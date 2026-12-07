"""
test_m5_parallel.py

M5 并发化 (2026-09-15) 的正确性回归测试。

为什么必须有这个测试
--------------------
原来 M5 是串行双层循环, 改成 ThreadPoolExecutor 之后, **结果会乱序返回**。
而 S_ans 的 (行=模型, 列=题) 布局、以及 `model_answers[k][l]` 这种
"第 k 题第 l 个模型"的下标约定, 是**整条下游链的隐含契约**:
  - S_ans 是能力空间的输入, 行序必须与 BACKBONE_MODELS 一致;
  - anchor_profiles[k]["answers"] 的顺序必须与 PROBE_MODELS 一致, 否则
    M9 的 profile→坐标映射会静默错位。
一旦并发填错顺序, 不会报错, 只会得到一份看不出问题的错误数据。

所以这里用一个**完成顺序恰好与提交顺序相反**的假客户端: 题号越大返回越快。
如果实现按"完成顺序"追加, 下面的断言必然失败。
"""
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from src.common.data_structures import Question  # noqa: E402
from src.offline.m5_model_evaluator import ModelEvaluator  # noqa: E402

MODELS = [
    {"name": "M0", "model_id": "m0"},
    {"name": "M1", "model_id": "m1"},
    {"name": "M2", "model_id": "m2"},
    {"name": "M3", "model_id": "m3"},      # 非 probe
]
PROBES = ["M0", "M1", "M2"]
K = 8


def make_questions():
    out = []
    for k in range(K):
        out.append(Question.from_dict({
            "qid": f"q{k}", "image_path": None, "question_text": "x",
            "choices": [], "answer": str(k), "question_type": "free_form",
            "task_type": "t", "domain": "d", "difficulty": "e", "metadata": {},
        }))
    return out


class FakeVLMClient:
    """
    确定性假客户端。答案 = f"{模型序号}-{题号}", 所以能从答案反推出
    "这条记录本来属于哪个 (模型, 题)" —— 顺序填错立刻能看出来。
    **延迟与题号成反比**: 题号越大越快完成, 完成顺序与提交顺序完全相反。
    """

    def __init__(self, sleep_base=0.02):
        self.sleep_base = sleep_base
        self.calls = []

    def call_zero_shot(self, model_name, question):
        self.calls.append((model_name, question.qid))
        k = int(question.qid[1:])
        l = int(model_name[1:])
        time.sleep(self.sleep_base * (K - k))      # 题号越大越快
        return {"answer": f"{l}-{k}", "confidence": 0.5 + 0.01 * l,
                "cost": 0.1 * (l + 1), "visual_ground": 0.3,
                "format_ok": True, "tokens_used": 10, "latency": 0.0}


class TestM5ParallelOrdering(unittest.TestCase):

    def setUp(self):
        self.qs = make_questions()
        self.fake = FakeVLMClient()
        self.ev = ModelEvaluator(
            model_list=MODELS, vlm_client=self.fake, probe_model_names=PROBES,
        )
        # 判分确定性化: 答案 f"{l}-{k}" 与真值 str(k) 相比 —— 这里不关心对错,
        # 只要判断结果可预测。改成"恒正确"以便独立检查 S_ans 布局。
        self.ev._judge_answer = lambda q, a: True

    def test_s_ans_shape(self):
        r = self.ev.evaluate(self.qs)
        self.assertEqual(r["S_ans"].shape, (len(MODELS), K))

    def test_all_models_were_called_once_per_question(self):
        self.ev.evaluate(self.qs)
        self.assertEqual(len(self.fake.calls), len(MODELS) * K)
        self.assertEqual(len(set(self.fake.calls)), len(MODELS) * K)

    def test_profiles_answers_not_scrambled(self):
        """
        核心断言: anchor_profiles[k]['answers'][l] 必须是"第 k 题、第 l 个 probe"
        的答案 —— 也就是 "l-k" 里 l 正好等于下标。
        若按完成顺序追加, 这里会全乱。
        """
        r = self.ev.evaluate(self.qs)
        profiles = r["anchor_profiles"]
        self.assertEqual(len(profiles), K)
        for k in range(K):
            ans = profiles[k]["answers"]
            self.assertEqual(len(ans), len(PROBES))
            for l in range(len(PROBES)):
                self.assertEqual(
                    ans[l], f"{l}-{k}",
                    f"profile[{k}].answers[{l}] 顺序错位: 得到 {ans[l]!r}",
                )

    def test_confidences_and_slot_ok_align(self):
        r = self.ev.evaluate(self.qs)
        for k in range(K):
            p = r["anchor_profiles"][k]
            self.assertEqual(len(p["confidences"]), len(PROBES))
            self.assertEqual(len(p["slot_ok"]), len(PROBES))
            for l in range(len(PROBES)):
                self.assertAlmostEqual(p["confidences"][l], 0.5 + 0.01 * l, places=6)
                self.assertTrue(p["slot_ok"][l])
            self.assertEqual(p["n_valid"], len(PROBES))

    def test_s_ans_all_correct_when_judge_says_correct(self):
        r = self.ev.evaluate(self.qs)
        self.assertTrue(np.all(r["S_ans"] == 1.0))

    def test_failure_recorded_as_error_and_zero(self):
        """异常路径不变: 该槽记 ERROR / conf 0.0 / format False / S_ans 0。"""
        def boom(name, q):
            if name == "M1" and q.qid == "q3":
                raise RuntimeError("mock failure")
            return FakeVLMClient.call_zero_shot(self.fake, name, q)
        self.fake.call_zero_shot = boom
        self.ev._judge_answer = lambda q, a: a != "ERROR"
        r = self.ev.evaluate(self.qs)
        self.assertEqual(r["S_ans"][1, 3], 0.0)
        p = r["anchor_profiles"][3]
        self.assertEqual(p["answers"][1], "ERROR")
        self.assertEqual(p["confidences"][1], 0.0)
        self.assertFalse(p["slot_ok"][1])
        self.assertEqual(p["n_valid"], len(PROBES) - 1)
        # 其它槽不受影响
        self.assertEqual(r["S_ans"][1, 2], 1.0)

    def test_progress_callback_called_per_model(self):
        seen = []
        self.ev.evaluate(self.qs, progress_callback=lambda i, n, a: seen.append((i, n, a)))
        self.assertEqual([n for _, n, _ in seen], [m["name"] for m in MODELS])
        self.assertEqual([i for i, _, _ in seen], list(range(len(MODELS))))


if __name__ == "__main__":
    unittest.main()
