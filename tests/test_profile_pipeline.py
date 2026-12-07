"""
test_profile_pipeline.py

profile 提取链路的**真测试** —— 2026-09-14 修复后的回归网。

背景: 原有的 test_m8_profile_builder.py / test_m5_model_evaluator.py 导入的是
`src.online.profile_builder` / `src.offline.model_evaluator`, 这两个模块并不存在,
所以整两个文件都被 skip 掉了 —— profile 这条链实际上一直没有测试。这里补上能跑的。

覆盖的四个修复:
  1. 无 CONFIDENCE 标记时 confidence 不再静默给 0.5  (vlm_client)
  2. agreement/entropy 先归一化再比, 且只统计有标记的槽  (summarize_slots)
  3. profile 带 slot_ok / n_valid, 能定位是哪一槽没答出来
  4. M9 特征向量降到 4 维, 且无效槽不污染置信度统计
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from src.common.data_structures import Question  # noqa: E402
from src.online.m8_profile_builder import summarize_slots  # noqa: E402
from src.online.m9_svd_mapper import _profile_to_vector  # noqa: E402
from src.utils.vlm_client import (  # noqa: E402
    VLMClient,
    normalize_answer_for_agreement,
    profile_provenance,
)

MC_CHOICES = ["10", "40", "70", "140"]  # 与 mathvista_777 一致, 正确项 B=40


def mc_question():
    return Question.from_dict({
        "qid": "t_mc", "image_path": None, "question_text": "q",
        "choices": list(MC_CHOICES), "answer": "B",
        "question_type": "multi_choice", "task_type": "t",
        "domain": "d", "difficulty": "e", "metadata": {},
    })


def ff_question():
    return Question.from_dict({
        "qid": "t_ff", "image_path": None, "question_text": "q",
        "choices": [], "answer": "5",
        "question_type": "free_form", "task_type": "t",
        "domain": "d", "difficulty": "e", "metadata": {},
    })


class TestParseAnswerConfidence(unittest.TestCase):
    """修复 1: 无标记时不再给 0.5。"""

    def setUp(self):
        self.client = VLMClient()

    def test_marker_parsed(self):
        ans, conf, fmt = self.client._parse_answer_confidence("B\nCONFIDENCE: 90")
        self.assertEqual(ans, "B")
        self.assertAlmostEqual(conf, 0.9)
        self.assertTrue(fmt)

    def test_no_marker_gives_zero_not_half(self):
        """旧实现给 0.5 —— 会让'没答出来'和'真报 50%'完全无法区分。"""
        ans, conf, fmt = self.client._parse_answer_confidence(
            "The user wants me to find the perimeter of the parallelogram..."
        )
        self.assertEqual(conf, 0.0)
        self.assertFalse(fmt)

    def test_genuine_50_is_distinguishable_from_no_marker(self):
        _, conf_real, fmt_real = self.client._parse_answer_confidence("B\nCONFIDENCE: 50")
        _, conf_none, fmt_none = self.client._parse_answer_confidence("B")
        self.assertAlmostEqual(conf_real, 0.5)
        self.assertAlmostEqual(conf_none, 0.0)
        self.assertNotEqual(fmt_real, fmt_none)

    def test_thinking_block_stripped(self):
        raw = "<think>We have a circle ...</think>\n\nD\nCONFIDENCE: 100"
        ans, conf, fmt = self.client._parse_answer_confidence(raw)
        self.assertEqual(ans, "D")
        self.assertAlmostEqual(conf, 1.0)
        self.assertTrue(fmt)

    def test_reasoning_before_answer_takes_last_line(self):
        """先推理、末尾才给答案的模型不能被抽到首行推理文字。"""
        raw = "First I compute 2*(3+2)=10.\nThen the answer is 10\nCONFIDENCE: 100"
        ans, _, _ = self.client._parse_answer_confidence(raw)
        self.assertEqual(ans, "Then the answer is 10")

    def test_letter_beyond_e(self):
        """MathVista 选项最多 8 个, 真值里出现过 F/G; 旧的 [A-E] 会漏。"""
        ans, _, _ = self.client._parse_answer_confidence("F")
        self.assertEqual(ans, "F")


class TestNormalizeAnswer(unittest.TestCase):
    """修复 2 的基石: 归一化。"""

    def test_bare_letter(self):
        self.assertEqual(normalize_answer_for_agreement("B", "multi_choice", MC_CHOICES), "B")
        self.assertEqual(normalize_answer_for_agreement("(B)", "multi_choice", MC_CHOICES), "B")
        self.assertEqual(normalize_answer_for_agreement("b.", "multi_choice", MC_CHOICES), "B")

    def test_prose_containing_option_content(self):
        """internvl3.5 惯用整句 —— 关键场景。"""
        ans = "The perimeter is 2*(10+10) = 40 ft, so the answer is B."
        self.assertEqual(normalize_answer_for_agreement(ans, "multi_choice", MC_CHOICES), "B")

    def test_prose_containing_only_choice_text(self):
        self.assertEqual(
            normalize_answer_for_agreement("It should be 70", "multi_choice", MC_CHOICES), "C")

    def test_free_form_last_number(self):
        self.assertEqual(
            normalize_answer_for_agreement("So the total is 5.", "free_form", []), "5")

    def test_empty(self):
        self.assertEqual(normalize_answer_for_agreement("", "multi_choice", MC_CHOICES), "")
        self.assertEqual(normalize_answer_for_agreement(None, "free_form", []), "")


class TestSummarizeSlots(unittest.TestCase):
    """修复 2+3: 只统计有标记的槽, 归一化后比, 并记录 slot_ok / n_valid。"""

    def test_unmarked_slot_excluded(self):
        p = summarize_slots(
            confidences=[0.95, 1.0, 0.0],
            answers=["B", "B", "The user wants me to find ..."],
            costs=[0.0, 0.0, 0.0],
            visual_grounds=[0.3, 0.3, 0.9],
            format_flags=[True, True, False],
            question=mc_question(),
        )
        self.assertEqual(p["slot_ok"], [True, True, False])
        self.assertEqual(p["n_valid"], 2)
        self.assertEqual(p["agreement"], 1.0)
        self.assertFalse(p["format_stable"])

    def test_prose_with_marker_counts_as_agreement(self):
        """有标记的散文作答必须能算成一致 —— 这是 108/800 条的真实场景。"""
        p = summarize_slots(
            confidences=[0.95, 1.0, 0.9],
            answers=["B", "B", "The perimeter is 40 ft, so the answer is B."],
            costs=[0.0, 0.0, 0.0],
            visual_grounds=[0.3, 0.3, 0.6],
            format_flags=[True, True, True],
            question=mc_question(),
        )
        self.assertEqual(p["n_valid"], 3)
        self.assertEqual(p["agreement"], 1.0)
        self.assertEqual(p["entropy"], 0.0)

    def test_disagreement_still_detected(self):
        p = summarize_slots(
            confidences=[0.9, 0.9, 0.9],
            answers=["A", "B", "C"],
            costs=[0.0, 0.0, 0.0],
            visual_grounds=[0.3, 0.3, 0.3],
            format_flags=[True, True, True],
            question=mc_question(),
        )
        self.assertAlmostEqual(p["agreement"], 1 / 3, places=4)
        self.assertAlmostEqual(p["entropy"], 1.0, places=4)

    def test_unmappable_answers_do_not_agree_with_each_other(self):
        """
        三条都答了、但都映射不到选项 —— 不能算成"完全一致"。
        若直接用空串比对, 三个空串会相等 → agreement=1.0, 这是错的;
        正确语义是"三个都没对上" → 1/3。agreement 也必须严格等于 k/n_valid。
        """
        p = summarize_slots(
            confidences=[0.9, 0.9, 0.9],
            answers=["hmm not sure", "let me think again", "unclear"],
            costs=[0.0, 0.0, 0.0],
            visual_grounds=[0.3, 0.3, 0.3],
            format_flags=[True, True, True],
            question=mc_question(),
        )
        self.assertEqual(p["n_valid"], 3)
        self.assertAlmostEqual(p["agreement"], 1 / 3, places=4)
        self.assertIn(round(p["agreement"], 4),
                      {round(1 / 3, 4), round(2 / 3, 4), 1.0},
                      "agreement 必须是 k/n_valid 形式")

    def test_all_invalid(self):
        p = summarize_slots(
            confidences=[0.0, 0.0, 0.0],
            answers=["", "", ""],
            costs=[0.0, 0.0, 0.0],
            visual_grounds=[0.0, 0.0, 0.0],
            format_flags=[False, False, False],
            question=ff_question(),
        )
        self.assertEqual(p["n_valid"], 0)
        self.assertEqual(p["agreement"], 0.0)
        self.assertEqual(p["entropy"], 0.0)


class TestProfileToVector(unittest.TestCase):
    """修复 4: 4 维, 无效槽不污染置信度统计。"""

    def test_dimension_is_4(self):
        p = summarize_slots([0.9, 0.9, 0.9], ["A", "A", "A"], [0, 0, 0],
                           [0.3, 0.3, 0.3], [True, True, True], mc_question())
        self.assertEqual(_profile_to_vector(p).shape, (4,))

    def test_invalid_slot_excluded_from_confidence_stats(self):
        """无效槽的 conf 已被置 0.0, 不能再拉低 mean(conf)。"""
        with_bad = summarize_slots([0.9, 0.9, 0.0], ["A", "A", ""], [0, 0, 0],
                                  [0.3, 0.3, 0.0], [True, True, False], mc_question())
        all_good = summarize_slots([0.9, 0.9, 0.9], ["A", "A", "A"], [0, 0, 0],
                                   [0.3, 0.3, 0.3], [True, True, True], mc_question())
        v1, v2 = _profile_to_vector(with_bad), _profile_to_vector(all_good)
        self.assertAlmostEqual(v1[0], 0.9, places=6)   # mean(conf) 不受无效槽影响
        self.assertAlmostEqual(v1[0], v2[0], places=6)
        self.assertAlmostEqual(v1[3], 2 / 3, places=6)  # n_valid/n_total 区分两者
        self.assertAlmostEqual(v2[3], 1.0, places=6)

    def test_backward_compatible_without_slot_ok(self):
        """旧 profile 没有 slot_ok 时按"全部有效"处理, 不能崩。"""
        old = {"confidences": [0.9, 0.8, 0.7], "answers": ["A", "A", "B"],
               "agreement": 0.67, "entropy": 0.9, "format_stable": True,
               "visual_ground": 0.5, "cost_per_model": [0, 0, 0]}
        v = _profile_to_vector(old)
        self.assertEqual(v.shape, (4,))
        self.assertAlmostEqual(v[0], 0.8, places=6)
        self.assertAlmostEqual(v[3], 1.0, places=6)


class TestProvenance(unittest.TestCase):
    """修复 5: 口径指纹必须带上 max_tokens (旧 panel 缺这一项)。"""

    def test_has_max_tokens_and_versions(self):
        p = profile_provenance()
        for k in ("probe_models", "n_probe", "temperature", "max_tokens",
                  "profile_prompt_sha256", "profile_parser_version",
                  "profile_feature_version"):
            self.assertIn(k, p, f"指纹缺字段: {k}")
        self.assertIsNotNone(p["max_tokens"])
        self.assertEqual(p["n_probe"], len(p["probe_models"]))

    def test_records_effective_tokens_not_just_cap(self):
        """
        全局 max_tokens=2048, 但 internVL 走 request_max_tokens=8192。
        指纹必须记下"实际发出去的值", 否则后人会以为它跑在 2048。
        """
        p = profile_provenance()
        self.assertIn("per_model_effective_max_tokens", p)
        eff = p["per_model_effective_max_tokens"]
        self.assertEqual(set(eff), {m["name"] for m in p["probe_models"]},
                         "每个 probe 都必须有生效预算")
        if "internvl3.5-241b-a28b" in eff:
            self.assertEqual(eff["internvl3.5-241b-a28b"], 8192)
            self.assertNotEqual(eff["internvl3.5-241b-a28b"], p["max_tokens"],
                                "生效值不应退化成全局默认值")

    def test_effective_tokens_respect_cap(self):
        """request > cap 时必须被 cap 夹住。"""
        fake = [
            {"name": "A", "model_id": "a", "request_max_tokens": 99999,
             "max_tokens": 100},
            {"name": "B", "model_id": "b", "request_max_tokens": 512},
        ]
        eff = profile_provenance(fake)["per_model_effective_max_tokens"]
        self.assertEqual(eff["A"], 100)
        self.assertEqual(eff["B"], 512)
        self.assertIn("A", profile_provenance(fake)["per_model_max_tokens_cap"])


if __name__ == "__main__":
    unittest.main()
