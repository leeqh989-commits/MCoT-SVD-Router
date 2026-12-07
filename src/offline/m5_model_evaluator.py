"""
M5 多模型评测器 (最简版)

对 K 个锚点题目用 L 个主干模型逐题调用 VLM API 进行评测，
仅产出 S_ans (答案正确性矩阵) 和锚点 Profile。
"""
import os
import sys
import warnings
import concurrent.futures as cf
from collections import Counter
from math import log
from typing import Callable, Dict, List, Optional

import numpy as np
from openai import OpenAI
from tqdm import tqdm

# 兼容直接运行和包导入两种方式
_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.config import (
    BACKBONE_MODELS,
    JUDGE_API_CONFIG,
    PROBE_MODELS,
    VLM_CLIENT_CONFIG,
)
from src.common.data_structures import Question
from src.utils.vlm_client import (
    VLMClient,
    normalize_answer_for_agreement,
    profile_provenance,
)
from src.online.m8_profile_builder import summarize_slots


# 答案语义匹配 Prompt (参考 MathvistaQA_Cantor_Raw.py 的中等严格度规则)
JUDGE_SEMANTIC_MATCH_PROMPT = """
You are a math semantic matching expert. Determine if the model's answer matches the standard answer (semantically equivalent) using MODERATE rules:
1. Ignore units (e.g., "1000" = "1000 grams" = "1000g")
2. Ignore extra explanatory text (e.g., "1000" = "the answer is 1000")
3. CONSIDER case sensitivity (e.g., "ABC" ≠ "abc")
4. CONSIDER punctuation for numbers (e.g., "1,000" ≠ "1000")
5. Ignore minor formatting differences (e.g., "3/4" = "0.75")

For multiple choice, the standard answer may be a letter (e.g., "B") with options listed below; judge whether the model's answer corresponds to the same option.

Input:
- Standard answer: {standard_text}
- Model answer: {model_answer}

Output format (MUST return only one word):
- "correct" if semantically equivalent per rules
- "incorrect" if core value/answer is different
"""


class ModelEvaluator:
    """多模型评测器 (最简版: 只评测答案正确性)。"""

    def __init__(
        self,
        model_list: Optional[List[Dict]] = None,
        vlm_client: Optional[VLMClient] = None,
        probe_model_names: Optional[List[str]] = None,
        max_workers: Optional[int] = None,
    ) -> None:
        # model_list       : 全部候选模型 → 决定 S_ans 的行数 L
        # probe_model_names: 只用于聚合 anchor_profiles, 保持与查询侧口径一致
        #                    (查询侧的 profile 由 M8 用 PROBE_MODELS 产出)
        # max_workers      : 并发调用数; None 时读 VLM_CLIENT_CONFIG["concurrent_limit"]
        self.model_list = model_list if model_list is not None else BACKBONE_MODELS
        self.vlm_client = vlm_client if vlm_client is not None else VLMClient()
        self.probe_model_names = (
            list(probe_model_names) if probe_model_names is not None
            else [m["name"] for m in PROBE_MODELS]
        )
        self.max_workers = max_workers

        # AI 判分客户端 (纯文本语义匹配, 复用 JUDGE_API_CONFIG)
        self.judge_client = OpenAI(
            api_key=JUDGE_API_CONFIG.get("api_key", ""),
            base_url=JUDGE_API_CONFIG.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        )
        self.judge_model = JUDGE_API_CONFIG.get("model", "qwen-plus")

    # ------------------------------------------------------------------
    # 公开入口
    # ------------------------------------------------------------------

    def evaluate(
        self,
        anchor_questions: List[Question],
        progress_callback: Optional[Callable[[int, str, float], None]] = None,
    ) -> Dict:
        """
        对锚点题目进行多模型评测 (zero-shot)。

        对每个 (model, question) 组合调用 VLM API，收集答案正确性。

        Parameters
        ----------
        anchor_questions : List[Question]
            K 个锚点题目。
        progress_callback : Optional[Callable]
            进度回调，签名为 callback(model_idx, model_name, accuracy)。
            在每完成一个模型的评测后调用，供 M13 使用。

        Returns
        -------
        Dict
            {
                "S_ans":           np.ndarray (L, K)  答案正确性
                "anchor_profiles": List[Dict]          K 个锚点 Profile
                "model_results":   Dict               评测汇总
            }
        """
        L = len(self.model_list)
        K = len(anchor_questions)

        S_ans = np.zeros((L, K), dtype=np.float32)

        # 收集每个锚点的多模型回答
        model_answers: List[List[str]] = [[] for _ in range(K)]
        model_confidences: List[List[float]] = [[] for _ in range(K)]
        model_costs: List[List[float]] = [[] for _ in range(K)]
        model_visual_grounds: List[List[float]] = [[] for _ in range(K)]
        model_format_flags: List[List[bool]] = [[] for _ in range(K)]

        # 逐模型、逐题评测 —— **并发** (2026-09-15 改)
        #   为什么改: 原来是纯串行双层循环, 而 config.VLM_CLIENT_CONFIG["concurrent_limit"]
        #   = 4 这个参数**全项目没有任何地方读它**。冒烟实测 internvl 平均 27.5s/题
        #   (最大 42.8s), 200 题串行就是 92 分钟——单它一个就占了 M5 总时长的一大半。
        #   并发只改"怎么调", 不改任何口径: 同样的问题/prompt/预算, S_ans 与各列表的
        #   顺序仍然严格按 (模型, 题号) 填回去。
        n_workers = max(1, int(self.max_workers
                               if self.max_workers
                               else VLM_CLIENT_CONFIG.get("concurrent_limit", 4)))

        for l_idx, model_info in enumerate(self.model_list):
            model_name = model_info["name"]

            def _one(kq, _name=model_name):
                k_idx, question = kq
                try:
                    result = self.vlm_client.call_zero_shot(_name, question)
                    answer = result.get("answer", "")
                    # 答案正确性: AI 语义判分 (参考 MathvistaQA 的 semantic match)
                    is_correct = self._judge_answer(question, answer)
                    return {
                        "k": k_idx, "ok": True, "answer": answer,
                        "correct": bool(is_correct),
                        "conf": float(result.get("confidence", 0.0)),
                        "cost": float(result.get("cost", 0.0)),
                        "vg": float(result.get("visual_ground", 0.0)),
                        "fmt": bool(result.get("format_ok", False)),
                    }
                except Exception as e:
                    warnings.warn(
                        f"[M5] API 调用失败 ({_name} on {question.qid}): {e}"
                    )
                    return {"k": k_idx, "ok": False, "answer": "ERROR",
                            "correct": False, "conf": 0.0, "cost": 0.0,
                            "vg": 0.0, "fmt": False}

            results: List[Optional[Dict]] = [None] * K
            done = 0
            done_correct = 0
            with cf.ThreadPoolExecutor(max_workers=n_workers) as ex:
                futs = [ex.submit(_one, (k, q))
                        for k, q in enumerate(anchor_questions)]
                pbar = tqdm(
                    cf.as_completed(futs), total=K,
                    desc=f"[M5] {model_name} (x{n_workers})", unit="q",
                )
                for fu in pbar:
                    rec = fu.result()
                    results[rec["k"]] = rec
                    done += 1
                    done_correct += rec["correct"]
                    pbar.set_postfix({"acc": f"{done_correct}/{done}"})

            # **按 k_idx 顺序**填回, 复现串行版的数据布局
            correct_count = 0
            for k_idx in range(K):
                rec = results[k_idx]
                assert rec is not None, f"结果缺失: {model_name} k={k_idx}"
                S_ans[l_idx, k_idx] = 1.0 if rec["correct"] else 0.0
                if rec["correct"]:
                    correct_count += 1
                model_answers[k_idx].append(rec["answer"])
                model_confidences[k_idx].append(rec["conf"])
                model_costs[k_idx].append(rec["cost"])
                model_visual_grounds[k_idx].append(rec["vg"])
                model_format_flags[k_idx].append(rec["fmt"])

            # 每个模型完成后打印中间准确率
            acc = correct_count / K if K > 0 else 0.0
            print(f"[M5] {model_name}: {correct_count}/{K} correct ({acc:.2%})")

            # 回调通知 M13
            if progress_callback:
                progress_callback(l_idx, model_name, acc)

        # 构建 anchor_profiles
        # 注意: S_ans 用全部 model_list (L 个), 但 anchor_profiles 只用 probe 子集 ——
        # 查询侧的 profile 由 M8 用 PROBE_MODELS 产出, 两侧必须是同一批模型才对得上。
        probe_idx = [i for i, m in enumerate(self.model_list)
                     if m["name"] in self.probe_model_names]
        missing = [n for n in self.probe_model_names
                   if n not in {m["name"] for m in self.model_list}]
        if missing:
            raise ValueError(
                f"[M5] probe_model_names 中的 {missing} 不在候选池 model_list 里; "
                f"锚点 profile 的口径会不完整, 且与查询侧 profile 不可比。"
                f"请检查 config 的 PROBE_MODELS / BACKBONE_MODELS。"
            )
        if not probe_idx:
            raise ValueError("[M5] probe 子集与候选池无交集。")
        print(
            f"[M5] S_ans 用 {len(self.model_list)} 个模型; "
            f"anchor_profiles 只用 {len(probe_idx)} 个: "
            f"{[self.model_list[i]['name'] for i in probe_idx]}"
        )

        anchor_profiles = []
        for k_idx, question in enumerate(anchor_questions):
            profile = self._build_profile(
                confidences=[model_confidences[k_idx][i] for i in probe_idx],
                answers=[model_answers[k_idx][i] for i in probe_idx],
                costs=[model_costs[k_idx][i] for i in probe_idx],
                visual_grounds=[model_visual_grounds[k_idx][i] for i in probe_idx],
                format_flags=[model_format_flags[k_idx][i] for i in probe_idx],
                question=question,
            )
            anchor_profiles.append(profile)

        # 模型结果汇总
        model_results = {
            "num_models": L,
            "num_anchors": K,
            "per_model_mean": {
                self.model_list[l]["name"]: float(S_ans[l].mean())
                for l in range(L)
            },
        }

        return {
            "S_ans": S_ans,
            "anchor_profiles": anchor_profiles,
            "model_results": model_results,
            # 口径指纹: 由 run_phase1 写成 anchor_profiles.panel.json。
            # 没有它就无法核对锚点侧与 demo/在线侧是否同口径 —— 而两侧口径不同时,
            # M9 的"最近邻"是在比两套不同分布下算出来的向量。
            "profile_panel": profile_provenance(
                [self.model_list[i] for i in probe_idx]
            ),
        }

    def _judge_answer(self, question: Question, model_answer: str) -> bool:
        """
        用 AI 语义匹配判断模型答案是否正确。

        参考 MathvistaQA_Cantor_Raw.py: 调用 Qwen 文本模型做中等严格度匹配,
        失败时退回本地字母匹配。
        """
        if not model_answer or not model_answer.strip():
            return False

        # 标准答案: 选择题附加选项列表, 便于 AI 理解字母与选项内容的对应关系
        standard_text = question.answer
        if question.choices:
            options_text = "\n".join(question.choices)
            standard_text = f"{question.answer}\nOptions:\n{options_text}"

        match_prompt = JUDGE_SEMANTIC_MATCH_PROMPT.format(
            standard_text=standard_text,
            model_answer=model_answer.strip(),
        )

        try:
            completion = self.judge_client.chat.completions.create(
                model=self.judge_model,
                messages=[
                    {"role": "system", "content": "You must return only 'correct' or 'incorrect'."},
                    {"role": "user", "content": match_prompt},
                ],
                temperature=0.0,
            )
            match_result = (completion.choices[0].message.content or "").strip().lower()
            return match_result == "correct"
        except Exception as e:
            warnings.warn(f"[M5] AI 判分失败, 退回本地归一化匹配: {e}")
            # 旧实现是 `model_answer[0] == question.answer` —— **取首字符**比字母,
            # 于是答案 "Because the ..." 与正确项 "B" 会被判成相同 (首字母恰好是 B)。
            # 现在改成与 profile 侧同一套归一化, 再比。
            na = normalize_answer_for_agreement(
                model_answer, question.question_type, question.choices
            )
            gt = str(question.answer).strip()
            if not na:
                return False
            if question.question_type == "multi_choice":
                return na.upper() == gt.upper()
            try:
                return float(na) == float(gt.replace(",", ""))
            except (TypeError, ValueError):
                return na.lower() == gt.lower()

    # ------------------------------------------------------------------
    # Profile 构建 (纯计算)
    # ------------------------------------------------------------------

    def _build_profile(
        self,
        confidences: List[float],
        answers: List[str],
        costs: List[float],
        visual_grounds: List[float],
        format_flags: List[bool],
        question: Optional[Question] = None,
    ) -> Dict:
        """
        构建锚点 Profile。**必须与 M8.build_profile 逐行同构** ——
        查询侧(M8)与锚点侧(M5)的特征口径不一致, 最近邻就是在比两套不同的向量。

        Parameters
        ----------
        confidences : List[float]
            L 个模型的置信度。
        answers : List[str]
            L 个模型的回答。
        costs : List[float]
            L 个模型的 API 调用成本。
        visual_grounds : List[float]
            L 个模型的视觉锚定质量 (来自 _estimate_visual_ground)。
        format_flags : List[bool]
            L 个模型的输出格式合规标志 (来自 _parse_answer_confidence)。
        question : Optional[Question]
            用于答案归一化 (需要 question_type 与 choices)。

        Returns
        -------
        Dict
            Profile 字典:
            {
                "confidences":    List[float],
                "answers":        List[str],
                "agreement":      float,
                "entropy":        float,
                "format_stable":  bool,
                "visual_ground":  float,
                "cost_per_model": List[float],
                "slot_ok":        List[bool],
                "n_valid":        int,
            }
        """
        L = len(confidences)
        # 汇总逻辑与 M8 共用同一份实现 (summarize_slots), 不再各写一份。
        return summarize_slots(
            confidences=confidences,
            answers=answers,
            costs=costs,
            visual_grounds=visual_grounds,
            format_flags=format_flags,
            question=question,
        )


# ===== 调试入口 =====
if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    import numpy as np
    from src.config import N_TRAIN_SUBSET
    from src.common.data_structures import Question
    from src.offline.m1_dataloader import load_dataset
    from src.offline.m4_anchor_selector import AnchorSelector
    from src.offline.m2_multimodal_encoder import MultimodalEncoder

    print("=" * 60)
    print("M5 多模型评测器 (API 调试)")
    print("=" * 60)

    # 1. 加载少量数据 → 模拟锚点
    N = min(N_TRAIN_SUBSET, 50)
    train_qs, _ = load_dataset("scienceqa", n_train=N)
    print(f"\n训练题: {len(train_qs)} 道")

    # 2. 编码 + 聚类 → 选出 K 个锚点
    encoder = MultimodalEncoder()
    K_anchor = min(5, len(train_qs))
    selector = AnchorSelector(K=K_anchor)
    result = selector.select(train_qs, encoder)
    anchor_qs = result["anchor_questions"]
    print(f"锚点题: {len(anchor_qs)} 道")

    for i, q in enumerate(anchor_qs):
        text = q.question_text[:50].replace("\n", " ")
        print(f"  [{i}] {q.qid} | answer={q.answer} | diff={q.difficulty} | {text}...")

    # 3. 选少量模型 (首次只测 1 个控制成本, 跑通后逐步增加)
    model_subset = [BACKBONE_MODELS[0]]  # 只测 Qwen3-VL
    print(f"\n评测模型: {[m['name'] for m in model_subset]}")

    # 4. 真 API 评测 (需先在 .env 中填入 QWEN_API_KEY)
    evaluator = ModelEvaluator(model_list=model_subset)
    eval_result = evaluator.evaluate(anchor_qs)

    S_ans = eval_result["S_ans"]
    anchor_profiles = eval_result["anchor_profiles"]
    model_results = eval_result["model_results"]

    # 5. 输出 S_ans 矩阵
    L = len(model_subset)
    K = K_anchor
    print(f"\nS_ans 矩阵 ({L} models × {K} anchors):")
    header = "       " + " ".join(f"[a{i}]" for i in range(K))
    print(header)
    for l in range(L):
        row = f"{model_subset[l]['name']:>6s} " + " ".join(
            f" {S_ans[l, k]:.0f}  " for k in range(K)
        )
        print(row)

    # 6. 模型准确率汇总
    print(f"\n模型准确率汇总:")
    for name, acc in model_results["per_model_mean"].items():
        print(f"  {name}: {acc:.2%}")

    # 7. 打印一个 anchor_profile
    print(f"\n锚点 Profile 示例 (第1个):")
    p0 = anchor_profiles[0]
    print(f"  answers:       {p0['answers']}")
    print(f"  confidences:   {[f'{c:.3f}' for c in p0['confidences']]}")
    print(f"  agreement:     {p0['agreement']:.3f}")
    print(f"  entropy:       {p0['entropy']:.3f}")
    print(f"  format_stable: {p0['format_stable']}")
    print(f"  visual_ground: {p0['visual_ground']:.3f}")

    print(f"\n✓ M5 调试通过")
