"""
M8 Profile 构建器

为在线阶段的新题目构建 profile (只用 probe 模型)。

使用探针模型通过 VLM API 对题目进行真实评测，
提取 confidences、answers、agreement、entropy 等特征，
用于后续 SVD 映射和模型路由。
"""

from src.utils import provider_stop
import os
import sys
import warnings
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

# 兼容直接运行和包导入两种方式
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.config import PROBE_MODELS, BACKBONE_MODELS, PROBE_SLOT_REPAIR_MAX
from src.common.data_structures import Question
from src.utils.vlm_client import VLMClient, normalize_answer_for_agreement


def summarize_slots(
    confidences: List[float],
    answers: List[str],
    costs: List[float],
    visual_grounds: List[float],
    format_flags: List[bool],
    question: Optional[Question] = None,
) -> Dict:
    """
    把各 probe 槽的原始输出汇总成 profile —— **全流程唯一的汇总实现**。

    为什么抽出来: 原先 M8.build_profile 与 M5._build_profile 是两份逐行复制
    的实现, 2026-09-14 排查时发现两边的口径必须手动保持同步, 一旦漂移,
    查询侧与锚点侧的特征就不在一个空间里, M9 的"最近邻"失效。

    agreement / entropy 的两道门槛 (2026-09-14 在 800 条 demo 上实测)
    -----------------------------------------------------------------
    agreement / entropy **只在有标记的槽上**统计, 且先做答案归一化。
      1) 无标记槽 = 没答出来 (输出被截断/格式不合规), 它的 answer 是残缺推理。
         demo 侧这类有 212/800, 其中只有 25% 恰好含有正确短答案, 另 75% 是纯垃圾。
      2) 有标记但用整句作答的也有 108/800 (internvl3.5 惯用散文)。精确字符串
         比对会把它判成"不一致", 实测 115 条里 68 条 (59.1%) 其实是同一个答案。
    只做 1 → 0.7821; 只做 2 → 更低; 两者都做 → 0.8492,
    "三槽全一致"的条目从 337 升到 531。

    Parameters
    ----------
    confidences, answers, costs, visual_grounds, format_flags : List
        长度相同的各槽原始结果, 顺序即面板顺序。
    question : Optional[Question]
        提供 question_type / choices 用于答案归一化。

    Returns
    -------
    Dict
        profile 字典 (见 build_profile 的 Returns)。
    """
    q_type = question.question_type if question is not None else None
    q_choices = question.choices if question is not None else None

    valid_idx = [i for i, ok in enumerate(format_flags) if ok]
    n_valid = len(valid_idx)
    # 无法归一化的答案**不能互相算作一致**: 给每个槽一个独占 token。
    # 否则三个槽都映射不出来时会退化成"三个空串相等" → agreement=1.0,
    # 而正确语义是"三个都答了但都没对上任何选项" → agreement=1/3。
    # 用独占 token 而不是直接剔除, 还能让 agreement 严格等于 k/n_valid。
    norm_answers = []
    for pos, i in enumerate(valid_idx):
        a = normalize_answer_for_agreement(answers[i], q_type, q_choices)
        norm_answers.append(a if a else f"<unmapped:{pos}>")

    # agreement: 有效槽里多数答案的占比 (分母 = n_valid)
    answer_counts = Counter(norm_answers)
    if norm_answers:
        agreement = round(answer_counts.most_common(1)[0][1] / len(norm_answers), 4)
    else:
        agreement = 0.0

    # entropy: 有效槽的答案分布熵, 归一化到 [0, 1]
    entropy = 0.0
    for count in answer_counts.values():
        p = count / len(norm_answers)
        if p > 0:
            entropy -= p * np.log2(p)
    max_entropy = np.log2(len(norm_answers)) if len(norm_answers) > 1 else 1.0
    entropy = round(float(entropy / max_entropy), 4) if max_entropy > 0 else 0.0

    # format_stable: 保留以向后兼容 = 所有槽都有标记 (= n_valid == len)。
    # 它已被 slot_ok / n_valid 完全覆盖。
    format_stable = all(format_flags) if format_flags else False

    # visual_ground: 保留计算与存储, 但**不再进 M9 特征向量** ——
    # 实测它量的是"答案有多长"(internVL 答散文 0.386 vs 答短答 0.300,
    # 605/800 恒为 0.3), 且方向相反: 越是被截断的长 CoT 越容易命中
    # "image/figure" 而得分更高。
    visual_ground = round(float(np.mean(visual_grounds)), 4) if visual_grounds else 0.0

    # cost_per_model: 归一化成本 (保留, 下游未使用)
    max_cost = max(costs) if costs else 1.0
    cost_per_model = [
        round(c / max_cost, 4) if max_cost > 0 else 0.0 for c in costs
    ]

    return {
        "confidences": [float(c) for c in confidences],
        "answers": [str(a) for a in answers],
        "agreement": float(agreement),
        "entropy": float(entropy),
        "format_stable": format_stable,
        "visual_ground": visual_ground,
        "cost_per_model": cost_per_model,
        # 新增: 逐槽有效性。旧实现把 3 个槽压成一个布尔位, 出了问题定位不到
        # 是哪一槽, 事后也无法区分"没答出来"与"真报 0%"。见 2026-09-14 诊断。
        "slot_ok": [bool(f) for f in format_flags],
        "n_valid": n_valid,
    }


def build_profile(
    question: Question,
    probe_models: Optional[List[Dict]] = None,
    vlm_client: Optional[VLMClient] = None,
) -> Dict:
    """
    为给定题目构建 profile。

    使用少量 probe 模型对题目进行真实 API 评测，
    提取 confidences、answers、agreement、entropy 等特征。

    Parameters
    ----------
    question : Question
        待评测的题目。
    probe_models : Optional[List[Dict]]
        probe 模型列表，默认使用 PROBE_MODELS。
    vlm_client : Optional[VLMClient]
        VLM 客户端实例，若未传入则内部创建。

    Returns
    -------
    Dict
        {
            "confidences":    List[float],   # probe 模型置信度 (无标记槽为 0.0)
            "answers":        List[str],     # probe 模型回答
            "agreement":      float,         # 有效槽里多数答案的占比 0~1
            "entropy":        float,         # 有效槽的答案分布熵 (归一化)
            "format_stable":   bool,         # 所有槽是否都有标记 (= n_valid == n)
            "visual_ground":  float,         # 视觉锚定质量 0~1 (已不进特征向量)
            "cost_per_model": List[float],   # probe 模型归一化成本
            "slot_ok":        List[bool],    # 逐个槽是否有可解析的标记
            "n_valid":        int,           # slot_ok 中 True 的个数
        }
    """
    if probe_models is None:
        probe_models = PROBE_MODELS
    if vlm_client is None:
        vlm_client = VLMClient()

    n_probes = len(probe_models)
    confidences: List[float] = []
    answers: List[str] = []
    costs: List[float] = []
    tokens: List[int] = []
    latencies: List[float] = []
    errors: List[bool] = []
    visual_grounds: List[float] = []
    format_flags: List[bool] = []

    for probe_info in probe_models:
        model_name = probe_info["name"]
        try:
            result = vlm_client.call_zero_shot(model_name, question)
            confidences.append(result.get("confidence", 0.0))
            answers.append(result.get("answer", ""))
            costs.append(result.get("cost", 0.0))
            tokens.append(int(result.get("tokens_used", 0)))
            latencies.append(float(result.get("latency", 0.0)))
            errors.append(False)
            visual_grounds.append(result.get("visual_ground", 0.0))
            format_flags.append(result.get("format_ok", False))
        except Exception as e:
            provider_stop.raise_if_stopped(e)
            warnings.warn(
                f"[M8] Probe 模型 {model_name} 调用失败 ({question.qid}): {e}"
            )
            confidences.append(0.0)
            answers.append("ERROR")
            costs.append(0.0)
            tokens.append(0)
            latencies.append(0.0)
            errors.append(True)
            visual_grounds.append(0.0)
            format_flags.append(False)

    # --- 有界补槽 (2026-10-10) ---
    # 某个 probe 首采没吐可解析标记 / 调用失败时，对该**槽**重探至多
    # PROBE_SLOT_REPAIR_MAX 次，直到三槽齐全。重探的是**输入**（profile 是
    # 路由与检索的输入），不是按结果调参。InternVL 首采偶发丢 CONFIDENCE 标记，
    # 这一步把"槽坏"从结果里挤出去。
    for _ in range(PROBE_SLOT_REPAIR_MAX):
        bad = [i for i, ok in enumerate(format_flags) if not ok]
        if not bad:
            break
        for i in bad:
            model_name = probe_models[i]["name"]
            try:
                result = vlm_client.call_zero_shot(model_name, question)
            except Exception as e:
                provider_stop.raise_if_stopped(e)
                warnings.warn(
                    f"[M8] Probe 模型 {model_name} 补槽失败 ({question.qid}): {e}"
                )
                continue
            if result.get("format_ok", False):
                confidences[i] = result.get("confidence", 0.0)
                answers[i] = result.get("answer", "")
                costs[i] = result.get("cost", 0.0)
                tokens[i] = int(result.get("tokens_used", 0))
                latencies[i] = float(result.get("latency", 0.0))
                errors[i] = False
                visual_grounds[i] = result.get("visual_ground", 0.0)
                format_flags[i] = True

    # --- 汇总 --- (唯一实现在 summarize_slots, 与 M5 共用)
    profile = summarize_slots(
        confidences=confidences,
        answers=answers,
        costs=costs,
        visual_grounds=visual_grounds,
        format_flags=format_flags,
        question=question,
    )
    # Cost here uses the project's model cost factors, not a currency quote.
    # Preserve raw per-probe accounting alongside the normalized M9 feature.
    profile["probe_cost_units"] = float(sum(costs))
    profile["probe_cost_by_model"] = [float(v) for v in costs]
    profile["probe_tokens_by_model"] = tokens
    profile["probe_latency_by_model"] = latencies
    profile["probe_error_by_model"] = errors
    profile["probe_model_names"] = [m["name"] for m in probe_models]
    return profile


def build_profiles_batch(
    questions: List[Question],
    probe_models: Optional[List[Dict]] = None,
    vlm_client: Optional[VLMClient] = None,
) -> List[Dict]:
    """
    批量构建 profile，带 tqdm 进度显示。

    Parameters
    ----------
    questions : List[Question]
        题目列表。
    probe_models : Optional[List[Dict]]
        probe 模型列表，默认使用 PROBE_MODELS。
    vlm_client : Optional[VLMClient]
        VLM 客户端实例。

    Returns
    -------
    List[Dict]
        profile 字典列表，与 questions 顺序一致。
    """
    if probe_models is None:
        probe_models = PROBE_MODELS
    if vlm_client is None:
        vlm_client = VLMClient()

    profiles: List[Dict] = []
    for q in tqdm(questions, desc="[M8] Building profiles", unit="q"):
        profile = build_profile(q, probe_models=probe_models, vlm_client=vlm_client)
        profiles.append(profile)

    return profiles


# ===== 调试入口 =====
if __name__ == "__main__":
    from src.offline.m1_dataloader import load_dataset

    print("===== M8 Profile 构建器: 调试 =====\n")

    # 加载第一道有图片的测试题
    _, test_qs = load_dataset("scienceqa")
    q = next(q for q in test_qs if q.image_path)

    print(f"题目: {q.qid}")
    print(f"文本: {q.question_text[:100]}")
    print(f"图片: {q.image_path}")
    print(f"选项: {q.choices}")
    print(f"答案: {q.answer}")
    print()

    # 测试 Qwen2.5-VL-72B-Instruct (硅基流动)
    probes = [m for m in BACKBONE_MODELS if m["name"] == "Qwen2.5-VL-72B-Instruct"]
    print(f"测试模型: {[m['name'] for m in probes]}")
    print()

    print("=== 开始 M8 Profile 构建 ===\n")
    profile = build_profile(q, probe_models=probes)

    print("=== Profile 结果 ===")
    for k, v in profile.items():
        print(f"  {k}: {v}")
