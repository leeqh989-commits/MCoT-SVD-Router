"""
M7 Demo 仓库构建器

对全部训练题生成 Cantor 推理追踪，构建检索库 (DemoRetriever)。

三个阶段:
  A - 向量计算: 对每道训练题计算语义向量和 SVD 坐标
  B - Cantor 推理: 通过共享 CantorEngine 生成标准 4 阶段 CantorTrace
  C - 检索器构建: 封装所有 Demo 为 DemoRetriever

h 向量统一使用 M2 CLIP ViT-L/14 (768维), 不再依赖 M3 hidden-state。
"""

import os
import re
import sys
import warnings
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

# 兼容直接运行和包导入两种方式
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.common.data_structures import Question, Demonstration, DemoRetriever, CantorTrace
from src.config import DEMO_BUILD_BACKBONE


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定的 softmax。"""
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def cosine_similarity(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    计算向量 a 与矩阵 B 中每一行的余弦相似度。

    Args:
        a: (D,) 单个向量
        B: (N, D) 向量矩阵

    Returns:
        (N,) 余弦相似度数组
    """
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return B_norm @ a_norm


def build_demo_repository(
    train_questions: List[Question],
    anchor_embeddings: np.ndarray,
    anchor_svd_coords: np.ndarray,
    encoder=None,
    cantor_engine=None,
    softweight_tau: float = 0.5,
    coord_source: str = "profile",
    demo_profiles: Optional[Dict[str, Dict]] = None,
    anchor_profiles: Optional[List[Dict]] = None,
    neighbor_k: int = 5,
    strict: bool = True,
    model_capability_vectors: Optional[np.ndarray] = None,
    model_names: Optional[List[str]] = None,
) -> DemoRetriever:
    """
    构建 Demo 仓库 (三个阶段: A-向量计算, B-Cantor推理, C-检索器构建)。

    h 向量使用 M2 CLIP 编码器 (768维), 满足:
      - 固定维度 → 可存入仓库批量算余弦
      - 离线在线同源 → h* 和 h_r 来自同一模型同一层同一 pooling
      - 余弦相似度有语义意义 → 对比学习训练, 天然为检索设计
    h 向量只服务 DemoScore 的 α 项 (topical 检索)。

    SVD 坐标 z_r 的来源由 coord_source 决定 (2026-09 修正):
      "profile" (默认): probe profile → M9(top-k) → 坐标。
          与模型路由、查询侧检索同源。需要提供 demo_profiles 与 anchor_profiles。
      "semantic": 旧行为 —— CLIP 语义对**全部锚点**做 softmax 加权平均。
          因 M6 按行中心化 (Σ_a Z_a = 0), 近均匀平均会几乎完全相消,
          实测 ‖z_r‖ 只剩锚点尺度的 3.1%, 方向近乎随机, 仅供回归对照。

    Parameters
    ----------
    train_questions : List[Question]
        训练题列表，长度 N。
    anchor_embeddings : np.ndarray
        锚点多模态语义向量, shape=(K, 768)。来自 M4。
    anchor_svd_coords : np.ndarray
        锚点 SVD 坐标 Z 矩阵, shape=(K, k)。来自 M6。
    encoder : optional
        多模态编码器实例 (M2), 有 .encode(questions) → np.ndarray (N, 768) 方法。
        必须提供, 否则无法生成语义向量。
    cantor_engine : optional
        共享 CantorEngine 实例, 用于生成标准 CantorTrace。
    softweight_tau : float
        [已弃用] 仅 coord_source="semantic" 时使用的温度 τ。
    coord_source : str
        "profile" | "semantic"，见上。
    demo_profiles : Optional[Dict[str, Dict]]
        qid → probe profile。coord_source="profile" 时必需。
        由 scripts/collect_demo_profiles.py 采集。
    anchor_profiles : Optional[List[Dict]]
        K 个锚点的 profile。coord_source="profile" 时必需。
    neighbor_k : int
        坐标估计的近邻锚点数，应与 SVD_MAPPER_NEIGHBOR_K 一致。
    strict : bool
        缺 profile 时: True 直接报错; False 回退到"最近锚点坐标"。

    Returns
    -------
    DemoRetriever
        封装所有 Demo 及其向量表示的检索器。
    """
    N = len(train_questions)
    K_anchor = anchor_embeddings.shape[0]

    if encoder is None:
        raise ValueError(
            "[M7] encoder 不能为 None。h 向量需要 M2 CLIP 编码器提供的 768 维语义向量。"
        )

    use_profile = (coord_source == "profile")
    if use_profile:
        if demo_profiles is None:
            raise ValueError(
                "[M7] coord_source='profile' 需要传入 demo_profiles "
                "(先跑 scripts/collect_demo_profiles.py)"
            )
        if anchor_profiles is None:
            raise ValueError("[M7] coord_source='profile' 需要传入 anchor_profiles")
        from src.online.m9_svd_mapper import estimate_svd_coordinate
    elif coord_source != "semantic":
        raise ValueError(
            f"[M7] 未知的 coord_source={coord_source!r}; 应为 'profile' 或 'semantic'"
        )

    # ===== 阶段 A: 向量计算 =====
    demo_semantic_vecs_list: List[np.ndarray] = []
    demo_svd_coords_list: List[np.ndarray] = []
    n_fallback = 0

    # 批量编码所有训练题的语义向量
    all_sem_vecs = encoder.encode(train_questions)  # (N, 768)
    all_sem_vecs = np.asarray(all_sem_vecs)

    for i, q in enumerate(train_questions):
        # a. 从编码器取当前题目的语义向量 sem_r (只服务 α 项)
        sem_r = all_sem_vecs[i]  # (768,)

        # b. 计算 semantic → anchor 余弦相似度 (用于取最近锚点 / 旧的 softmax 加权)
        sims = cosine_similarity(sem_r, anchor_embeddings)  # (K,)
        nearest_idx = int(np.argmax(sims))

        # c. SVD 坐标 z_r
        if use_profile:
            prof = demo_profiles.get(q.qid)
            if prof is None:
                if strict:
                    raise RuntimeError(
                        f"[M7] 缺少 {q.qid} 的 probe profile —— "
                        f"demo_profiles 与训练集不匹配, 或采集未完成"
                    )
                z_r = np.asarray(anchor_svd_coords[nearest_idx], dtype=np.float64)
                n_fallback += 1
            else:
                z_r = estimate_svd_coordinate(
                    new_profile=prof,
                    anchor_profiles=anchor_profiles,
                    anchor_svd_coords=anchor_svd_coords,
                    neighbor_k=neighbor_k,
                )
        else:
            # [旧行为] 对全部锚点做 softmax 加权平均 —— 已知会塌缩
            weights = softmax(sims / softweight_tau)  # (K,)
            z_r = np.sum(weights[:, np.newaxis] * anchor_svd_coords, axis=0)  # (k,)

        demo_semantic_vecs_list.append(sem_r)
        demo_svd_coords_list.append(z_r)

    if n_fallback:
        warnings.warn(
            f"[M7] {n_fallback}/{N} 条 demo 缺少 profile, 已回退到'最近锚点坐标' "
            f"(strict=False)。这些 demo 的 β 项区分度会退化。"
        )

    # ===== 阶段 B: Cantor 推理 =====
    demos: List[Demonstration] = []

    if cantor_engine is not None:
        # 真实 Cantor tracing: 对每道训练题调用共享引擎
        pbar = tqdm(
            enumerate(train_questions),
            total=N,
            desc="[M7] Cantor tracing",
            unit="q",
        )
        for i, q in pbar:
            try:
                trace = cantor_engine.run(
                    q,
                    DEMO_BUILD_BACKBONE,
                    selected_demos=[],
                    expert_prior=None,
                )
            except Exception as e:
                warnings.warn(
                    f"[M7] Cantor tracing 失败 ({q.qid}): {e}. "
                    f"使用空 Cantor trace。"
                )
                trace = None

            demo = _build_demonstration(
                idx=i,
                question=q,
                trace=trace,
                demo_semantic_vecs_list=demo_semantic_vecs_list,
                demo_svd_coords_list=demo_svd_coords_list,
                anchor_embeddings=anchor_embeddings,
                is_real=trace is not None,
                model_capability_vectors=model_capability_vectors,
                model_names=model_names,
            )
            demos.append(demo)
    else:
        # 无 cantor_engine: 仅保留向量表示, 不生成 CantorTrace
        warnings.warn(
            "[M7] 未提供 cantor_engine，所有 Demo 将不包含 CantorTrace。"
        )
        for i, q in enumerate(train_questions):
            demo = _build_demonstration(
                idx=i,
                question=q,
                trace=None,
                demo_semantic_vecs_list=demo_semantic_vecs_list,
                demo_svd_coords_list=demo_svd_coords_list,
                anchor_embeddings=anchor_embeddings,
                is_real=False,
                model_capability_vectors=model_capability_vectors,
                model_names=model_names,
            )
            demos.append(demo)

    # ===== 阶段 C: 构建检索器 =====
    retriever = DemoRetriever(
        demos=demos,
        demo_semantic_vecs=np.stack(demo_semantic_vecs_list),    # (N, 768)
        demo_svd_coords=np.stack(demo_svd_coords_list),           # (N, k)
        demo_quality_scores=np.array([d.quality_score for d in demos]),  # (N,)
    )

    return retriever


def _build_demonstration(
    idx: int,
    question: Question,
    trace: Optional[CantorTrace],
    demo_semantic_vecs_list: List[np.ndarray],
    demo_svd_coords_list: List[np.ndarray],
    anchor_embeddings: np.ndarray,
    is_real: bool,
    model_capability_vectors: Optional[np.ndarray] = None,
    model_names: Optional[List[str]] = None,
) -> Demonstration:
    """
    构建单个 Demonstration 对象。
    """
    final_answer_text = trace.final_answer if trace is not None else question.answer
    answer_correct = _answer_matches(question, final_answer_text)

    # 质量分: 真实 Cantor trace 按正确性给 1.0/0.5, 否则按正确性给 1.0/0.0
    if trace is not None:
        quality_score = 1.0 if answer_correct else 0.5
    else:
        quality_score = 1.0 if answer_correct else 0.0

    # 最近锚点
    sem_vec = demo_semantic_vecs_list[idx]
    sims = cosine_similarity(sem_vec, anchor_embeddings)
    nearest_anchor_id = f"anchor_{int(np.argmax(sims))}"

    model_affinity = {}
    if model_capability_vectors is not None:
        if model_names is None:
            model_names = [f"model_{i}" for i in range(len(model_capability_vectors))]
        for name, vector in zip(model_names, model_capability_vectors):
            model_affinity[str(name)] = float(
                np.dot(np.asarray(vector, dtype=np.float64), np.asarray(demo_svd_coords_list[idx], dtype=np.float64))
            )

    return Demonstration(
        drid=f"demo_train_{idx}",
        question=question,
        trace=trace,
        svd_coord=demo_svd_coords_list[idx],
        semantic_vec=demo_semantic_vecs_list[idx],
        quality_score=quality_score,
        correctness=answer_correct,
        nearest_anchor_id=nearest_anchor_id,
        model_affinity=model_affinity,
        metadata={
            "train_index": idx,
            "cantor_real": is_real,
            "eligible_for_retrieval": bool(is_real and trace is not None),
            "ineligible_reason": None if (is_real and trace is not None) else "missing_trace",
            "build_answer_correctness": bool(answer_correct),
        },
    )


def _answer_matches(question: Question, prediction: str) -> bool:
    """判断 Cantor 最终答案与标准答案是否匹配 (M7 建库用)。

    选择题必须走**答案提取**，不能在整段文本里找第一个 A-E 字母：
    `"Final Answer: D"` 的第一个字母是 "Answer" 里的 a，旧实现因此把所有
    带该行的输出都判成 A（quality 实际变成"标准答案是不是 A"）。

    自由题只做精确/数值匹配，禁止子串包含：`"2"` 不能命中 `"12"`。
    """
    if not prediction or not str(prediction).strip():
        return False
    prediction = str(prediction)

    if question.question_type == "multi_choice":
        from src.online.answer_extractor import regex_final_answer
        from src.utils.vlm_client import normalize_answer_for_agreement

        pred_letter, ok = regex_final_answer(prediction, question)
        if not ok:
            return False
        gold_letter = normalize_answer_for_agreement(
            str(question.answer or ""), question_type="multi_choice",
            choices=question.choices,
        )
        if not gold_letter:
            gold = str(question.answer or "").strip().upper()
            n = len(question.choices or [])
            if len(gold) == 1 and "A" <= gold <= chr(ord("A") + n - 1):
                gold_letter = gold
        return bool(gold_letter) and pred_letter.upper() == gold_letter.upper()

    pred = _normalize_free_form(prediction)
    gold = _normalize_free_form(question.answer)
    if not pred or not gold:
        return False
    if pred == gold:
        return True

    gold_num = _as_number(gold)
    if gold_num is not None:
        pred_num = _as_number(pred)
        if pred_num is not None:
            return abs(pred_num - gold_num) < 1e-6
        # 答案可能包在句子里；仅当标准答案是纯数值时取最后一个数。
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", pred)
        if nums:
            try:
                return abs(float(nums[-1].replace(",", "")) - gold_num) < 1e-6
            except ValueError:
                return False
    return False


def _normalize_free_form(text) -> str:
    s = str(text or "").strip()
    s = re.sub(r"(?im)^\s*final\s+answer\s*[:：]\s*", "", s).strip()
    s = re.sub(r"^\\boxed\{(.*)\}$", r"\1", s).strip()
    s = re.sub(r"[*_`]+", "", s).strip()
    s = s.strip("\"'“”‘’").strip()
    s = re.sub(r"\s+", " ", s).strip().lower().rstrip(".。")
    return s


def _as_number(text: str) -> Optional[float]:
    s = str(text or "").strip().replace(",", "")
    s = re.sub(r"^[¥$€£%]+|[¥$€£%]+$", "", s).strip()
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


# ===== 调试入口 =====
if __name__ == "__main__":
    import sys
    sys.path.insert(0, r"c:\Users\Lee\Desktop\科研2")
    from src.offline.m1_dataloader import load_dataset
    from src.online.cantor_engine import CantorEngine

    print("===== M7 Demo 仓库构建器: 真实模型调试 =====\n")

    # 加载第一道带图片的题目 (MathVista)
    train_qs, _ = load_dataset("mathvista", n_train=5)
    img_qs = [q for q in train_qs if q.image_path]
    if not img_qs:
        print("未找到带图片的题目，退出")
        sys.exit(0)
    q = img_qs[0]

    print(f"题目: {q.qid}")
    print(f"文本: {q.question_text[:120]}")
    print(f"图片: {q.image_path}")
    print(f"选项: {q.choices}")
    print(f"答案: {q.answer}")
    print()

    # M7 阶段 A: 语义向量 (M2 CLIP 编码, 768 维)
    from src.offline.m2_multimodal_encoder import MultimodalEncoder
    print(f"=== 阶段 A: 语义向量编码 (CLIP ViT-L/14) ===\n")
    encoder = MultimodalEncoder()
    sem_vec = encoder.encode([q])[0]
    print(f"  semantic_vec shape: {sem_vec.shape}")
    print(f"  L2 norm:            {np.linalg.norm(sem_vec):.4f} (应为 1.0)")
    print(f"  前 8 维:            {np.round(sem_vec[:8], 4)}")
    print(f"  min / max:          {sem_vec.min():.4f} / {sem_vec.max():.4f}")
    print()

    # M7 阶段 B 的核心: 用 Qwen3-VL 跑共享 Cantor 引擎
    TEST_BACKBONE = "Qwen3-VL"
    engine = CantorEngine()
    print(f"=== 用 {TEST_BACKBONE} 跑 Cantor 推理 (4 阶段) ===\n")
    trace = engine.run(q, TEST_BACKBONE, selected_demos=[], expert_prior=None)

    print("\n=== CantorTrace 结果 ===")
    print(f"  image_summary:         {trace.image_summary}")
    print(f"  principle_analysis:    {trace.principle_analysis}")
    print(f"  decision_rationale:    {trace.decision_rationale}")
    print(f"  sub_tasks:             {trace.sub_tasks}")
    print(f"  expert_answers:        {trace.expert_answers}")
    print(f"  supplementary_info:    {trace.supplementary_information[:200]}")
    print(f"  final_answer:          {trace.final_answer}")
    print(f"  标准答案:              {q.answer}")
    print(f"  是否正确:              {_answer_matches(q, trace.final_answer)}")
    print(f"  tokens={trace.total_tokens}, cost={trace.total_cost:.4f}, latency={trace.total_latency:.2f}s")

    print("\n✓ M7 Cantor 推理调试通过")
