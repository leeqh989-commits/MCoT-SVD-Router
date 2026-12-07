"""
M10 Demo 检索器

联合语义 (CLIP) + 能力 (SVD) 检索 Top-K demo，两步检索：粗筛 → 贪心精排。

h 向量使用 M2 CLIP ViT-L/14 编码器 (768维)，保证:
  - 固定维度
  - 离线在线同源 (同一模型、同一层、同一 pooling)
  - 余弦相似度有语义意义 (对比学习训练, 天然适合检索)

DemoScore 公式:
    DemoScore(x*, x_r) = α·cos(sem*, sem_r) + β·cos(ẑ*, z_r)
                          + γ·diversity(r,R) + δ·quality(r)
"""

from typing import Any, Dict, List, Tuple, Optional
import numpy as np

from src.common.data_structures import DemoRetriever, Demonstration


# Protocol-level names.  The construction-only Phase-1 artifact stores one
# proxy affinity per backbone in Demonstration.model_affinity; it does not
# contain an independently measured calibrated affinity table.
COMPATIBILITY_MODES = ("independent", "joint_proxy", "joint_calibrated")
_COMPATIBILITY_ALIASES = {
    # Backward-compatible spellings used by older smoke scripts and snapshots.
    "proxy": "joint_proxy",
    "joint": "joint_proxy",
    "calibrated": "joint_calibrated",
}


def normalize_compatibility_mode(mode: str) -> str:
    """Return the canonical protocol name for a compatibility mode.

    ``joint_proxy`` is the only model-conditioned mode available from the
    construction Phase-1 artifacts.  Legacy aliases are accepted at the API
    boundary so old callers do not silently change behavior, while all
    routing logs can use the canonical name.
    """
    canonical = _COMPATIBILITY_ALIASES.get(mode, mode)
    if canonical not in COMPATIBILITY_MODES:
        raise ValueError(
            f"unknown compatibility_mode={mode!r}; "
            f"expected one of {COMPATIBILITY_MODES}"
        )
    return canonical


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度。"""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _demo_score(
    sem_star: np.ndarray,
    z_hat: np.ndarray,
    sem_r: np.ndarray,
    z_r: np.ndarray,
    diversity: float,
    quality: float,
    alpha: float,
    beta: float,
    gamma: float,
    delta: float,
    compatibility: float = 0.0,
    kappa: float = 0.0,
) -> float:
    """
    DemoScore 公式:
        α·cos(sem*, sem_r) + β·cos(ẑ*, z_r) + γ·diversity + δ·quality

    其中 sem* 和 sem_r 均为 M2 CLIP 编码器的 768 维语义向量。
    """
    sim_semantic = _cosine_similarity(sem_star, sem_r)
    sim_capability = _cosine_similarity(z_hat, z_r)
    return (
        alpha * sim_semantic
        + beta * sim_capability
        + gamma * diversity
        + delta * quality
        + kappa * compatibility
    )


def compute_base_score(
    sem_star: np.ndarray,
    z_hat: np.ndarray,
    demo_semantic_vecs: np.ndarray,
    demo_svd_coords: np.ndarray,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """
    计算所有 demo 的基础评分 (语义 + 能力)。

    base_score[r] = α·cos(sem*, sem_r) + β·cos(ẑ*, z_r)

    Args:
        sem_star: 新题 M2 CLIP 语义向量, shape=(768,)。
        z_hat: 新题 SVD 坐标, shape=(k,)。
        demo_semantic_vecs: 所有 demo 的语义向量, shape=(N, 768)。
        demo_svd_coords: 所有 demo 的 SVD 坐标, shape=(N, k)。
        alpha: 语义权重。
        beta: 能力权重。

    Returns:
        shape=(N,) 的基础评分数组。
    """
    N = demo_semantic_vecs.shape[0]
    base_scores = np.zeros(N, dtype=np.float64)

    for i in range(N):
        sim_semantic = _cosine_similarity(sem_star, demo_semantic_vecs[i])
        sim_capability = _cosine_similarity(z_hat, demo_svd_coords[i])
        base_scores[i] = alpha * sim_semantic + beta * sim_capability

    return base_scores


def retrieve_demos(
    sem_star: np.ndarray,
    z_hat: np.ndarray,
    demo_repository: DemoRetriever,
    top_k: int = 3,
    alpha: float = 0.4,
    beta: float = 0.4,
    gamma: float = 0.1,
    delta: float = 0.1,
    kappa: float = 0.0,
    selected_backbone: Optional[str] = None,
    compatibility_mode: str = "independent",
    return_breakdown: bool = False,
    min_quality_score: float = 0.0,
):
    """
    对全部合格 demo 做全库贪心选择。第一轮不含 diversity，后续轮次
    把 diversity 作为边际项加入评分；不会先把候选永久截断到 2*top_k。

    Args:
        sem_star: 新题 M2 CLIP 语义向量, shape=(768,)。
        z_hat: 新题 SVD 坐标, shape=(k,)。
        demo_repository: DemoRetriever 对象。
        top_k: 返回的 demo 数量。
        alpha: 语义相似度权重。
        beta: 能力匹配度权重。
        gamma: 多样性权重。
        delta: 质量分权重。
        return_breakdown: 为 True 时额外返回逐轮、逐候选的分项分数
            （指导文件 §5 要求"全体合格 demo 的分项分与总分"可追溯）。

    Returns:
        (selected_demo_ids, selected_demos)，或当 return_breakdown=True 时
        (selected_demo_ids, selected_demos, breakdown)。
    """
    all_demos = demo_repository.demos
    eligible_indices = [
        i for i, demo in enumerate(all_demos)
        if (demo.metadata.get("eligible_for_retrieval", demo.trace is not None)
            and float(demo.quality_score) >= float(min_quality_score))
    ]
    if not eligible_indices:
        return [], []

    all_semantic_vecs = demo_repository.get_semantic_vecs()
    all_svd_coords = demo_repository.get_svd_coords()
    all_quality_scores = demo_repository.get_quality_scores()

    compatibility_mode = normalize_compatibility_mode(compatibility_mode)
    if compatibility_mode == "joint_calibrated":
        raise NotImplementedError(
            "joint_calibrated requires an independent measured affinity table; "
            "the current construction Phase-1 artifacts only provide joint_proxy"
        )
    if compatibility_mode != "independent" and not selected_backbone:
        raise ValueError("model-conditioned demo retrieval requires selected_backbone")

    def compatibility_for(idx: int) -> float:
        if compatibility_mode == "independent":
            return 0.0
        affinity = all_demos[idx].model_affinity or {}
        if selected_backbone not in affinity:
            raise RuntimeError(
                f"demo {all_demos[idx].drid} lacks model_affinity for "
                f"backbone {selected_backbone!r} (mode={compatibility_mode})"
            )
        return float(affinity[selected_backbone])

    # ===== 全库贪心选择 =====
    selected_indices: List[int] = []
    breakdown: List[Dict[str, Any]] = []

    for _ in range(min(top_k, len(eligible_indices))):
        best_idx: Optional[int] = None
        best_score = -float("inf")
        round_candidates: List[Dict[str, Any]] = []

        for idx in eligible_indices:
            if idx in selected_indices:
                continue

            sem_r = all_semantic_vecs[idx]
            z_r = all_svd_coords[idx]
            quality = float(all_quality_scores[idx])

            # 多样性: 1 - mean(cos(sem_r, sem_s) for s in selected)
            if selected_indices:
                sims = [
                    _cosine_similarity(sem_r, all_semantic_vecs[s])
                    for s in selected_indices
                ]
                diversity = 1.0 - np.mean(sims)
            else:
                diversity = 0.0

            compatibility = compatibility_for(idx)

            # NOTE: the total must keep coming from _demo_score so that enabling
            # the breakdown cannot change any selected demo.  The individual
            # terms below are recomputed only for traceability.
            score = _demo_score(
                sem_star, z_hat, sem_r, z_r,
                diversity=diversity,
                quality=quality,
                compatibility=compatibility,
                alpha=alpha, beta=beta, gamma=gamma, delta=delta, kappa=kappa,
            )

            if return_breakdown:
                round_candidates.append({
                    "drid": all_demos[idx].drid,
                    "semantic": _cosine_similarity(sem_star, sem_r),
                    "capability": _cosine_similarity(z_hat, z_r),
                    "diversity": float(diversity),
                    "quality": quality,
                    "compatibility": float(compatibility),
                    "total": float(score),
                    "weights": {"alpha": alpha, "beta": beta, "gamma": gamma,
                                "delta": delta, "kappa": kappa},
                })

            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is not None:
            selected_indices.append(int(best_idx))
        else:
            break

        if return_breakdown:
            round_candidates.sort(key=lambda c: (-c["total"], c["drid"]))
            breakdown.append({
                "round": len(breakdown),
                "already_selected": [all_demos[i].drid for i in selected_indices[:-1]],
                "selected": all_demos[int(best_idx)].drid,
                "n_candidates": len(round_candidates),
                "candidates": round_candidates,
            })

    selected_demos = [demo_repository.demos[i] for i in selected_indices]
    selected_demo_ids = [d.drid for d in selected_demos]

    if return_breakdown:
        return selected_demo_ids, selected_demos, breakdown
    return selected_demo_ids, selected_demos


# ===== 调试入口 =====
if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, r"c:\Users\Lee\Desktop\科研2")

    from src.config import (
        PHASE1_DIR, DEMO_TOP_K,
        DEMOSCORE_ALPHA, DEMOSCORE_BETA, DEMOSCORE_GAMMA, DEMOSCORE_DELTA,
    )
    from src.utils.io_helper import IOHelper
    from src.common.data_structures import Question, DemoRetriever, Demonstration

    print("=" * 60)
    print("M10 Demo 检索器 (调试)")
    print("=" * 60)

    # ---------- 1. 加载 / 构造 demo 仓库 ----------
    traces_path = os.path.join(PHASE1_DIR, "demo_cantor_traces.json")
    ds_path = os.path.join(PHASE1_DIR, "demo_semantic_vecs.npy")
    dz_path = os.path.join(PHASE1_DIR, "demo_svd_coords.npy")

    if all(os.path.isfile(p) for p in (traces_path, ds_path, dz_path)):
        demos_raw = IOHelper.load_json(traces_path)
        ds = IOHelper.load_array(ds_path)
        dz = IOHelper.load_array(dz_path)
        demos = [Demonstration.from_dict(d) for d in demos_raw]
        for i, d in enumerate(demos):
            if i < len(ds):
                d.semantic_vec = ds[i]
            if i < len(dz):
                d.svd_coord = dz[i]
        retriever = DemoRetriever(
            demos=demos, demo_semantic_vecs=ds, demo_svd_coords=dz
        )
        print(f"加载真实 demo 仓库: {len(retriever)} 个 demo")
        print(f"  semantic_vecs: {ds.shape}, svd_coords: {dz.shape}")
    else:
        print("未找到 Phase1 demo 产物, 使用合成 demo 仓库")
        rng = np.random.default_rng(42)
        N = 50
        ds = rng.normal(0, 1, (N, 768))
        dz = rng.normal(0, 1, (N, 4))
        demos = []
        for i in range(N):
            q = Question(
                qid=f"syn_{i}", image_path=None,
                question_text=f"synthetic question {i}",
                choices=[], answer="x", question_type="free_form",
            )
            demos.append(Demonstration(
                drid=f"syn_{i}", question=q,
                semantic_vec=ds[i], svd_coord=dz[i],
                quality_score=float(rng.uniform(0.0, 1.0)),
            ))
        retriever = DemoRetriever(
            demos=demos, demo_semantic_vecs=ds, demo_svd_coords=dz
        )
        print(f"合成 demo 仓库: {len(retriever)} 个 demo")

    # ---------- 2. 构造查询向量 (自洽性验证) ----------
    # 取 demo[0] 的语义向量 + 小扰动作为"新题", 验证检索能否找回它及相似 demo
    sem_star = retriever.get_semantic_vecs()[0].copy()
    sem_star += np.random.default_rng(0).normal(0, 0.05, sem_star.shape)
    z_hat = retriever.get_svd_coords()[0].copy()
    print(f"\n查询向量: sem_star={sem_star.shape}, z_hat={z_hat.shape}")

    # ---------- 3. 检索 ----------
    print(f"\n检索 Top-{DEMO_TOP_K} demo "
          f"(α={DEMOSCORE_ALPHA}, β={DEMOSCORE_BETA}, γ={DEMOSCORE_GAMMA}, δ={DEMOSCORE_DELTA})...")
    ids, selected = retrieve_demos(
        sem_star=sem_star,
        z_hat=z_hat,
        demo_repository=retriever,
        top_k=DEMO_TOP_K,
        alpha=DEMOSCORE_ALPHA, beta=DEMOSCORE_BETA,
        gamma=DEMOSCORE_GAMMA, delta=DEMOSCORE_DELTA,
    )

    print(f"\n选中 demo ids: {ids}")
    for d in selected:
        final = d.trace.final_answer if d.trace is not None else "N/A"
        print(f"  {d.drid:>8s} | quality={d.quality_score:.2f} | final_answer={final[:40]}")

    print("\n✓ M10 调试完成")
