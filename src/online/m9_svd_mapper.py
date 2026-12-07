"""
M9 SVD 映射器
将新题的 profile 映射到 SVD 能力空间，估计其 SVD 坐标 z_hat。
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


def _profile_to_vector(profile: Dict) -> np.ndarray:
    """
    将 Profile 字典转换为 4 维特征向量。

    为什么从 6 维降到 4 维 (2026-09-14 在 800 条 demo 上实测)
    --------------------------------------------------------
    旧的 6 维 [mean(conf), std(conf), agreement, entropy, format_stable,
    visual_ground] 有效秩只有 ~2:
        奇异值比 [1, 0.557, 0.107, 0.069, 0.036, 0.036]
        前 2 维解释 98.6% 方差; 各维不同取值个数 [28, 29, 3, 3, 2, 5]
    减掉的三维各有明确毛病:
      * entropy     与 agreement **一一对应** —— L=3 时 agreement∈{1/3,2/3,1}
                    唯一决定 entropy∈{0, 0.5794, 1}, 实测 (agreement, entropy)
                    只有 3 种组合。两维是同一个量的两种写法。
      * format_stable 与"存在某个 conf==0.5"在 795/800 条上完全等价, 是
                    "无标记时默认给 0.5" 的副产品; 且 3 个槽压成 1 个布尔位,
                    定位不到是哪一槽。换成 n_valid/n_total 严格更有信息量。
      * visual_ground 量的是"答案有多长": internVL 答散文时均值 0.386、
                    答短答时 0.300, 605/800 恒为 0.3。而且方向相反 ——
                    越是被截断的长思维链越容易命中 "image/figure" 而得分更高。

    新 4 维
    -------
        [mean(conf | 有效槽), std(conf | 有效槽), agreement, n_valid / n_total]

      * 前两维只统计**有标记**的槽, 避免"没答出来"污染置信度分布;
      * agreement 已在 profile 构建时归一化, 且只在有效槽上算;
      * n_valid / n_total 单独承载"有几个探针真的答了", 与"答得多一致"正交。

    向后兼容: 缺 `slot_ok` 的旧 profile 视为所有槽都有效。

    Args:
        profile: Profile 字典。

    Returns:
        shape=(4,) 的特征向量。
    """
    confidences = np.asarray(profile["confidences"], dtype=np.float64)
    n_total = len(confidences) if len(confidences) else 1

    slot_ok = profile.get("slot_ok")
    if slot_ok is None or len(slot_ok) != len(confidences):
        conf_valid = confidences
        n_valid = len(confidences)
    else:
        valid = np.asarray(slot_ok, dtype=bool)
        conf_valid = confidences[valid]
        n_valid = int(valid.sum())

    if conf_valid.size:
        mean_conf = float(np.mean(conf_valid))
        std_conf = float(np.std(conf_valid)) if conf_valid.size > 1 else 0.0
    else:
        mean_conf, std_conf = 0.0, 0.0

    return np.array([
        mean_conf,
        std_conf,
        float(profile.get("agreement", 0.0)),
        n_valid / n_total,
    ], dtype=np.float64)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度。"""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """稳定版 softmax，带 temperature 参数。"""
    x_scaled = x / max(temperature, 1e-12)
    x_max = np.max(x_scaled)
    exp_x = np.exp(x_scaled - x_max)
    return exp_x / np.sum(exp_x)


def estimate_svd_coordinate_from_similarity(
    similarities: np.ndarray,
    anchor_svd_coords: np.ndarray,
    neighbor_k: int = 5,
    temperature: float = 1.0,
    exclude_index: Optional[int] = None,
) -> np.ndarray:
    """
    由"与各锚点的相似度"估计 SVD 坐标: 取 top-neighbor_k 个锚点, softmax 加权求和。

    **这是全流程唯一的 SVD 坐标估计实现**, 三个调用方共用:
        - 模型路由      (M13 _route_backbone_and_z, 基于 M8 profile)
        - demo 库建库   (M7 build_demo_repository 阶段A, 基于 M8 profile)
        - 查询侧检索    (M13 _demo_query_coord, 基于 M8 profile)

    历史教训: 曾经有三份独立实现, 其中两份对**全部 K 个锚点**做 softmax 加权平均。
    由于 M6 对 S_ans 按行中心化, 锚点坐标是零均值的 (Σ_a Z_a = 0), 对全部锚点做
    近均匀平均会几乎完全相消 —— 实测 ‖ẑ‖ 只剩锚点尺度的 3%, 方向由残差决定。
    截断到 top-k 是这一族估计器的**必要**条件, 不是可选调参。

    注: `temperature` 在本参数尺度下**实际不起作用** (top-1 与 top-5 的余弦差仅约
    7e-4, softmax 权重近似等权)。保留形参以兼容；是否删除待评估。

    Args:
        similarities: shape=(K,)，查询与每个锚点的相似度。必须已排除不可用项。
        anchor_svd_coords: shape=(K, k)，锚点 SVD 坐标。
        neighbor_k: 参与加权的近邻锚点数量。
        temperature: softmax 温度。
        exclude_index: 若给定，该索引的相似度被置为 -inf (留一评测用)。

    Returns:
        shape=(k,) 的估计坐标。
    """
    sims = np.asarray(similarities, dtype=np.float64).copy()
    K = sims.shape[0]
    if K == 0:
        raise ValueError("similarities 不能为空。")
    if anchor_svd_coords.shape[0] != K:
        raise ValueError(
            f"similarities 长度 ({K}) 与 anchor_svd_coords 行数 "
            f"({anchor_svd_coords.shape[0]}) 不一致。"
        )

    k_dim = anchor_svd_coords.shape[1]

    # 近邻选择与软加权 (与 estimate_capability_scores_from_similarity 同一实现)
    top_indices, weights = _topk_anchor_weights(
        similarities=sims,
        neighbor_k=neighbor_k,
        temperature=temperature,
        exclude_index=exclude_index,
    )

    # 加权求和锚点坐标
    z_hat = np.zeros(k_dim, dtype=np.float64)
    for idx, w in zip(top_indices, weights):
        z_hat += w * anchor_svd_coords[idx]

    return z_hat


def estimate_svd_coordinate(
    new_profile: Dict,
    anchor_profiles: List[Dict],
    anchor_svd_coords: np.ndarray,
    neighbor_k: int = 5,
    temperature: float = 1.0,
) -> np.ndarray:
    """
    通过近邻锚点的加权估计，将新题 profile 映射到 SVD 能力空间。

    算法流程:
        1. 将 new_profile 和每个 anchor_profile 转为 6 维特征向量。
        2. 计算 new_profile 与各锚点的余弦相似度。
        3. 取相似度最高的 neighbor_k 个锚点。
        4. 用 softmax(temperature) 对相似度做软加权。
        5. 加权求和锚点 SVD 坐标，得到 z_hat。

    实际计算委托给 estimate_svd_coordinate_from_similarity（全流程唯一实现）。

    Args:
        new_profile: 新题的 Profile 字典。
        anchor_profiles: K 个锚点的 Profile 列表。
        anchor_svd_coords: shape=(K, k)，锚点的 SVD 坐标矩阵。
        neighbor_k: 参与加权的近邻锚点数量。
        temperature: softmax 的温度参数。

    Returns:
        shape=(k,) 的 ndarray，新题的估计 SVD 坐标 z_hat。
    """
    K = len(anchor_profiles)
    if K == 0:
        raise ValueError("anchor_profiles 不能为空。")

    similarities = _anchor_similarities(new_profile, anchor_profiles)

    return estimate_svd_coordinate_from_similarity(
        similarities=similarities,
        anchor_svd_coords=anchor_svd_coords,
        neighbor_k=neighbor_k,
        temperature=temperature,
    )


def estimate_capability_scores(
    new_profile: Dict,
    anchor_profiles: List[Dict],
    anchor_score_matrix: np.ndarray,
    neighbor_k: int = 5,
    temperature: float = 1.0,
) -> np.ndarray:
    """
    [消融 1] 不经过 SVD 的能力匹配分: profile → 近邻锚点 → 原始评分加权平均。

    与 estimate_svd_coordinate 的唯一差别是"加权对象":
        本函数:   加权平均原始评分矩阵 S 的列   → (L,)
        坐标估计: 加权平均锚点 SVD 坐标 Z       → (k,)

    近邻选择与权重完全一致 (共用 _anchor_similarities 与 _topk_anchor_weights),
    因此"去 SVD"这个消融不会夹带任何近邻口径的变化。

    Args:
        new_profile: 新题的 Profile 字典。
        anchor_profiles: K 个锚点的 Profile 列表。
        anchor_score_matrix: shape=(L, K)，原始评分矩阵 (S_ans)。
        neighbor_k: 参与加权的近邻锚点数量。
        temperature: softmax 的温度参数。

    Returns:
        shape=(L,) 的能力匹配分向量。
    """
    if len(anchor_profiles) == 0:
        raise ValueError("anchor_profiles 不能为空。")

    similarities = _anchor_similarities(new_profile, anchor_profiles)

    return estimate_capability_scores_from_similarity(
        similarities=similarities,
        anchor_score_matrix=anchor_score_matrix,
        neighbor_k=neighbor_k,
        temperature=temperature,
    )


def _topk_anchor_weights(
    similarities: np.ndarray,
    neighbor_k: int = 5,
    temperature: float = 1.0,
    exclude_index: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    取相似度最高的 neighbor_k 个锚点, 返回 (索引, 权重)。

    权重为对 top-k 相似度做 softmax(temperature)。这是"近邻加权"的**唯一**实现,
    SVD 坐标估计与原始评分估计共用, 保证两条路径的近邻选择与权重逐位一致。
    """
    sims = np.asarray(similarities, dtype=np.float64).copy()
    if sims.shape[0] == 0:
        raise ValueError("similarities 不能为空。")
    if exclude_index is not None:
        sims[int(exclude_index)] = -np.inf

    top_k = min(neighbor_k, sims.shape[0])
    top_indices = np.argsort(sims)[-top_k:]
    weights = _softmax(sims[top_indices], temperature=temperature)
    return top_indices, weights


def _anchor_similarities(new_profile: Dict, anchor_profiles: List[Dict]) -> np.ndarray:
    """新题 profile 与全部锚点 profile 的余弦相似度, shape=(K,)。"""
    vec_new = _profile_to_vector(new_profile)
    sims = np.empty(len(anchor_profiles), dtype=np.float64)
    for i, ap in enumerate(anchor_profiles):
        sims[i] = _cosine_similarity(vec_new, _profile_to_vector(ap))
    return sims


def estimate_capability_scores_from_similarity(
    similarities: np.ndarray,
    anchor_score_matrix: np.ndarray,
    neighbor_k: int = 5,
    temperature: float = 1.0,
    exclude_index: Optional[int] = None,
) -> np.ndarray:
    """
    由"与各锚点的相似度"直接估计**模型能力匹配分** —— 不经过 SVD 分解。

    这是消融 1 (去 SVD 能力空间) 的能力通道实现:

        SVD 路径 (基准):   ẑ* = Σ_a w_a · Z[a];      匹配分 = P @ ẑ*
        本函数 (消融):     匹配分 = Σ_a w_a · S[:, a]

    其中:
        Z (K, k)  = SVD 分解得到的锚点坐标 —— 本函数**不使用**
        P (L, k)  = SVD 分解得到的模型能力向量 —— 本函数**不使用**
        S (L, K)  = 原始评分矩阵 (模型 × 锚点, 二值正确性)

    即: 不做任何分解, 直接把近邻锚点的**原始评分列**加权平均, 得到每个模型
    "在最像的这几道参考题上表现如何"。近邻选择与权重由 _topk_anchor_weights 给出,
    与 SVD 路径**完全一致** —— 两条路径的唯一差别就是"用不用 SVD 的产物"。

    Args:
        similarities: shape=(K,)，查询与每个锚点的相似度。
        anchor_score_matrix: shape=(L, K)，原始评分矩阵 (S_ans)。
        neighbor_k: 参与加权的近邻锚点数量。
        temperature: softmax 温度。
        exclude_index: 若给定，该索引的相似度被置为 -inf (留一评测用)。

    Returns:
        shape=(L,) 的能力匹配分向量。
    """
    sims = np.asarray(similarities, dtype=np.float64)
    S = np.asarray(anchor_score_matrix, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError(f"anchor_score_matrix 应为二维 (L, K), 实际 shape={S.shape}")
    if S.shape[1] != sims.shape[0]:
        raise ValueError(
            f"相似度长度 ({sims.shape[0]}) 与评分矩阵列数 ({S.shape[1]}) 不一致 —— "
            f"S_ans 的列必须与锚点列表一一对应。"
        )

    top_indices, weights = _topk_anchor_weights(
        similarities=sims,
        neighbor_k=neighbor_k,
        temperature=temperature,
        exclude_index=exclude_index,
    )

    # (L, K_top) @ (K_top,) -> (L,)
    scores = S[:, top_indices] @ weights

    # 尺度对齐: 原始评分是 [0, 1] 的加权平均 (实测每题标准差中位数仅 0.094),
    # 而 SVD 重构 P @ ẑ 的跨度是 ±10 量级。ModelScore 是四项**相加**, 若不做对齐,
    # 能力项在总评分里会被稀释到听不见 —— 那样测到的是"能力项被缩小了", 而不是
    # "换了一种能力表示"。按题中心化 + 单位方差保持排序不变, 只统一尺度。
    # std==0 表示所有模型同分 (实测 52/200 的题如此), 此时输出零向量: 能力项不提供
    # 任何区分信息, 路由退化为只由 conf/cost/latency 决定 —— 这正是原始评分的真实状态。
    std = float(np.std(scores))
    if std < 1e-12:
        return np.zeros_like(scores)
    return (scores - float(np.mean(scores))) / std


# ===== 调试入口 =====
if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, r"c:\Users\Lee\Desktop\科研2")

    from src.config import PHASE1_DIR, BACKBONE_MODELS
    from src.utils.io_helper import IOHelper

    print("=" * 60)
    print("M9 SVD 映射器 (调试)")
    print("=" * 60)

    # ---------- 1. 加载锚点 profile + 锚点 SVD 坐标 ----------
    anchor_profiles_path = os.path.join(PHASE1_DIR, "anchor_profiles.json")
    svd_z_path = os.path.join(PHASE1_DIR, "Z.npy")

    if os.path.isfile(anchor_profiles_path) and os.path.isfile(svd_z_path):
        anchor_profiles = IOHelper.load_json(anchor_profiles_path)
        anchor_svd_coords = IOHelper.load_array(svd_z_path)
        print(f"加载真实 Phase1 产物:")
        print(f"  anchor_profiles: {len(anchor_profiles)} 个")
        print(f"  anchor_svd_coords (Z): {anchor_svd_coords.shape}")
    else:
        print("未找到 Phase1 产物 (anchor_profiles.json / Z.npy), 使用合成锚点数据")
        rng = np.random.default_rng(42)
        K, k_dim = 20, 4
        anchor_profiles = [
            {
                "confidences": [float(v) for v in rng.uniform(0.3, 0.9, 3)],
                "agreement": float(rng.uniform(0.3, 1.0)),
                "entropy": float(rng.uniform(0.0, 1.0)),
                "format_stable": bool(rng.integers(0, 2)),
                "visual_ground": float(rng.uniform(0.0, 1.0)),
            }
            for _ in range(K)
        ]
        anchor_svd_coords = rng.normal(0, 1, (K, k_dim))
        print(f"  合成 {K} 个锚点, Z shape={anchor_svd_coords.shape}")

    # ---------- 2. 构建新题 profile (M8 真实调用, 3 个可用 probe) ----------
    print("\n构建新题 profile (M8 真实调用)...")
    from src.offline.m1_dataloader import load_dataset
    from src.online.m8_profile_builder import build_profile

    _, test_qs = load_dataset("scienceqa")
    q = next(q for q in test_qs if q.image_path)
    print(f"  题目: {q.qid} | {q.question_text[:80]}")

    probe_models = [
        m for m in BACKBONE_MODELS
        if m["name"] in ("Qwen3-VL", "GLM-4.5V", "internvl3.5-241b-a28b")
    ]
    print(f"  probe 模型: {[m['name'] for m in probe_models]}")

    new_profile = build_profile(q, probe_models=probe_models)
    print(f"  agreement={new_profile['agreement']}, entropy={new_profile['entropy']}, "
          f"format_stable={new_profile['format_stable']}, visual_ground={new_profile['visual_ground']}")

    # ---------- 3. SVD 坐标估计 ----------
    print("\n估计新题 SVD 坐标 z_hat ...")
    z_hat = estimate_svd_coordinate(
        new_profile=new_profile,
        anchor_profiles=anchor_profiles,
        anchor_svd_coords=anchor_svd_coords,
        neighbor_k=min(5, len(anchor_profiles)),
        temperature=1.0,
    )
    print(f"  z_hat: {np.round(z_hat, 4)}")
    print(f"  z_hat shape: {z_hat.shape}, L2 范数: {np.linalg.norm(z_hat):.4f}")

    print("\n✓ M9 调试完成")
