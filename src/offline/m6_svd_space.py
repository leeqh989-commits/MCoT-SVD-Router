"""
M6 SVD 能力空间模块

对评分矩阵 S 进行 SVD 分解，得到模型能力向量 P 和锚点需求向量 Z。

输入: S (L×K 评分矩阵), k (维度数 或 None), cvr_threshold (累积方差阈值)
输出: P (L×k 模型能力向量), Z (K×k 锚点需求向量), 以及分解的中间产物
"""

import os
import numpy as np
from typing import Tuple, Optional


def svd_decompose(
    S: np.ndarray,
    k: Optional[int] = None,
    cvr_threshold: float = 0.85,
) -> dict:
    """
    对评分矩阵 S (L × K) 进行截断 SVD 分解。

    S[i, j] = backbone 模型 i 对锚点题目 j 的评分。
    分解得到模型能力向量 P (L × k) 和锚点需求向量 Z (K × k)。

    Args:
        S: 评分矩阵, shape=(L, K), L 个 backbone 模型 × K 个锚点题目
        k: 目标能力维度。若为 None, 则根据 cvr_threshold 自动选取
        cvr_threshold: 累积方差比例阈值, 默认 0.85 (85% 方差解释)

    Returns:
        dict:
            - "Uk": (L, k) 左奇异向量 (截断)
            - "sigma_k": (k,) 奇异值 (截断)
            - "Vk": (K, k) 右奇异向量 (截断)
            - "P": (L, k) 模型能力向量, P = Uk @ diag(sigma_k)
            - "Z": (K, k) 锚点需求向量, Z = Vk @ diag(sigma_k)
            - "variances": (rank,) 各奇异值解释的方差比例
            - "cvr": (rank,) 累积解释方差
            - "k_selected": int 实际选用的维度
            - "reconstruction_error": float S 与重构矩阵的均方误差
            - "S_recon": (L, K) 重构后的评分矩阵
    """
    L, K = S.shape

    # 1. 中心化: 按行去均值, 使每一行均值为0
    S_mean = np.mean(S, axis=1, keepdims=True)  # (L, 1)
    S_centered = S - S_mean  # (L, K)

    # 2. thin SVD: U_full @ diag(sigma_full) @ Vt_full
    U_full, sigma_full, Vt_full = np.linalg.svd(S_centered, full_matrices=False)
    # U_full: (L, min(L,K)),  sigma_full: (min(L,K),),  Vt_full: (min(L,K), K)

    # 3. 方差解释比例与累积方差
    sigma_sq = sigma_full ** 2
    total_var = np.sum(sigma_sq)
    variances = sigma_sq / total_var if total_var > 0 else np.zeros_like(sigma_full)
    cvr = np.cumsum(variances)  # cumulative variance ratio

    # 4. 自动选 k (若未指定)
    if k is None:
        # cvr >= cvr_threshold 是布尔数组, argmin 找到第一个 True 的索引, +1 转为维度数
        mask = cvr >= cvr_threshold
        if np.any(mask):
            k = int(np.argmax(mask)) + 1  # argmax 等价于 argmin 因为第一个 True 之后全是 True
        else:
            k = len(sigma_full)  # 阈值过高, 使用全部维度
    k_selected = min(k, len(sigma_full))

    # 5. 截断
    Uk = U_full[:, :k_selected]                     # (L, k)
    sigma_k = sigma_full[:k_selected]               # (k,)
    Vk = Vt_full[:k_selected, :].T                   # (K, k)  注意 Vt_full 行是右奇异向量, 需要转置

    # 6. 模型能力向量 P 和锚点需求向量 Z
    sigma_diag = np.diag(sigma_k)                    # (k, k)
    P = Uk @ sigma_diag                              # (L, k)
    Z = Vk @ sigma_diag                              # (K, k)

    # 7. 重构与误差
    S_recon = Uk @ sigma_diag @ Vk.T + S_mean       # (L, K)
    reconstruction_error = float(np.mean((S - S_recon) ** 2))

    return {
        "Uk": Uk,
        "sigma_k": sigma_k,
        "Vk": Vk,
        "P": P,
        "Z": Z,
        # Legacy factor P is retained for reproducibility.  The route-side
        # operator is model_bias + P_route @ Z.T, i.e. U Sigma V.T + mean.
        "P_route": Uk,
        "model_bias": S_mean[:, 0],
        "variances": variances[:k_selected],
        "cvr": cvr[:k_selected],
        "k_selected": k_selected,
        "reconstruction_error": reconstruction_error,
        "S_recon": S_recon,
    }


def get_model_ability_vectors(P: np.ndarray) -> np.ndarray:
    """
    返回模型能力向量 P (便捷访问器)。

    Args:
        P: (L, k) 模型能力向量矩阵

    Returns:
        P 矩阵
    """
    return P


def get_anchor_requirement_vectors(Z: np.ndarray) -> np.ndarray:
    """
    返回锚点需求向量 Z (便捷访问器)。

    Args:
        Z: (K, k) 锚点需求向量矩阵

    Returns:
        Z 矩阵
    """
    return Z


# ===== 调试入口 =====
if __name__ == "__main__":
    import sys
    sys.path.insert(0, r"c:\Users\Lee\Desktop\科研2")
    from src.config import SVD_CVR_THRESHOLD, BACKBONE_MODELS, PHASE1_DIR

    print("=" * 60)
    print("M6 SVD 能力空间模块 (调试)")
    print("=" * 60)

    # 尝试加载 M5 产出的真实 S_ans
    s_ans_path = os.path.join(PHASE1_DIR, "S_ans.npy")

    if os.path.isfile(s_ans_path):
        print(f"\n加载真实 S_ans: {s_ans_path}")
        S = np.load(s_ans_path)
        print(f"S_ans shape: {S.shape} (L={S.shape[0]} 模型 × K={S.shape[1]} 锚点)")
        print(f"S_ans 值范围: [{S.min():.3f}, {S.max():.3f}], mean={S.mean():.3f}")

        # 输出每模型正确率
        print(f"\n各模型准确率 (在锚点集上):")
        for idx, model_info in enumerate(BACKBONE_MODELS):
            if idx < S.shape[0]:
                acc = S[idx].mean()
                print(f"  {model_info['name']}: {acc:.2%}")
    else:
        print(f"\n未找到 M5 产物 ({s_ans_path}), 使用模拟数据")
        L = len(BACKBONE_MODELS)
        K = 200
        print(f"模拟评分矩阵: {L} 模型 × {K} 锚点")
        np.random.seed(42)
        S = np.random.rand(L, K) * 0.8 + 0.2

    # ---- SVD 分解 ----
    print(f"\nSVD 分解 (cvr_threshold={SVD_CVR_THRESHOLD})...")
    result = svd_decompose(S, cvr_threshold=SVD_CVR_THRESHOLD)

    print(f"\n分解结果:")
    print(f"  k 自动选取:    {result['k_selected']}")
    print(f"  各维方差比例:   {[f'{v:.2%}' for v in result['variances']]}")
    print(f"  累积方差:       {[f'{c:.2%}' for c in result['cvr']]}")
    print(f"  重构误差 (MSE): {result['reconstruction_error']:.6f}")
    print(f"  奇异值:         {[f'{s:.3f}' for s in result['sigma_k']]}")
    print(f"  P (模型能力):   {result['P'].shape}")
    print(f"  Z (锚点需求):   {result['Z'].shape}")

    # ---- 模型能力可视化 ----
    P = result["P"]
    print(f"\n模型在 k={result['k_selected']} 维能力空间中的坐标:")
    header = f"{'模型':>25s} " + " ".join(f"Dim{d:>8}" for d in range(P.shape[1]))
    print(header)
    print("-" * len(header))
    for idx, model_info in enumerate(BACKBONE_MODELS):
        if idx < P.shape[0]:
            coords = " ".join(f"{P[idx, d]:8.3f}" for d in range(P.shape[1]))
            print(f"  {model_info['name']:>23s} {coords}")

    # ---- 不同 k 对比 ----
    print(f"\n不同 k 值对比:")
    for k_val in [3, 5, 8]:
        r = svd_decompose(S, k=k_val)
        print(f"  k={k_val}: 重构误差={r['reconstruction_error']:.6f}, "
              f"累积方差={r['cvr'][-1]:.2%}")

    print(f"\n✓ M6 调试通过")
