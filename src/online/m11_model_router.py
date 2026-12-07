"""
M11 模型路由器
根据能力匹配+置信度+成本选择最优 backbone 模型。
"""

import warnings
from typing import Dict, List, Optional

import numpy as np


def _expand_confidences_for_all_models(
    probe_confidences: List[float],
    model_capability_vectors: np.ndarray,
    z_hat: np.ndarray,
    probe_model_names: Optional[List[str]] = None,
    model_configs: Optional[List[Dict]] = None,
    capability_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    将 probe 模型的置信度扩展到全部 L 个 backbone 模型。

    profile 里只有 probe 模型（通常 3 个）的置信度。
    对于非 probe 模型，用能力匹配度 dot(P[l,:], z_hat) 做近似替代，
    并缩放到与 probe_confidences 相近的分布。

    两种对齐方式:
      * 提供 probe_model_names + model_configs  → **按名字对齐**（推荐）
      * 否则                                     → 按位置对齐（旧行为, 向后兼容）

    为什么需要按名字对齐: 一旦 probe 面板不再是候选池的前缀（例如候选池扩到 7 个
    而 probe 仍是 3 个），按位置对齐会把置信度写到**错误的模型行**上，而且不报错。

    Args:
        probe_confidences: probe 模型的置信度列表。
        model_capability_vectors: P 矩阵, shape=(L, k)。
        z_hat: 新题 SVD 坐标, shape=(k,)。
        probe_model_names: 每个置信度对应的模型名, 顺序与 probe_confidences 一致。
        model_configs: 候选模型配置列表（含 "name"），用于 名字→行号 映射。
        capability_scores: 可选, shape=(L,)。**替代 dot(P, z_hat) 的能力匹配分**。
            消融 1 (去 SVD) 传入"原始评分加权"得到的能力分, 使非 probe 模型的
            置信度补值同样来自原始评分而不是 SVD 产物, 保证该通道来源一致。

    Returns:
        shape=(L,) 的置信度数组。
    """
    L = model_capability_vectors.shape[0]
    all_confidences = np.zeros(L, dtype=np.float64)
    filled = np.zeros(L, dtype=bool)

    # 计算每个模型的能力匹配度
    if capability_scores is not None:
        capability_scores = np.asarray(capability_scores, dtype=np.float64).reshape(-1)
        if capability_scores.shape[0] != L:
            raise ValueError(
                f"capability_scores 长度 ({capability_scores.shape[0]}) 与模型数 "
                f"({L}) 不一致。"
            )
    else:
        capability_scores = np.array([
            float(np.dot(model_capability_vectors[l], z_hat)) for l in range(L)
        ], dtype=np.float64)

    if probe_model_names and model_configs:
        # ---- 路径 1: 按名字对齐 ----
        name_to_idx = {c.get("name", f"model_{i}"): i
                       for i, c in enumerate(model_configs)}
        for k, nm in enumerate(probe_model_names):
            if k >= len(probe_confidences):
                break
            i = name_to_idx.get(nm)
            if i is None:
                warnings.warn(
                    f"[M11] probe 模型 {nm!r} 不在 model_configs 中, 该置信度被丢弃"
                )
                continue
            all_confidences[i] = probe_confidences[k]
            filled[i] = True
    else:
        # ---- 路径 2: 按位置对齐 (旧行为, 未提供名字时) ----
        num_probe = len(probe_confidences)
        if num_probe >= L:
            return np.array(probe_confidences[:L], dtype=np.float64)
        for i in range(min(num_probe, L)):
            all_confidences[i] = probe_confidences[i]
            filled[i] = True

    # ---- 未被 probe 覆盖的模型: 用能力匹配度近似替代 ----
    # 归一化基准取**全部 L 个**模型的能力分 (与改造前的实现逐位一致),
    # 而不是只取未覆盖的那几个。
    rest = [l for l in range(L) if not filled[l]]
    if rest:
        base = all_confidences[filled]
        lo = float(np.min(base)) if base.size else 0.0
        hi = float(np.max(base)) if base.size else 1.0
        cap_min = float(np.min(capability_scores))
        cap_max = float(np.max(capability_scores))
        if cap_max - cap_min > 1e-12:
            cap_scaled = (
                (capability_scores - cap_min) / (cap_max - cap_min) * (hi - lo) + lo
            )
        else:
            cap_scaled = np.full(L, (hi + lo) / 2.0)
        for l in rest:
            all_confidences[l] = cap_scaled[l]

    return all_confidences


def compute_model_scores(
    z_hat: np.ndarray,
    profile: Dict,
    model_capability_vectors: np.ndarray,
    model_configs: List[Dict],
    eta: float = 0.3,
    lambda_: float = 0.1,
    mu: float = 0.1,
    probe_only: bool = False,
    probe_model_names: Optional[List[str]] = None,
    capability_scores: Optional[np.ndarray] = None,
    model_bias: Optional[np.ndarray] = None,
    confidence_capability_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    计算所有 backbone 模型的 ModelScore。

    ModelScore(m_l | x*) = capability[l] + η·conf[l]
                            - λ·cost[l] - μ·latency[l]

    置信度只有 probe 面板（通常 3 个模型）测过，需扩展到全部 L 个：
      提供 probe_model_names → 按**名字**把置信度放到正确的模型行（推荐）
      不提供                 → 按位置对齐（旧行为，向后兼容）

    Args:
        z_hat: 新题 SVD 坐标, shape=(k,)。
        profile: 新题 Profile 字典。
        model_capability_vectors: P 矩阵, shape=(L, k)。
        model_configs: 每个模型的配置字典列表 (包含 name/cost/latency)。
        eta: 置信度权重。
        lambda_: 成本惩罚权重。
        mu: 延迟惩罚权重。
        probe_only: 是否为 probe_only 模式。
        probe_model_names: 每个 confidence 对应的模型名，顺序同 profile["confidences"]。
        capability_scores: 可选, shape=(L,)。**替代 dot(P[l], z_hat) 的能力匹配分**。
            消融 1 (去 SVD) 传入原始评分加权得到的能力分。传入时 P 与 z_hat 都不再
            参与本函数的能力项与非 probe 置信度补值。
        confidence_capability_scores: 可选, shape=(L,)。**仅**用于非 probe 置信度
            补值的替代表现分（A01: 传中心化后的 t_q），能力项仍由 capability_scores
            决定。为 None 时保持旧行为（补值与能力项同源）。

    Returns:
        shape=(L,) 的评分数组。
    """
    L = model_capability_vectors.shape[0]
    if L != len(model_configs):
        raise ValueError(
            f"model_capability_vectors 行数 ({L}) 与 model_configs 长度 "
            f"({len(model_configs)}) 不一致。"
        )
    if model_bias is not None:
        model_bias = np.asarray(model_bias, dtype=np.float64).reshape(-1)
        if model_bias.shape[0] != L:
            raise ValueError(
                f"model_bias length ({model_bias.shape[0]}) does not match models ({L})"
            )
    if capability_scores is not None:
        capability_scores = np.asarray(capability_scores, dtype=np.float64)
        if capability_scores.shape[0] != L:
            raise ValueError(
                f"capability_scores 长度 ({capability_scores.shape[0]}) 与模型数 "
                f"({L}) 不一致。"
            )
    if confidence_capability_scores is not None:
        confidence_capability_scores = np.asarray(
            confidence_capability_scores, dtype=np.float64)
        if confidence_capability_scores.shape[0] != L:
            raise ValueError(
                "confidence_capability_scores 长度 "
                f"({confidence_capability_scores.shape[0]}) 与模型数 ({L}) 不一致。"
            )

    # 处理置信度
    # External capability_scores are complete scores.  The standard SVD route
    # uses U_k @ z_hat plus the model row mean (bias).
    if capability_scores is None:
        capability_match_scores = np.asarray(
            model_capability_vectors @ np.asarray(z_hat, dtype=np.float64),
            dtype=np.float64,
        ).reshape(-1)
        if model_bias is not None:
            capability_match_scores = capability_match_scores + model_bias
        imputation_scores = confidence_capability_scores
    else:
        capability_match_scores = capability_scores
        imputation_scores = (capability_scores
                             if confidence_capability_scores is None
                             else confidence_capability_scores)

    confidences_raw = profile.get("confidences", [])

    if probe_model_names:
        # 新路径: 按名字对齐 (探针面板 ≠ 候选池 时必须走这条)
        confidences = _expand_confidences_for_all_models(
            probe_confidences=list(confidences_raw),
            model_capability_vectors=model_capability_vectors,
            z_hat=z_hat,
            probe_model_names=list(probe_model_names),
            model_configs=model_configs,
            capability_scores=imputation_scores,
        )
    elif probe_only or len(confidences_raw) < L:
        # 旧路径: 位置对齐
        confidences = _expand_confidences_for_all_models(
            probe_confidences=confidences_raw,
            model_capability_vectors=model_capability_vectors,
            z_hat=z_hat,
            capability_scores=imputation_scores,
        )
    else:
        confidences = np.array(confidences_raw[:L], dtype=np.float64)

    # 提取 cost 和 latency
    costs = np.array([cfg.get("cost", 0.0) for cfg in model_configs], dtype=np.float64)
    latencies = np.array([cfg.get("latency", 0.0) for cfg in model_configs], dtype=np.float64)

    # 归一化 cost 和 latency 到 [0, 1] 区间 (如果数值跨度较大)
    cost_norm = costs
    latency_norm = latencies
    if np.max(costs) > 1.0:
        cost_max = np.max(costs)
        if cost_max > 1e-12:
            cost_norm = costs / cost_max
    if np.max(latencies) > 1.0:
        latency_max = np.max(latencies)
        if latency_max > 1e-12:
            latency_norm = latencies / latency_max

    # ModelScore = dot(P[l,:], z_hat) + η·conf - λ·cost - μ·latency
    # capability_scores 给定时, 能力项用传入值 (消融 1: 来自原始评分, 与 P/z_hat 无关)
    scores = np.zeros(L, dtype=np.float64)
    for l in range(L):
        capability_match = float(capability_match_scores[l])
        scores[l] = (
            capability_match
            + eta * confidences[l]
            - lambda_ * cost_norm[l]
            - mu * latency_norm[l]
        )

    return scores


def route_single_backbone(
    z_hat: np.ndarray,
    profile: Dict,
    model_capability_vectors: np.ndarray,
    model_configs: List[Dict],
    eta: float = 0.3,
    lambda_: float = 0.1,
    mu: float = 0.1,
    probe_only: bool = False,
    probe_model_names: Optional[List[str]] = None,
    capability_scores: Optional[np.ndarray] = None,
    model_bias: Optional[np.ndarray] = None,
    confidence_capability_scores: Optional[np.ndarray] = None,
) -> Dict:
    """
    策略1: 选择单一最优 backbone 模型。

    score[l] = capability[l] + η·conf[l] - λ·cost[l] - μ·latency[l]
    selected = argmax(score)

    Args:
        z_hat: 新题 SVD 坐标, shape=(k,)。
        profile: 新题 Profile 字典。
        model_capability_vectors: P 矩阵, shape=(L, k)。
        model_configs: 模型配置列表。
        eta: 置信度权重。
        lambda_: 成本惩罚权重。
        mu: 延迟惩罚权重。
        probe_only: 是否为 probe_only 模式。
        probe_model_names: 每个 confidence 对应的模型名 (按名字对齐置信度)。
        capability_scores: 可选, shape=(L,)。替代 dot(P, z_hat) 的能力匹配分
            (消融 1: 去 SVD)。
        confidence_capability_scores: 可选, shape=(L,)。仅用于非 probe 置信度
            补值的替代表现分 (A01: t_q), 不影响能力项。

    Returns:
        包含 selected_backbone 和 routing_scores 的字典。
    """
    scores = compute_model_scores(
        z_hat=z_hat,
        profile=profile,
        model_capability_vectors=model_capability_vectors,
        model_configs=model_configs,
        eta=eta,
        lambda_=lambda_,
        mu=mu,
        probe_only=probe_only,
        probe_model_names=probe_model_names,
        capability_scores=capability_scores,
        model_bias=model_bias,
        confidence_capability_scores=confidence_capability_scores,
    )

    best_idx = int(np.argmax(scores))
    selected_backbone = model_configs[best_idx].get("name", f"model_{best_idx}")

    routing_scores = {
        model_configs[i].get("name", f"model_{i}"): float(scores[i])
        for i in range(len(scores))
    }

    return {
        "selected_backbone": selected_backbone,
        "routing_scores": routing_scores,
    }


def route_staged(
    z_hat: np.ndarray,
    profile: Dict,
    model_capability_vectors: np.ndarray,
    model_configs: List[Dict],
    probe_only: bool = False,
    probe_model_names: Optional[List[str]] = None,
    capability_scores: Optional[np.ndarray] = None,
    model_bias: Optional[np.ndarray] = None,
) -> Dict:
    """
    策略2: 分阶段路由 (消融 E-A5)。

    阶段及参数:
        - Decision 阶段: eta=0.3, lambda_=0.1, mu=0.1 (同策略1)
        - Expert 阶段: eta=0.15, lambda_=0.03, mu=0.03
        - Answer 阶段: eta=0.45, lambda_=0.0, mu=0.0

    返回每个阶段的 routing 结果。

    Args:
        z_hat: 新题 SVD 坐标, shape=(k,)。
        profile: 新题 Profile 字典。
        model_capability_vectors: P 矩阵, shape=(L, k)。
        model_configs: 模型配置列表。
        probe_only: 是否为 probe_only 模式。
        probe_model_names: 每个 confidence 对应的模型名 (按名字对齐置信度)。

    Returns:
        包含各阶段 routing 结果的字典。
    """
    # Decision 阶段
    decision_result = route_single_backbone(
        z_hat=z_hat,
        profile=profile,
        model_capability_vectors=model_capability_vectors,
        model_configs=model_configs,
        eta=0.3,
        lambda_=0.1,
        mu=0.1,
        probe_only=probe_only,
        probe_model_names=probe_model_names,
        capability_scores=capability_scores,
        model_bias=model_bias,
    )

    # Expert 阶段
    expert_result = route_single_backbone(
        z_hat=z_hat,
        profile=profile,
        model_capability_vectors=model_capability_vectors,
        model_configs=model_configs,
        eta=0.15,
        lambda_=0.03,
        mu=0.03,
        probe_only=probe_only,
        probe_model_names=probe_model_names,
        capability_scores=capability_scores,
        model_bias=model_bias,
    )

    # Answer 阶段
    answer_result = route_single_backbone(
        z_hat=z_hat,
        profile=profile,
        model_capability_vectors=model_capability_vectors,
        model_configs=model_configs,
        eta=0.45,
        lambda_=0.0,
        mu=0.0,
        probe_only=probe_only,
        probe_model_names=probe_model_names,
        capability_scores=capability_scores,
        model_bias=model_bias,
    )

    return {
        "decision": decision_result,
        "expert": expert_result,
        "answer": answer_result,
    }
