"""Matched A01 capability-representation comparison; no API calls or model fitting.

A01 has exactly THREE arms (see `E0契约_A01_A02_20261005.md` §1):

    A01_FullJ  -- the formal method's low-rank SVD capability representation,
                  i.e. ``S_mean + U_k S_k V_k^T`` with
                  ``z* = sum_a w_a (V_k S_k)[a]``.
    A01_Raw    -- full-rank raw performance scores ``S``,
                  evaluated on the SAME anchor neighbourhood and weights.
    A01_NoCap  -- capability channel set to zero.

All three share identical anchor-neighbour selection, identical weights ``w(x)``,
and an identical nuisance channel; the ONLY thing that changes is the capability
operator.

History / why this file changed (2026-10-05)
--------------------------------------------
The corrected production route uses the first power of singular values and restores
the model row mean. The old ``P @ Z^T = U_k S_k^2 V_k^T`` operator was inconsistent
with the documented reconstruction and is no longer the FullJ control.

Scale note (must be reported, not silently equalised)
-----------------------------------------------------
The three arms do not put the same amount of signal on the capability channel:

    A01_FullJ  ~ |S_mean + U_k S_k V_k^T w|
    A01_Raw    ~ |S w|
    A01_NoCap  = 0

so "Full J vs Raw" also moves the capability-to-nuisance balance.  This function
therefore returns ``capability_scale`` / ``nuisance_scale`` per arm so the effect
is visible in the trace instead of being mistaken for a pure representation effect.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from src.online.m9_svd_mapper import _anchor_similarities, _topk_anchor_weights

# The three registered A01 arms.  Order is the reporting order.
A01_ARMS = ("FullJ", "Raw", "NoCap")

# Human-readable operator identity per arm, written into the trace.
A01_OPERATOR_NAME = {
    "FullJ": "production_mean_plus_Uk_Sk_VkT",
    "Raw": "full_rank_raw_score_matrix",
    "NoCap": "zero",
}


def _unit_penalty(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    top = float(np.max(arr))
    return arr / top if top > 1.0 else arr


def _capability_operators(
    score_matrix: np.ndarray, rank: int
) -> Tuple[Dict[str, np.ndarray], float]:
    """Return ({arm: (L, K) operator}, operator-identity check error).

    ``FullJ`` is built as ``S_mean + U_k S_k V_k^T`` and cross-checked against
    the corrected route factors ``P_route = U_k`` / ``Z = V_k S_k``.
    """
    S = np.asarray(score_matrix, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("A01 score matrix must be 2-D (L models x K anchors)")
    model_mean = S.mean(axis=1, keepdims=True)
    centered = S - model_mean
    U, singular, Vt = np.linalg.svd(centered, full_matrices=False)
    if not 1 <= rank <= len(singular):
        raise ValueError(f"A01 invalid rank {rank}; must be in [1, {len(singular)}]")
    k = int(rank)
    Uk, sk, Vtk = U[:, :k], singular[:k], Vt[:k, :]
    fullj = model_mean + (Uk * sk) @ Vtk               # = mean + U_k S_k V_k^T
    # Independent route construction via P_route = U_k and Z = V_k S_k.
    P_route = Uk
    Z = Vtk.T * sk
    identity_error = float(np.abs(fullj - (model_mean + P_route @ Z.T)).max())
    return {
        "FullJ": fullj,
        "Raw": S,
        "NoCap": np.zeros_like(S),
    }, identity_error


def matched_scores(profile, anchor_profiles, score_matrix, model_configs,
                   probe_model_names, model_weights, neighbor_k=5, rank=4):
    """Matched three-arm A01 comparison.

    Returns, for each arm in ``A01_ARMS``: ``capability_scores``, ``model_scores``
    and ``ranking``; plus the shared anchor neighbourhood, the shared nuisance
    channel, and per-arm scale diagnostics.
    """
    S = np.asarray(score_matrix, dtype=np.float64)
    if (S.ndim != 2 or S.shape[0] != len(model_configs)
            or S.shape[1] != len(anchor_profiles)):
        raise ValueError("A01 model/anchor order or shape mismatch")

    operators, identity_error = _capability_operators(S, rank)

    similarities = _anchor_similarities(profile, anchor_profiles)
    indices, weights = _topk_anchor_weights(
        similarities, neighbor_k=neighbor_k, temperature=1.0
    )

    names = [m["name"] for m in model_configs]
    if len(set(names)) != len(names):
        raise ValueError("A01 duplicate model name")

    observed = list(profile.get("confidences", []))
    slot_ok = list(profile.get("slot_ok") or [True] * len(observed))
    if len(slot_ok) != len(observed) or len(observed) != len(probe_model_names):
        raise ValueError("A01 profile panel mismatch")
    usable = [float(v) for v, ok in zip(observed, slot_ok) if ok]
    if not usable:
        raise ValueError("A01 no valid probe confidence")
    # This imputation is independent of the capability representation and is
    # therefore byte-identical across the three arms.
    confidences = np.full(len(names), float(np.mean(usable)))
    for name, value, ok in zip(probe_model_names, observed, slot_ok):
        if name not in names:
            raise ValueError(f"A01 probe outside model pool: {name}")
        if ok:
            confidences[names.index(name)] = float(value)

    cost = _unit_penalty([m.get("cost", 0.0) for m in model_configs])
    latency = _unit_penalty([m.get("latency", 0.0) for m in model_configs])
    nuisance = (model_weights["eta"] * confidences
                - model_weights["lambda_"] * cost
                - model_weights["mu"] * latency)

    cap = {arm: operators[arm][:, indices] @ weights for arm in A01_ARMS}
    model_scores = {arm: cap[arm] + nuisance for arm in A01_ARMS}
    ranking = {arm: np.argsort(-model_scores[arm], kind="stable").tolist()
               for arm in A01_ARMS}

    nuisance_scale = float(np.abs(nuisance).mean())
    capability_scale = {arm: float(np.abs(cap[arm]).mean()) for arm in A01_ARMS}
    balance = {
        arm: (capability_scale[arm] / nuisance_scale if nuisance_scale > 0 else None)
        for arm in A01_ARMS
    }

    return {
        "anchor_indices": indices.tolist(),
        "anchor_weights": weights.tolist(),
        "capability_scores": {arm: cap[arm].tolist() for arm in A01_ARMS},
        "model_scores": {arm: model_scores[arm].tolist() for arm in A01_ARMS},
        "ranking": ranking,
        "model_names": names,
        "rank": int(rank),
        "common_confidences": confidences.tolist(),
        "common_nuisance": nuisance.tolist(),
        "capability_operator": dict(A01_OPERATOR_NAME),
        "capability_scale": capability_scale,
        "nuisance_scale": nuisance_scale,
        "capability_nuisance_balance": balance,
        "operator_identity_check": identity_error,
    }
