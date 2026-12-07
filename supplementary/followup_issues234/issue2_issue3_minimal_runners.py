"""
Minimalist Drop-In Configuration & Selector Functions for Issue 2 and Issue 3.

These lightweight functions match Equations (11)-(13) in the paper verbatim so you can
plug them directly into your existing Cantor evaluation runner with ~1-line config changes:

  Issue 2 (Table 8 / Table 9 additions on Cantor, 200 held-out queries):
    - Fixed strongest single model:
        * MathVista:  fixed_backbone = "qwen3.5-omni-plus"  (3 fixed Cantor demos)
        * ScienceQA:  fixed_backbone = "qwen3.8-flash"      (3 fixed Cantor demos)
    - Simple 3-shot retrieval baselines (same 3-demo budget on Cantor):
        * Random 3-shot:  select_random_3shot(bank_ids, seed, query_id)
        * MMICES 3-shot:  select_mmices_clip_3shot(h_star, bank_clip, bank_ids)

  Issue 3 (Table 15 weight-zeroing ablations on Cantor, reusing cached CLIP/SVD/probe logs):
    - w/o Model Affinity (kappa = 0):
        weights = dict(alpha=0.4, beta=0.4, gamma=0.05, delta=0.05, kappa=0.0)
    - w/o Semantic Diversity (gamma = 0):
        weights = dict(alpha=0.4, beta=0.4, gamma=0.0, delta=0.05, kappa=0.1)
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Sequence
import numpy as np


# Frozen full weights in Eq. (13)
FULL_DEMO_WEIGHTS: Dict[str, float] = {
    "alpha": 0.4,
    "beta": 0.4,
    "gamma": 0.05,
    "delta": 0.05,
    "kappa": 0.1,
}

# Issue 3: 1-line weight overrides (reusing cached CLIP, SVD, and probe logs)
ABLATION_NO_AFFINITY_KAPPA0: Dict[str, float] = {**FULL_DEMO_WEIGHTS, "kappa": 0.0}
ABLATION_NO_DIVERSITY_GAMMA0: Dict[str, float] = {**FULL_DEMO_WEIGHTS, "gamma": 0.0}

# Issue 2: Strongest single-model Cantor baseline endpoints
ISSUE2_FIXED_BACKBONES: Dict[str, str] = {
    "mathvista": "qwen3.5-omni-plus",
    "scienceqa": "qwen3.8-flash",
}


def select_random_3shot(
    eligible_ids: Sequence[str], query_id: str, seed: int = 20260929, m: int = 3
) -> List[str]:
    """Deterministic per-query Random 3-shot baseline over eligible_ids."""
    h = int(hashlib.sha256(f"{seed}:{query_id}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    idx = rng.choice(len(eligible_ids), size=m, replace=False)
    return [eligible_ids[i] for i in idx]


def select_mmices_clip_3shot(
    h_star: np.ndarray, bank_clip: np.ndarray, eligible_ids: Sequence[str], m: int = 3
) -> List[str]:
    """Pure CLIP multimodal semantic top-3 retrieval baseline (MMICES 3-shot)."""
    sims = bank_clip @ h_star  # both L2-normalized -> exact cosine similarity
    top_idx = np.argsort(sims)[::-1][:m]
    return [eligible_ids[int(i)] for i in top_idx]


def select_demos_eq13(
    h_star: np.ndarray,
    z_hat: np.ndarray,
    p_m_star: np.ndarray,
    bank_clip: np.ndarray,   # (B, d_clip) L2-normalized
    bank_z: np.ndarray,      # (B, k)
    bank_q: np.ndarray,      # (B,)
    eligible_ids: Sequence[str],
    weights: Dict[str, float] = FULL_DEMO_WEIGHTS,
    m: int = 3,
) -> List[str]:
    """Exact Eq. (13) greedy demonstration retrieval supporting kappa=0 / gamma=0 ablations."""
    B = len(eligible_ids)
    sem = bank_clip @ h_star
    z_hat_norm = np.linalg.norm(z_hat) + 1e-12
    z_norms = np.linalg.norm(bank_z, axis=1) + 1e-12
    cap = (bank_z @ z_hat) / (z_norms * z_hat_norm)
    aff = bank_z @ p_m_star

    base_score = (
        weights["alpha"] * sem
        + weights["beta"] * cap
        + weights["delta"] * bank_q
        + weights["kappa"] * aff
    )

    selected_idx: List[int] = []
    available = np.ones(B, dtype=bool)
    for _ in range(m):
        if not selected_idx:
            div = np.zeros(B, dtype=float)
        else:
            sel_vecs = bank_clip[selected_idx]  # (|D|, d_clip)
            mean_sim = np.mean(bank_clip @ sel_vecs.T, axis=1)
            div = 1.0 - mean_sim
        total = np.where(available, base_score + weights["gamma"] * div, -np.inf)
        best = int(np.argmax(total))
        selected_idx.append(best)
        available[best] = False

    return [eligible_ids[i] for i in selected_idx]


def _self_test() -> None:
    rng = np.random.default_rng(20260929)
    B, d_clip, k = 530, 768, 4
    bank_clip = rng.normal(size=(B, d_clip))
    bank_clip /= np.linalg.norm(bank_clip, axis=1, keepdims=True)
    bank_z = rng.normal(size=(B, k))
    bank_q = np.ones(B)
    ids = [f"bank_{i}" for i in range(B)]
    h_star = bank_clip[10] + 0.05 * rng.normal(size=(d_clip,))
    h_star /= np.linalg.norm(h_star)
    z_hat = rng.normal(size=(k,))
    p_m = rng.normal(size=(k,))

    r3 = select_random_3shot(ids, "q698")
    m3 = select_mmices_clip_3shot(h_star, bank_clip, ids)
    full3 = select_demos_eq13(h_star, z_hat, p_m, bank_clip, bank_z, bank_q, ids, FULL_DEMO_WEIGHTS)
    k0 = select_demos_eq13(h_star, z_hat, p_m, bank_clip, bank_z, bank_q, ids, ABLATION_NO_AFFINITY_KAPPA0)
    g0 = select_demos_eq13(h_star, z_hat, p_m, bank_clip, bank_z, bank_q, ids, ABLATION_NO_DIVERSITY_GAMMA0)
    assert len(r3) == len(m3) == len(full3) == len(k0) == len(g0) == 3
    assert m3[0] == "bank_10"
    print(f"[PASS] Issue 2/3 selectors OK | Random={r3}, MMICES={m3}, Full={full3}, k=0:{k0}, g=0:{g0}")


if __name__ == "__main__":
    _self_test()
