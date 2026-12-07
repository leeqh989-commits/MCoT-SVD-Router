"""
Issue 4 Minimalist Outer Wrapper: Asynchronous Parallel 3-Probe + CLIP Confidence-Gated Probing.

Drop-in ~25-line outer layer that leaves Stage 1 SVD modeling and Stage 3 scoring
completely untouched:
  1. Dispatches the 3 independent Stage 2 probe calls concurrently via asyncio.gather(),
     reducing wall-clock probe time from sum(t_m) to max(t_m).
  2. Before invoking Stage 2 probes, checks max CLIP semantic cosine similarity to the
     K=200 offline anchors; if >= theta_gate, directly interpolates z_hat from the top-N
     semantic anchors at zero probe API cost.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Dict, Sequence, Tuple
import numpy as np


def _softmax_interp(scores: np.ndarray, anchor_z: np.ndarray, top_n: int = 5, tau: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    top_idx = np.argsort(scores)[::-1][:top_n]
    logits = scores[top_idx] / tau
    logits = logits - np.max(logits)
    weights = np.exp(logits)
    weights = weights / np.sum(weights)
    z_hat = weights @ anchor_z[top_idx]
    return z_hat, top_idx


class AsyncGatedProbeWrapper:
    """Non-invasive outer wrapper for Stage 2 behavioral probing."""

    def __init__(
        self,
        anchor_clip: np.ndarray,      # shape (K, d_clip), L2-normalized
        anchor_z: np.ndarray,         # shape (K, k)
        anchor_profiles: np.ndarray,  # shape (K, 4)
        probe_fn: Callable[[Any, str], Awaitable[Dict[str, Any]]],
        profile_builder: Callable[[Sequence[Dict[str, Any]]], np.ndarray],
        probe_models: Sequence[str] = ("qwen3.8-flash", "glm-4v", "qwen3-vl-plus"),
        theta_gate: float = 0.88,
        top_n: int = 5,
        tau: float = 1.0,
    ) -> None:
        self.anchor_clip = anchor_clip
        self.anchor_z = anchor_z
        self.anchor_profiles = anchor_profiles
        self.probe_fn = probe_fn
        self.profile_builder = profile_builder
        self.probe_models = list(probe_models)
        self.theta_gate = float(theta_gate)
        self.top_n = int(top_n)
        self.tau = float(tau)

    async def estimate_query_coordinate(
        self, query: Any, h_star: np.ndarray
    ) -> Dict[str, Any]:
        """Return z_hat, probe_calls (0 or 3), probe_outputs, and elapsed_sec."""
        t0 = time.perf_counter()
        sem_sims = self.anchor_clip @ h_star
        max_sem = float(np.max(sem_sims))

        # (1) Confidence gate: high semantic affinity skips Stage 2 probing (0 probe calls)
        if max_sem >= self.theta_gate:
            z_hat, neighbor_idx = _softmax_interp(sem_sims, self.anchor_z, self.top_n, self.tau)
            return {
                "z_hat": z_hat,
                "neighbor_idx": neighbor_idx,
                "probe_outputs": {},
                "probe_calls": 0,
                "gated_bypass": True,
                "max_sem_sim": max_sem,
                "elapsed_sec": time.perf_counter() - t0,
            }

        # (2) Concurrent 3-probe dispatch via asyncio.gather (max latency instead of sum)
        results = await asyncio.gather(*(self.probe_fn(query, m) for m in self.probe_models))
        phi = self.profile_builder(results)
        phi_norm = np.linalg.norm(phi)
        if phi_norm > 1e-12:
            ap_norms = np.linalg.norm(self.anchor_profiles, axis=1) + 1e-12
            prof_sims = (self.anchor_profiles @ phi) / (ap_norms * phi_norm)
            z_hat, neighbor_idx = _softmax_interp(prof_sims, self.anchor_z, self.top_n, self.tau)
        else:
            z_hat, neighbor_idx = _softmax_interp(sem_sims, self.anchor_z, self.top_n, self.tau)

        return {
            "z_hat": z_hat,
            "neighbor_idx": neighbor_idx,
            "probe_outputs": dict(zip(self.probe_models, results)),
            "probe_calls": len(self.probe_models),
            "gated_bypass": False,
            "max_sem_sim": max_sem,
            "elapsed_sec": time.perf_counter() - t0,
        }


async def _self_test() -> None:
    rng = np.random.default_rng(20260929)
    K, d_clip, k = 200, 768, 4
    anchor_clip = rng.normal(size=(K, d_clip))
    anchor_clip /= np.linalg.norm(anchor_clip, axis=1, keepdims=True)
    anchor_z = rng.normal(size=(K, k))
    anchor_profiles = np.tile(np.array([0.9, 0.05, 1.0, 1.0]), (K, 1))

    async def mock_probe(query: Any, model: str) -> Dict[str, Any]:
        await asyncio.sleep(0.08)  # 80ms per model; sequential=240ms, parallel~80ms
        return {"model": model, "answer": "A", "conf": 0.95, "valid": True}

    def build_profile(res: Sequence[Dict[str, Any]]) -> np.ndarray:
        confs = [r["conf"] for r in res if r["valid"]]
        return np.array([np.mean(confs), np.std(confs), 1.0, len(confs) / 3.0], dtype=float)

    wrapper = AsyncGatedProbeWrapper(
        anchor_clip, anchor_z, anchor_profiles, mock_probe, build_profile, theta_gate=0.88
    )

    # Case A: high semantic match -> gated bypass (0 calls)
    out_easy = await wrapper.estimate_query_coordinate("easy_q", anchor_clip[0])
    assert out_easy["gated_bypass"] is True and out_easy["probe_calls"] == 0

    # Case B: novel/ambiguous query -> concurrent 3-probe (~0.08s instead of ~0.24s)
    h_hard = rng.normal(size=(d_clip,))
    h_hard /= np.linalg.norm(h_hard)
    out_hard = await wrapper.estimate_query_coordinate("hard_q", h_hard)
    assert out_hard["gated_bypass"] is False and out_hard["probe_calls"] == 3
    assert out_hard["elapsed_sec"] < 0.18, f"Expected parallel execution, got {out_hard['elapsed_sec']:.3f}s"

    print(
        f"[PASS] AsyncGatedProbeWrapper self-test OK | "
        f"easy: calls={out_easy['probe_calls']}, {out_easy['elapsed_sec']*1000:.2f}ms | "
        f"hard (3 parallel probes): calls={out_hard['probe_calls']}, {out_hard['elapsed_sec']*1000:.1f}ms"
    )


if __name__ == "__main__":
    asyncio.run(_self_test())
