"""A01 matched full-representation controls (no API calls, no SVD cache reuse).

Two arms share the SAME centered score matrix ``A = S - mean(S)``, the SAME
anchor neighbourhoods/weights, the SAME profiles and the SAME model pool:

    A01_FullLR_matched   A_r = U_r diag(sigma_r) V_r^T   (low-rank)
    A01_FullRaw_matched  A_raw = A                        (uncompressed)

For an item x with anchor weights ``w_x`` (200-dim sparse, sum=1):

    t_x = A_arm @ w_x            # 6-dim relative performance profile
    s_x = mu + t_x               # 6-dim estimated model performance

The model router consumes ``s_q`` for the capability term but passes ``t_q``
to the shared confidence-imputation function.  Demo retrieval uses
``cos(t_q, t_d)`` for the beta term and ``s_d[m]`` for the kappa proxy.

The Raw arm never reads P/Z/Uk/Vk/sigma/demo_svd_coords and never calls an
SVD/eigendecomposition.  The LR arm computes its own SVD from ``S`` so no
legacy compatibility cache is involved.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.common.data_structures import DemoRetriever, Demonstration
from src.online.m9_svd_mapper import _anchor_similarities, _topk_anchor_weights

A01_FULL_VARIANTS = ("LR", "Raw")
A01_FULL_GROUP_NAMES = {
    "LR": "A01_FullLR_matched",
    "Raw": "A01_FullRaw_matched",
}
A01_FULL_RANK = {"mathvista": 4, "scienceqa": 3}
REPRESENTATION_VERSION = "a01_full_matched_v1"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def flatten_weight(indices: np.ndarray, weights: np.ndarray,
                   n_anchors: int) -> np.ndarray:
    w = np.zeros(int(n_anchors), dtype=np.float64)
    w[np.asarray(indices, dtype=int)] = np.asarray(weights, dtype=np.float64)
    return w


def build_arm_operator(score_matrix: np.ndarray, variant: str,
                       rank: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Return (model_mean, operator, diagnostics) for one arm."""
    S = np.asarray(score_matrix, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("A01 score matrix must be 2-D (models x anchors)")
    if variant not in A01_FULL_VARIANTS:
        raise ValueError(f"unknown A01 full variant: {variant!r}")
    model_mean = S.mean(axis=1)
    centered = S - model_mean[:, None]
    diagnostics: Dict[str, Any] = {
        "variant": variant,
        "representation_version": REPRESENTATION_VERSION,
        "requested_rank": int(rank),
    }
    if variant == "Raw":
        diagnostics["operator"] = "full_rank_centered_score_matrix"
        diagnostics["decomposition_calls"] = 0
        return model_mean, centered, diagnostics
    U, singular, Vt = np.linalg.svd(centered, full_matrices=False)
    if not 1 <= int(rank) <= len(singular):
        raise ValueError(f"invalid A01 LR rank {rank}; expected 1..{len(singular)}")
    k = int(rank)
    operator = (U[:, :k] * singular[:k]) @ Vt[:k, :]
    diagnostics.update({
        "operator": "Ur_diag_sigma_r_VrT",
        "decomposition_calls": 1,
        "singular_values": [float(v) for v in singular],
        "energy_retained": float(np.sum(singular[:k] ** 2)
                                 / np.sum(singular ** 2)),
    })
    return model_mean, operator, diagnostics


def demo_profile_order(demo_traces: Sequence[Dict], demo_profiles: Dict[str, Dict]
                       ) -> List[Dict]:
    """Align demo profiles with the demo trace order (keyed by question qid)."""
    ordered = []
    missing = []
    for entry in demo_traces:
        qid = str((entry.get("question") or {}).get("qid"))
        profile = demo_profiles.get(qid)
        if profile is None:
            missing.append(qid)
        ordered.append(profile)
    if missing:
        raise ValueError(
            f"demo_profiles missing {len(missing)} demo qids, e.g. {missing[:3]}")
    return ordered


@dataclass
class A01FullRepresentation:
    variant: str
    rank: int
    score_matrix: np.ndarray
    model_names: Sequence[str]
    anchor_profiles: Sequence[Dict]
    demo_profiles: Sequence[Dict]
    neighbor_k: int = 5
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.variant not in A01_FULL_VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}")
        names = list(self.model_names)
        if len(names) != int(np.asarray(self.score_matrix).shape[0]):
            raise ValueError("model_names must match score-matrix rows")
        if len(set(names)) != len(names):
            raise ValueError("duplicate model names in A01 representation")
        if len(self.demo_profiles) == 0:
            raise ValueError("A01 representation needs demo profiles")
        self.model_names = names
        self.n_anchors = int(np.asarray(self.score_matrix).shape[1])
        self.model_mean, self.operator, self.diagnostics = build_arm_operator(
            self.score_matrix, self.variant, self.rank)
        demo_w = np.zeros((len(self.demo_profiles), self.n_anchors),
                          dtype=np.float64)
        demo_anchor_indices: List[List[int]] = []
        demo_anchor_weights: List[List[float]] = []
        for i, profile in enumerate(self.demo_profiles):
            idx, weights, w = self._weights_for_profile(profile)
            demo_w[i] = w
            demo_anchor_indices.append(idx.tolist())
            demo_anchor_weights.append(weights.tolist())
        self.demo_w = demo_w
        self.demo_anchor_indices = demo_anchor_indices
        self.demo_anchor_weights = demo_anchor_weights
        self.demo_t = (self.operator @ demo_w.T).T
        self.demo_s = self.model_mean[None, :] + self.demo_t
        self.demo_index = {f"demo_train_{i}": i for i in range(len(demo_w))}

    def _weights_for_profile(self, profile: Dict[str, Any]
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        similarities = _anchor_similarities(profile, self.anchor_profiles)
        idx, weights = _topk_anchor_weights(
            similarities, neighbor_k=self.neighbor_k,
            temperature=self.temperature)
        return idx, weights, flatten_weight(idx, weights, self.n_anchors)

    def query_vectors(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        idx, weights, w = self._weights_for_profile(profile)
        t = self.operator @ w
        s = self.model_mean + t
        return {
            "anchor_indices": idx.tolist(),
            "anchor_weights": weights.tolist(),
            "w": w,
            "t": t,
            "s": s,
        }

    def build_demo_retriever(self, demos: Sequence[Demonstration],
                             semantic_vecs: np.ndarray) -> DemoRetriever:
        if len(demos) != len(self.demo_profiles):
            raise ValueError("demo list and precomputed demo vectors differ")
        copies: List[Demonstration] = []
        for i, demo in enumerate(demos):
            affinity = {
                name: float(self.demo_s[i, m])
                for m, name in enumerate(self.model_names)
            }
            copies.append(replace(demo, model_affinity=affinity))
        return DemoRetriever(
            demos=copies,
            demo_semantic_vecs=semantic_vecs,
            demo_svd_coords=self.demo_t,
            demo_quality_scores=None,
        )

    def route(self, profile: Dict[str, Any], model_configs: Sequence[Dict],
              model_weights: Dict[str, float],
              probe_model_names: Sequence[str]) -> Dict[str, Any]:
        """Model routing with s_q as capability and t_q for confidence imputation."""
        from src.online.m11_model_router import (
            _expand_confidences_for_all_models, route_single_backbone,
        )

        names = [cfg.get("name") for cfg in model_configs]
        if names != list(self.model_names):
            raise ValueError(
                "A01 representation model order differs from the active pool")
        q = self.query_vectors(profile)
        L = len(model_configs)
        placeholder = np.zeros((L, 0), dtype=np.float64)
        empty = np.zeros(0, dtype=np.float64)
        result = route_single_backbone(
            z_hat=empty,
            profile=profile,
            model_capability_vectors=placeholder,
            model_configs=list(model_configs),
            capability_scores=q["s"],
            confidence_capability_scores=q["t"],
            probe_model_names=list(probe_model_names),
            model_bias=None,
            **model_weights,
        )
        expanded = _expand_confidences_for_all_models(
            probe_confidences=list(profile.get("confidences", [])),
            model_capability_vectors=placeholder,
            z_hat=empty,
            probe_model_names=list(probe_model_names),
            model_configs=list(model_configs),
            capability_scores=q["t"],
        )
        costs = np.asarray([cfg.get("cost", 0.0) for cfg in model_configs],
                           dtype=np.float64)
        latencies = np.asarray([cfg.get("latency", 0.0) for cfg in model_configs],
                               dtype=np.float64)
        cost_norm = costs / costs.max() if costs.max() > 1.0 else costs
        latency_norm = (latencies / latencies.max()
                        if latencies.max() > 1.0 else latencies)
        terms = {}
        for i, name in enumerate(names):
            score = result["routing_scores"][name]
            terms[name] = {
                "capability_s": float(q["s"][i]),
                "confidence_expanded": float(expanded[i]),
                "eta_confidence": float(model_weights["eta"] * expanded[i]),
                "cost_penalty": float(-model_weights["lambda_"] * cost_norm[i]),
                "latency_penalty": float(-model_weights["mu"] * latency_norm[i]),
                "score": float(score),
            }
        return {
            "query": q,
            "result": result,
            "expanded_confidences": expanded,
            "model_terms": terms,
        }

    def demo_details(self, drids: Sequence[str], query_t: np.ndarray,
                     selected_model: str) -> List[Dict[str, Any]]:
        model_idx = self.model_names.index(selected_model)
        details = []
        for drid in drids:
            i = self.demo_index.get(drid)
            if i is None:
                details.append({"drid": drid, "available": False})
                continue
            details.append({
                "drid": drid,
                "available": True,
                "t": [float(v) for v in self.demo_t[i]],
                "s": [float(v) for v in self.demo_s[i]],
                "beta_cosine": _cosine(query_t, self.demo_t[i]),
                "kappa_proxy": float(self.demo_s[i, model_idx]),
                "anchor_indices": self.demo_anchor_indices[i],
                "anchor_weights": self.demo_anchor_weights[i],
            })
        return details

    def bank_arrays(self) -> Dict[str, np.ndarray]:
        return {
            "model_mean": np.asarray(self.model_mean, dtype=np.float64),
            "operator": np.asarray(self.operator, dtype=np.float64),
            "demo_w": self.demo_w,
            "demo_t": self.demo_t,
            "demo_s": self.demo_s,
        }

    def bank_meta(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        meta = {
            "representation_version": REPRESENTATION_VERSION,
            "variant": self.variant,
            "rank": int(self.rank),
            "model_names": list(self.model_names),
            "neighbor_k": int(self.neighbor_k),
            "temperature": float(self.temperature),
            "n_anchors": int(self.n_anchors),
            "n_demos": int(len(self.demo_profiles)),
            "diagnostics": self.diagnostics,
        }
        if extra:
            meta.update(extra)
        return meta


def sha256_file(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_bank(directory: str, representation: A01FullRepresentation,
               meta: Optional[Dict[str, Any]] = None) -> str:
    os.makedirs(directory, exist_ok=True)
    for name, array in representation.bank_arrays().items():
        np.save(os.path.join(directory, name + ".npy"), array)
    payload = representation.bank_meta(meta)
    path = os.path.join(directory, "meta.json")
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return path
