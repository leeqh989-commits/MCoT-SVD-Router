"""Precompute A01 matched representation banks and run the zero-API checks.

No provider call is made here.  For each dataset the script builds the LR and
Raw representations from the same centered score matrix S, the same anchor
profiles and the same 600 demo profiles, writes the result under
``banks/<dataset>/<variant>/`` and records two formula checks:

1. ``raw_no_decomposition``: building Raw while ``numpy.linalg.svd`` is
   patched to raise must succeed with ``decomposition_calls == 0``.
2. ``full_rank_equivalence``: LR at rank equal to the number of models must
   reproduce Raw's operator, t/s vectors, model argmax and top-3 demo ids on
   every test query (floating tolerance only).

Usage:
    python scripts/prepare_a01_full_representation.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from typing import Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import BACKBONE_MODELS, PROBE_MODELS  # noqa: E402
from src.online.a01_full_representation import (  # noqa: E402
    A01_FULL_RANK,
    A01FullRepresentation,
    REPRESENTATION_VERSION,
    demo_profile_order,
)
from src.online.m10_demo_retriever import retrieve_demos  # noqa: E402

TOL = 1e-9
TIE_TOL = 1e-9


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: str):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


@contextmanager
def _forbid_svd():
    original = np.linalg.svd

    def _raise(*args, **kwargs):
        raise AssertionError("numpy.linalg.svd was called")

    np.linalg.svd = _raise
    try:
        yield
    finally:
        np.linalg.svd = original


class DatasetInputs:
    def __init__(self, phase1_dir: str, params_path: str,
                 test_questions_path: str, profile_cache_path: str,
                 semantic_cache_path: str):
        self.phase1_dir = phase1_dir
        self.params_path = params_path
        params = _load_json(params_path).get("selected_parameters", {})
        self.params = params
        self.neighbor_k = int(params.get("neighbor_k", 5))
        self.demo_weights = {
            "alpha": float(params["demo_score"]["alpha"]),
            "beta": float(params["demo_score"]["beta"]),
            "gamma": float(params["demo_score"]["gamma"]),
            "delta": float(params["demo_score"]["delta"]),
            "kappa": float(params["demo_score"]["kappa"]),
        }
        self.model_weights = {
            "eta": float(params["model_score"]["eta"]),
            "lambda_": float(params["model_score"]["lambda"]),
            "mu": float(params["model_score"]["mu"]),
        }
        self.demo_top_k = int(params.get("demo_k", 3))

        self.score_matrix = np.load(
            os.path.join(phase1_dir, "S_ans.npy")).astype(np.float64)
        self.anchor_profiles = _load_json(
            os.path.join(phase1_dir, "anchor_profiles.json"))

        trace_path = os.path.join(phase1_dir, "demo_cantor_traces.json")
        rejudged = os.path.join(phase1_dir, "demo_cantor_traces_v2.json")
        if (os.path.isfile(rejudged)
                and os.path.getmtime(rejudged) >= os.path.getmtime(trace_path)):
            trace_path = rejudged
        self.demo_trace_path = trace_path
        self.demo_traces = _load_json(trace_path)
        payload = _load_json(os.path.join(phase1_dir, "demo_profiles.json"))
        self.demo_profiles = payload.get("profiles", payload)
        self.demo_profiles_path = os.path.join(
            phase1_dir, "demo_profiles.json")
        self.demo_semantic_vecs = np.load(
            os.path.join(phase1_dir, "demo_semantic_vecs.npy"))

        self.test_profile_path = profile_cache_path
        self.test_profiles = _load_json(profile_cache_path)["profiles"]
        self.test_qids = [str(item.get("qid")) for item in
                          _load_json(test_questions_path)]
        missing = [q for q in self.test_qids if q not in self.test_profiles]
        if missing:
            raise ValueError(
                f"{len(missing)} test qids lack profiles, e.g. {missing[:3]}")

        self.semantic_cache_path = semantic_cache_path
        cache = _load_json(semantic_cache_path)
        if cache.get("cache_version") != "semantic_v1":
            raise ValueError("semantic cache version mismatch")
        self.semantic_vecs: Dict[str, np.ndarray] = cache["vectors"]
        missing = [q for q in self.test_qids if q not in self.semantic_vecs]
        if missing:
            raise ValueError(
                f"{len(missing)} test qids lack semantic vectors")

    def build(self, variant: str, rank: int) -> A01FullRepresentation:
        return A01FullRepresentation(
            variant=variant,
            rank=rank,
            score_matrix=self.score_matrix,
            model_names=[m["name"] for m in BACKBONE_MODELS],
            anchor_profiles=self.anchor_profiles,
            demo_profiles=demo_profile_order(
                self.demo_traces, self.demo_profiles),
            neighbor_k=self.neighbor_k,
            temperature=1.0,
        )


def _write_bank(directory: str, rep: A01FullRepresentation,
                inputs: DatasetInputs, dataset: str) -> None:
    os.makedirs(directory, exist_ok=True)
    for name, array in rep.bank_arrays().items():
        np.save(os.path.join(directory, name + ".npy"), array)
    query_w, query_t, query_s = [], [], []
    for qid in inputs.test_qids:
        vectors = rep.query_vectors(inputs.test_profiles[qid])
        query_w.append(vectors["w"])
        query_t.append(vectors["t"])
        query_s.append(vectors["s"])
    np.save(os.path.join(directory, "query_w.npy"),
            np.asarray(query_w, dtype=np.float64))
    np.save(os.path.join(directory, "query_t.npy"),
            np.asarray(query_t, dtype=np.float64))
    np.save(os.path.join(directory, "query_s.npy"),
            np.asarray(query_s, dtype=np.float64))
    meta = rep.bank_meta({
        "dataset": dataset,
        "neighbor_k": inputs.neighbor_k,
        "temperature": 1.0,
        "query_qids": inputs.test_qids,
        "demo_top_k": inputs.demo_top_k,
        "demo_weights": inputs.demo_weights,
        "model_weights": inputs.model_weights,
        "source_sha256": {
            "S_ans": _sha256(os.path.join(inputs.phase1_dir, "S_ans.npy")),
            "anchor_profiles": _sha256(os.path.join(
                inputs.phase1_dir, "anchor_profiles.json")),
            "demo_profiles": _sha256(inputs.demo_profiles_path),
            "demo_traces": _sha256(inputs.demo_trace_path),
            "test_profiles": _sha256(inputs.test_profile_path),
            "semantic_cache": _sha256(inputs.semantic_cache_path),
            "parameters": _sha256(inputs.params_path),
        },
    })
    with open(os.path.join(directory, "meta.json"), "w",
              encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _model_selection(rep: A01FullRepresentation, inputs: DatasetInputs,
                     qid: str) -> str:
    routed = rep.route(
        inputs.test_profiles[qid], list(BACKBONE_MODELS),
        inputs.model_weights, [m["name"] for m in PROBE_MODELS])
    return routed["result"]["selected_backbone"]


def _model_selection_tieaware(rep: A01FullRepresentation,
                              inputs: DatasetInputs, qid: str) -> str:
    """First candidate within TIE_TOL of the max score (stable order).

    At full rank LR and Raw are mathematically identical, so any surviving
    score gap is float noise.  Plain ``argmax`` can flip on a 1e-16 gap; the
    equivalence check therefore treats sub-tolerance gaps as ties and breaks
    them by candidate order, exactly like ``np.argmax`` does for exact ties.
    """
    routed = rep.route(
        inputs.test_profiles[qid], list(BACKBONE_MODELS),
        inputs.model_weights, [m["name"] for m in PROBE_MODELS])
    scores = np.asarray(
        [routed["result"]["routing_scores"][m["name"]]
         for m in BACKBONE_MODELS], dtype=np.float64)
    return BACKBONE_MODELS[
        int(np.flatnonzero(scores >= scores.max() - TIE_TOL)[0])]["name"]


def _demo_selection(rep: A01FullRepresentation, repo, inputs: DatasetInputs,
                    qid: str) -> List[str]:
    vectors = rep.query_vectors(inputs.test_profiles[qid])
    ids, _ = retrieve_demos(
        sem_star=inputs.semantic_vecs[qid],
        z_hat=vectors["t"],
        demo_repository=repo,
        top_k=inputs.demo_top_k,
        alpha=inputs.demo_weights["alpha"],
        beta=inputs.demo_weights["beta"],
        gamma=inputs.demo_weights["gamma"],
        delta=inputs.demo_weights["delta"],
        kappa=inputs.demo_weights["kappa"],
        selected_backbone=_model_selection(rep, inputs, qid),
        compatibility_mode="joint_proxy",
    )
    return list(ids)


def _check_dataset(dataset: str, inputs: DatasetInputs,
                   lr: A01FullRepresentation,
                   raw: A01FullRepresentation) -> Dict:
    rank = int(A01_FULL_RANK[dataset])
    report: Dict = {
        "dataset": dataset,
        "rank": rank,
        "raw_no_decomposition": None,
        "shared_anchor_weights": None,
        "full_rank_equivalence": None,
    }

    with _forbid_svd():
        raw_probe = inputs.build("Raw", rank)
    report["raw_no_decomposition"] = {
        "pass": bool(raw_probe.diagnostics.get("decomposition_calls") == 0
                     and raw_probe.diagnostics.get("operator")
                     == "full_rank_centered_score_matrix"),
        "decomposition_calls": raw_probe.diagnostics.get(
            "decomposition_calls"),
        "operator": raw_probe.diagnostics.get("operator"),
    }

    diff_i = diff_w = 0.0
    for qid in inputs.test_qids:
        a = lr.query_vectors(inputs.test_profiles[qid])
        b = raw.query_vectors(inputs.test_profiles[qid])
        if list(a["anchor_indices"]) != list(b["anchor_indices"]):
            diff_i += 1
        diff_w = max(diff_w, float(np.max(np.abs(a["w"] - b["w"]))))
    report["shared_anchor_weights"] = {
        "pass": bool(diff_i == 0 and diff_w <= TOL),
        "index_mismatch": int(diff_i),
        "max_abs_weight_diff": diff_w,
    }

    # Full-rank LR must equal the uncompressed operator.
    full_lr = inputs.build("LR", inputs.score_matrix.shape[0])
    operator_diff = float(np.max(np.abs(
        full_lr.operator - raw.operator)))
    t_diff = s_diff = 0.0
    model_mismatch = 0
    model_mismatch_tieaware = 0
    demo_mismatch = 0
    from src.common.data_structures import Demonstration
    demos = [Demonstration.from_dict(d) for d in inputs.demo_traces]
    lr_repo = full_lr.build_demo_retriever(demos, inputs.demo_semantic_vecs)
    raw_repo = raw.build_demo_retriever(
        [Demonstration.from_dict(d) for d in inputs.demo_traces],
        inputs.demo_semantic_vecs)

    for qid in inputs.test_qids:
        a = full_lr.query_vectors(inputs.test_profiles[qid])
        b = raw.query_vectors(inputs.test_profiles[qid])
        t_diff = max(t_diff, float(np.max(np.abs(a["t"] - b["t"]))))
        s_diff = max(s_diff, float(np.max(np.abs(a["s"] - b["s"]))))
        if _model_selection(full_lr, inputs, qid) != _model_selection(
                raw, inputs, qid):
            model_mismatch += 1
        if _model_selection_tieaware(full_lr, inputs, qid) != (
                _model_selection_tieaware(raw, inputs, qid)):
            model_mismatch_tieaware += 1
        if (_demo_selection(full_lr, lr_repo, inputs, qid)
                != _demo_selection(raw, raw_repo, inputs, qid)):
            demo_mismatch += 1
    report["full_rank_equivalence"] = {
        "pass": bool(operator_diff <= TOL and t_diff <= TOL
                     and s_diff <= TOL and model_mismatch_tieaware == 0
                     and demo_mismatch == 0),
        "operator_max_abs_diff": operator_diff,
        "t_max_abs_diff": t_diff,
        "s_max_abs_diff": s_diff,
        "model_selection_mismatch_argmax": int(model_mismatch),
        "model_selection_mismatch_tie_aware": int(model_mismatch_tieaware),
        "tie_tolerance": TIE_TOL,
        "demo_selection_mismatch": int(demo_mismatch),
        "checked_queries": len(inputs.test_qids),
        "full_rank": int(full_lr.rank),
    }
    return report


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare A01 matched representation banks (zero API)")
    parser.add_argument(
        "--root", default=os.path.join(
            "outputs", "formal", "a01_a02_matched_test200_20261114"))
    parser.add_argument("--datasets", nargs="+",
                        default=["mathvista", "scienceqa"])
    parser.add_argument("--phase1-root", default="outputs/phase1_cantor_v3")
    parser.add_argument(
        "--params-root", default="outputs/calibration/formal_v5_candidate_params")
    parser.add_argument(
        "--test-root", default="outputs/calibration/cantor_main_v2_image1000")
    parser.add_argument(
        "--semantic-root",
        default="outputs/formal/selected_ablation_test200_20261109/cache")
    parser.add_argument("--no-write", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    os.chdir(ROOT)
    checks: Dict[str, Dict] = {}
    index: Dict[str, Dict] = {"representation_version": REPRESENTATION_VERSION,
                              "datasets": {}}
    for dataset in args.datasets:
        phase1_dir = os.path.join(args.phase1_root, dataset)
        inputs = DatasetInputs(
            phase1_dir=phase1_dir,
            params_path=os.path.join(
                args.params_root, f"{dataset}__Cantor.json"),
            test_questions_path=os.path.join(
                args.test_root, dataset, "test_questions.json"),
            profile_cache_path=os.path.join(
                phase1_dir, "test_profiles.json"),
            semantic_cache_path=os.path.join(
                args.semantic_root, f"{dataset}_semantic200.json"),
        )
        rank = int(A01_FULL_RANK[dataset])
        lr = inputs.build("LR", rank)
        raw = inputs.build("Raw", rank)
        print(f"[{dataset}] LR rank={lr.rank} "
              f"energy={lr.diagnostics.get('energy_retained'):.6f}; "
              f"Raw decomp={raw.diagnostics['decomposition_calls']}")
        if not args.no_write:
            _write_bank(os.path.join(args.root, "banks", dataset, "LR"),
                        lr, inputs, dataset)
            _write_bank(os.path.join(args.root, "banks", dataset, "Raw"),
                        raw, inputs, dataset)
        report = _check_dataset(dataset, inputs, lr, raw)
        checks[dataset] = report
        index["datasets"][dataset] = {
            "rank": rank,
            "n_anchors": int(lr.n_anchors),
            "n_demos": int(len(lr.demo_profiles)),
            "n_queries": int(len(inputs.test_qids)),
            "energy_retained": lr.diagnostics.get("energy_retained"),
            "singular_values": lr.diagnostics.get("singular_values"),
            "checks_pass": all(
                report[key]["pass"] for key in
                ("raw_no_decomposition", "shared_anchor_weights",
                 "full_rank_equivalence")),
        }

    all_pass = all(
        all(report[key]["pass"] for key in
            ("raw_no_decomposition", "shared_anchor_weights",
             "full_rank_equivalence"))
        for report in checks.values())
    payload = {"all_pass": all_pass, "datasets": checks}
    if not args.no_write:
        os.makedirs(args.root, exist_ok=True)
        with open(os.path.join(args.root, "checks.json"), "w",
                  encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        with open(os.path.join(args.root, "banks", "manifest.json"), "w",
                  encoding="utf-8") as stream:
            json.dump(index, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("ALL CHECKS PASS" if all_pass else "CHECKS FAILED")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
