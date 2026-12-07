"""Checkpointed, one-question-at-a-time Phase-1 M7 builder.

This is intentionally separate from the historical batch builder: every
completed construction question is flushed to a checkpoint JSON immediately,
so a provider timeout or process interruption never discards earlier traces.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mathvista", "scienceqa"], required=True)
    ap.add_argument("--construction-file", required=True)
    ap.add_argument("--phase1-dir", required=True)
    ap.add_argument("--model-pool-size", type=int, choices=[3, 6], required=True)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    os.environ["MCOT_PHASE1_DIR"] = args.phase1_dir
    from src.config import (BACKBONE_MODELS, DEMO_COORD_SOURCE, DEMO_COORD_STRICT,
                            SVD_MAPPER_NEIGHBOR_K, DEMO_BUILD_BACKBONE)
    from src.common.data_structures import Question, Demonstration
    from src.utils.io_helper import IOHelper
    from src.offline.m2_multimodal_encoder import MultimodalEncoder
    from src.offline.m7_demo_repository import _build_demonstration
    from src.online.cantor_engine import CantorEngine

    phase = Path(args.phase1_dir)
    products = {k: phase / Path(v).name for k, v in __import__("src.config", fromlist=["PHASE1_PRODUCTS"]).PHASE1_PRODUCTS.items()}
    questions = [Question.from_dict(x) for x in json.loads(Path(args.construction_file).read_text(encoding="utf-8"))]
    profiles = IOHelper.load_json(str(products["demo_profiles"])).get("profiles", {})
    anchor_profiles = IOHelper.load_json(str(products["anchor_profiles"]))
    anchor_emb = IOHelper.load_array(str(products["anchor_embeddings"]))
    Z = IOHelper.load_array(str(products["svd_Z"]))
    P = IOHelper.load_array(str(products["svd_P"]))
    model_names = [m["name"] for m in BACKBONE_MODELS[:args.model_pool_size]]

    encoder = MultimodalEncoder()
    sem = encoder.encode(questions)
    checkpoint = phase / "demo_cantor_traces.checkpoint.json"
    rows = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.is_file() else []
    done = {r["question"]["qid"] for r in rows}
    failed = set()
    for r in rows:
        if r.get("metadata", {}).get("m7_error"):
            failed.add(r["question"]["qid"])
    if args.retry_failed:
        rows = [r for r in rows if not r.get("metadata", {}).get("m7_error")]
        done = {r["question"]["qid"] for r in rows}

    print(f"M7 checkpointed: {args.dataset}, total={len(questions)}, done={len(done)}, remaining={len(questions)-len(done)}, workers={args.workers}")
    pending = [(i, q) for i, q in enumerate(questions) if q.qid not in done]
    def one(item):
        i, q = item
        engine = CantorEngine()
        t0 = time.time()
        sem_r = sem[i]
        sims = np.asarray(anchor_emb, dtype=np.float64)
        sims = sims / (np.linalg.norm(sims, axis=1, keepdims=True) + 1e-12)
        nearest = int(np.argmax(sims @ (sem_r / (np.linalg.norm(sem_r) + 1e-12))))
        try:
            z_r = __import__("src.online.m9_svd_mapper", fromlist=["estimate_svd_coordinate"]).estimate_svd_coordinate(
                new_profile=profiles[q.qid], anchor_profiles=anchor_profiles,
                anchor_svd_coords=Z, neighbor_k=SVD_MAPPER_NEIGHBOR_K)
            trace = engine.run(q, DEMO_BUILD_BACKBONE, selected_demos=[], expert_prior=None)
            coord_buf = np.zeros((len(questions), Z.shape[1]), dtype=np.float64)
            coord_buf[i] = z_r
            demo = _build_demonstration(i, q, trace, sem, coord_buf, anchor_emb,
                                        trace is not None, P, model_names)
        except Exception as exc:
            # Preserve a retryable row; do not silently mark it as a valid demo.
            coord_buf = np.zeros((len(questions), Z.shape[1]), dtype=np.float64)
            coord_buf[i] = Z[nearest]
            demo = _build_demonstration(i, q, None, sem, coord_buf, anchor_emb,
                                        False, P, model_names)
            demo.metadata["m7_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        row = demo.to_dict()
        return i, row, time.time() - t0

    if args.workers <= 1:
        results = (one(item) for item in pending)
    else:
        pool = cf.ThreadPoolExecutor(max_workers=args.workers)
        results = pool.map(one, pending)
    try:
        for i, row, elapsed in results:
            rows.append(row)
            checkpoint.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            print(f"[{len(rows)}/{len(questions)}] {row['question']['qid']} elapsed={elapsed:.1f}s error={row.get('metadata',{}).get('m7_error')}", flush=True)
    finally:
        if args.workers > 1:
            pool.shutdown(wait=True)

    # Completion order is arbitrary under workers; formal arrays must follow
    # construction question order exactly.
    order = {q.qid: i for i, q in enumerate(questions)}
    rows.sort(key=lambda r: order[r["question"]["qid"]])

    if len(rows) != len(questions):
        raise RuntimeError("checkpoint row count mismatch")
    # Final arrays are written only after all rows exist.
    # Demonstration.to_dict() intentionally omits vector payloads; the
    # repository stores them in separate .npy products.  Recompute coordinates
    # from the frozen construction profiles and preserve the encoder's
    # construction order for semantic vectors.
    from src.online.m9_svd_mapper import estimate_svd_coordinate
    coords = np.asarray([
        estimate_svd_coordinate(
            new_profile=profiles[q.qid], anchor_profiles=anchor_profiles,
            anchor_svd_coords=Z, neighbor_k=SVD_MAPPER_NEIGHBOR_K,
        ) for q in questions
    ], dtype=np.float32)
    sems = np.asarray(sem, dtype=np.float32)
    np.save(products["demo_svd_coords"], coords)
    np.save(products["demo_semantic_vecs"], sems)
    products["demo_cantor_traces"].write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"M7 complete: rows={len(rows)}, errors={sum(bool(r.get('metadata',{}).get('m7_error')) for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
