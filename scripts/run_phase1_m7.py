"""Build the construction demo repository after M1-M6 and M8 profiles exist.

This is the second half of the v2 Phase-1 pipeline. It performs the expensive
Cantor trace generation once, using the construction questions only, and
writes the final demo coordinates and proxy model affinity into the selected
Phase-1 directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mathvista", "scienceqa"], required=True)
    ap.add_argument("--construction-file", required=True)
    ap.add_argument("--phase1-dir", required=True)
    ap.add_argument("--model-pool-size", type=int, choices=[3, 6], required=True)
    args = ap.parse_args()

    os.environ["MCOT_PHASE1_DIR"] = args.phase1_dir
    from src.config import (
        BACKBONE_MODELS,
        DEMO_COORD_SOURCE,
        DEMO_COORD_STRICT,
        DEMO_BUILD_BACKBONE,
        SVD_MAPPER_NEIGHBOR_K,
    )
    from src.common.data_structures import Question
    from src.utils.io_helper import IOHelper
    from src.offline.m2_multimodal_encoder import MultimodalEncoder
    from src.offline.m7_demo_repository import build_demo_repository
    from src.online.cantor_engine import CantorEngine

    if args.model_pool_size not in {3, 6}:
        raise ValueError("model-pool-size must be 3 or 6")
    products = {
        name: os.path.join(args.phase1_dir, os.path.basename(path))
        for name, path in __import__("src.config", fromlist=["PHASE1_PRODUCTS"]).PHASE1_PRODUCTS.items()
    }
    with open(args.construction_file, encoding="utf-8") as stream:
        train_q = [Question.from_dict(item) for item in json.load(stream)]
    profiles_path = products["demo_profiles"]
    if not os.path.isfile(profiles_path):
        raise FileNotFoundError(
            f"Missing construction demo profiles: {profiles_path}. "
            "Run collect_demo_profiles.py --questions-file first."
        )
    demo_profiles = IOHelper.load_json(profiles_path).get("profiles", {})
    anchor_profiles = IOHelper.load_json(products["anchor_profiles"])
    anchor_emb = IOHelper.load_array(products["anchor_embeddings"])
    Z = IOHelper.load_array(products["svd_Z"])
    P = IOHelper.load_array(products["svd_P"])
    model_list = BACKBONE_MODELS[:args.model_pool_size]
    encoder = MultimodalEncoder()

    print(f"M7 dataset={args.dataset} construction={len(train_q)} pool={args.model_pool_size}")
    t0 = time.time()
    retriever = build_demo_repository(
        train_questions=train_q,
        anchor_embeddings=anchor_emb,
        anchor_svd_coords=Z,
        encoder=encoder,
        cantor_engine=CantorEngine(),
        coord_source=DEMO_COORD_SOURCE,
        demo_profiles=demo_profiles,
        anchor_profiles=anchor_profiles,
        neighbor_k=SVD_MAPPER_NEIGHBOR_K,
        strict=DEMO_COORD_STRICT,
        model_capability_vectors=P,
        model_names=[m["name"] for m in model_list],
    )
    IOHelper.save_array(retriever.get_svd_coords(), products["demo_svd_coords"])
    IOHelper.save_array(retriever.get_semantic_vecs(), products["demo_semantic_vecs"])
    IOHelper.save_json([d.to_dict() for d in retriever.demos], products["demo_cantor_traces"])
    print(f"M7 complete: {len(retriever)} demos, elapsed={(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
