"""Freeze the formal v5 (fix) candidate parameters.

Same frozen values as formal v4; the only additions are:
  * route_score_mode="corrected" recorded explicitly (the run default),
  * demo_render_mode="answer_text" for DirectQA (de-labelled demo rendering).

No API calls, no test-split tuning.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FIXED_BACKBONE  # noqa: E402

MODEL_POOL_SIZE = 6
DATASETS = ("mathvista", "scienceqa")
HOSTS = ("Cantor", "DirectQA")

SELECTED_PARAMETERS = {
    "demo_score": {"alpha": 0.4, "beta": 0.4, "gamma": 0.05, "delta": 0.05, "kappa": 0.1},
    "model_score": {"eta": 0.5, "lambda": 0.05, "mu": 0.05},
    "fixed_backbone": FIXED_BACKBONE,
    "demo_k": 3,
    "neighbor_k": 5,
    "host_max_tokens": 2048,
    "sc_paths": 3,
    "sc_temperature": 0.7,
    "route_score_mode": "corrected",
}

OUT_DIR = ROOT / "outputs/calibration/formal_v5_candidate_params"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for dataset in DATASETS:
        for host in HOSTS:
            parameters = dict(SELECTED_PARAMETERS)
            if host == "DirectQA":
                parameters["demo_render_mode"] = "answer_text"
            payload = {
                "dataset": dataset,
                "host": host,
                "model_pool_size": MODEL_POOL_SIZE,
                "selected_parameters": parameters,
            }
            path = OUT_DIR / f"{dataset}__{host}.json"
            path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            written.append((path, digest))
    for path, digest in written:
        print(f"{digest}  {path.relative_to(ROOT)}")
    print(f"\nFIXED_BACKBONE={FIXED_BACKBONE}  written={len(written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
