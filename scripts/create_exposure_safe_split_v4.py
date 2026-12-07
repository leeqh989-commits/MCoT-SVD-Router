"""Create a new formal split whose test set excludes known historical qids.

This is an offline, deterministic operation.  It does not reuse a previous
test split and never calls a model.  The resulting manifest deliberately uses
protocol ``formal_four_host_v4``; Phase-1 artifacts and calibration must be
rebuilt against this manifest before the formal gate can pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.offline.m1_dataloader import load_dataset

ROOT = Path(__file__).resolve().parents[1]


def digest(qids: list[str]) -> str:
    return hashlib.sha256("\n".join(qids).encode("utf-8")).hexdigest()


def order_key(seed: int, qid: str) -> str:
    return hashlib.sha256(f"formal_four_host_v4:{seed}:{qid}".encode("utf-8")).hexdigest()


def historical_qids() -> set[str]:
    seen: set[str] = set()
    for path in (ROOT / "outputs").glob("phase2*/experiment_results.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for result in data.values():
            for row in result.get("routing_logs", []):
                if row.get("qid"):
                    seen.add(str(row["qid"]))
    return seen


def make_split(dataset: str, dest: Path, seed: int, pool_size: int = 1000) -> dict:
    train, official_test = load_dataset(dataset)
    source = [q for q in (train + official_test if dataset == "mathvista" else official_test)
              if q.image_path and Path(q.image_path).is_file()]
    reservoir = sorted(source, key=lambda q: order_key(seed, q.qid))[:pool_size]
    exposed = historical_qids() if dataset == "mathvista" else set()
    clean = [q for q in reservoir if q.qid not in exposed]
    if len(clean) < 200:
        raise ValueError(f"{dataset}: only {len(clean)} exposure-safe questions available")
    clean = sorted(clean, key=lambda q: order_key(seed + 1, q.qid))
    test = clean[:200]
    remaining = [q for q in reservoir if q.qid not in {x.qid for x in test}]
    ordered = sorted(remaining, key=lambda q: order_key(seed + 2, q.qid))
    construction, calibration = ordered[:600], ordered[600:800]
    if len(construction) != 600 or len(calibration) != 200:
        raise ValueError("split could not produce 600/200/200")
    out = dest / dataset
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("construction", construction), ("calibration", calibration), ("test", test)):
        (out / f"{name}_questions.json").write_text(
            json.dumps([q.to_dict() for q in rows], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
    manifest = {
        "protocol_version": "formal_four_host_v4",
        "dataset": dataset,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "source_name": "image_complete_reservoir",
        "reservoir_count": len(reservoir),
        "construction_count": len(construction),
        "calibration_count": len(calibration),
        "test_count": len(test),
        "construction_qids": [q.qid for q in construction],
        "calibration_qids": [q.qid for q in calibration],
        "test_qids": [q.qid for q in test],
        "construction_qids_sha256": digest([q.qid for q in construction]),
        "calibration_qids_sha256": digest([q.qid for q in calibration]),
        "test_qids_sha256": digest([q.qid for q in test]),
        "historical_exposure_policy": "exclude_known_phase2_evaluated_qids_from_test; rebuild_phase1_required",
        "historical_exposed_qids_excluded": len(exposed & {q.qid for q in reservoir}),
    }
    (out / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="outputs/calibration/formal_four_host_v4")
    ap.add_argument("--seed", type=int, default=20261003)
    args = ap.parse_args()
    dest = ROOT / args.dest
    manifests = {d: make_split(d, dest, args.seed) for d in ("mathvista", "scienceqa")}
    (dest / "datasets_manifest.json").write_text(
        json.dumps({"protocol_version": "formal_four_host_v4", "datasets": manifests},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({d: {k: m[k] for k in ("construction_count", "calibration_count", "test_count", "historical_exposed_qids_excluded")}
                      for d, m in manifests.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
