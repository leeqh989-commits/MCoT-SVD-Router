"""Paired statistics for the formal v5 (fix) four-cell run. Zero API."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/formal/formal_v5_fix_20261023"
ARMS = ["Base", "R", "S", "J"]
PAIRS = [("S", "Base"), ("J", "Base"), ("R", "Base"), ("J", "R"), ("J", "S")]
RNG = random.Random(20261023)
N_BOOT = 20000


def load_verdicts(path: Path) -> dict[str, bool]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            st = rec.get("status")
            out[rec["qid"]] = bool(rec.get("is_correct")) if st == "ok" else None
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def bootstrap_ci(a: list[int], b: list[int]):
    n = len(a)
    diffs = []
    for _ in range(N_BOOT):
        idx = [RNG.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.05 * N_BOOT)], diffs[int(0.95 * N_BOOT) - 1]


def main() -> int:
    for ds in ("mathvista", "scienceqa"):
        for host in ("Cantor", "DirectQA"):
            d = BASE / ds / host / "rep01"
            verdicts = {arm: load_verdicts(d / "judge_verdicts" / f"{arm}.jsonl")
                        for arm in ARMS}
            common = set(verdicts["Base"])
            for arm in ARMS:
                common &= set(verdicts[arm])
            qids = sorted(common)
            empty = {}
            backbones = {}
            demos = {}
            run_id = None
            for arm in ARMS:
                preds = d / "stream"
                run_dirs = list(preds.iterdir())
                run_id = run_dirs[0].name
                empty[arm] = 0
                with (run_dirs[0] / arm / "predictions.jsonl").open(encoding="utf-8") as fh:
                    for line in fh:
                        rec = json.loads(line)
                        if not str(rec.get("prediction") or "").strip():
                            empty[arm] += 1
                backbones[arm] = {}
                demos[arm] = {"zero": 0, "nonzero": 0}
                with (run_dirs[0] / arm / "routing_logs.jsonl").open(encoding="utf-8") as fh:
                    for line in fh:
                        rec = json.loads(line)
                        m = rec.get("backbone")
                        if m:
                            backbones[arm][m] = backbones[arm].get(m, 0) + 1
                        nd = rec.get("num_demos")
                        if nd is not None:
                            demos[arm]["zero" if nd == 0 else "nonzero"] += 1
            print(f"\n=== {ds} / {host}  (run {run_id}, n={len(qids)}) ===")
            for arm in ARMS:
                corr = sum(1 for q in qids if verdicts[arm][q])
                acc = corr / len(qids)
                bb = ",".join(f"{k}:{v}" for k, v in
                              sorted(backbones[arm].items(), key=lambda x: -x[1]))
                print(f"  {arm:4s} Acc={acc:.4f} ({corr}/{len(qids)}) "
                      f"empty={empty[arm]} demos0={demos[arm]['zero']} "
                      f"demos>0={demos[arm]['nonzero']}  backbone[{bb}]")
            for x, y in PAIRS:
                a = [1 if verdicts[x][q] else 0 for q in qids]
                b = [1 if verdicts[y][q] else 0 for q in qids]
                dlt = sum(a) - sum(b)
                g = sum(1 for i in range(len(qids)) if a[i] == 1 and b[i] == 0)
                l = sum(1 for i in range(len(qids)) if a[i] == 0 and b[i] == 1)
                maxdiff = max(a)  # placeholder for clarity
                p = mcnemar_exact(g, l)
                lo, hi = bootstrap_ci(a, b)
                print(f"    {x} - {y}: delta={dlt:+d} ({dlt/len(qids):+.4f}) "
                      f"gain={g} loss={l} McNemar p={p:.4g} "
                      f"90%CI=[{lo:+.4f}, {hi:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
