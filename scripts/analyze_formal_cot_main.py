"""Paired statistics and health counters for the formal CoT main run (test200).

Zero API.  Cells: {mathvista, scienceqa} x {ordinary_CoT, CoT_SC},
arms Base/R/S/J, rep01.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/formal/formal_cot_main_v1_20261026"
HOSTS = ("ordinary_CoT", "CoT_SC")
DATASETS = ("mathvista", "scienceqa")
ARMS = ["Base", "R", "S", "J"]
PAIRS = [("S", "Base"), ("J", "Base"), ("R", "Base"), ("J", "R"), ("J", "S")]
RNG = random.Random(20261026)
N_BOOT = 20000


def load_verdicts(path: Path) -> dict[str, bool | None]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[rec["qid"]] = (bool(rec["is_correct"])
                               if rec.get("status") == "ok" else None)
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


def paired_line(x: str, y: str, vx, vy, qids: list[str]) -> None:
    a = [1 if vx[q] else 0 for q in qids]
    b = [1 if vy[q] else 0 for q in qids]
    dlt = sum(a) - sum(b)
    gain = sum(1 for i in range(len(qids)) if a[i] == 1 and b[i] == 0)
    loss = sum(1 for i in range(len(qids)) if a[i] == 0 and b[i] == 1)
    p = mcnemar_exact(gain, loss)
    lo, hi = bootstrap_ci(a, b)
    print(f"    {x} - {y}: delta={dlt:+d} ({dlt/len(qids):+.4f}) "
          f"gain={gain} loss={loss} McNemar p={p:.4g} "
          f"90%CI=[{lo:+.4f}, {hi:+.4f}]")


def health(art: Path) -> dict:
    empty = trunc = parse_fail = emergency = 0
    backbones = Counter()
    demo_counts = Counter()
    selected = Counter()
    vote_agree = []
    with (art / "predictions.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if not str(rec.get("prediction") or "").strip():
                empty += 1
    with (art / "cantor_traces.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            trunc += int(bool(rec.get("truncated")))
            parse_fail += int(rec.get("parse_status") != "ok")
            emergency += int(bool(rec.get("emergency_attempt")))
            backbones[rec.get("backbone")] += 1
            demo_ids = rec.get("selected_demo_ids") or []
            demo_counts[len(demo_ids)] += 1
            for demo_id in demo_ids:
                selected[demo_id] += 1
            if rec.get("vote_agreement") is not None:
                vote_agree.append(float(rec["vote_agreement"]))
    return {
        "empty": empty, "trunc": trunc, "parse_fail": parse_fail,
        "emergency": emergency,
        "backbones": backbones.most_common(),
        "demo_counts": dict(demo_counts),
        "top_demos": selected.most_common(6),
        "vote_agree": (sum(vote_agree) / len(vote_agree)
                       if vote_agree else None),
    }


def main() -> int:
    for ds in DATASETS:
        for host in HOSTS:
            d = BASE / ds / host / "rep01"
            run_id = next((d / "stream").iterdir()).name
            verdicts = {arm: load_verdicts(d / "judge_verdicts" / f"{arm}.jsonl")
                        for arm in ARMS}
            qids = sorted(set.intersection(*(set(v) for v in verdicts.values())))
            metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))

            print(f"\n=== {ds} / {host}  (run {run_id}, n={len(qids)}) ===")
            for arm in ARMS:
                corr = sum(1 for q in qids if verdicts[arm][q])
                h = health(d / "stream" / run_id / arm)
                bb = ",".join(f"{k}:{v}" for k, v in h["backbones"])
                agree = (None if h["vote_agree"] is None
                         else round(h["vote_agree"], 3))
                m = metrics.get(arm, {})
                print(f"  {arm:4s} Acc={corr/len(qids):.4f} ({corr}/{len(qids)}) "
                      f"empty={h['empty']} trunc={h['trunc']} "
                      f"parse_fail={h['parse_fail']} emergency={h['emergency']} "
                      f"demos={h['demo_counts']} agree={agree}")
                print(f"       cost/q={m.get('AverageOnlineCostUnits', 0):.3f} "
                      f"tokens/q={m.get('TotalTokensPerQ', 0):.0f} "
                      f"p95={m.get('P95LatencySeconds', 0):.1f}s "
                      f"backbone[{bb}]")
                if arm in ("S", "J"):
                    print(f"       top_demos={h['top_demos']}")
            for x, y in PAIRS:
                paired_line(x, y, verdicts[x], verdicts[y], qids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
