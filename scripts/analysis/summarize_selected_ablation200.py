"""Summarise the selected formal-200 ablation (plan 20261109).

Reads the reused formal_v5_fix_20261023 Base/R/S/J and the new runs under
outputs/formal/selected_ablation_test200_20261109, then writes the tables,
paired bootstrap CIs, resource split, per-question CSV and plot data.

Offline only: no model or judge calls.  Missing arms/verdicts are reported,
never imputed as wrong.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NEW = ROOT / "outputs/formal/selected_ablation_test200_20261109"
FORMAL = ROOT / "outputs/formal/formal_v5_fix_20261023"
TEST = ROOT / "outputs/calibration/cantor_main_v2_image1000"
P1 = ROOT / "outputs/phase1_cantor_v3"
A03 = ROOT / "outputs/pilot/a03_random_20261109/phase1"
DATASETS = ("mathvista", "scienceqa")
RANK = {"mathvista": 4, "scienceqa": 3}
SEED = 20261109
N_BOOT = 20000
ARM_LABEL = {
    "J": "J",
    "A01_FullJ_fixedDemo": "A01_matchedLR",
    "A01_Raw_fixedDemo": "A01_Raw",
    "A03_Random": "A03_Random",
    "A04_kappa0": "A04_kappa0",
    "R": "R",
    "S": "S",
    "A10_noprobe": "A10_NoProbe",
    "Base": "Base",
}
MAIN_ARMS = ["J", "A01_FullJ_fixedDemo", "A01_Raw_fixedDemo", "A03_Random",
             "A04_kappa0", "R", "S", "A10_noprobe", "Base"]
REF = {
    "A01_FullJ_fixedDemo": "J",
    "A01_Raw_fixedDemo": "A01_FullJ_fixedDemo",
    "A03_Random": "J",
    "A04_kappa0": "J",
    "R": "J",
    "S": "J",
    "A10_noprobe": "J",
}
PROBE_ARMS = {"J", "A01_FullJ_fixedDemo", "A01_Raw_fixedDemo", "A03_Random",
              "A04_kappa0", "R", "S"}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def cell_for(ds: str, arm: str) -> Path:
    if arm in {"Base", "R", "S", "J"}:
        return FORMAL / ds / "Cantor" / "rep01"
    if arm == "A03_Random":
        return NEW / ds / "Cantor" / "random_anchor" / "rep01"
    return NEW / ds / "Cantor" / "original_space" / "rep01"


def raw_arm(arm: str) -> str:
    return "J" if arm == "A03_Random" else arm


def load_arm(cell: Path, arm_name: str):
    path = cell / "experiment_results.json"
    if not path.is_file():
        return None
    data = load_json(path)
    block = data.get(raw_arm(arm_name)) or {}
    if not block.get("routing_logs"):
        return None
    logs = {str(r["qid"]): r for r in block["routing_logs"]}
    traces = {str(t["qid"]): t for t in block.get("cantor_traces") or []}
    idx = {str(r["qid"]): i for i, r in enumerate(block["routing_logs"])}
    preds = block.get("predictions") or []
    gts = block.get("ground_truths") or []
    pred = {q: (preds[i] if i < len(preds) else None) for q, i in idx.items()}
    gt = {q: (gts[i] if i < len(gts) else None) for q, i in idx.items()}
    verdict = {}
    vp = cell / "judge_verdicts" / f"{raw_arm(arm_name)}.jsonl"
    if vp.is_file():
        for line in vp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    verdict[str(rec["qid"])] = bool(rec["is_correct"])
    metrics = {}
    mp = cell / "metrics.json"
    if mp.is_file():
        metrics = (load_json(mp).get(raw_arm(arm_name)) or {})
    return {"logs": logs, "traces": traces, "pred": pred, "gt": gt,
            "verdict": verdict, "metrics": metrics, "dir": cell}


def profile_probe(profile: dict) -> dict:
    return {
        "probe_calls": len(profile.get("probe_model_names") or []),
        "probe_tokens": float(sum(profile.get("probe_tokens_by_model") or [])),
        "probe_latency": float(sum(profile.get("probe_latency_by_model") or [])),
        "probe_cost": float(profile.get("probe_cost_units") or 0.0),
    }


def arm_resources(arm, arm_name: str, qid: str, profiles: dict) -> dict:
    log = arm["logs"].get(qid) or {}
    trace = arm["traces"].get(qid) or {}
    if arm_name == "Base":
        probe = {"probe_calls": 0, "probe_tokens": 0.0,
                 "probe_latency": 0.0, "probe_cost": 0.0}
    elif arm_name == "A10_noprobe":
        probe = {"probe_calls": 0, "probe_tokens": 0.0,
                 "probe_latency": 0.0, "probe_cost": 0.0}
    elif arm_name == "S" and not (log.get("probe_tokens") or 0):
        probe = profile_probe(profiles.get(qid) or {})
    else:
        probe_tokens = float(log.get("probe_tokens") or 0.0)
        probe = {
            "probe_calls": (len((log.get("profile") or {}).get("probe_model_names") or [])
                            if probe_tokens > 0 else 0),
            "probe_tokens": probe_tokens,
            "probe_latency": float(log.get("probe_latency") or 0.0),
            "probe_cost": float(log.get("probe_cost_units") or 0.0),
        }
    stage_calls = trace.get("stage_calls") or {}
    stage_tokens = trace.get("stage_tokens") or {}
    stage_cost = trace.get("stage_cost") or {}
    stage_errors = trace.get("stage_errors") or {}
    return {
        **probe,
        "host_calls": int(sum(stage_calls.values())),
        "host_tokens": float(trace.get("total_tokens") or 0.0),
        "host_cost": float(trace.get("total_cost") or 0.0),
        "host_latency": float(trace.get("total_latency") or 0.0),
        "decision_calls": int(stage_calls.get("decision", 0)),
        "expert_calls": int(stage_calls.get("expert", 0)),
        "synthesis_calls": int(stage_calls.get("synthesis", 0)),
        "decision_tokens": float(stage_tokens.get("decision", 0)),
        "expert_tokens": float(stage_tokens.get("expert", 0)),
        "synthesis_tokens": float(stage_tokens.get("synthesis", 0)),
        "decision_cost": float(stage_cost.get("decision", 0)),
        "expert_cost": float(stage_cost.get("expert", 0)),
        "synthesis_cost": float(stage_cost.get("synthesis", 0)),
        "retry_count": int(trace.get("retry_count") or 0),
        "stage_errors": int(sum(int(v) for v in stage_errors.values()
                                if isinstance(v, (int, float)))),
        "num_demos": int(trace.get("num_demos") or log.get("num_demos") or 0),
        "decision_demo_count": int(trace.get("decision_demo_count") or 0),
        "expert_demo_hits": int(trace.get("expert_demo_hits") or 0),
        "synthesis_demo_count": int(trace.get("synthesis_demo_count") or 0),
    }


def pair_stats(ds: str, exp_name: str, ref_name: str, arms: dict,
               profiles: dict, qids: list[str]) -> dict:
    exp = arms.get(exp_name)
    ref = arms.get(ref_name)
    out = {"dataset": ds, "experiment": ARM_LABEL.get(exp_name, exp_name),
           "reference": ARM_LABEL.get(ref_name, ref_name),
           "n_all": len(qids), "n_judge": 0, "n_pair": 0, "correct": 0,
           "acc": None, "ref_correct": 0, "ref_acc": None, "delta": None,
           "ci_lo": None, "ci_hi": None, "w_to_c": None, "c_to_w": None,
           "both_correct": None, "both_wrong": None,
           "model_change": None, "demo_set_change": None, "order_change": None,
           "answer_change": None, "p_exact": None}
    if exp is None:
        return out
    judged = [q for q in qids if q in exp["verdict"]]
    out["n_judge"] = len(judged)
    out["correct"] = sum(exp["verdict"][q] for q in judged)
    out["acc"] = 100.0 * out["correct"] / len(qids) if qids else None
    if ref is None:
        return out
    paired = [q for q in judged if q in ref["verdict"]]
    out["n_pair"] = len(paired)
    y_exp = np.asarray([1.0 if exp["verdict"][q] else 0.0 for q in paired])
    y_ref = np.asarray([1.0 if ref["verdict"][q] else 0.0 for q in paired])
    out["ref_correct"] = int(y_ref.sum())
    out["ref_acc"] = 100.0 * float(y_ref.mean()) if len(paired) else None
    if len(paired):
        out["delta"] = 100.0 * float((y_exp - y_ref).mean())
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(paired), size=(N_BOOT, len(paired)))
        diffs = (y_exp[idx] - y_ref[idx]).mean(axis=1) * 100.0
        out["ci_lo"] = float(np.percentile(diffs, 2.5))
        out["ci_hi"] = float(np.percentile(diffs, 97.5))
        out["w_to_c"] = int(((y_ref == 0) & (y_exp == 1)).sum())
        out["c_to_w"] = int(((y_ref == 1) & (y_exp == 0)).sum())
        out["both_correct"] = int(((y_ref == 1) & (y_exp == 1)).sum())
        out["both_wrong"] = int(((y_ref == 0) & (y_exp == 0)).sum())
        out["p_exact"] = mcnemar_exact(out["c_to_w"], out["w_to_c"])
        both = [q for q in paired if q in exp["logs"] and q in ref["logs"]]
        if both:
            out["model_change"] = sum(
                exp["logs"][q].get("backbone") != ref["logs"][q].get("backbone")
                for q in both)
            out["demo_set_change"] = sum(
                set(exp["logs"][q].get("demo_ids") or [])
                != set(ref["logs"][q].get("demo_ids") or []) for q in both)
            out["order_change"] = sum(
                list(exp["logs"][q].get("demo_ids") or [])
                != list(ref["logs"][q].get("demo_ids") or []) for q in both)
            out["answer_change"] = sum(
                (exp["pred"].get(q) or "") != (ref["pred"].get(q) or "")
                for q in both)
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [1.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, pvals[i] * (m - rank))
        prev = max(prev, adj)
        out[i] = prev
    return out


def mean_resources(arm, arm_name: str, profiles: dict, qids: list[str]) -> dict:
    stats = [arm_resources(arm, arm_name, q, profiles)
             for q in qids if q in arm["logs"]]
    if not stats:
        return {}
    fields = ["probe_calls", "host_calls", "probe_tokens", "host_tokens",
              "probe_cost", "host_cost", "host_latency", "stage_errors",
              "num_demos", "decision_demo_count", "expert_demo_hits",
              "synthesis_demo_count", "retry_count",
              "decision_tokens", "expert_tokens", "synthesis_tokens"]
    out = {f: statistics.fmean(s[f] for s in stats) for f in fields}
    out["total_calls"] = out["probe_calls"] + out["host_calls"]
    out["total_tokens"] = out["probe_tokens"] + out["host_tokens"]
    out["total_cost"] = out["probe_cost"] + out["host_cost"]
    return out


def table_rows(rows: list[dict], fields: list[str]) -> list[dict]:
    return [{k: ("" if r.get(k) is None else
                 (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k)))
             for k in fields} for r in rows]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in table_rows(rows, fields):
            w.writerow(r)


def write_md(path: Path, title: str, rows: list[dict], fields: list[str],
             note: str = "") -> None:
    lines = [f"# {title}", ""]
    if note:
        lines += [note, ""]
    lines.append("| " + " | ".join(fields) + " |")
    lines.append("|" + "|".join(["---"] * len(fields)) + "|")
    for r in table_rows(rows, fields):
        lines.append("| " + " | ".join(str(r[k]) for k in fields) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def tex_escape(x) -> str:
    s = str(x)
    for a, b in [("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#" )]:
        s = s.replace(a, b)
    return s


def write_tex(path: Path, rows: list[dict], fields: list[str]) -> None:
    lines = [r"\begin{tabular}{" + "l" * len(fields) + "}", r"\hline",
             " & ".join(tex_escape(f) for f in fields) + r" \\", r"\hline"]
    for r in table_rows(rows, fields):
        lines.append(" & ".join(tex_escape(r[k]) for k in fields) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def main() -> int:
    for name in ("summaries", "tables", "comparisons", "figures", "plot_data"):
        (NEW / name).mkdir(parents=True, exist_ok=True)

    collected = {}
    for ds in DATASETS:
        qids = [str(q["qid"]) for q in load_json(
            TEST / ds / "test_questions.json")]
        profiles = (load_json(P1 / ds / "test_profiles.json").get("profiles")
                    or {})
        arms = {}
        for arm in MAIN_ARMS:
            arms[arm] = load_arm(cell_for(ds, arm), arm)
        collected[ds] = {"qids": qids, "profiles": profiles, "arms": arms}

    # ---------------- main table + paired differences ----------------
    main_rows = []
    pair_rows = []
    resource_rows = []
    main_family = []
    for ds in DATASETS:
        info = collected[ds]
        qids, profiles, arms = info["qids"], info["profiles"], info["arms"]
        for arm in MAIN_ARMS:
            ref = REF.get(arm)
            stats = pair_stats(ds, arm, ref, arms, profiles, qids) if ref else {
                "dataset": ds, "experiment": ARM_LABEL[arm], "reference": "--",
                "n_all": len(qids), "n_judge": 0, "n_pair": 0,
                "correct": 0, "acc": None, "ref_correct": 0, "ref_acc": None,
                "delta": None, "ci_lo": None, "ci_hi": None,
                "w_to_c": None, "c_to_w": None, "both_correct": None,
                "both_wrong": None, "model_change": None,
                "demo_set_change": None, "order_change": None,
                "answer_change": None, "p_exact": None}
            if not ref:
                a = arms.get(arm)
                if a is not None:
                    judged = [q for q in qids if q in a["verdict"]]
                    stats["n_judge"] = len(judged)
                    stats["correct"] = sum(a["verdict"][q] for q in judged)
                    stats["acc"] = 100.0 * stats["correct"] / len(qids)
                    stats["ref_correct"] = "--"
                    stats["ref_acc"] = "--"
            res = mean_resources(arms[arm], arm, profiles, qids) if arms.get(arm) else {}
            if res:
                resource_rows.append({
                    "dataset": ds, "arm": ARM_LABEL[arm],
                    "probe_calls_q": res["probe_calls"],
                    "host_calls_q": res["host_calls"],
                    "total_calls_q": res["total_calls"],
                    "probe_tokens_q": res["probe_tokens"],
                    "host_tokens_q": res["host_tokens"],
                    "total_tokens_q": res["total_tokens"],
                    "probe_cost_q": res["probe_cost"],
                    "host_cost_q": res["host_cost"],
                    "cost_units_q": res["total_cost"],
                    "stage_errors": res["stage_errors"],
                    "host_p95_s": arms[arm]["metrics"].get("P95LatencySeconds"),
                    "api_error_rate": arms[arm]["metrics"].get("APIErrorRate"),
                    "source": str(cell_for(ds, arm)),
                })
            source = ("formal_v5_fix_20261023" if arm in {"Base", "R", "S", "J"}
                      else ("a03_random_20261109" if arm == "A03_Random"
                            else "selected_ablation_test200_20261109"))
            main_rows.append({
                **stats,
                "model_change_pct": (100.0 * stats["model_change"] / stats["n_pair"]
                                     if stats.get("model_change") is not None
                                     and stats.get("n_pair") else None),
                "demo_set_change_pct": (100.0 * stats["demo_set_change"] / stats["n_pair"]
                                        if stats.get("demo_set_change") is not None
                                        and stats.get("n_pair") else None),
                "calls_q": res.get("total_calls"),
                "tokens_q": res.get("total_tokens"),
                "cost_q": res.get("total_cost"),
                "host_p95_s": arms[arm]["metrics"].get("P95LatencySeconds") if arms.get(arm) else None,
                "api_error_pct": (100.0 * arms[arm]["metrics"].get("APIErrorRate", 0.0)
                                  if arms.get(arm) else None),
                "source": source,
            })
            if ref and stats["n_pair"]:
                pair_rows.append({
                    "dataset": ds,
                    "contrast": f"{ARM_LABEL[arm]}-{ARM_LABEL[ref]}",
                    "reference": ARM_LABEL[ref],
                    "family": ("main" if (ds, arm) in {
                        ("mathvista", "A01_Raw_fixedDemo"),
                        ("mathvista", "A03_Random"),
                        ("mathvista", "A04_kappa0"),
                        ("mathvista", "R"), ("mathvista", "S"),
                        ("mathvista", "A10_noprobe"),
                        ("scienceqa", "A01_Raw_fixedDemo"),
                        ("scienceqa", "A03_Random"),
                        ("scienceqa", "A04_kappa0"),
                        ("scienceqa", "R"), ("scienceqa", "S"),
                        ("scienceqa", "A10_noprobe")} else "supplementary"),
                    "n_pair": stats["n_pair"], "delta_pp": stats["delta"],
                    "ci_lo": stats["ci_lo"], "ci_hi": stats["ci_hi"],
                    "w_to_c": stats["w_to_c"], "c_to_w": stats["c_to_w"],
                    "p_exact": stats["p_exact"],
                })
                if pair_rows[-1]["family"] == "main":
                    main_family.append(pair_rows[-1])
    ps = holm([r["p_exact"] for r in main_family])
    for r, p in zip(main_family, ps):
        r["p_holm"] = p
    for r in pair_rows:
        r.setdefault("p_holm", "")

    main_fields = ["dataset", "experiment", "reference", "n_all", "n_judge",
                   "n_pair", "correct", "acc", "delta", "ci_lo", "ci_hi",
                   "w_to_c", "c_to_w", "model_change_pct", "demo_set_change_pct",
                   "calls_q", "tokens_q", "cost_q", "host_p95_s",
                   "api_error_pct", "source"]
    nice = [{"dataset": r["dataset"], "experiment": r["experiment"],
             "reference": r["reference"], "n_all": r["n_all"],
             "n_judge": r["n_judge"], "n_pair": r["n_pair"],
             "correct": r["correct"], "acc": fmt(r["acc"], 1),
             "delta": ("--" if r["delta"] is None else format(r["delta"], "+.1f")),
             "ci": ("--" if r["ci_lo"] is None else
                    f"[{r['ci_lo']:+.1f},{r['ci_hi']:+.1f}]"),
             "w_to_c": r["w_to_c"], "c_to_w": r["c_to_w"],
             "model_change_pct": fmt(r["model_change_pct"], 1),
             "demo_set_change_pct": fmt(r["demo_set_change_pct"], 1),
             "calls_q": fmt(r["calls_q"]), "tokens_q": fmt(r["tokens_q"], 0),
             "cost_q": fmt(r["cost_q"]), "host_p95_s": fmt(r["host_p95_s"], 1),
             "api_error_pct": fmt(r["api_error_pct"], 1),
             "source": r["source"]} for r in main_rows]
    write_csv(NEW / "tables/ablation_main.csv", nice,
              ["dataset", "experiment", "reference", "n_all", "n_judge", "n_pair",
               "correct", "acc", "delta", "ci", "w_to_c", "c_to_w",
               "model_change_pct", "demo_set_change_pct", "calls_q",
               "tokens_q", "cost_q", "host_p95_s", "api_error_pct", "source"])
    write_md(NEW / "tables/ablation_main.md", "正式200题消融总表", nice,
             list(nice[0].keys()),
             "单rep；Δ与95%CI为同题配对bootstrap（seed 20261109，20000次）。"
             "A01_Raw参考A01_matchedLR，其余变体参考生产J。"
             "R/S/J/Base复用formal_v5_fix_20261023。")
    write_tex(NEW / "tables/ablation_main.tex", nice, list(nice[0].keys()))

    pair_fieldnames = ["dataset", "contrast", "reference", "family", "n_pair",
                       "delta_pp", "ci_lo", "ci_hi", "w_to_c", "c_to_w",
                       "p_exact", "p_holm"]
    write_csv(NEW / "summaries/paired_differences.csv", pair_rows,
              pair_fieldnames)
    write_csv(NEW / "summaries/resource_summary.csv", resource_rows,
              list(resource_rows[0].keys()) if resource_rows else [
                  "dataset", "arm"])

    # ---------------- per-question + comparisons ----------------
    per_q_rows = []
    comparison_rows = {}
    for ds in DATASETS:
        info = collected[ds]
        qids, profiles, arms = info["qids"], info["profiles"], info["arms"]
        for arm in MAIN_ARMS:
            if not arms.get(arm):
                continue
            ref_name = REF.get(arm)
            ref = arms.get(ref_name) if ref_name else None
            comp_rows = []
            for q in qids:
                if q not in arms[arm]["logs"]:
                    continue
                log = arms[arm]["logs"][q]
                res = arm_resources(arms[arm], arm, q, profiles)
                row = {
                    "dataset": ds, "qid": q,
                    "experiment": ARM_LABEL[arm],
                    "reference": ARM_LABEL.get(ref_name, "--"),
                    "figure_group": ds,
                    "prediction": arms[arm]["pred"].get(q),
                    "judge": arms[arm]["verdict"].get(q),
                    "reference_prediction": (ref["pred"].get(q) if ref else ""),
                    "reference_judge": (ref["verdict"].get(q) if ref else ""),
                    "backbone": log.get("backbone"),
                    "reference_backbone": (ref["logs"].get(q, {}).get("backbone")
                                           if ref else ""),
                    "demo_ids": "|".join(log.get("demo_ids") or []),
                    "reference_demo_ids": ("|".join(ref["logs"].get(q, {}).get("demo_ids") or [])
                                           if ref else ""),
                    "probe_calls": res["probe_calls"],
                    "probe_tokens": res["probe_tokens"],
                    "probe_cost_units": round(res["probe_cost"], 4),
                    "host_calls": res["host_calls"],
                    "host_tokens": res["host_tokens"],
                    "host_cost_units": round(res["host_cost"], 4),
                    "stage_errors": res["stage_errors"],
                    "latency_s": round(res["probe_latency"] + res["host_latency"], 3),
                }
                per_q_rows.append(row)
                if ref_name:
                    comp_rows.append({
                        "dataset": ds, "qid": q, "experiment": ARM_LABEL[arm],
                        "reference": ARM_LABEL[ref_name],
                        "exp_correct": row["judge"], "ref_correct": row["reference_judge"],
                        "exp_prediction": row["prediction"],
                        "ref_prediction": row["reference_prediction"],
                        "exp_backbone": row["backbone"],
                        "ref_backbone": row["reference_backbone"],
                        "exp_demo_ids": row["demo_ids"],
                        "ref_demo_ids": row["reference_demo_ids"],
                        "demo_changed": (set((log.get("demo_ids") or []))
                                         != set((ref["logs"].get(q, {}).get("demo_ids") or []))),
                        "order_changed": ((log.get("demo_ids") or [])
                                          != (ref["logs"].get(q, {}).get("demo_ids") or [])),
                        "answer_changed": ((row["prediction"] or "")
                                           != (row["reference_prediction"] or "")),
                    })
            if comp_rows:
                key = "a01" if arm.startswith("A01") else (
                    "a03" if arm == "A03_Random" else (
                        "a04" if arm == "A04_kappa0" else (
                            "a05" if arm == "R" else (
                                "a06" if arm == "S" else "a10"))))
                comparison_rows.setdefault((key, ds), []).extend(comp_rows)
    for (key, ds), rows in comparison_rows.items():
        write_csv(NEW / f"comparisons/{key}_{ds}.csv", rows, list(rows[0].keys()))
    write_csv(NEW / "summaries/per_question.csv", per_q_rows,
              list(per_q_rows[0].keys()) if per_q_rows else ["dataset", "qid"])

    # ---------------- A01 ----------------
    a01_rows = []
    a01_usage = []
    for ds in DATASETS:
        info = collected[ds]
        qids, profiles, arms = info["qids"], info["profiles"], info["arms"]
        lr, raw = arms.get("A01_FullJ_fixedDemo"), arms.get("A01_Raw_fixedDemo")
        if not lr or not raw:
            continue
        st = pair_stats(ds, "A01_Raw_fixedDemo", "A01_FullJ_fixedDemo",
                        arms, profiles, qids)
        scales = []
        for arm in (lr, raw):
            caps = [float(arm["logs"][q].get("capability_scale"))
                    for q in qids if q in arm["logs"]
                    and isinstance(arm["logs"][q].get("capability_scale"), (int, float))]
            nui = [float(arm["logs"][q].get("nuisance_scale"))
                   for q in qids if q in arm["logs"]
                   and isinstance(arm["logs"][q].get("nuisance_scale"), (int, float))]
            bal = [float(arm["logs"][q].get("capability_nuisance_balance"))
                   for q in qids if q in arm["logs"]
                   and isinstance(arm["logs"][q].get("capability_nuisance_balance"),
                                  (int, float))]
            scales.append({
                "arm": ARM_LABEL["A01_Raw_fixedDemo" if arm is raw else "A01_FullJ_fixedDemo"],
                "capability_scale": statistics.fmean(caps) if caps else None,
                "nuisance_scale": statistics.fmean(nui) if nui else None,
                "balance": statistics.fmean(bal) if bal else None,
            })
        res_lr = mean_resources(lr, "A01_FullJ_fixedDemo", profiles, qids)
        res_raw = mean_resources(raw, "A01_Raw_fixedDemo", profiles, qids)
        a01_rows.append({
            "dataset": ds,
            "LR_correct": sum(lr["verdict"].values()),
            "LR_acc": 100.0 * sum(lr["verdict"].values()) / len(qids),
            "Raw_correct": sum(raw["verdict"].values()),
            "Raw_acc": 100.0 * sum(raw["verdict"].values()) / len(qids),
            "delta_pp": st["delta"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
            "W_to_C": st["w_to_c"], "C_to_W": st["c_to_w"],
            "model_change_pct": (100.0 * st["model_change"] / st["n_pair"]
                                 if st["n_pair"] else None),
            "LR_capability_scale": scales[0]["capability_scale"],
            "LR_nuisance_scale": scales[0]["nuisance_scale"],
            "LR_balance": scales[0]["balance"],
            "Raw_capability_scale": scales[1]["capability_scale"],
            "Raw_nuisance_scale": scales[1]["nuisance_scale"],
            "Raw_balance": scales[1]["balance"],
            "LR_calls_q": res_lr.get("total_calls"),
            "Raw_calls_q": res_raw.get("total_calls"),
            "LR_tokens_q": res_lr.get("total_tokens"),
            "Raw_tokens_q": res_raw.get("total_tokens"),
            "LR_cost_q": res_lr.get("total_cost"),
            "Raw_cost_q": res_raw.get("total_cost"),
            "LR_host_p95": lr["metrics"].get("P95LatencySeconds"),
            "Raw_host_p95": raw["metrics"].get("P95LatencySeconds"),
        })
        models = ["Qwen3.8-Flash", "GLM-4.5V", "Qwen3-VL-Plus",
                  "Qwen3-VL-30B-A3B", "DeepSeek-Flash", "Qwen3.5-Omni-Plus"]
        for m in models:
            n_lr = sum(lr["logs"][q].get("backbone") == m for q in qids
                       if q in lr["logs"])
            n_raw = sum(raw["logs"][q].get("backbone") == m for q in qids
                        if q in raw["logs"])
            a01_usage.append({"dataset": ds, "model": m, "LR_n": n_lr,
                              "LR_share": n_lr / len(qids),
                              "Raw_n": n_raw, "Raw_share": n_raw / len(qids)})
    write_csv(NEW / "tables/a01_representation.csv", a01_rows,
              list(a01_rows[0].keys()) if a01_rows else ["dataset"])
    write_md(NEW / "tables/a01_representation.md", "A01 路由端 Raw vs 匹配低秩",
             a01_rows, list(a01_rows[0].keys()) if a01_rows else ["dataset"],
             "两份能力分尺度单位为日志原值；Raw不是整套系统raw。")
    write_tex(NEW / "tables/a01_representation.tex", a01_rows,
              list(a01_rows[0].keys()) if a01_rows else ["dataset"])
    write_csv(NEW / "tables/a01_model_selection.csv", a01_usage,
              ["dataset", "model", "LR_n", "LR_share", "Raw_n", "Raw_share"])

    # ---------------- A03 ----------------
    a03_rows, a03_diag = [], []
    for ds in DATASETS:
        info = collected[ds]
        qids, profiles, arms = info["qids"], info["profiles"], info["arms"]
        rand, j = arms.get("A03_Random"), arms.get("J")
        if not rand or not j:
            continue
        st = pair_stats(ds, "A03_Random", "J", arms, profiles, qids)
        res_r = mean_resources(rand, "A03_Random", profiles, qids)
        res_j = mean_resources(j, "J", profiles, qids)
        a03_rows.append({
            "dataset": ds, "K": 200, "rank": RANK[ds], "seed": SEED,
            "cluster_correct": sum(j["verdict"].values()),
            "cluster_acc": 100.0 * sum(j["verdict"].values()) / len(qids),
            "random_correct": sum(rand["verdict"].values()),
            "random_acc": 100.0 * sum(rand["verdict"].values()) / len(qids),
            "delta_pp": st["delta"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
            "model_change_pct": (100.0 * st["model_change"] / st["n_pair"]
                                 if st["n_pair"] else None),
            "demo_set_change_pct": (100.0 * st["demo_set_change"] / st["n_pair"]
                                    if st["n_pair"] else None),
            "order_change_pct": (100.0 * st["order_change"] / st["n_pair"]
                                 if st["n_pair"] else None),
            "random_calls_q": res_r.get("total_calls"),
            "random_tokens_q": res_r.get("total_tokens"),
            "random_cost_q": res_r.get("total_cost"),
            "cluster_calls_q": res_j.get("total_calls"),
            "cluster_tokens_q": res_j.get("total_tokens"),
            "cluster_cost_q": res_j.get("total_cost"),
        })
        q_vectors = {}
        cache_path = NEW / "cache" / f"{ds}_semantic200.json"
        if cache_path.is_file():
            q_vectors = load_json(cache_path).get("vectors") or {}
        for strategy, phase in (("cluster", P1 / ds), ("random", A03 / ds)):
            A = np.load(phase / "anchor_embeddings.npy").astype(np.float64)
            An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
            pair_cos = ((An @ An.T).sum() - len(An)) / (len(An) * (len(An) - 1))
            dists = []
            for q in qids:
                v = q_vectors.get(q)
                if v is None:
                    continue
                v = np.asarray(v, dtype=np.float64)
                v = v / max(float(np.linalg.norm(v)), 1e-12)
                dists.append(1.0 - float(np.max(An @ v)))
            summary_path = phase / "svd_summary.json"
            if summary_path.is_file():
                s = load_json(summary_path)
                energy = s.get("cvr", [None])[-1] if s.get("cvr") else None
                mse = s.get("reconstruction_error")
            else:
                S = np.load(phase / "S_ans.npy").astype(np.float64)
                from src.offline.m6_svd_space import svd_decompose
                svd = svd_decompose(S, k=RANK[ds])
                energy = float(svd["cvr"][-1])
                mse = float(svd["reconstruction_error"])
            if strategy == "random":
                meta = load_json(phase / "anchor_reuse_meta.json")
                ckpt = load_json(phase / "new_answers_checkpoint.json")["answers"]
                new_ans = meta["n_new_vlm_answers"]
                reused = (meta["n_original_anchor_reused"]
                          + meta["n_demo_profile_reused"])
                probe_judge = sum(1 for r in ckpt.values()
                                  if r.get("source") == "reused_probe")
                new_judge = sum(1 for r in ckpt.values()
                                if r.get("source") == "new_answer")
            else:
                new_ans, reused, probe_judge, new_judge = 0, 1200, "--", "--"
            a03_diag.append({
                "dataset": ds, "strategy": strategy, "K": len(A),
                "rank": RANK[ds], "seed": SEED if strategy == "random" else "--",
                "mean_nearest_dist_200": (statistics.fmean(dists)
                                          if dists else None),
                "distance_n": len(dists),
                "anchor_pair_mean_cos": float(pair_cos),
                "reconstruction_mse": mse,
                "energy_retained": energy,
                "new_answers": new_ans, "reused_scores": reused,
                "probe_judged": probe_judge, "new_answer_judged": new_judge,
            })
    write_csv(NEW / "tables/a03_anchor_strategy.csv", a03_rows,
              list(a03_rows[0].keys()) if a03_rows else ["dataset"])
    write_md(NEW / "tables/a03_anchor_strategy.md", "A03 随机锚点 vs 聚类锚点",
             a03_rows, list(a03_rows[0].keys()) if a03_rows else ["dataset"],
             "K=200、rank=4/3、随机空间seed=20261109；单抽样种子，不报种子方差。")
    write_tex(NEW / "tables/a03_anchor_strategy.tex", a03_rows,
              list(a03_rows[0].keys()) if a03_rows else ["dataset"])
    write_csv(NEW / "tables/a03_space_diagnostics.csv", a03_diag,
              list(a03_diag[0].keys()) if a03_diag else ["dataset"])

    # ---------------- A04 ----------------
    a04_rows, a04_changes = [], []
    for ds in DATASETS:
        info = collected[ds]
        qids, profiles, arms = info["qids"], info["profiles"], info["arms"]
        k0, j = arms.get("A04_kappa0"), arms.get("J")
        if not k0 or not j:
            continue
        st = pair_stats(ds, "A04_kappa0", "J", arms, profiles, qids)
        res_k = mean_resources(k0, "A04_kappa0", profiles, qids)
        a04_rows.append({
            "dataset": ds, "J_correct": sum(j["verdict"].values()),
            "J_acc": 100.0 * sum(j["verdict"].values()) / len(qids),
            "k0_correct": sum(k0["verdict"].values()),
            "k0_acc": 100.0 * sum(k0["verdict"].values()) / len(qids),
            "delta_pp": st["delta"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
            "model_change_pct": (100.0 * st["model_change"] / st["n_pair"]
                                 if st["n_pair"] else None),
            "demo_set_change_pct": (100.0 * st["demo_set_change"] / st["n_pair"]
                                    if st["n_pair"] else None),
            "order_change_pct": (100.0 * st["order_change"] / st["n_pair"]
                                 if st["n_pair"] else None),
            "W_to_C": st["w_to_c"], "C_to_W": st["c_to_w"],
            "calls_q": res_k.get("total_calls"), "tokens_q": res_k.get("total_tokens"),
            "cost_q": res_k.get("total_cost"),
        })
        cats = {"same_demo_same_answer": 0, "demo_changed_same_correct": 0,
                "fixed": 0, "broke": 0, "same_demo_answer_changed_same_correct": 0}
        for q in qids:
            if q not in k0["verdict"] or q not in j["verdict"]:
                continue
            if j["verdict"][q] != k0["verdict"][q]:
                cats["fixed" if k0["verdict"][q] else "broke"] += 1
                continue
            demo_same = (list(k0["logs"][q].get("demo_ids") or [])
                         == list(j["logs"][q].get("demo_ids") or []))
            ans_same = (k0["pred"].get(q) or "") == (j["pred"].get(q) or "")
            if demo_same and ans_same:
                cats["same_demo_same_answer"] += 1
            elif demo_same and not ans_same:
                cats["same_demo_answer_changed_same_correct"] += 1
            else:
                cats["demo_changed_same_correct"] += 1
        a04_changes.append({"dataset": ds, **cats})
    write_csv(NEW / "tables/a04_compatibility.csv", a04_rows,
              list(a04_rows[0].keys()) if a04_rows else ["dataset"])
    write_md(NEW / "tables/a04_compatibility.md", "A04 κ=0（固定权重诊断）",
             a04_rows, list(a04_rows[0].keys()) if a04_rows else ["dataset"],
             "κ=0等价独立选择（A07别名），固定其他权重，不另跑A07。")
    write_tex(NEW / "tables/a04_compatibility.tex", a04_rows,
              list(a04_rows[0].keys()) if a04_rows else ["dataset"])
    write_csv(NEW / "tables/a04_demo_changes.csv", a04_changes,
              ["dataset", "same_demo_same_answer", "demo_changed_same_correct",
               "fixed", "broke", "same_demo_answer_changed_same_correct"])
    write_csv(NEW / "tables/a04_offline_cost.csv", [
        {"dataset": ds, "extra_calibration_api_saved": 0,
         "mechanism": "offline dot product compatibility proxy",
         "note": "关闭κ不省任何模型调用"} for ds in DATASETS],
        ["dataset", "extra_calibration_api_saved", "mechanism", "note"])

    # ---------------- A05 ----------------
    a05_rows, a05_usage = [], []
    for ds in DATASETS:
        info = collected[ds]
        qids, profiles, arms = info["qids"], info["profiles"], info["arms"]
        r, j, base = arms.get("R"), arms.get("J"), arms.get("Base")
        if not r or not j:
            continue
        rj = pair_stats(ds, "R", "J", arms, profiles, qids)
        rb = pair_stats(ds, "R", "Base", arms, profiles, qids)
        res = mean_resources(r, "R", profiles, qids)
        a05_rows.append({
            "dataset": ds, "R_correct": sum(r["verdict"].values()),
            "R_acc": 100.0 * sum(r["verdict"].values()) / len(qids),
            "J_correct": sum(j["verdict"].values()),
            "J_acc": 100.0 * sum(j["verdict"].values()) / len(qids),
            "Base_correct": sum(base["verdict"].values()) if base else None,
            "Base_acc": (100.0 * sum(base["verdict"].values()) / len(qids)
                         if base else None),
            "R_minus_J_delta": rj["delta"], "R_minus_J_ci_lo": rj["ci_lo"],
            "R_minus_J_ci_hi": rj["ci_hi"],
            "R_minus_Base_delta": rb["delta"], "R_minus_Base_ci_lo": rb["ci_lo"],
            "R_minus_Base_ci_hi": rb["ci_hi"],
            "R_calls_q": res.get("total_calls"),
            "R_tokens_q": res.get("total_tokens"),
            "R_cost_q": res.get("total_cost"),
            "R_api_error_pct": 100.0 * r["metrics"].get("APIErrorRate", 0.0),
        })
        models = ["Qwen3.8-Flash", "GLM-4.5V", "Qwen3-VL-Plus",
                  "Qwen3-VL-30B-A3B", "DeepSeek-Flash", "Qwen3.5-Omni-Plus"]
        for m in models:
            sel = [q for q in qids if q in r["logs"]
                   and r["logs"][q].get("backbone") == m]
            n_j = sum(j["logs"][q].get("backbone") == m for q in qids
                      if q in j["logs"])
            cond = [r["verdict"][q] for q in sel if q in r["verdict"]]
            a05_usage.append({
                "dataset": ds, "model": m, "R_n": len(sel),
                "R_share": len(sel) / len(qids),
                "R_cond_acc_n": len(cond),
                "R_cond_acc": (100.0 * sum(cond) / len(cond) if cond else None),
                "J_n": n_j, "J_share": n_j / len(qids),
            })
    write_csv(NEW / "tables/a05_routing.csv", a05_rows,
              list(a05_rows[0].keys()) if a05_rows else ["dataset"])
    write_md(NEW / "tables/a05_routing.md", "A05 仅模型路由（复用正式R）",
             a05_rows, list(a05_rows[0].keys()) if a05_rows else ["dataset"])
    write_tex(NEW / "tables/a05_routing.tex", a05_rows,
              list(a05_rows[0].keys()) if a05_rows else ["dataset"])
    write_csv(NEW / "tables/a05_model_usage.csv", a05_usage,
              ["dataset", "model", "R_n", "R_share", "R_cond_acc_n",
               "R_cond_acc", "J_n", "J_share"])

    # ---------------- A06 ----------------
    a06_rows, a06_len = [], []
    for ds in DATASETS:
        info = collected[ds]
        qids, profiles, arms = info["qids"], info["profiles"], info["arms"]
        s, j, base = arms.get("S"), arms.get("J"), arms.get("Base")
        if not s or not j:
            continue
        sj = pair_stats(ds, "S", "J", arms, profiles, qids)
        sb = pair_stats(ds, "S", "Base", arms, profiles, qids)
        res = mean_resources(s, "S", profiles, qids)
        a06_rows.append({
            "dataset": ds, "S_correct": sum(s["verdict"].values()),
            "S_acc": 100.0 * sum(s["verdict"].values()) / len(qids),
            "J_correct": sum(j["verdict"].values()),
            "J_acc": 100.0 * sum(j["verdict"].values()) / len(qids),
            "Base_correct": sum(base["verdict"].values()) if base else None,
            "Base_acc": (100.0 * sum(base["verdict"].values()) / len(qids)
                         if base else None),
            "S_minus_J_delta": sj["delta"], "S_minus_J_ci_lo": sj["ci_lo"],
            "S_minus_J_ci_hi": sj["ci_hi"],
            "S_minus_Base_delta": sb["delta"], "S_minus_Base_ci_lo": sb["ci_lo"],
            "S_minus_Base_ci_hi": sb["ci_hi"],
            "decision_parse_rate": s["metrics"].get("ParseSuccessRate"),
            "selected_demos_mean": res.get("num_demos"),
            "decision_demos_mean": res.get("decision_demo_count"),
            "expert_demo_hits_mean": res.get("expert_demo_hits"),
            "synthesis_demos_mean": res.get("synthesis_demo_count"),
            "probe_calls_q": res.get("probe_calls"),
            "host_calls_q": res.get("host_calls"),
            "total_tokens_q": res.get("total_tokens"),
            "cost_q": res.get("total_cost"),
        })
        a06_len.append({
            "dataset": ds,
            "selected_demos_mean": res.get("num_demos"),
            "decision_demos_mean": res.get("decision_demo_count"),
            "expert_demo_hits_mean": res.get("expert_demo_hits"),
            "synthesis_demos_mean": res.get("synthesis_demo_count"),
            "decision_tokens_mean": res.get("decision_tokens"),
            "expert_tokens_mean": res.get("expert_tokens"),
            "synthesis_tokens_mean": res.get("synthesis_tokens"),
            "per_demo_token_lengths": "未记录",
            "image_tokens": "未记录",
            "note": "示范条数来自trace；单条demo token长度未单独记录",
        })
    write_csv(NEW / "tables/a06_demo_routing.csv", a06_rows,
              list(a06_rows[0].keys()) if a06_rows else ["dataset"])
    write_md(NEW / "tables/a06_demo_routing.md", "A06 固定模型+完整选例（复用正式S）",
             a06_rows, list(a06_rows[0].keys()) if a06_rows else ["dataset"],
             "S日志无profile，probe资源按同题test_profiles补记。")
    write_tex(NEW / "tables/a06_demo_routing.tex", a06_rows,
              list(a06_rows[0].keys()) if a06_rows else ["dataset"])
    write_csv(NEW / "tables/a06_demo_lengths.csv", a06_len,
              list(a06_len[0].keys()) if a06_len else ["dataset"])

    # ---------------- A10 ----------------
    a10_rows, a10_cost = [], []
    for ds in DATASETS:
        info = collected[ds]
        qids, profiles, arms = info["qids"], info["profiles"], info["arms"]
        nop, j = arms.get("A10_noprobe"), arms.get("J")
        if not nop or not j:
            continue
        st = pair_stats(ds, "A10_noprobe", "J", arms, profiles, qids)
        res = mean_resources(nop, "A10_noprobe", profiles, qids)
        res_j = mean_resources(j, "J", profiles, qids)
        a10_rows.append({
            "dataset": ds, "J_correct": sum(j["verdict"].values()),
            "J_acc": 100.0 * sum(j["verdict"].values()) / len(qids),
            "NoProbe_correct": sum(nop["verdict"].values()),
            "NoProbe_acc": 100.0 * sum(nop["verdict"].values()) / len(qids),
            "delta_pp": st["delta"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
            "J_probe_calls_q": res_j.get("probe_calls"),
            "NoProbe_probe_calls_q": res.get("probe_calls"),
            "NoProbe_host_calls_q": res.get("host_calls"),
            "NoProbe_total_calls_q": res.get("total_calls"),
            "J_total_tokens_q": res_j.get("total_tokens"),
            "NoProbe_total_tokens_q": res.get("total_tokens"),
            "J_cost_q": res_j.get("total_cost"),
            "NoProbe_cost_q": res.get("total_cost"),
            "J_host_p95": j["metrics"].get("P95LatencySeconds"),
            "NoProbe_host_p95": nop["metrics"].get("P95LatencySeconds"),
            "model_agreement_pct": (100.0 * (st["n_pair"] - st["model_change"])
                                    / st["n_pair"] if st["n_pair"] else None),
            "demo_set_agreement_pct": (100.0 * (st["n_pair"] - st["demo_set_change"])
                                       / st["n_pair"] if st["n_pair"] else None),
        })
        for arm_name, arm in (("J", j), ("NoProbe", nop)):
            r = mean_resources(arm, arm_name, profiles, qids)
            a10_cost.append({
                "dataset": ds, "arm": arm_name,
                "probe_cost_q": r.get("probe_cost"),
                "decision_cost_q": r.get("decision_cost"),
                "expert_cost_q": r.get("expert_cost"),
                "synthesis_cost_q": r.get("synthesis_cost"),
                "retry_count_q": r.get("retry_count"),
                "offline_amortized_q": 0.0,
                "encoding_retrieval": "本地编码，未单列成本",
                "missing_fields": "独立检索/专家预算未单列" ,
            })
    write_csv(NEW / "tables/a10_probe_value.csv", a10_rows,
              list(a10_rows[0].keys()) if a10_rows else ["dataset"])
    write_md(NEW / "tables/a10_probe_value.md", "A10 去在线probe",
             a10_rows, list(a10_rows[0].keys()) if a10_rows else ["dataset"],
             "NoProbe以probe_enabled=false/probe_calls=0记账；不追加预算曲线。")
    write_tex(NEW / "tables/a10_probe_value.tex", a10_rows,
              list(a10_rows[0].keys()) if a10_rows else ["dataset"])
    write_csv(NEW / "tables/a10_cost_breakdown.csv", a10_cost,
              list(a10_cost[0].keys()) if a10_cost else ["dataset"])

    # ---------------- plot data ----------------
    pd_rows = []
    for r in main_rows:
        if r["delta"] is None:
            continue
        key = r["experiment"]
        if key == "A01_matchedLR" or key == "Base" or key == "J":
            continue
        pd_rows.append({"dataset": r["dataset"], "arm": key,
                        "delta_pp": r["delta"], "ci_lo": r["ci_lo"],
                        "ci_hi": r["ci_hi"]})
    write_csv(NEW / "plot_data/paired_deltas.csv", pd_rows,
              ["dataset", "arm", "delta_pp", "ci_lo", "ci_hi"])
    write_csv(NEW / "plot_data/a01_raw_vs_lr.csv", a01_rows,
              ["dataset", "LR_acc", "Raw_acc", "LR_correct", "Raw_correct"])
    write_csv(NEW / "plot_data/a03_anchor_strategy.csv", a03_diag,
              list(a03_diag[0].keys()) if a03_diag else ["dataset"])
    write_csv(NEW / "plot_data/a03_accuracy.csv", a03_rows,
              ["dataset", "cluster_acc", "random_acc", "delta_pp",
               "ci_lo", "ci_hi"])
    write_csv(NEW / "plot_data/a04_demo_effect.csv", a04_changes,
              list(a04_changes[0].keys()) if a04_changes else ["dataset"])
    comp_rows = []
    for ds in DATASETS:
        info = collected[ds]
        for arm, ref in (("J", None), ("R", "J"), ("S", "J"), ("Base", None)):
            a = info["arms"].get(arm)
            if a is None:
                continue
            acc = 100.0 * sum(a["verdict"].values()) / len(info["qids"])
            comp_rows.append({"dataset": ds, "arm": ARM_LABEL[arm], "acc": acc,
                              "correct": sum(a["verdict"].values()),
                              "n": len(info["qids"])})
    write_csv(NEW / "plot_data/a05_a06_components.csv", comp_rows,
              ["dataset", "arm", "acc", "correct", "n"])
    usage_rows = []
    for ds in DATASETS:
        info = collected[ds]
        qids = info["qids"]
        for arm in ("R", "J", "S", "Base"):
            a = info["arms"].get(arm)
            if a is None:
                continue
            for m in ["Qwen3.8-Flash", "GLM-4.5V", "Qwen3-VL-Plus",
                      "Qwen3-VL-30B-A3B", "DeepSeek-Flash", "Qwen3.5-Omni-Plus"]:
                n = sum(a["logs"][q].get("backbone") == m for q in qids
                        if q in a["logs"])
                usage_rows.append({"dataset": ds, "arm": ARM_LABEL[arm],
                                   "model": m, "n": n, "share": n / len(qids)})
    write_csv(NEW / "plot_data/model_usage.csv", usage_rows,
              ["dataset", "arm", "model", "n", "share"])
    eff_rows = []
    for r in resource_rows:
        eff_rows.append({"dataset": r["dataset"], "arm": r["arm"],
                         "cost_units_q": r["cost_units_q"],
                         "acc": next((m["acc"] for m in main_rows
                                      if m["dataset"] == r["dataset"]
                                      and m["experiment"] == r["arm"]), None),
                         "probe_calls_q": r["probe_calls_q"],
                         "host_calls_q": r["host_calls_q"],
                         "probe_tokens_q": r["probe_tokens_q"],
                         "host_tokens_q": r["host_tokens_q"]})
    write_csv(NEW / "plot_data/a10_accuracy_cost.csv",
              [e for e in eff_rows if e["arm"] in {"J", "A10_NoProbe", "Base"}],
              ["dataset", "arm", "cost_units_q", "acc"])
    write_csv(NEW / "plot_data/a10_calls_tokens.csv",
              [e for e in eff_rows if e["arm"] in {"J", "A10_NoProbe"}],
              ["dataset", "arm", "probe_calls_q", "host_calls_q",
               "probe_tokens_q", "host_tokens_q"])

    # ---------------- run sources + overview ----------------
    sources = {}
    for ds in DATASETS:
        for arm in MAIN_ARMS:
            a = collected[ds]["arms"].get(arm)
            sources[f"{ds}/{ARM_LABEL[arm]}"] = {
                "run_id": (f"selected200_{ds}_original_rep01"
                           if arm in {"A01_FullJ_fixedDemo", "A01_Raw_fixedDemo",
                                      "A04_kappa0", "A10_noprobe"} else
                           (f"selected200_{ds}_random_seed20261109_rep01"
                            if arm == "A03_Random" else "formal_v5_fix_20261023")),
                "source_path": str(cell_for(ds, arm)),
                "reused": arm in {"Base", "R", "S", "J"},
                "available": a is not None,
            }
    dump_json(NEW / "summaries/run_sources.json", sources)
    ov = [
        "# 正式200题选定消融：结果概览", "",
        "单次运行（rep01）。主参考为生产J；A01_Raw参考A01_matchedLR。"
        "Base/R/S/J复用formal_v5_fix_20261023，其历史阶段/API错误保留。"
        "95%CI为同题配对bootstrap（seed 20261109，20000次），"
        "不覆盖锚点抽样或probe重生成。", "",
    ]
    for ds in DATASETS:
        rows = [r for r in nice if r["dataset"] == ds]
        ov += [f"## {ds}", "",
               "| Arm | Ref | Correct | Acc% | Δpp [95%CI] | W→C/C→W |",
               "|---|---|---:|---:|---|---|"]
        for r in rows:
            ov.append(f"| {r['experiment']} | {r['reference']} | {r['correct']} | "
                      f"{r['acc']} | {r['delta']} {r['ci']} | "
                      f"{r['w_to_c']}/{r['c_to_w']} |")
        ov.append("")
    ov += ["## 本轮未扩展", "",
           "- 3个随机种子/均值±标准差：未做，表中为单rep。",
           "- 预算-准确率曲线、等预算对照：未做，仅报告固定设置的资源拆分。",
           "- 其他宿主、A01 NoCap/均值组、A07联合、B04秩扫描及额外消融：未加入。",
           "- 图表见 figures/，图注见 captions.md。", ""]
    (NEW / "summaries/ablation_overview.md").write_text("\n".join(ov),
                                                        encoding="utf-8")
    print("wrote", NEW)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
