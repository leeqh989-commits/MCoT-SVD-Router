"""B01/B07/B09 formal-200 offline analysis (plan 2026-11-11).

Inputs are the formal 200-question runs only:
  Base/R/S/J  outputs/formal/formal_v5_fix_20261023/<ds>/Cantor/rep01
  A10/A01/A04 outputs/formal/selected_ablation_test200_20261109/<ds>/Cantor/original_space/rep01
  A03         .../<ds>/Cantor/random_anchor/rep01 (group J)
  B04 ranks   outputs/formal/selected_analysis_test200_20261111/b04/runs/<ds>/r<r>/rep01

Writes tables/, per_question/, plot_data/ and summaries/{sources,completion_status}.json
under outputs/formal/selected_analysis_test200_20261111/.  No API calls.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs/formal/selected_analysis_test200_20261111"
FORMAL = ROOT / "outputs/formal/formal_v5_fix_20261023"
ABL = ROOT / "outputs/formal/selected_ablation_test200_20261109"
TEST = ROOT / "outputs/calibration/cantor_main_v2_image1000"
P1 = ROOT / "outputs/phase1_cantor_v3"
B04 = OUT / "b04/runs"

DATASETS = ("mathvista", "scienceqa")
SEED = 20261111
N_BOOT = 20000
MAIN_ARMS = ("Base", "R", "S", "J", "A10_noprobe")
ARM_DIR = {
    "Base": FORMAL, "R": FORMAL, "S": FORMAL, "J": FORMAL,
    "A10_noprobe": ABL, "A01_FullJ_fixedDemo": ABL, "A01_Raw_fixedDemo": ABL,
    "A04_kappa0": ABL,
}
ARM_LABEL = {
    "Base": "Base", "R": "R", "S": "S", "J": "J",
    "A10_noprobe": "A10_NoProbe", "A01_FullJ_fixedDemo": "A01_FullJ",
    "A01_Raw_fixedDemo": "A01_Raw", "A04_kappa0": "A04_kappa0",
}
REF_RANK = {"mathvista": 4, "scienceqa": 3}
RANKS = (1, 2, 3, 4, 5, 6)


def arm_dir(ds: str, arm: str, root_out: bool = False) -> Path:
    if arm.startswith("A03_"):
        return ABL / ds / "Cantor/random_anchor/rep01"
    base = ARM_DIR.get(arm)
    if base is None:
        raise KeyError(arm)
    if base is ABL:
        return ABL / ds / "Cantor/original_space/rep01"
    return FORMAL / ds / "Cantor/rep01"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(x, nd=2):
    if x is None:
        return "--"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "--"
    return f"{x:.{nd}f}"


def pct(x):
    return None if x is None else 100.0 * x


def tex_escape(text: str) -> str:
    rep = {"\\": r"\textbackslash{}", "%": r"\%", "&": r"\&", "#": r"\#",
           "_": r"\_", "{": r"\{", "}": r"\}"}
    return "".join(rep.get(ch, ch) for ch in str(text))


def write_table(name: str, header: list, rows: list, caption: str = "") -> None:
    """Write csv/md/tex with the same header and rows (values already strings)."""
    tbl = OUT / "tables"
    tbl.mkdir(parents=True, exist_ok=True)
    with (tbl / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    lines = [f"# {caption or name}", "",
             "| " + " | ".join(str(h) for h in header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v).replace("|", "/") for v in row) + " |")
    (tbl / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tex = [r"\begin{tabular}{" + "l" * min(3, len(header)) +
           "r" * (len(header) - min(3, len(header))) + "}", r"\hline",
           " & ".join(tex_escape(h) for h in header) + r" \\", r"\hline"]
    for row in rows:
        tex.append(" & ".join(tex_escape(v) for v in row) + r" \\")
    tex += [r"\hline", r"\end{tabular}"]
    (tbl / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def write_csv(path: Path, header: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# --------------------------------------------------------------------------
# arm loading
# --------------------------------------------------------------------------
def load_arm(cell: Path, arm: str):
    path = cell / "experiment_results.json"
    if not path.is_file():
        return None
    block = (load_json(path).get(arm) or {})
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
    vp = cell / "judge_verdicts" / f"{arm}.jsonl"
    if vp.is_file():
        for line in vp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    verdict[str(rec["qid"])] = bool(rec["is_correct"])
    judge = {}
    if vp.is_file():
        for line in vp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    judge[str(rec["qid"])] = rec
    metrics = {}
    mp = cell / "metrics.json"
    if mp.is_file():
        metrics = (load_json(mp).get(arm) or {})
    attempts = []
    ap = cell / "request_attempts.jsonl"
    if ap.is_file():
        attempts = [json.loads(l) for l in ap.read_text(encoding="utf-8").splitlines()
                    if l.strip()]
    return {"logs": logs, "traces": traces, "pred": pred, "gt": gt,
            "verdict": verdict, "judge": judge, "metrics": metrics,
            "attempts": attempts, "dir": cell}


def load_profiles(ds: str) -> dict:
    p = P1 / ds / "test_profiles.json"
    if not p.is_file():
        return {}
    return (load_json(p).get("profiles") or {})


def profile_probe_totals(profile: dict):
    tokens = sum(float(x or 0) for x in profile.get("probe_tokens_by_model") or [])
    latency = sum(float(x or 0) for x in profile.get("probe_latency_by_model") or [])
    cost = profile.get("probe_cost_units")
    if cost is None:
        cost = sum(float(x or 0) for x in profile.get("probe_cost_by_model") or [])
    names = profile.get("probe_model_names") or []
    return len(names), tokens, float(cost or 0.0), latency


# --------------------------------------------------------------------------
# resource ledger
# --------------------------------------------------------------------------
STAGES = ("decision", "expert", "synthesis")


def question_ledger(log: dict, trace: dict | None, profile: dict | None,
                    arm: str = ""):
    row = {f"probe_{k}": 0.0 for k in ("calls", "tokens", "cost", "latency")}
    # Base has no probe at all; A10 explicitly disabled it (placeholder profile).
    explicit_zero = (arm in ("Base", "A10_noprobe")
                     or log.get("probe_enabled") is False
                     or log.get("probe_calls") == 0)
    if explicit_zero:
        pass
    elif (log.get("probe_tokens") or 0) > 0 and log.get("profile"):
        prof = log["profile"]
        row["probe_calls"] = len(prof.get("probe_model_names") or [])
        row["probe_tokens"] = float(log.get("probe_tokens") or 0)
        row["probe_cost"] = float(log.get("probe_cost_units") or 0)
        row["probe_latency"] = float(log.get("probe_latency") or 0)
    elif profile:
        # S logs omit the profile; recover it from the cached test_profiles.
        c, t, co, la = profile_probe_totals(profile)
        row["probe_calls"], row["probe_tokens"] = float(c), t
        row["probe_cost"], row["probe_latency"] = co, la
    for stage in STAGES:
        calls = (trace or {}).get("stage_calls") or {}
        toks = (trace or {}).get("stage_tokens") or {}
        cost = (trace or {}).get("stage_cost") or {}
        lat = (trace or {}).get("stage_latency") or {}
        row[f"{stage}_calls"] = float(calls.get(stage) or 0)
        row[f"{stage}_tokens"] = float(toks.get(stage) or 0)
        row[f"{stage}_cost"] = float(cost.get(stage) or 0)
        row[f"{stage}_latency"] = float(lat.get(stage) or 0)
    host_calls = sum(row[f"{s}_calls"] for s in STAGES)
    host_tokens_stage = sum(row[f"{s}_tokens"] for s in STAGES)
    host_cost_stage = sum(row[f"{s}_cost"] for s in STAGES)
    row["host_calls"] = host_calls
    row["host_tokens"] = float((trace or {}).get("total_tokens") or 0)
    row["host_cost"] = float((trace or {}).get("total_cost") or 0)
    row["host_latency"] = float((trace or {}).get("total_latency") or 0)
    has_stage_tokens = bool((trace or {}).get("stage_tokens"))
    has_stage_cost = bool((trace or {}).get("stage_cost"))
    row["unallocated_tokens"] = (row["host_tokens"] - host_tokens_stage
                                 if has_stage_tokens else None)
    row["unallocated_cost"] = (row["host_cost"] - host_cost_stage
                               if has_stage_cost else None)
    row["total_calls"] = row["probe_calls"] + host_calls
    row["total_tokens"] = row["probe_tokens"] + row["host_tokens"]
    row["total_cost"] = row["probe_cost"] + row["host_cost"]
    row["total_latency"] = row["probe_latency"] + row["host_latency"]
    row["retry_count"] = float((trace or {}).get("retry_count") or 0)
    row["stage_error_n"] = float(sum(((trace or {}).get("stage_errors") or {}).values()))
    return row


LEDGER_KEYS = ("probe_calls", "probe_tokens", "probe_cost", "probe_latency",
               "decision_calls", "decision_tokens", "decision_cost", "decision_latency",
               "expert_calls", "expert_tokens", "expert_cost", "expert_latency",
               "synthesis_calls", "synthesis_tokens", "synthesis_cost", "synthesis_latency",
               "host_calls", "host_tokens", "host_cost", "host_latency",
               "unallocated_tokens", "unallocated_cost",
               "total_calls", "total_tokens", "total_cost", "total_latency",
               "retry_count", "stage_error_n")


def build_ledger(arm: dict, profiles: dict, qids: list, arm_name: str) -> dict:
    out = {}
    for q in qids:
        log = arm["logs"].get(q)
        if log is None:
            continue
        trace = arm["traces"].get(q)
        out[q] = question_ledger(log, trace, profiles.get(q), arm_name)
    return out


def mean_over(ledger: dict, keys: tuple, qids: list):
    vals = {k: [] for k in keys}
    for q in qids:
        row = ledger.get(q)
        if not row:
            for k in keys:
                vals[k].append(0.0)
            continue
        for k in keys:
            v = row.get(k)
            vals[k].append(float(v) if v is not None else 0.0)
    return {k: (statistics.fmean(v) if v else None) for k, v in vals.items()}


# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------
def group_rows(qids: list, group_of: dict) -> list:
    buckets = {}
    for i, q in enumerate(qids):
        buckets.setdefault(group_of.get(q, q), []).append(i)
    return [np.asarray(v, dtype=np.int64) for v in buckets.values()]


def resample_indices(groups: list, n_boot: int, rng) -> np.ndarray:
    if all(len(g) == 1 for g in groups):
        return rng.integers(0, len(groups), size=(n_boot, len(groups)), dtype=np.int64)
    flat = np.concatenate(groups)
    out = np.empty((n_boot, len(flat)), dtype=np.int64)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        out[b] = np.concatenate([groups[i] for i in pick])
    return out


def ci_from_boot(samples: np.ndarray):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def exact_mcnemar(b: int, c: int) -> float | None:
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


# --------------------------------------------------------------------------
# B01
# --------------------------------------------------------------------------
def run_b01(data: dict, questions: dict, group_of: dict) -> None:
    arms = ("Base", "R", "S", "J")
    cell_names = {"Base": "A00_Base", "S": "A01_S", "R": "A10_R", "J": "A11_J"}
    four_rows, effect_rows = [], []
    pq_rows = []
    plot_rows = []
    for ds in DATASETS:
        qs = list(questions[ds].keys())
        arms_ds = {a: data[ds][a] for a in arms}
        common = [q for q in qs if all(q in arms_ds[a]["verdict"] for a in arms)]
        y = {a: np.array([1.0 if arms_ds[a]["verdict"][q] else 0.0 for q in common])
             for a in arms}
        groups = group_rows(common, group_of[ds])
        rng = np.random.default_rng(SEED)
        idx = resample_indices(groups, N_BOOT, rng)
        yb = {a: y[a][idx].mean(axis=1) for a in arms}
        d_boot = yb["J"] - yb["R"] - yb["S"] + yb["Base"]

        # four cells
        for a in arms:
            led = data[ds]["_ledger"][a]
            m = mean_over(led, ("total_calls", "total_tokens", "total_cost"), qs)
            met = arms_ds[a]["metrics"]
            n_judge = len(arms_ds[a]["verdict"])
            correct = sum(arms_ds[a]["verdict"].values())
            err_rate = met.get("APIErrorRate")
            four_rows.append([
                ds, cell_names[a], len(qs), n_judge, correct,
                fmt(100.0 * correct / n_judge if n_judge else None, 1),
                fmt(100.0 * err_rate, 1) if isinstance(err_rate, (int, float)) else "--",
                fmt(m["total_calls"], 3), fmt(m["total_tokens"], 1),
                fmt(m["total_cost"], 4),
                fmt(100.0 * (met.get("JudgeCoverage") or 0), 1),
            ])

        def add_effect(label, point, lo, hi, b=None, c=None, note=""):
            effect_rows.append([
                ds, label, fmt(point, 2), fmt(lo, 2), fmt(hi, 2), len(common),
                len(groups), "" if b is None else f"{b}/{c}",
                fmt(exact_mcnemar(b, c), 4) if b is not None else "--", note,
            ])

        contrasts = [
            ("R-Base", "R", "Base"),
            ("S-Base", "S", "Base"),
            ("J-R", "J", "R"),
            ("J-S", "J", "S"),
            ("J-Base", "J", "Base"),
        ]
        for label, hi_arm, lo_arm in contrasts:
            diff = y[hi_arm] - y[lo_arm]
            s = diff[idx].mean(axis=1) * 100.0
            lo, hi = ci_from_boot(s)
            b = int(((y[hi_arm] == 0) & (y[lo_arm] == 1)).sum())
            c = int(((y[hi_arm] == 1) & (y[lo_arm] == 0)).sum())
            add_effect(label, 100.0 * diff.mean(), lo, hi, b, c, "描述性，未校正多重比较")
        d = y["J"] - y["R"] - y["S"] + y["Base"]
        int_lo, int_hi = ci_from_boot(100.0 * d_boot)
        add_effect("interaction", 100.0 * d.mean(), int_lo, int_hi,
                   note="主结果；四格同一索引整体重采样")
        model_main = 50.0 * ((y["R"] - y["Base"]) + (y["J"] - y["S"])).mean()
        mm_boot = 50.0 * ((yb["R"] - yb["Base"]) + (yb["J"] - yb["S"]))
        lo, hi = ci_from_boot(mm_boot)
        add_effect("model_main", model_main, lo, hi, note="50×(R−Base+J−S)")
        demo_main = 50.0 * ((y["S"] - y["Base"]) + (y["J"] - y["R"])).mean()
        dm_boot = 50.0 * ((yb["S"] - yb["Base"]) + (yb["J"] - yb["R"]))
        lo, hi = ci_from_boot(dm_boot)
        add_effect("demo_main", demo_main, lo, hi, note="50×(S−Base+J−R)")
        plot_rows += [
            [ds, "interaction", fmt(100.0 * d.mean(), 3),
             fmt(int_lo, 3), fmt(int_hi, 3)],
        ]

        for q in common:
            pq_rows.append([
                q, group_of[ds].get(q, q),
                arms_ds["Base"]["pred"].get(q), int(y["Base"][common.index(q)]),
                arms_ds["R"]["pred"].get(q), int(y["R"][common.index(q)]),
                arms_ds["S"]["pred"].get(q), int(y["S"][common.index(q)]),
                arms_ds["J"]["pred"].get(q), int(y["J"][common.index(q)]),
                int(d[common.index(q)]),
                arms_ds["Base"]["logs"][q].get("backbone"),
                arms_ds["R"]["logs"][q].get("backbone"),
                arms_ds["S"]["logs"][q].get("backbone"),
                arms_ds["J"]["logs"][q].get("backbone"),
                "|".join(arms_ds["Base"]["logs"][q].get("demo_ids") or []),
                "|".join(arms_ds["R"]["logs"][q].get("demo_ids") or []),
                "|".join(arms_ds["S"]["logs"][q].get("demo_ids") or []),
                "|".join(arms_ds["J"]["logs"][q].get("demo_ids") or []),
            ])

    write_table(
        "b01_four_cells",
        ["数据集", "单元", "N_all", "N_judge", "Correct", "Acc%",
         "API错误率%", "调用/题", "token/题", "cost units/题", "judge覆盖%"],
        four_rows, "B01 正式200题四格（模型路由×示例路由）")
    write_table(
        "b01_effects",
        ["数据集", "对比", "Δpp", "CI低", "CI高", "qid数", "图组数",
         "W→C/C→W", "McNemar p(未校正)", "备注"],
        effect_rows, "B01 条件增量、主效应与交互（配对bootstrap 20000次，seed 20261111）")
    write_csv(OUT / "per_question/b01_interaction.csv",
              ["qid", "image_group", "Base_pred", "Base_y", "R_pred", "R_y",
               "S_pred", "S_y", "J_pred", "J_y", "d_i",
               "Base_backbone", "R_backbone", "S_backbone", "J_backbone",
               "Base_demos", "R_demos", "S_demos", "J_demos"], pq_rows)
    write_csv(OUT / "plot_data/b01_interaction.csv",
              ["dataset", "metric", "estimate_pp", "ci_low_pp", "ci_high_pp"], plot_rows)


# --------------------------------------------------------------------------
# B07
# --------------------------------------------------------------------------
def run_b07(data: dict, questions: dict, profiles: dict, group_of: dict) -> None:
    from src.utils.vlm_client import normalize_answer_for_agreement as norm

    sets = ("agree_correct", "agree_wrong", "disagree", "undecidable")
    labels = {"agree_correct": "一致且正确", "agree_wrong": "一致且错误（共同错误）",
              "disagree": "不一致", "undecidable": "不可判"}
    group_rows_out, acc_rows = [], []
    pq_rows, err_rows = [], []
    plot_sizes, plot_acc, plot_forest = [], [], []
    cases = {}
    arm_names = ("J", "R", "S", "Base", "A10_noprobe")
    for ds in DATASETS:
        qs = questions[ds]
        prof = profiles[ds]
        members = {g: [] for g in sets}
        detail = {}
        for qid, q in qs.items():
            p = prof.get(qid)
            answers = (p or {}).get("answers") or []
            slot_ok = (p or {}).get("slot_ok") or [False] * 3
            probe_err = (p or {}).get("probe_error_by_model") or [False] * 3
            slot_valid, slot_norm = [], []
            for i in range(3):
                ok = bool(slot_ok[i]) and not bool(probe_err[i])
                nz = norm(str(answers[i]), q.get("question_type"),
                          q.get("choices") or None) if (ok and i < len(answers)) else ""
                slot_valid.append(ok)
                slot_norm.append(nz if ok else "")
            valid_norm = [z for z in slot_norm if z]
            gt_norm = norm(str(q.get("answer")), q.get("question_type"),
                           q.get("choices") or None)
            reason = ""
            if len(valid_norm) < 2:
                grp, reason = "undecidable", "有效probe槽<2"
            elif len(set(valid_norm)) == 1:
                common = valid_norm[0]
                if not gt_norm:
                    grp, reason = "undecidable", "标准答案无法归一化"
                elif common == gt_norm:
                    grp = "agree_correct"
                else:
                    grp = "agree_wrong"
            else:
                grp = "disagree"
            members[grp].append(qid)
            detail[qid] = {"group": grp, "reason": reason, "valid_norm": valid_norm,
                           "slot_norm": slot_norm, "slot_valid": slot_valid,
                           "gt_norm": gt_norm, "profile": p, "question": q,
                           "common_answer": valid_norm[0] if grp in
                           ("agree_correct", "agree_wrong") else None}
        # B07 grouping must partition all 200 questions.
        assert sum(len(v) for v in members.values()) == len(qs), ds

        for grp in sets:
            qids = members[grp]
            n = len(qids)
            n_valid_dist = {}
            for qid in qids:
                k = len(detail[qid]["valid_norm"])
                n_valid_dist[k] = n_valid_dist.get(k, 0) + 1
            agree3 = sum(1 for qid in qids
                         if len(detail[qid]["valid_norm"]) == 3 and
                         detail[qid]["group"] in ("agree_correct", "agree_wrong"))
            agree2 = sum(1 for qid in qids
                         if len(detail[qid]["valid_norm"]) == 2 and
                         detail[qid]["group"] in ("agree_correct", "agree_wrong"))
            row = [ds, labels[grp], n, fmt(100.0 * n / len(qs), 1),
                   "；".join(f"{k}槽:{v}" for k, v in sorted(n_valid_dist.items())) or "--",
                   agree3, agree2]
            accs = {}
            for arm in arm_names:
                arm_d = data[ds][arm]
                judged = [q for q in qids if q in arm_d["verdict"]]
                corr = sum(arm_d["verdict"][q] for q in judged)
                accs[arm] = (corr / len(judged)) if judged else None
                row += [corr, len(judged), fmt(pct(accs[arm]), 1)]
            # paired NoProbe-J and R-J inside the group
            pair_degenerate = False
            for ref, other in (("J", "A10_noprobe"), ("J", "R")):
                both = [q for q in qids if q in data[ds][ref]["verdict"]
                        and q in data[ds][other]["verdict"]]
                if both:
                    yj = np.array([1.0 if data[ds][ref]["verdict"][q] else 0.0 for q in both])
                    yo = np.array([1.0 if data[ds][other]["verdict"][q] else 0.0 for q in both])
                    diff = yo.mean() - yj.mean()
                    rng = np.random.default_rng(SEED)
                    boot = []
                    for _ in range(N_BOOT):
                        idxb = rng.integers(0, len(both), size=len(both))
                        boot.append(yo[idxb].mean() - yj[idxb].mean())
                    lo, hi = ci_from_boot(100.0 * np.asarray(boot))
                    wc = int(((yo == 1) & (yj == 0)).sum())
                    cw = int(((yo == 0) & (yj == 1)).sum())
                    row += [fmt(100.0 * diff, 1), fmt(lo, 1), fmt(hi, 1),
                            f"{wc}/{cw}"]
                    if wc + cw == 0:
                        pair_degenerate = True
                    if n >= 5:
                        plot_forest.append([ds, labels[grp], ARM_LABEL[other],
                                            fmt(100.0 * diff, 2), fmt(lo, 2),
                                            fmt(hi, 2), n])
                else:
                    row += ["--", "--", "--", "--"]
            service_fallback = sum(
                1 for q in qids
                if (data[ds]["J"]["traces"].get(q) or {}).get("empty_fallback"))
            if n == 0:
                note = "空组：Acc/CI不适用"
            elif n < 5:
                note = "n<5，区间不可解释"
            elif pair_degenerate:
                note = "无翻转，区间退化；不作等价证据"
            elif grp == "undecidable":
                note = "含有效槽<2或GT无法归一化"
            else:
                note = ""
            row += ["不适用/未实现", service_fallback, note]
            group_rows_out.append(row)
            acc_rows.append([ds, labels[grp], n,
                             fmt(pct(accs["J"]), 1), fmt(pct(accs["R"]), 1),
                             fmt(pct(accs["A10_noprobe"]), 1)])
            plot_sizes.append([ds, labels[grp], n, fmt(100.0 * n / len(qs), 1)])
            plot_acc.append([ds, labels[grp], n, fmt(pct(accs["J"]), 2),
                             fmt(pct(accs["R"]), 2), fmt(pct(accs["A10_noprobe"]), 2)])

        # per-question table
        for qid in qs:
            det = detail[qid]
            row = [qid, det["group"], det["reason"],
                   "|".join(str(a) for a in (det["profile"] or {}).get("answers") or []),
                   "|".join(det["slot_norm"]),
                   "|".join("1" if v else "0" for v in det["slot_valid"]),
                   qs[qid].get("answer"), det["gt_norm"]]
            for arm in arm_names:
                arm_d = data[ds][arm]
                row += [arm_d["pred"].get(qid),
                        "" if qid not in arm_d["verdict"] else int(arm_d["verdict"][qid])]
            jlog = data[ds]["J"]["logs"].get(qid) or {}
            jtrace = data[ds]["J"]["traces"].get(qid) or {}
            row += [jlog.get("backbone"), "|".join(jlog.get("demo_ids") or []),
                    int((det["profile"] or {}).get("n_valid") or 0),
                    (det["profile"] or {}).get("agreement"),
                    int(sum((jtrace.get("stage_errors") or {}).values())),
                    jtrace.get("synthesis_answer_source"),
                    bool(jtrace.get("empty_fallback")),
                    bool(jlog.get("runtime_cache_hit"))]
            pq_rows.append(row)

        # common-error evidence table + case files
        for qid in sorted(members["agree_wrong"]):
            det = detail[qid]
            q = qs[qid]
            prof_q = det["profile"] or {}
            jlog = data[ds]["J"]["logs"].get(qid) or {}
            z = jlog.get("z_route")
            nearest_id, nearest_d, spread = "", None, None
            try:
                zarr = np.asarray(z, dtype=float)
                if zarr.ndim == 1 and (P1 / ds / "Z.npy").is_file():
                    Z = np.load(P1 / ds / "Z.npy")
                    d = np.linalg.norm(Z - zarr[None, :], axis=1)
                    k = int(np.argmin(d))
                    anchors = load_json(P1 / ds / "anchor_questions.json")
                    nearest_id = anchors[k].get("qid") if k < len(anchors) else str(k)
                    nearest_d = float(d[k])
                    spread = float(np.std(zarr))
            except Exception:
                pass
            conf = prof_q.get("confidences") or []
            err_rows.append([
                ds, qid, det["common_answer"], q.get("answer"), det["gt_norm"],
                "|".join(str(a) for a in prof_q.get("answers") or []),
                "|".join(fmt(float(c), 3) for c in conf),
                prof_q.get("agreement"), prof_q.get("entropy"),
                jlog.get("backbone"), "|".join(jlog.get("demo_ids") or []),
                nearest_id, fmt(nearest_d, 3), fmt(spread, 3),
                data[ds]["J"]["pred"].get(qid),
                data[ds]["A10_noprobe"]["pred"].get(qid),
            ])
            cases.setdefault(ds, []).append(qid)

    write_table(
        "b07_groups",
        ["数据集", "组", "n", "占200%", "有效槽分布", "3槽一致", "2槽一致",
         "J Correct", "J 已判", "J Acc%", "R Correct", "R 已判", "R Acc%",
         "S Correct", "S 已判", "S Acc%", "Base Correct", "Base 已判", "Base Acc%",
         "NoProbe Correct", "NoProbe 已判", "NoProbe Acc%",
         "NoProbe−J Δpp", "CI低", "CI高", "NoProbe W→C/C→W",
         "R−J Δpp", "CI低", "CI高", "R W→C/C→W", "回退率",
         "service_fallback_n", "备注"],
        group_rows_out, "B07 按probe有效归一化答案分四组（组内配对bootstrap）")
    write_csv(OUT / "per_question/b07_probe_groups.csv",
              ["qid", "group", "undecidable_reason",
               "probe_answers", "probe_normalized", "slot_valid",
               "gt_raw", "gt_normalized",
               "J_pred", "J_y", "R_pred", "R_y", "S_pred", "S_y",
               "Base_pred", "Base_y", "A10_pred", "A10_y",
               "J_backbone", "J_demos", "n_valid", "agreement",
               "stage_error_n", "synthesis_answer_source", "empty_fallback",
               "runtime_cache_hit"], pq_rows)
    write_csv(OUT / "tables/b07_common_errors.csv",
              ["dataset", "qid", "common_answer", "gt_raw", "gt_normalized",
               "probe_answers", "probe_confidences", "agreement", "entropy",
               "J_backbone", "J_demos", "nearest_anchor_qid", "nearest_distance",
               "coord_spread", "J_pred", "NoProbe_pred"], err_rows)
    write_csv(OUT / "plot_data/b07_group_sizes.csv",
              ["dataset", "group", "n", "share_pct"], plot_sizes)
    write_csv(OUT / "plot_data/b07_group_accuracy.csv",
              ["dataset", "group", "n", "J_acc", "R_acc", "NoProbe_acc"], plot_acc)
    write_csv(OUT / "plot_data/b07_group_forest.csv",
              ["dataset", "group", "contrast", "delta_pp", "ci_low", "ci_high", "n"],
              plot_forest)

    # case files: first two common-error qids per dataset, evidence only
    for ds, qids in cases.items():
        for qid in qids[:2]:
            q = questions[ds][qid]
            p = profiles[ds].get(qid) or {}
            jlog = data[ds]["J"]["logs"].get(qid) or {}
            jtrace = data[ds]["J"]["traces"].get(qid) or {}
            atrace = data[ds]["A10_noprobe"]["traces"].get(qid) or {}
            lines = [
                f"# B07 共同错误案例 {ds} {qid}", "",
                f"- 图像路径：`{q.get('image_path')}`",
                f"- 题目类型：{q.get('question_type')}",
                f"- 标准答案：`{q.get('answer')}`",
                f"- probe原始答案：{json.dumps(p.get('answers'), ensure_ascii=False)}",
                f"- slot_ok：{p.get('slot_ok')}；probe_error：{p.get('probe_error_by_model')}",
                f"- probe置信度：{p.get('confidences')}；agreement={p.get('agreement')}；"
                f"entropy={p.get('entropy')}",
                f"- 共同答案（归一化）：`{norm(str((p.get('answers') or [''])[0]), q.get('question_type'), q.get('choices') or None)}`",
                f"- J答案：`{data[ds]['J']['pred'].get(qid)}`；"
                f"NoProbe答案：`{data[ds]['A10_noprobe']['pred'].get(qid)}`",
                f"- J选中模型：{jlog.get('backbone')}；demo：{jlog.get('demo_ids')}",
                f"- J trace final_answer：`{jtrace.get('final_answer')}`",
                f"- J stage_calls：{jtrace.get('stage_calls')}；"
                f"stage_errors：{jtrace.get('stage_errors')}",
                f"- NoProbe stage_calls：{atrace.get('stage_calls')}",
                "", "本案例仅用于解释分组，不作为统计功效证据。", "",
            ]
            (OUT / "cases").mkdir(parents=True, exist_ok=True)
            (OUT / "cases" / f"b07_{ds}_{qid}.md").write_text(
                "\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------
# B09
# --------------------------------------------------------------------------
def load_sleep_windows():
    """Kernel-Power 506/507 intervals, cached to summaries/sleep_windows.json."""
    OUT.joinpath("summaries").mkdir(parents=True, exist_ok=True)
    cache = OUT / "summaries/sleep_windows.json"
    if cache.is_file():
        try:
            raw = load_json(cache)
            return [(datetime.fromisoformat(a), datetime.fromisoformat(b))
                    for a, b in raw]
        except Exception:
            pass
    cmd = ("Get-WinEvent -FilterHashtable @{LogName='System'; Id=506,507} "
           "-MaxEvents 300 -ErrorAction SilentlyContinue | "
           "Select-Object @{n='t';e={$_.TimeCreated.ToString('o')}},Id | "
           "ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                             capture_output=True, text=True, timeout=90)
        events = json.loads(out.stdout or "[]")
        if isinstance(events, dict):
            events = [events]
    except Exception:
        events = []
    intervals, start = [], None
    for ev in sorted(events, key=lambda e: e.get("t", "")):
        try:
            t = datetime.fromisoformat(ev["t"])
        except Exception:
            continue
        if int(ev.get("Id")) == 506:
            start = t
        elif int(ev.get("Id")) == 507 and start is not None:
            if t > start:
                intervals.append((start, t))
            start = None
    cache.write_text(json.dumps([[a.isoformat(), b.isoformat()] for a, b in intervals],
                                ensure_ascii=False, indent=1), encoding="utf-8")
    return intervals


def _parse_utc(s):
    if not s:
        return None
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def sleep_flag(times: list, intervals: list):
    """True if any request interval crosses a recorded sleep window."""
    if not times or not intervals:
        return None
    valid = [(t, lat) for t, lat in times if t is not None]
    if not valid:
        return None
    for t, lat in valid:
        end = t + timedelta(seconds=float(lat or 0))
        for a, b in intervals:
            aa = a.astimezone(timezone.utc)
            bb = b.astimezone(timezone.utc)
            if t <= bb and end >= aa:
                return True
    return False


def run_b09(data: dict, questions: dict, profiles: dict) -> None:
    intervals = load_sleep_windows()
    resource_rows, jvnp_rows, latency_rows = [], [], []
    ledger_rows, request_rows = [], []
    plot_acc_cost, plot_stack, plot_calls = [], [], []
    for ds in DATASETS:
        qs = list(questions[ds].keys())
        arms = [a for a in data[ds] if a not in ("_ledger", "_attempts")]
        for arm in arms:
            arm_d = data[ds][arm]
            led = data[ds]["_ledger"].get(arm, {})
            m = mean_over(led, LEDGER_KEYS, qs)
            judged = [q for q in qs if q in arm_d["verdict"]]
            correct = sum(arm_d["verdict"][q] for q in judged)
            acc = correct / len(judged) if judged else None
            coverage = len(led) / len(qs)
            panel = "main" if arm in MAIN_ARMS else "supplement"
            judge_tok = statistics.fmean(
                [float((arm_d["judge"].get(q) or {}).get("tokens_used") or 0)
                 for q in qs])
            judge_cost = statistics.fmean(
                [float((arm_d["judge"].get(q) or {}).get("cost_units") or 0)
                 for q in qs])
            deployment_probe = 0.0 if arm in ("Base", "A10_noprobe") else 3.0
            actual_new_probe = 0.0  # every arm reused the existing test_profiles cache
            note = ""
            if arm == "S":
                note = "S日志缺profile，probe按test_profiles补记"
            if arm == "A10_noprobe":
                note = "A10显式probe_enabled=false，占位profile不计费"
            resource_rows.append([
                ds, ARM_LABEL.get(arm, arm), panel, len(qs), len(judged),
                fmt(100.0 * acc if acc is not None else None, 1),
                fmt(m["probe_calls"], 3), fmt(m["probe_tokens"], 1),
                fmt(m["probe_cost"], 4),
                fmt(m["decision_calls"], 3), fmt(m["decision_tokens"], 1),
                fmt(m["decision_cost"], 4),
                fmt(m["expert_calls"], 3), fmt(m["expert_tokens"], 1),
                fmt(m["expert_cost"], 4),
                fmt(m["synthesis_calls"], 3), fmt(m["synthesis_tokens"], 1),
                fmt(m["synthesis_cost"], 4),
                fmt(m["unallocated_tokens"], 1), fmt(m["unallocated_cost"], 4),
                fmt(m["total_calls"], 3), fmt(m["total_tokens"], 1),
                fmt(m["total_cost"], 4),
                fmt(100.0 * (arm_d["metrics"].get("APIErrorRate") or 0), 1),
                fmt(100.0 * coverage, 1),
                fmt(actual_new_probe, 1), fmt(deployment_probe, 1),
                fmt(judge_tok, 1), fmt(judge_cost, 4), note,
            ])
            if arm in MAIN_ARMS:
                plot_acc_cost.append([ds, ARM_LABEL.get(arm, arm),
                                      fmt(pct(acc), 2),
                                      fmt(m["total_cost"], 4),
                                      fmt(100.0 * (arm_d["metrics"].get("APIErrorRate") or 0), 2)])
                plot_stack.append([
                    ds, ARM_LABEL.get(arm, arm),
                    fmt(m["probe_cost"], 4), fmt(m["decision_cost"], 4),
                    fmt(m["expert_cost"], 4), fmt(m["synthesis_cost"], 4),
                    fmt(m["unallocated_cost"], 4),
                ])
                plot_calls.append([
                    ds, ARM_LABEL.get(arm, arm),
                    fmt(m["probe_calls"], 3),
                    fmt(m["decision_calls"] + m["expert_calls"] + m["synthesis_calls"], 3),
                    fmt(m["probe_tokens"], 1), fmt(m["host_tokens"], 1),
                ])
            # latency quality
            times = []
            by_qid = {}
            for rec in arm_d["attempts"]:
                t = _parse_utc(rec.get("time_utc"))
                by_qid.setdefault(str(rec.get("qid")), []).append(
                    (t, float(rec.get("latency") or 0)))
            sleep_hits = 0
            unknown = 0
            trusted_vals = []
            raw_vals = []
            for q in qs:
                row = led.get(q)
                if row is None:
                    continue
                raw = row["total_latency"]
                raw_vals.append(raw)
                if not by_qid:
                    unknown += 1
                    continue
                flag = sleep_flag(by_qid.get(q, []), intervals)
                if flag is None:
                    unknown += 1
                elif flag:
                    sleep_hits += 1
                else:
                    trusted_vals.append(raw)
            def pctl(vals, p):
                return float(np.percentile(vals, p)) if vals else None
            latency_rows.append([
                ds, ARM_LABEL.get(arm, arm), len(raw_vals),
                fmt(statistics.fmean(raw_vals) if raw_vals else None, 1),
                fmt(pctl(raw_vals, 50), 1), fmt(pctl(raw_vals, 95), 1),
                sleep_hits, unknown, len(trusted_vals),
                fmt(statistics.fmean(trusted_vals) if trusted_vals else None, 1),
                fmt(pctl(trusted_vals, 50), 1), fmt(pctl(trusted_vals, 95), 1),
                (f"已记录待机窗口{len(intervals)}个；"
                 "延迟为probe+host累计服务时间，非端到端"),
            ])
            for q in qs:
                row = led.get(q)
                if row is None:
                    continue
                ledger_rows.append([
                    ds, ARM_LABEL.get(arm, arm), q,
                    int(arm_d["verdict"].get(q)) if q in arm_d["verdict"] else "",
                    row["probe_calls"], fmt(row["probe_tokens"], 1),
                    fmt(row["probe_cost"], 4), fmt(row["probe_latency"], 3),
                    row["decision_calls"], fmt(row["decision_tokens"], 1),
                    fmt(row["decision_cost"], 4),
                    row["expert_calls"], fmt(row["expert_tokens"], 1),
                    fmt(row["expert_cost"], 4),
                    row["synthesis_calls"], fmt(row["synthesis_tokens"], 1),
                    fmt(row["synthesis_cost"], 4),
                    fmt(row["unallocated_tokens"], 1) if row["unallocated_tokens"] is not None else "",
                    fmt(row["unallocated_cost"], 4) if row["unallocated_cost"] is not None else "",
                    fmt(row["total_calls"], 3), fmt(row["total_tokens"], 1),
                    fmt(row["total_cost"], 4), fmt(row["total_latency"], 3),
                    int(row["retry_count"]), int(row["stage_error_n"]),
                    int(deployment_probe), int(actual_new_probe),
                ])
            for rec in arm_d["attempts"]:
                t = _parse_utc(rec.get("time_utc"))
                q = str(rec.get("qid"))
                flag = sleep_flag(by_qid.get(q, []), intervals) if by_qid else None
                request_rows.append([
                    ds, ARM_LABEL.get(arm, arm), q, rec.get("role"),
                    rec.get("status"), rec.get("model"), rec.get("provider"),
                    rec.get("tokens"), fmt(float(rec.get("cost_units") or 0), 4),
                    fmt(float(rec.get("latency") or 0), 3),
                    t.isoformat() if t else "",
                    "" if flag is None else int(flag),
                ])

        # J vs NoProbe paired comparison
        j, npb = data[ds]["J"], data[ds]["A10_noprobe"]
        both = [q for q in qs if q in j["verdict"] and q in npb["verdict"]]
        yj = np.array([1.0 if j["verdict"][q] else 0.0 for q in both])
        yn = np.array([1.0 if npb["verdict"][q] else 0.0 for q in both])
        diff = yn - yj
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(both), size=(N_BOOT, len(both)))
        ci = ci_from_boot(100.0 * diff[idx].mean(axis=1))
        led_j, led_n = data[ds]["_ledger"]["J"], data[ds]["_ledger"]["A10_noprobe"]
        res_ci = {}
        for key in ("total_cost", "total_tokens", "total_calls"):
            jv = np.array([led_j[q][key] for q in both])
            nv = np.array([led_n[q][key] for q in both])
            d = nv - jv
            res_ci[key] = (float(d.mean()),) + ci_from_boot(d[idx].mean(axis=1))
            meanj = float(jv.mean())
            sav = 100.0 * (meanj - float(nv.mean())) / meanj
            boot_j = jv[idx].mean(axis=1)
            boot_n = nv[idx].mean(axis=1)
            res_ci[key + "_saving"] = (sav,) + ci_from_boot(
                100.0 * (boot_j - boot_n) / boot_j)
        wc = int(((yn == 1) & (yj == 0)).sum())
        cw = int(((yn == 0) & (yj == 1)).sum())
        jvnp_rows.append([
            ds, len(both), fmt(100.0 * yj.mean(), 1), fmt(100.0 * yn.mean(), 1),
            fmt(100.0 * diff.mean(), 1), fmt(ci[0], 1), fmt(ci[1], 1),
            f"{wc}/{cw}", fmt(exact_mcnemar(wc, cw), 4),
            fmt(res_ci["total_cost"][0], 4), fmt(res_ci["total_cost"][1], 4),
            fmt(res_ci["total_cost"][2], 4), fmt(res_ci["total_cost_saving"][0], 1),
            fmt(res_ci["total_cost_saving"][1], 1), fmt(res_ci["total_cost_saving"][2], 1),
            fmt(res_ci["total_tokens"][0], 1), fmt(res_ci["total_tokens_saving"][0], 1),
            fmt(res_ci["total_tokens_saving"][1], 1), fmt(res_ci["total_tokens_saving"][2], 1),
            fmt(res_ci["total_calls"][0], 3), fmt(res_ci["total_calls_saving"][0], 1),
            fmt(res_ci["total_calls_saving"][1], 1), fmt(res_ci["total_calls_saving"][2], 1),
            "cost units=模型因子×tokens/1000；非货币账单",
        ])

    write_table(
        "b09_online_resources",
        ["数据集", "方法", "面板", "N", "已判", "Acc%",
         "probe调用/题", "probe token/题", "probe cost/题",
         "decision调用", "decision token", "decision cost",
         "expert调用", "expert token", "expert cost",
         "synthesis调用", "synthesis token", "synthesis cost",
         "未分配token/题", "未分配cost/题",
         "总调用/题", "总token/题", "总cost/题",
         "API错误率%", "资源覆盖%", "实际新增probe/题", "部署等价probe/题",
         "judge token/题", "judge cost/题", "备注"],
        resource_rows, "B09 在线资源账（200题分母；probe+三host阶段）")
    write_table(
        "b09_j_vs_noprobe",
        ["数据集", "配对n", "J Acc%", "NoProbe Acc%", "Δpp", "CI低", "CI高",
         "W→C/C→W", "McNemar p(未校正)",
         "cost差(NoProbe−J)", "CI低", "CI高", "cost节省%", "CI低", "CI高",
         "token差", "token节省%", "CI低", "CI高",
         "调用差", "调用节省%", "CI低", "CI高", "单位说明"],
        jvnp_rows, "B09 J vs A10 NoProbe（逐题配对bootstrap）")
    write_table(
        "b09_latency_quality",
        ["数据集", "方法", "raw_n", "raw均值s", "raw P50", "raw P95",
         "确认跨待机n", "待机未知n", "可信n", "可信均值s", "可信P50", "可信P95",
         "说明"],
        latency_rows, "B09 延迟原始值与待机筛选（累计服务时间）")
    write_csv(OUT / "per_question/b09_resource_ledger.csv",
              ["dataset", "arm", "qid", "correct",
               "probe_calls", "probe_tokens", "probe_cost", "probe_latency",
               "decision_calls", "decision_tokens", "decision_cost",
               "expert_calls", "expert_tokens", "expert_cost",
               "synthesis_calls", "synthesis_tokens", "synthesis_cost",
               "unallocated_tokens", "unallocated_cost",
               "total_calls", "total_tokens", "total_cost", "total_latency",
               "retry_count", "stage_error_n",
               "deployment_probe_calls", "actual_new_probe_calls"], ledger_rows)
    if request_rows:
        write_csv(OUT / "per_question/b09_request_ledger.csv",
                  ["dataset", "arm", "qid", "role", "status", "model", "provider",
                   "tokens", "cost_units", "latency_s", "time_utc",
                   "sleep_overlap"], request_rows)
    write_csv(OUT / "plot_data/b09_accuracy_cost.csv",
              ["dataset", "arm", "acc_pct", "cost_per_q", "api_error_pct"],
              plot_acc_cost)
    write_csv(OUT / "plot_data/b09_cost_stack.csv",
              ["dataset", "arm", "probe", "decision", "expert", "synthesis",
               "unallocated"], plot_stack)
    write_csv(OUT / "plot_data/b09_calls_tokens.csv",
              ["dataset", "arm", "probe_calls", "host_calls",
               "probe_tokens", "host_tokens"], plot_calls)


# --------------------------------------------------------------------------
# B04 rank results (new runs; reference rank reuses formal J)
# --------------------------------------------------------------------------
def holm_adjust(pvals: list) -> list:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for pos, i in enumerate(order):
        val = min(1.0, (m - pos) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


def run_b04_rank(questions: dict, profiles: dict) -> None:
    rows, pq_rows, plot_rows, energy_rows = [], [], [], []
    comparisons = []  # (ds, r, p, row_index)
    for ds in DATASETS:
        ref = load_arm(FORMAL / ds / "Cantor/rep01", "J")
        for r in RANKS:
            meta_p = ROOT / f"outputs/pilot/b04_rank_20261109/phase1/{ds}/r{r}/svd_summary.json"
            meta = load_json(meta_p) if meta_p.is_file() else {}
            energy_rows.append([ds, r, fmt(100 * meta.get("energy_retained"), 3)
                                if meta.get("energy_retained") is not None else "--",
                                fmt(meta.get("reconstruction_mse"), 6)
                                if meta.get("reconstruction_mse") is not None else "--"])
            is_ref = r == REF_RANK[ds]
            cell = FORMAL / ds / "Cantor/rep01" if is_ref else B04 / ds / f"r{r}/rep01"
            arm = load_arm(cell, "J")
            if arm is None:
                rows.append([ds, r, fmt(100 * meta.get("energy_retained"), 1)
                             if meta.get("energy_retained") is not None else "--",
                             fmt(meta.get("reconstruction_mse"), 4)
                             if meta.get("reconstruction_mse") is not None else "--",
                             0, "--", "--", "--", "--", "--", "--", "--",
                             "--", "--", "--", "--", "--", "--",
                             "未完成，不填未运行值"])
                plot_rows.append([ds, r, "", "", "", "", "", "", 1 if is_ref else 0, 0])
                continue
            qids = [q for q in questions[ds] if q in arm["verdict"]]
            common = [q for q in qids if q in ref["verdict"]]
            led = build_ledger(arm, profiles[ds], common, "J")
            ref_led = build_ledger(ref, profiles[ds], common, "J")
            n_j = len(common)
            y = np.array([1.0 if arm["verdict"][q] else 0.0 for q in common])
            yr = np.array([1.0 if ref["verdict"][q] else 0.0 for q in common])
            corr = int(y.sum())
            ref_corr = int(yr.sum())
            acc = 100.0 * corr / n_j if n_j else None
            delta = 100.0 * (y.mean() - yr.mean()) if n_j else None
            rng = np.random.default_rng(SEED)
            idx = rng.integers(0, n_j, size=(N_BOOT, n_j)) if n_j else None
            if n_j:
                dci = ci_from_boot(100.0 * (y[idx].mean(axis=1) - yr[idx].mean(axis=1)))
                aci = ci_from_boot(100.0 * y[idx].mean(axis=1))
            else:
                dci = aci = (None, None)
            fixed = int(((y == 1) & (yr == 0)).sum())
            broke = int(((y == 0) & (yr == 1)).sum())
            model_ch = sum(arm["logs"][q].get("backbone") != ref["logs"][q].get("backbone")
                           for q in common)
            demo_set_ch = sum(set(arm["logs"][q].get("demo_ids") or []) !=
                              set(ref["logs"][q].get("demo_ids") or []) for q in common)
            order_ch = sum(list(arm["logs"][q].get("demo_ids") or []) !=
                           list(ref["logs"][q].get("demo_ids") or []) for q in common)
            res = mean_over(led, ("total_calls", "total_tokens", "total_cost"), common)
            stage_err_q = sum(1 for q in common
                              if any(((arm["traces"].get(q) or {})
                                      .get("stage_errors") or {}).values()))
            p_mcn = exact_mcnemar(broke, fixed)
            note = "参考秩，复用正式J" if is_ref else ""
            if n_j < len(questions[ds]):
                note = (note + "；" if note else "") + f"未判{len(questions[ds]) - n_j}题"
            if r == 6:
                note = (note + "；" if note else "") + "r6为全秩SVD点，非路由Raw"
            rows.append([ds, r, fmt(100 * meta.get("energy_retained"), 1)
                         if meta.get("energy_retained") is not None else "--",
                         fmt(meta.get("reconstruction_mse"), 4)
                         if meta.get("reconstruction_mse") is not None else "--",
                         n_j, corr, fmt(acc, 1), fmt(delta, 1),
                         fmt(dci[0], 1), fmt(dci[1], 1), f"{fixed}/{broke}",
                         model_ch, demo_set_ch, order_ch,
                         fmt(res["total_calls"], 3), fmt(res["total_tokens"], 1),
                         fmt(res["total_cost"], 4), stage_err_q, note])
            if not is_ref and p_mcn is not None:
                comparisons.append([ds, r, p_mcn, len(rows) - 1])
            plot_rows.append([ds, r, fmt(acc, 2), fmt(aci[0], 2), fmt(aci[1], 2),
                              fmt(delta, 2), fmt(dci[0], 2), fmt(dci[1], 2),
                              int(is_ref), n_j])
            for q in common:
                row = led[q]
                pq_rows.append([
                    ds, r, q, arm["gt"].get(q), arm["pred"].get(q),
                    int(arm["verdict"][q]), arm["logs"][q].get("backbone"),
                    "|".join(arm["logs"][q].get("demo_ids") or []),
                    fmt(row["total_calls"], 3), fmt(row["total_tokens"], 1),
                    fmt(row["total_cost"], 4), int(row["stage_error_n"]),
                    int(row["retry_count"]), int(is_ref),
                ])

    pvals = [c[2] for c in comparisons]
    adj = holm_adjust(pvals)
    for (ds, r, p_mcn, ri), a in zip(comparisons, adj):
        rows[ri].append(fmt(p_mcn, 4))
        rows[ri].append(fmt(a, 4))
    for row in rows:
        if len(row) == 19:
            row.extend(["--", "--"])

    write_table(
        "b04_rank_results",
        ["数据集", "r", "能量%", "重构MSE", "已判N", "Correct", "Acc%",
         "Δpp vs参考秩", "CI低", "CI高", "W→C/C→W", "模型改变", "demo集合改变",
         "顺序改变", "调用/题", "token/题", "cost/题", "阶段错误题数",
         "备注", "McNemar p(10项family)", "Holm校正p"],
        rows, "B04 正式200题SVD秩扫描（参考秩复用正式J）")
    write_csv(OUT / "per_question/b04_rank.csv",
              ["dataset", "r", "qid", "gt", "prediction", "correct", "backbone",
               "demo_ids", "calls", "tokens", "cost_units", "stage_error_n",
               "retry_count", "is_reference"], pq_rows)
    write_csv(OUT / "plot_data/b04_rank_accuracy.csv",
              ["dataset", "r", "acc_pct", "acc_ci_low", "acc_ci_high",
               "delta_pp", "delta_ci_low", "delta_ci_high", "is_reference",
               "n_judged"], plot_rows)
    write_csv(OUT / "plot_data/b04_energy_reconstruction.csv",
              ["dataset", "r", "energy_pct", "reconstruction_mse"], energy_rows)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def main() -> int:
    for sub in ("tables", "per_question", "plot_data", "summaries", "cases", "figures"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    questions, profiles, group_of = {}, {}, {}
    for ds in DATASETS:
        qlist = load_json(TEST / ds / "test_questions.json")
        questions[ds] = {str(q["qid"]): q for q in qlist}
        profiles[ds] = load_profiles(ds)
        group_of[ds] = {str(q["qid"]): str((q.get("metadata") or {}).get("pid")
                                           or q["qid"]) for q in qlist}

    data = {}
    for ds in DATASETS:
        data[ds] = {}
        for arm in ("Base", "R", "S", "J", "A10_noprobe",
                    "A01_FullJ_fixedDemo", "A01_Raw_fixedDemo", "A04_kappa0"):
            got = load_arm(arm_dir(ds, arm), arm)
            if got is not None:
                data[ds][arm] = got
        a03 = load_arm(ABL / ds / "Cantor/random_anchor/rep01", "J")
        if a03 is not None:
            data[ds]["A03_RandomAnchor"] = a03
        for r in RANKS:
            if r == REF_RANK[ds]:
                continue
            cell = B04 / ds / f"r{r}/rep01"
            got = load_arm(cell, "J")
            if got is not None and len(got["verdict"]) == len(questions[ds]):
                data[ds][f"B04_r{r}"] = got
        # ledgers
        data[ds]["_ledger"] = {}
        qids = list(questions[ds].keys())
        for arm, arm_d in list(data[ds].items()):
            if arm.startswith("_"):
                continue
            data[ds]["_ledger"][arm] = build_ledger(arm_d, profiles[ds], qids, arm)

    run_b01(data, questions, group_of)
    run_b07(data, questions, profiles, group_of)
    run_b09(data, questions, profiles)
    run_b04_rank(questions, profiles)

    # sources + completion status
    sources = {
        "generated_by": "scripts/analysis/summarize_selected_analysis200.py",
        "test_questions": {ds: str(TEST / ds / "test_questions.json") for ds in DATASETS},
        "test_profiles": {ds: str(P1 / ds / "test_profiles.json") for ds in DATASETS},
        "formal_main": {
            arm: str(FORMAL / "<ds>/Cantor/rep01") for arm in ("Base", "R", "S", "J")},
        "formal_ablation": {
            arm: str(ABL / "<ds>/Cantor/original_space/rep01")
            for arm in ("A10_noprobe", "A01_FullJ_fixedDemo",
                        "A01_Raw_fixedDemo", "A04_kappa0")},
        "a03_random_anchor": str(ABL / "<ds>/Cantor/random_anchor/rep01"),
        "b04_new_runs": str(B04 / "<ds>/r<r>/rep01"),
        "reuse_notes": [
            "B01复用formal_v5 Base/R/S/J，未新跑推理",
            "B07分组用phase1_cantor_v3原test_profiles，未新增probe调用",
            "B09的S probe从test_profiles按qid补记；A10按probe_enabled=false计0",
            "B04参考秩MathVista r4/ScienceQA r3直接复用正式J；其余秩为本批新run",
        ],
        "judge": "judge_verdicts/<arm>.jsonl，两条目按dataset+qid关联",
    }
    (OUT / "summaries/sources.json").write_text(
        json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")

    b04_status = {}
    for ds in DATASETS:
        b04_status[ds] = {}
        for r in RANKS:
            if r == REF_RANK[ds]:
                b04_status[ds][f"r{r}"] = "reference_reused_formal_J"
                continue
            cell = B04 / ds / f"r{r}/rep01"
            done = (cell / "experiment_results.json").is_file()
            n = len(data[ds].get(f"B04_r{r}", {}).get("verdict", {}))
            b04_status[ds][f"r{r}"] = ("complete" if done and n == 200
                                       else f"incomplete_judged_{n}")
    completion = {
        "date": "2026-11-11",
        "inference": {"B01": "reused_formal", "B07": "no_new_inference",
                      "B09": "reused_formal", "B04": b04_status},
        "judging": {"B04": b04_status},
        "offline_summary": {
            "B01": True, "B07": True, "B09": True,
            "B04_spectrum_stability": (OUT / "tables/b04_stability.csv").is_file(),
            "B04_rank_results": (OUT / "tables/b04_rank_results.csv").is_file(),
        },
        "figures": (OUT / "figures/captions.md").is_file(),
        "limitations": [
            "κ0第二套2×2未做：无固定模型选例κ0格，不能与A04单格混用",
            "未做预算扫描/SC路径/等费用增强基线，B09仅固定设置资源拆分",
            "单rep、单套固定probe；不提供多种子标准差",
            "B04空间扰动20次为离线重采样，不是20份生成样本",
            "正式旧run无逐请求时间戳，延迟可信子集主要来自新run",
        ],
    }
    (OUT / "summaries/completion_status.json").write_text(
        json.dumps(completion, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[B01/B07/B09] wrote tables/per_question/plot_data under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
