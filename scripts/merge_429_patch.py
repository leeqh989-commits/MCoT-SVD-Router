# -*- coding: utf-8 -*-
"""Merge the 429 patch run into a copy of the E-A1/E-A4 wave.

Zero API. Copies the original cell tree, replaces per-question records for the
patch qids, and writes a merge report. The original tree is never modified.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.run_phase2 import _runtime_summary  # noqa: E402
SRC = os.path.join(ROOT, "outputs/formal/formal_ablation_ea1_ea4_20261028b")
PATCH = os.path.join(ROOT, "outputs/formal/formal_ablation_ea1_ea4_20261028c_429patch")
DST = os.path.join(ROOT, "outputs/formal/formal_ablation_ea1_ea4_20261028b_patched429")
INPUTS = os.path.join(PATCH, "_inputs")
ARMS = ("E-A1", "E-A4")
CELLS = [("mathvista", "Cantor"), ("mathvista", "CoT_SC"),
         ("scienceqa", "Cantor"), ("scienceqa", "CoT_SC")]


def jl(path):
    return [json.loads(l) for l in io.open(path, encoding="utf-8") if l.strip()]


def wl(path, rows):
    with io.open(path, "w", encoding="utf-8") as s:
        for r in rows:
            s.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_id(cell_dir):
    return json.load(io.open(os.path.join(cell_dir, "run_manifest.json"), encoding="utf-8"))["run_id"]


def replace_rows(orig_rows, patch_rows, arm, qids, key_fields=("qid",)):
    patch_by = {tuple(r[k] for k in key_fields): r for r in patch_rows if r.get("group") == arm}
    replaced, missing = [], []
    out = []
    for r in orig_rows:
        if r.get("group") != arm:
            out.append(r)
            continue
        key = tuple(r[k] for k in key_fields)
        if r["qid"] in qids and key in patch_by:
            out.append(patch_by[key])
            replaced.append(r["qid"])
        else:
            if r["qid"] in qids:
                missing.append(r["qid"])
            out.append(r)
    return out, replaced, missing


def rebuild_metrics(metrics_path, arm_stream, verdicts, patch_note):
    """Rewrite one arm's metrics entry from the merged 200-row streams.

    The copied metrics.json still describes the contaminated run; accuracy,
    judge aggregates and runtime summaries all have to follow the merged rows.
    """
    metrics = json.load(io.open(metrics_path, encoding="utf-8"))
    entry = dict(metrics[arm_stream["arm"]])
    entry.update(_runtime_summary(arm_stream["data"]))

    n = len(verdicts)
    correct = sum(1 for r in verdicts if r.get("is_correct"))
    statuses = {}
    for r in verdicts:
        s = r.get("status", "unknown")
        statuses[s] = statuses.get(s, 0) + 1
    judged = sum(v for k, v in statuses.items() if k == "ok")
    entry.update({
        "NAll": n, "NCorrect": correct,
        "Acc": correct / n if n else 0.0,
        "OperationalAcc": correct / n if n else 0.0,
        "NJudgeCovered": judged,
        "JudgeCoverage": judged / n if n else 0.0,
        "JudgeCoveredAcc": correct / judged if judged else 0.0,
        "JudgeApiErrorRate": (n - judged) / n if n else 0.0,
        "JudgeTokens": sum(int(r.get("tokens_used") or 0) for r in verdicts),
        "JudgeLatencySeconds": sum(float(r.get("latency") or 0.0) for r in verdicts),
        "judge_status_counts": statuses,
        "AverageEndToEndCostUnits": (
            (float(entry.get("AverageOnlineCostUnits") or 0.0) +
             float(entry.get("AverageJudgeCostUnits") or 0.0))
            if entry.get("AverageOnlineCostUnits") is not None else None),
        "patched429": patch_note,
    })
    metrics[arm_stream["arm"]] = entry
    with io.open(metrics_path, "w", encoding="utf-8") as s:
        json.dump(metrics, s, ensure_ascii=False, indent=2)
    return entry


def main():
    report = {"source": os.path.relpath(SRC, ROOT), "patch": os.path.relpath(PATCH, ROOT),
              "destination": os.path.relpath(DST, ROOT), "cells": {}}
    for ds, host in CELLS:
        qid_path = os.path.join(INPUTS, f"{ds}__{host}__qids.json")
        src_dir = os.path.join(SRC, ds, host, "rep01")
        patch_dir = os.path.join(PATCH, ds, host, "rep01")
        dst_dir = os.path.join(DST, ds, host, "rep01")
        if not os.path.isdir(patch_dir):
            # No provider failures in this cell, so the source tree stands as is;
            # copy it over so the patched tree still covers every cell.
            if os.path.isdir(src_dir):
                if os.path.isdir(dst_dir):
                    shutil.rmtree(dst_dir)
                os.makedirs(os.path.dirname(dst_dir), exist_ok=True)
                shutil.copytree(src_dir, dst_dir)
                report["cells"][f"{ds}/{host}"] = {
                    "qids": 0, "note": "no provider failures; cell copied unchanged"}
            print(f"[copy] {ds}/{host}: no patch run, copied unchanged")
            continue
        qids = set(json.load(io.open(qid_path, encoding="utf-8")))
        arm_path = os.path.join(INPUTS, f"{ds}__{host}__fail_by_arm.json")
        fail_by_arm = ({a: set(v) for a, v in json.load(io.open(arm_path, encoding="utf-8")).items()}
                       if os.path.exists(arm_path) else {a: qids for a in ARMS})
        if os.path.isdir(dst_dir):
            shutil.rmtree(dst_dir)
        os.makedirs(os.path.dirname(dst_dir), exist_ok=True)
        shutil.copytree(src_dir, dst_dir)

        src_run, patch_run = run_id(src_dir), run_id(patch_dir)
        cell = {"qids": len(qids), "source_run_id": src_run, "patch_run_id": patch_run, "arms": {}}
        for arm in ARMS:
            arm_qids = fail_by_arm.get(arm, set())
            rec = {"arm_fail_qids": len(arm_qids)}
            merged = {}
            for name in ("predictions", "routing_logs", "cantor_traces"):
                sp = os.path.join(src_dir, "stream", src_run, arm, name + ".jsonl")
                pp = os.path.join(patch_dir, "stream", patch_run, arm, name + ".jsonl")
                dp = os.path.join(dst_dir, "stream", src_run, arm, name + ".jsonl")
                if not (os.path.exists(sp) and os.path.exists(pp)):
                    rec[name] = "skipped-missing-file"
                    continue
                orig = jl(sp)
                patched = jl(pp)
                out, replaced, missing = replace_rows(orig, patched, arm, arm_qids)
                wl(dp, out)
                merged[name] = out
                rec[name] = {"replaced": len(replaced), "missing": sorted(missing)}
            sv = os.path.join(src_dir, "judge_verdicts", arm + ".jsonl")
            pv = os.path.join(patch_dir, "judge_verdicts", arm + ".jsonl")
            dv = os.path.join(dst_dir, "judge_verdicts", arm + ".jsonl")
            if os.path.exists(pv):
                out, replaced, missing = replace_rows(jl(sv), jl(pv), arm, arm_qids)
                wl(dv, out)
                rec["verdicts"] = {"replaced": len(replaced), "missing": sorted(missing)}
                verd = {r["qid"]: bool(r["is_correct"]) for r in out}
                rec["acc"] = sum(verd.values()) / len(verd)
                rec["n"] = len(verd)
                rec["judge_tokens"] = sum(int(r.get("tokens_used") or 0) for r in out)
                rec["judge_latency_s"] = sum(float(r.get("latency") or 0.0) for r in out)
            mpath = os.path.join(dst_dir, "metrics.json")
            if len(merged) == 3 and "verdicts" in rec and os.path.exists(mpath):
                note = {"replaced_qids": rec["verdicts"]["replaced"],
                        "missing": rec["verdicts"]["missing"],
                        "patch_run_id": patch_run}
                entry = rebuild_metrics(mpath, {"arm": arm, "data": merged}, out, note)
                rec["metrics_acc"] = entry["Acc"]
                rec["metrics_api_error_rate"] = entry["APIErrorRate"]
            if "cantor_traces" in merged:
                rec["zero_token_synthesis"] = sum(
                    1 for r in merged["cantor_traces"]
                    if r.get("stage_tokens", {}).get("synthesis", 1) == 0)
            cell["arms"][arm] = rec
        report["cells"][f"{ds}/{host}"] = cell
        print(f"[merged] {ds}/{host}: {cell['qids']} qids",
              {a: cell["arms"][a].get("acc") for a in ARMS})

    os.makedirs(DST, exist_ok=True)
    with io.open(os.path.join(DST, "merge_report.json"), "w", encoding="utf-8") as s:
        json.dump(report, s, ensure_ascii=False, indent=1)
    print("wrote", os.path.join(os.path.relpath(DST, ROOT), "merge_report.json"))


if __name__ == "__main__":
    main()
