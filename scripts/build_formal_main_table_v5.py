"""Merge the formal main results (v5 + CoT main) into one table.

Zero API.  Reads judge verdicts for paired statistics and metrics.json for
accounting fields.  Writes Markdown, JSON and LaTeX under outputs/tables/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V5_ROOT = ROOT / "outputs/formal/formal_v5_fix_20261023"
COT_ROOT = ROOT / "outputs/formal/formal_cot_main_v1_20261026"
OUT_DIR = ROOT / "outputs/tables"
DATASETS = ("mathvista", "scienceqa")
ARMS = ("Base", "R", "S", "J")
CONTRASTS = ("R-Base", "S-Base", "J-Base", "J-R", "J-S")
HOSTS = ("DirectQA", "ordinary_CoT", "CoT_SC", "Cantor")
HOST_LABEL = {"DirectQA": "DirectQA", "ordinary_CoT": "ordinary CoT",
              "CoT_SC": "CoT+SC", "Cantor": "Cantor"}
HOST_ROOT = {"DirectQA": V5_ROOT, "Cantor": V5_ROOT,
             "ordinary_CoT": COT_ROOT, "CoT_SC": COT_ROOT}
N_BOOT = 20000
RNG = np.random.default_rng(20261026)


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


def bootstrap_ci(a: np.ndarray, b: np.ndarray) -> tuple[list[float], list[float]]:
    diff = a - b
    n = diff.size
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    means = diff[idx].mean(axis=1)
    ci90 = np.percentile(means, [5, 95])
    ci95 = np.percentile(means, [2.5, 97.5])
    return [float(ci90[0]), float(ci90[1])], [float(ci95[0]), float(ci95[1])]


def cell(dataset: str, host: str) -> dict:
    d = HOST_ROOT[host] / dataset / host / "rep01"
    run_id = next((d / "stream").iterdir()).name
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    verdicts = {arm: load_verdicts(d / "judge_verdicts" / f"{arm}.jsonl")
                for arm in ARMS}
    qids = sorted(set.intersection(*(set(v) for v in verdicts.values())))
    vec = {arm: np.array([1 if verdicts[arm][q] else 0 for q in qids], dtype=np.int64)
           for arm in ARMS}

    arms = {}
    for arm in ARMS:
        n = len(qids)
        acc = int(vec[arm].sum()) / n
        m = metrics[arm]
        if abs(acc - float(m.get("Acc", acc))) > 5e-4:
            print(f"[warn] {dataset}/{host}/{arm}: verdict acc {acc:.4f} "
                  f"!= metrics Acc {m.get('Acc')}")
        arms[arm] = {
            "acc": acc,
            "n": n,
            "n_correct": int(vec[arm].sum()),
            "operational_acc": m.get("OperationalAcc"),
            "valid_completion_rate": m.get("ValidCompletionRate"),
            "judge_coverage": m.get("JudgeCoverage"),
            "online_cost_per_q": m.get("AverageOnlineCostUnits"),
            "host_calls_per_q": m.get("HostCallsPerQ"),
            "host_tokens_per_q": m.get("HostTokensPerQ"),
            "p50_latency_s": m.get("P50LatencySeconds"),
            "p95_latency_s": m.get("P95LatencySeconds"),
            "parse_success_rate": m.get("ParseSuccessRate"),
            "api_error_rate": m.get("APIErrorRate"),
        }

    contrasts = {}
    for arm in CONTRASTS:
        x, y = arm.split("-")
        a, b = vec[x], vec[y]
        gain = int(((a == 1) & (b == 0)).sum())
        loss = int(((a == 0) & (b == 1)).sum())
        ci90, ci95 = bootstrap_ci(a, b)
        contrasts[arm] = {
            "delta_pp": 100.0 * float(a.mean() - b.mean()),
            "ci90_pp": [100.0 * v for v in ci90],
            "ci95_pp": [100.0 * v for v in ci95],
            "gain": gain,
            "loss": loss,
            "mcnemar_p": mcnemar_exact(gain, loss),
        }

    return {
        "dataset": dataset,
        "host": host,
        "run_id": run_id,
        "run_dir": str(d.relative_to(ROOT)),
        "n": len(qids),
        "arms": arms,
        "contrasts": contrasts,
    }


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "<.0001"
    return f"{p:.3g}"


def md_table(cells: list[dict]) -> list[str]:
    lines = [
        "| Host | Group | Acc | Δ vs Base (pp) | 90% CI (pp) | McNemar p | "
        "Valid % | JudgeCov % | Cost/q | P95 (s) | Calls/q | Tok/q | run_id |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in cells:
        for arm in ARMS:
            a = c["arms"][arm]
            if arm == "Base":
                dlt, ci, p = "0.00", "—", "—"
            else:
                k = f"{arm}-Base"
                ct = c["contrasts"][k]
                dlt = f"{ct['delta_pp']:+.2f}"
                ci = f"[{ct['ci90_pp'][0]:+.2f}, {ct['ci90_pp'][1]:+.2f}]"
                p = fmt_p(ct["mcnemar_p"])
            lines.append(
                f"| {HOST_LABEL[c['host']]} | {arm} | {100*a['acc']:.2f} | {dlt} | "
                f"{ci} | {p} | {100*a['valid_completion_rate']:.2f} | "
                f"{100*a['judge_coverage']:.2f} | {a['online_cost_per_q']:.2f} | "
                f"{a['p95_latency_s']:.1f} | {a['host_calls_per_q']:.2f} | "
                f"{a['host_tokens_per_q']:.0f} | {c['run_id']} |")
    return lines


def md_paired(cells: list[dict]) -> list[str]:
    keys = ("R-Base", "S-Base", "J-Base", "J-R", "J-S")
    lines = [
        "| Dataset | Host | R−Base | S−Base | J−Base | J−R | J−S |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for c in (x for x in cells if x["dataset"] == ds):
            vals = []
            for k in keys:
                ct = c["contrasts"][k]
                vals.append(f"{ct['delta_pp']:+.2f} (p={fmt_p(ct['mcnemar_p'])})")
            lines.append(f"| {'MathVista' if ds == 'mathvista' else 'ScienceQA'}"
                         f" | {HOST_LABEL[c['host']]} | " + " | ".join(vals) + " |")
    return lines


def tex_table(cells: list[dict]) -> str:
    body = []
    for host in HOSTS:
        group_rows = [c for c in cells if c["host"] == host]
        for idx, arm in enumerate(ARMS):
            first = (f"\\multirow{{{len(ARMS)}}}{{*}}{{{HOST_LABEL[host]}}}"
                     if idx == 0 else "")
            parts = [first, f"{arm}"]
            for c in group_rows:
                a = c["arms"][arm]
                if arm == "Base":
                    dlt, ci, p = "0", "--", "--"
                else:
                    ct = c["contrasts"][f"{arm}-Base"]
                    dlt = f"{ct['delta_pp']:+.2f}"
                    ci = f"$[{ct['ci90_pp'][0]:+.2f},{ct['ci90_pp'][1]:+.2f}]$"
                    p = fmt_p(ct["mcnemar_p"])
                parts.extend([f"{100*a['acc']:.2f}", dlt, ci, p,
                              f"{100*a['valid_completion_rate']:.2f}",
                              f"{a['online_cost_per_q']:.2f}",
                              f"{a['p95_latency_s']:.1f}",
                              f"{a['host_calls_per_q']:.2f}",
                              f"{a['host_tokens_per_q']:.0f}"])
            body.append(" & ".join(parts) + " \\\\")
        if host != HOSTS[-1]:
            body.append("\\addlinespace")
    header = (
        "\\begin{table*}[t]\n\\centering\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.2pt}\n\\renewcommand{\\arraystretch}{1.1}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{ll|rrrrrrrrr|rrrrrrrrr}\n\\toprule\n"
        "\\multirow{2}{*}{Host} & \\multirow{2}{*}{Group}\n"
        "& \\multicolumn{9}{c|}{MathVista} & \\multicolumn{9}{c}{ScienceQA-IMG} \\\\\n"
        "\\cmidrule(lr){3-11}\\cmidrule(lr){12-20}\n"
        " & & Acc & $\\Delta$ & CI90 & $p$ & Valid & Cost/q & P95(s) & Calls/q & Tok/q\n"
        "& Acc & $\\Delta$ & CI90 & $p$ & Valid & Cost/q & P95(s) & Calls/q & Tok/q \\\\\n"
        "\\midrule\n")
    footer = (
        "\\bottomrule\n\\end{tabular}%\n}\n"
        "\\caption{Formal main results (protocol \\texttt{calibration\\_v3}, six-model pool, "
        "test200, rep01). DirectQA/Cantor come from the v5 run; ordinary CoT and CoT+SC "
        "come from the CoT main run with the 600-example CoT library. $\\Delta$ is the "
        "question-paired difference against the same-host Base; CI90 is a 20,000-draw "
        "paired bootstrap interval; $p$ is the exact McNemar test. Intervals and $p$ are "
        "uncorrected for multiple comparisons. Cost/q is normalized online cost per "
        "question (probe + retrieval + Host + retries); Calls/q and Tok/q count Host "
        "calls and Host tokens only. The 3-model pool was not run.}\n"
        "\\label{tab:main-results-v5-merged}\n\\end{table*}\n")
    return header + "\n".join(body) + "\n" + footer


def main() -> int:
    cells = [cell(ds, host) for host in HOSTS for ds in DATASETS]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": {
            "protocol": "calibration_v3",
            "model_pool_size": 6,
            "fixed_backbone": "Qwen3-VL-Plus",
            "test_file": "outputs/calibration/cantor_main_v2_image1000/{dataset}/test_questions.json",
            "questions": 200,
            "repetitions": 1,
            "stats": "exact McNemar; 20,000-draw question-level paired bootstrap (90/95%)",
            "multiple_comparison_correction": "none",
            "sources": {
                "DirectQA": "outputs/formal/formal_v5_fix_20261023",
                "Cantor": "outputs/formal/formal_v5_fix_20261023",
                "ordinary_CoT": "outputs/formal/formal_cot_main_v1_20261026",
                "CoT_SC": "outputs/formal/formal_cot_main_v1_20261026",
            },
            "demo_libraries": {
                "DirectQA": "outputs/phase1_cantor_v3",
                "Cantor": "outputs/phase1_cantor_v3",
                "ordinary_CoT": "outputs/phase1_cot_demo600_v1",
                "CoT_SC": "outputs/phase1_cot_demo600_v1",
            },
        },
        "cells": {f"{c['dataset']}/{c['host']}": {
            "run_id": c["run_id"], "run_dir": c["run_dir"], "n": c["n"],
            "arms": c["arms"], "contrasts": c["contrasts"]}
            for c in cells},
    }
    (OUT_DIR / "main_results_v5_merged.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = ["# 正式主表 v5 + CoT（test200，六模型池，rep01）", "",
          "协议 `calibration_v3`，冻结参数与 v5 一致；DirectQA/Cantor 取 v5 正式 run，"
          "ordinary CoT / CoT+SC 取 CoT 主实验 run（600 条 CoT 示例库）。"
          "Δ/CI/p 均为同宿主 Base 的同题配对比较；CI 为 20,000 次按题 bootstrap（90%），"
          "p 为 exact McNemar；**未做多重比较校正**。3-model 池本轮未跑。", ""]
    for ds in DATASETS:
        md.append(f"## {'MathVista' if ds == 'mathvista' else 'ScienceQA-Image1000'}")
        md.append("")
        md.extend(md_table([c for c in cells if c["dataset"] == ds]))
        md.append("")
    md.append("## 配对主比较")
    md.append("")
    md.append("差异单位为 pp；括号内为 exact McNemar 双侧 p。未做多重比较校正；"
              "J−R、J−S 是条件增量，不单独证明模型×示例协同。")
    md.append("")
    md.extend(md_paired(cells))
    md.append("")
    md.append("## 说明")
    md.append("")
    md.append("- Base：固定 Qwen3-VL-Plus；R：仅路由；S：仅示例检索；J：路由 + 联合示例检索。")
    md.append("- Valid = Host 有效完成率；Cost/q = 每问在线成本（含 probe/检索/Host/重试）；"
              "Calls/q、Tok/q 只计 Host 调用与 Host tokens；P95 为在线延迟。")
    md.append("- 单次重复（rep=1），无法分离 run-to-run 采样波动；区间仅反映题目层面的不确定性。")
    md.append("- 四宿主两两之间不是随机化对照，跨宿主行只作描述性比较。")
    (OUT_DIR / "main_results_v5_merged.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")
    (OUT_DIR / "main_results_v5_merged.tex").write_text(
        tex_table(cells) + "\n", encoding="utf-8")

    for c in cells:
        print(f"{c['dataset']:10s} {HOST_LABEL[c['host']]:12s} "
              + " ".join(f"{a}={c['arms'][a]['acc']:.4f}" for a in ARMS)
              + " | J-Base " + f"{c['contrasts']['J-Base']['delta_pp']:+.2f}pp "
              + f"p={c['contrasts']['J-Base']['mcnemar_p']:.3g}")
    print(f"\nwrote {OUT_DIR.relative_to(ROOT)}/main_results_v5_merged.{{md,json,tex}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
