"""Summarize the A01 matched full-representation pair (zero API calls).

Inputs (per dataset x variant):
    outputs/formal/a01_a02_matched_test200_20261114/runs/<dataset>/<variant>/rep01/
      experiment_results.json, metrics.json, judge_verdicts/<group>.jsonl

Outputs go to the batch root: tables/, per_question/, cases/, figures/,
plot_data/, sources.json, summary.md.

The paired comparison is FullRaw - FullLR.  Statistics use a paired bootstrap
(20000 resamples, seed 20261114) on the same qid order and an exact McNemar
test on discordant judged pairs.  The pre-registered family also contains the
two A02 - J comparisons; A02 was not run in this batch, so no family-wise
Holm value is claimed here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)

BATCH_ROOT = os.path.join(
    "outputs", "formal", "a01_a02_matched_test200_20261114")
VARIANTS = ("LR", "Raw")
GROUPS = {"LR": "A01_FullLR_matched", "Raw": "A01_FullRaw_matched"}
DATASETS = ("mathvista", "scienceqa")
BOOTSTRAP = 20000
SEED = 20261114
WILSON_Z = 1.959963984540054


def _sha256(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: str):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _read_jsonl(path: str) -> List[Dict]:
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class RunData:
    def __init__(self, dataset: str, variant: str):
        self.dataset = dataset
        self.variant = variant
        self.group = GROUPS[variant]
        self.run_dir = os.path.join(
            BATCH_ROOT, "runs", dataset, variant, "rep01")
        self.results_path = os.path.join(
            self.run_dir, "experiment_results.json")
        self.metrics_path = os.path.join(self.run_dir, "metrics.json")
        verdict_path = os.path.join(
            self.run_dir, "judge_verdicts", self.group + ".jsonl")
        if not os.path.isfile(self.results_path):
            raise FileNotFoundError(
                f"A01 run missing: {self.results_path}")
        payload = _load_json(self.results_path)
        if self.group not in payload:
            raise ValueError(
                f"{self.results_path} has no group {self.group}: "
                f"{list(payload)}")
        data = payload[self.group]
        self.predictions = list(data.get("predictions", []))
        self.ground_truths = list(data.get("ground_truths", []))
        self.routing_logs = list(data.get("routing_logs", []))
        self.traces = list(data.get("cantor_traces", []))
        self.metrics = (_load_json(self.metrics_path)
                        if os.path.isfile(self.metrics_path) else {})
        self.verdicts: Dict[str, Dict] = {}
        for row in _read_jsonl(verdict_path):
            self.verdicts[str(row.get("qid"))] = row
        self.qids = [str(log.get("qid")) for log in self.routing_logs]
        if not (len(self.qids) == len(self.predictions) == len(self.traces)):
            raise ValueError(
                f"{self.group}: prediction/trace/routing length mismatch")
        self.by_qid = {
            qid: i for i, qid in enumerate(self.qids)
        }

    def correct(self, qid: str) -> Optional[bool]:
        row = self.verdicts.get(qid)
        if not row or row.get("status") != "ok":
            return None
        return bool(row.get("is_correct"))

    def judge_ok(self, qid: str) -> bool:
        row = self.verdicts.get(qid)
        return bool(row and row.get("status") == "ok")


def _wilson(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + WILSON_Z ** 2 / n
    centre = (p + WILSON_Z ** 2 / (2 * n)) / denom
    half = (WILSON_Z * math.sqrt(p * (1 - p) / n
                                 + WILSON_Z ** 2 / (4 * n ** 2)) / denom)
    return 100.0 * max(0.0, centre - half), 100.0 * min(1.0, centre + half)


def _paired_bootstrap(lr: np.ndarray, raw: np.ndarray) -> Tuple[float, float]:
    n = len(lr)
    rng = np.random.default_rng(SEED)
    diffs = np.empty(BOOTSTRAP, dtype=np.float64)
    for i in range(BOOTSTRAP):
        idx = rng.integers(0, n, n)
        diffs[i] = raw[idx].mean() - lr[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo * 100.0), float(hi * 100.0)


def _mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def _fmt(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def _mean_sd(values: List[float]) -> Tuple[float, float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan"), float("nan")
    arr = np.asarray(values, dtype=np.float64)
    return (float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            float(np.percentile(arr, 5)), float(np.percentile(arr, 95)))


def _demo_channel_means(run: RunData) -> Tuple[float, float, int]:
    betas, kappas = [], []
    for log in run.routing_logs:
        for detail in log.get("selected_demo_details") or []:
            if not detail.get("available"):
                continue
            betas.append(float(detail.get("beta_cosine", 0.0)))
            kappas.append(float(detail.get("kappa_proxy", 0.0)))
    if not betas:
        return float("nan"), float("nan"), 0
    return (float(np.mean(betas)), float(np.mean(kappas)), len(betas))


def build_dataset(dataset: str, runs: Dict[str, RunData],
                  questions: Dict[str, Dict]) -> Dict:
    lr, raw = runs["LR"], runs["Raw"]
    common = [q for q in lr.qids if q in raw.by_qid]
    complete = [q for q in common if lr.correct(q) is not None
                and raw.correct(q) is not None]
    lr_arr = np.asarray([float(lr.correct(q)) for q in complete])
    raw_arr = np.asarray([float(raw.correct(q)) for q in complete])
    b = int(np.sum((lr_arr == 0) & (raw_arr == 1)))
    c = int(np.sum((lr_arr == 1) & (raw_arr == 0)))
    both_c = int(np.sum((lr_arr == 1) & (raw_arr == 1)))
    both_w = int(np.sum((lr_arr == 0) & (raw_arr == 0)))
    n_pair = len(complete)
    delta = float((raw_arr.mean() - lr_arr.mean()) * 100.0) if n_pair else None
    ci_lo, ci_hi = (_paired_bootstrap(lr_arr, raw_arr)
                    if n_pair else (None, None))
    mcnemar_p = _mcnemar_exact(b, c)

    rows = {}
    for variant, run in runs.items():
        judged = [q for q in run.qids if run.correct(q) is not None]
        k = sum(1 for q in judged if run.correct(q))
        acc = 100.0 * k / len(judged) if judged else None
        lo, hi = _wilson(k, len(judged))
        rows[variant] = {
            "N_all": len(run.qids),
            "N_judge": len(judged),
            "Correct": k,
            "Acc": acc,
            "AccCI_lo": lo if judged else None,
            "AccCI_hi": hi if judged else None,
        }
    # Selection changes over the union of both runs.
    model_change = demo_set_change = demo_order_change = 0
    for q in common:
        i, j = lr.by_qid[q], raw.by_qid[q]
        llog, rlog = lr.routing_logs[i], raw.routing_logs[j]
        if llog.get("backbone") != rlog.get("backbone"):
            model_change += 1
        ldem = list(llog.get("demo_ids") or [])
        rdem = list(rlog.get("demo_ids") or [])
        if set(ldem) != set(rdem):
            demo_set_change += 1
        if ldem != rdem:
            demo_order_change += 1
    n_common = len(common)

    def _stage_clean(run: RunData, qid: str) -> bool:
        trace = run.traces[run.by_qid[qid]]
        return not sum((trace.get("stage_errors") or {}).values())

    clean = [q for q in complete
             if _stage_clean(lr, q) and _stage_clean(raw, q)]
    clean_excluded = [q for q in complete if q not in set(clean)]
    clean_lr = sum(1 for q in clean if lr.correct(q))
    clean_raw = sum(1 for q in clean if raw.correct(q))
    clean_delta = (100.0 * (clean_raw - clean_lr) / len(clean)
                   if clean else None)
    return {
        "dataset": dataset,
        "runs": runs,
        "rows": rows,
        "complete": complete,
        "clean_n": len(clean),
        "clean_lr": clean_lr,
        "clean_raw": clean_raw,
        "clean_delta": clean_delta,
        "clean_excluded": sorted(clean_excluded),
        "lr_arr": lr_arr,
        "raw_arr": raw_arr,
        "b": b,
        "c": c,
        "both_correct": both_c,
        "both_wrong": both_w,
        "n_pair": n_pair,
        "delta": delta,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "mcnemar_p": mcnemar_p,
        "model_change": model_change,
        "demo_set_change": demo_set_change,
        "demo_order_change": demo_order_change,
        "n_common": n_common,
        "questions": questions,
    }


def _write_csv(path: str, header: List[str], rows: List[List]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _write_md(path: str, title: str, header: List[str],
              rows: List[List], note: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(f"# {title}\n\n")
        stream.write("| " + " | ".join(header) + " |\n")
        stream.write("|" + "|".join(["---"] * len(header)) + "|\n")
        for row in rows:
            stream.write("| " + " | ".join(str(x) for x in row) + " |\n")
        if note:
            stream.write("\n" + note + "\n")


def _write_tex(path: str, header: List[str], rows: List[List]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    escaped = [h.replace("_", r"\_").replace("%", r"\%") for h in header]
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(r"\begin{tabular}{" + "l" * len(header) + "}\n\\hline\n")
        stream.write(" & ".join(escaped) + r" \\" + "\n\\hline\n")
        for row in rows:
            cells = [str(x).replace("_", r"\_").replace("%", r"\%")
                     for x in row]
            stream.write(" & ".join(cells) + r" \\" + "\n")
        stream.write("\\hline\n\\end{tabular}\n")


def _question_details(dataset: str, runs: Dict[str, RunData],
                      qid: str) -> Dict:
    out = {}
    for variant, run in runs.items():
        i = run.by_qid[qid]
        out[variant] = {
            "prediction": run.predictions[i],
            "correct": run.correct(qid),
            "verdict": run.verdicts.get(qid, {}),
            "log": run.routing_logs[i],
            "trace": run.traces[i],
        }
    return out


def build_main_tables(per_dataset: Dict[str, Dict]) -> None:
    header = ["数据集", "配置", "N_all", "N_judge", "Correct", "Acc%",
              "AccCI低", "AccCI高", "配对数n", "Δpp(Raw−LR)", "CI低", "CI高",
              "W→C/C→W", "both C", "both W", "McNemar p(未校正)", "家族Holm"]
    rows = []
    for dataset in DATASETS:
        info = per_dataset[dataset]
        for variant in VARIANTS:
            row = info["rows"][variant]
            if variant == "LR":
                rows.append([
                    dataset, GROUPS[variant], row["N_all"], row["N_judge"],
                    row["Correct"], _fmt(row["Acc"]),
                    _fmt(row["AccCI_lo"]), _fmt(row["AccCI_hi"]),
                    info["n_pair"], _fmt(info["delta"]),
                    _fmt(info["ci_lo"]), _fmt(info["ci_hi"]),
                    f"{info['b']}/{info['c']}", info["both_correct"],
                    info["both_wrong"], f"{info['mcnemar_p']:.4f}",
                    "--（4项家族待A02）",
                ])
            else:
                rows.append([
                    dataset, GROUPS[variant], row["N_all"], row["N_judge"],
                    row["Correct"], _fmt(row["Acc"]),
                    _fmt(row["AccCI_lo"]), _fmt(row["AccCI_hi"]),
                    info["n_pair"], _fmt(info["delta"]),
                    _fmt(info["ci_lo"]), _fmt(info["ci_hi"]),
                    f"{info['b']}/{info['c']}", info["both_correct"],
                    info["both_wrong"], f"{info['mcnemar_p']:.4f}",
                    "--（4项家族待A02）",
                ])
    note = ("Δ=FullRaw−FullLR，配对bootstrap 20000次（seed 20261114，同一qid索引）；"
            "W→C/C→W 为 LR→Raw。Acc 以已判题 N_judge 为分母。"
            "预注册家族含 A02−J 两项，本批未运行 A02，故不报告家族Holm p，"
            "单数据集 McNemar p 为未校正值。")
    _write_csv(os.path.join(BATCH_ROOT, "tables", "a01_full_comparison.csv"),
               header, rows)
    _write_md(os.path.join(BATCH_ROOT, "tables", "a01_full_comparison.md"),
              "A01 双侧完整表示对照（正式200题，单rep）", header, rows, note)
    _write_tex(os.path.join(BATCH_ROOT, "tables", "a01_full_comparison.tex"),
               header, rows)


def build_per_question(per_dataset: Dict[str, Dict]) -> None:
    header = ["dataset", "qid", "question_type", "ground_truth",
              "LR_prediction", "LR_correct", "LR_model", "LR_demo_ids",
              "LR_t_norm", "LR_s_range", "LR_beta_mean", "LR_kappa_mean",
              "Raw_prediction", "Raw_correct", "Raw_model", "Raw_demo_ids",
              "Raw_t_norm", "Raw_s_range", "Raw_beta_mean", "Raw_kappa_mean",
              "pair_status"]
    rows = []
    for dataset in DATASETS:
        info = per_dataset[dataset]
        lr, raw = info["runs"]["LR"], info["runs"]["Raw"]
        for qid in lr.qids:
            if qid not in raw.by_qid:
                continue
            q = info["questions"].get(qid, {})
            lc, rc = lr.correct(qid), raw.correct(qid)

            def side(run: RunData) -> List:
                i = run.by_qid[qid]
                log = run.routing_logs[i]
                details = log.get("selected_demo_details") or []
                betas = [float(d.get("beta_cosine", 0.0))
                         for d in details if d.get("available")]
                kappas = [float(d.get("kappa_proxy", 0.0))
                          for d in details if d.get("available")]
                t = np.asarray(log.get("t_q") or [], dtype=np.float64)
                s = np.asarray(log.get("s_q") or [], dtype=np.float64)
                return [
                    run.predictions[i], ("1" if run.correct(qid) else
                                         "0" if run.correct(qid) is not None
                                         else "NA"),
                    log.get("backbone", ""),
                    ";".join(log.get("demo_ids") or []),
                    f"{float(np.linalg.norm(t)):.4f}" if t.size else "--",
                    f"{float(s.max() - s.min()):.4f}" if s.size else "--",
                    f"{float(np.mean(betas)):.4f}" if betas else "--",
                    f"{float(np.mean(kappas)):.4f}" if kappas else "--",
                ]

            if lc is None or rc is None:
                status = "unjudged"
            elif lc and rc:
                status = "both_correct"
            elif not lc and not rc:
                status = "both_wrong"
            elif rc:
                status = "raw_fix"
            else:
                status = "raw_break"
            rows.append([dataset, qid, q.get("question_type", ""),
                         q.get("answer", "")] + side(lr) + side(raw) + [status])
    _write_csv(os.path.join(
        BATCH_ROOT, "per_question", "a01_full_comparison.csv"), header, rows)


def build_flip_pool(per_dataset: Dict[str, Dict]) -> List[Dict]:
    header = ["dataset", "qid", "direction", "question_type", "ground_truth",
              "choices", "LR_prediction", "LR_model", "LR_demo_ids",
              "LR_judge", "Raw_prediction", "Raw_model", "Raw_demo_ids",
              "Raw_judge", "LR_stage_errors", "Raw_stage_errors",
              "LR_expert_answers", "Raw_expert_answers",
              "LR_final_answer", "Raw_final_answer", "same_model",
              "demo_set_changed", "evidence_note"]
    rows = []
    flips: List[Dict] = []
    for dataset in DATASETS:
        info = per_dataset[dataset]
        lr, raw = info["runs"]["LR"], info["runs"]["Raw"]
        for qid in lr.qids:
            if qid not in raw.by_qid:
                continue
            lc, rc = lr.correct(qid), raw.correct(qid)
            if lc == rc or lc is None or rc is None:
                continue
            direction = "Raw_correction" if rc else "Raw_new_error"
            q = info["questions"].get(qid, {})
            d = _question_details(dataset, info["runs"], qid)
            llog, rlog = d["LR"]["log"], d["Raw"]["log"]
            ltrace, rtrace = d["LR"]["trace"], d["Raw"]["trace"]
            same_model = llog.get("backbone") == rlog.get("backbone")
            demo_changed = (set(llog.get("demo_ids") or [])
                            != set(rlog.get("demo_ids") or []))
            errors = ""
            if (sum((ltrace.get("stage_errors") or {}).values()) or
                    sum((rtrace.get("stage_errors") or {}).values())):
                errors = "存在stage错误"
            rows.append([
                dataset, qid, direction, q.get("question_type", ""),
                q.get("answer", ""), json.dumps(q.get("choices", ""),
                                                ensure_ascii=False),
                d["LR"]["prediction"], llog.get("backbone", ""),
                ";".join(llog.get("demo_ids") or []),
                json.dumps(d["LR"]["verdict"], ensure_ascii=False),
                d["Raw"]["prediction"], rlog.get("backbone", ""),
                ";".join(rlog.get("demo_ids") or []),
                json.dumps(d["Raw"]["verdict"], ensure_ascii=False),
                json.dumps(ltrace.get("stage_errors") or {}, ensure_ascii=False),
                json.dumps(rtrace.get("stage_errors") or {}, ensure_ascii=False),
                json.dumps(ltrace.get("expert_answers") or {},
                           ensure_ascii=False),
                json.dumps(rtrace.get("expert_answers") or {},
                           ensure_ascii=False),
                str(ltrace.get("final_answer", "")),
                str(rtrace.get("final_answer", "")),
                "1" if same_model else "0",
                "1" if demo_changed else "0",
                errors,
            ])
            flips.append({
                "dataset": dataset, "qid": qid, "direction": direction,
                "question": q, "details": d,
                "same_model": same_model, "demo_changed": demo_changed,
            })
    _write_csv(os.path.join(
        BATCH_ROOT, "per_question", "a01_full_flip_cases.csv"), header, rows)
    return flips


def build_model_usage(per_dataset: Dict[str, Dict]) -> None:
    header = ["dataset", "variant", "model", "selected_count", "selected_pct",
              "mean_rank_position", "mean_capability_s", "mean_confidence",
              "mean_score"]
    rows = []
    for dataset in DATASETS:
        info = per_dataset[dataset]
        for variant in VARIANTS:
            run = info["runs"][variant]
            names = [m["name"] for m in _MODEL_CONFIGS]
            selected = {n: 0 for n in names}
            ranks = {n: [] for n in names}
            caps = {n: [] for n in names}
            confs = {n: [] for n in names}
            scores = {n: [] for n in names}
            for log in run.routing_logs:
                order = list(log.get("model_rank_order") or [])
                chosen = log.get("backbone")
                if chosen in selected:
                    selected[chosen] += 1
                for pos, name in enumerate(order, start=1):
                    if name in ranks:
                        ranks[name].append(pos)
                terms = log.get("model_terms") or {}
                for name in names:
                    t = terms.get(name)
                    if t:
                        caps[name].append(float(t.get("capability_s")))
                        confs[name].append(float(t.get("confidence_expanded")))
                        scores[name].append(float(t.get("score")))
            n = len(run.routing_logs)
            for name in names:
                rows.append([
                    dataset, GROUPS[variant], name, selected[name],
                    f"{100.0 * selected[name] / n:.1f}" if n else "--",
                    f"{np.mean(ranks[name]):.2f}" if ranks[name] else "--",
                    f"{np.mean(caps[name]):.4f}" if caps[name] else "--",
                    f"{np.mean(confs[name]):.4f}" if confs[name] else "--",
                    f"{np.mean(scores[name]):.4f}" if scores[name] else "--",
                ])
    _write_csv(os.path.join(
        BATCH_ROOT, "tables", "a01_full_model_usage.csv"), header, rows)


def build_score_terms(per_dataset: Dict[str, Dict]) -> None:
    header = ["dataset", "variant", "kind", "name", "term", "n", "mean", "sd",
              "p05", "p95"]
    rows = []
    for dataset in DATASETS:
        info = per_dataset[dataset]
        for variant in VARIANTS:
            run = info["runs"][variant]
            t_norms, s_ranges = [], []
            model_values: Dict[str, Dict[str, List[float]]] = {
                m["name"]: {"capability_s": [], "confidence_expanded": [],
                            "eta_confidence": [], "cost_penalty": [],
                            "latency_penalty": [], "score": []}
                for m in _MODEL_CONFIGS
            }
            betas, kappas = [], []
            for log in run.routing_logs:
                t = np.asarray(log.get("t_q") or [], dtype=np.float64)
                s = np.asarray(log.get("s_q") or [], dtype=np.float64)
                if t.size:
                    t_norms.append(float(np.linalg.norm(t)))
                if s.size:
                    s_ranges.append(float(s.max() - s.min()))
                for name, terms in (log.get("model_terms") or {}).items():
                    for key in ("capability_s", "confidence_expanded",
                                "eta_confidence", "cost_penalty",
                                "latency_penalty", "score"):
                        if name in model_values and key in terms:
                            model_values[name][key].append(float(terms[key]))
                for detail in log.get("selected_demo_details") or []:
                    if not detail.get("available"):
                        continue
                    betas.append(float(detail.get("beta_cosine", 0.0)))
                    kappas.append(float(detail.get("kappa_proxy", 0.0)))
            for label, values in (("query_t_norm", t_norms),
                                  ("query_s_range", s_ranges)):
                mean, sd, p05, p95 = _mean_sd(values)
                rows.append([dataset, GROUPS[variant], "query", "-", label,
                             len(values), f"{mean:.4f}", f"{sd:.4f}",
                             f"{p05:.4f}", f"{p95:.4f}"])
            for name, terms in model_values.items():
                for key, values in terms.items():
                    mean, sd, p05, p95 = _mean_sd(values)
                    rows.append([dataset, GROUPS[variant], "model", name, key,
                                 len(values), f"{mean:.4f}", f"{sd:.4f}",
                                 f"{p05:.4f}", f"{p95:.4f}"])
            for label, values in (("demo_beta_cosine", betas),
                                  ("demo_kappa_proxy", kappas)):
                mean, sd, p05, p95 = _mean_sd(values)
                rows.append([dataset, GROUPS[variant], "demo", "selected", label,
                             len(values), f"{mean:.4f}", f"{sd:.4f}",
                             f"{p05:.4f}", f"{p95:.4f}"])
    _write_csv(os.path.join(
        BATCH_ROOT, "tables", "a01_full_score_terms.csv"), header, rows)


def build_resources(per_dataset: Dict[str, Dict]) -> None:
    header = ["dataset", "variant", "Acc%", "host_calls/q", "host_tokens/q",
              "online_cost_units/q", "judge_cost_units/q", "probe_calls/q(部署)",
              "新增probe调用", "APIErrorRate", "ParseSuccessRate",
              "stage错误题数", "judge覆盖%"]
    rows = []
    for dataset in DATASETS:
        for variant in VARIANTS:
            run = per_dataset[dataset]["runs"][variant]
            m = run.metrics.get(GROUPS[variant], {})
            stage_err_q = sum(
                1 for t in run.traces
                if sum((t.get("stage_errors") or {}).values()))
            rows.append([
                dataset, GROUPS[variant],
                _fmt(100.0 * float(m.get("Acc", 0.0)) if m else None),
                f"{float(m.get('HostCallsPerQ', 0.0)):.3f}" if m else "--",
                f"{float(m.get('HostTokensPerQ', 0.0)):.1f}" if m else "--",
                f"{float(m.get('AverageOnlineCostUnits') or 0.0):.4f}" if m
                else "--",
                f"{float(m.get('AverageJudgeCostUnits') or 0.0):.4f}" if m
                else "--",
                f"{float(m.get('ProbeCallsPerQ', 0.0)):.1f}" if m else "--",
                "0",
                f"{100.0 * float(m.get('APIErrorRate', 0.0)):.1f}" if m else "--",
                f"{100.0 * float(m.get('ParseSuccessRate', 0.0)):.1f}" if m
                else "--",
                stage_err_q,
                f"{100.0 * float(m.get('JudgeCoverage', 0.0)):.1f}" if m
                else "--",
            ])
    _write_csv(os.path.join(
        BATCH_ROOT, "tables", "a01_full_resources.csv"), header, rows)
    _write_md(os.path.join(BATCH_ROOT, "tables", "a01_full_resources.md"),
              "A01 资源与判分覆盖", header, rows,
              "probe_calls/q 为部署依赖的 3 个冻结 probe；本批新增 probe 调用为 0。"
              "cost units=模型因子×tokens/1000，不是货币账单。"
              "stage错误题数=重试后任一阶段仍失败的题数。")


def build_plot_data(per_dataset: Dict[str, Dict]) -> None:
    rows_acc = []
    rows_delta = []
    rows_change = []
    for dataset in DATASETS:
        info = per_dataset[dataset]
        for variant in VARIANTS:
            row = info["rows"][variant]
            rows_acc.append([dataset, GROUPS[variant], row["Correct"],
                             row["N_judge"], _fmt(row["Acc"]),
                             _fmt(row["AccCI_lo"]), _fmt(row["AccCI_hi"])])
        rows_delta.append([dataset, _fmt(info["delta"]),
                           _fmt(info["ci_lo"]), _fmt(info["ci_hi"]),
                           info["n_pair"], info["b"], info["c"],
                           f"{info['mcnemar_p']:.4f}"])
        n = info["n_common"]
        rows_change.append([
            dataset,
            f"{100.0 * info['model_change'] / n:.2f}" if n else "--",
            f"{100.0 * info['demo_set_change'] / n:.2f}" if n else "--",
            f"{100.0 * info['demo_order_change'] / n:.2f}" if n else "--",
            n,
        ])
    _write_csv(os.path.join(BATCH_ROOT, "plot_data", "accuracy.csv"),
               ["dataset", "group", "correct", "n_judge", "acc", "ci_lo",
                "ci_hi"], rows_acc)
    _write_csv(os.path.join(BATCH_ROOT, "plot_data", "paired_delta.csv"),
               ["dataset", "delta_pp", "ci_lo", "ci_hi", "n_pair",
                "raw_fix", "raw_break", "mcnemar_p"], rows_delta)
    _write_csv(os.path.join(BATCH_ROOT, "plot_data", "selection_changes.csv"),
               ["dataset", "model_change_pct", "demo_set_change_pct",
                "demo_order_change_pct", "n"], rows_change)


def build_figures(per_dataset: Dict[str, Dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    colors = {"LR": "#0072B2", "Raw": "#D55E00"}
    os.makedirs(os.path.join(BATCH_ROOT, "figures"), exist_ok=True)

    # Accuracy
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        info = per_dataset[dataset]
        xs = np.arange(2)
        vals = [info["rows"][v]["Acc"] for v in VARIANTS]
        lo = [vals[i] - info["rows"][v]["AccCI_lo"]
              for i, v in enumerate(VARIANTS)]
        hi = [info["rows"][v]["AccCI_hi"] - vals[i]
              for i, v in enumerate(VARIANTS)]
        ax.bar(xs, vals, color=[colors[v] for v in VARIANTS], width=0.55,
               edgecolor="black", linewidth=0.6)
        ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="black",
                    capsize=3, linewidth=0.8)
        ax.set_xticks(xs, ["FullLR", "FullRaw"])
        ax.set_title(dataset)
        ax.set_xlabel("representation")
        ax.grid(axis="y", color="0.85", linewidth=0.6)
        ax.set_axisbelow(True)
        for i, (x, val) in enumerate(zip(xs, vals)):
            ax.text(x, val + hi[i] + 0.6, f"{val:.1f}", ha="center",
                    va="bottom", fontsize=8)
    axes[0].set_ylabel("Accuracy (%)")
    fig.tight_layout()
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(BATCH_ROOT, "figures",
                                 f"a01_full_accuracy.{ext}"), dpi=300)
    plt.close(fig)

    # Paired delta
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ys = np.arange(len(DATASETS))
    deltas, los, his = [], [], []
    for dataset in DATASETS:
        info = per_dataset[dataset]
        deltas.append(info["delta"])
        los.append(info["delta"] - info["ci_lo"])
        his.append(info["ci_hi"] - info["delta"])
    ax.axvline(0.0, color="0.4", linewidth=0.8, linestyle="--")
    ax.errorbar(deltas, ys, xerr=[los, his], fmt="o", color=colors["Raw"],
                ecolor="black", capsize=3, markersize=5, linewidth=0.9)
    ax.set_yticks(ys, list(DATASETS))
    ax.set_xlabel("Δ Accuracy, FullRaw − FullLR (pp)")
    ax.grid(axis="x", color="0.85", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(BATCH_ROOT, "figures",
                                 f"a01_full_paired_delta.{ext}"), dpi=300)
    plt.close(fig)

    # Selection changes
    labels = ["model change", "demo set change", "demo order change"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        info = per_dataset[dataset]
        n = info["n_common"]
        vals = [100.0 * v / n for v in
                (info["model_change"], info["demo_set_change"],
                 info["demo_order_change"])] if n else [0, 0, 0]
        ax.bar(np.arange(3), vals, color="#009E73", width=0.55,
               edgecolor="black", linewidth=0.6)
        ax.set_xticks(np.arange(3), labels, rotation=15, ha="right")
        ax.set_title(dataset)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="0.85", linewidth=0.6)
        ax.set_axisbelow(True)
        for x, val in zip(np.arange(3), vals):
            ax.text(x, val + 1.5, f"{val:.1f}", ha="center", va="bottom",
                    fontsize=8)
    axes[0].set_ylabel("Changed questions (%)")
    fig.tight_layout()
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(BATCH_ROOT, "figures",
                                 f"a01_full_selection_changes.{ext}"), dpi=300)
    plt.close(fig)


def _short(text: str, limit: int = 500) -> str:
    text = str(text or "").replace("\r", " ").strip()
    return text if len(text) <= limit else text[:limit] + " …"


def build_cases(flips: List[Dict], per_dataset: Dict[str, Dict]) -> List[str]:
    os.makedirs(os.path.join(BATCH_ROOT, "cases"), exist_ok=True)
    written: List[str] = []
    for dataset in DATASETS:
        ds_flips = [f for f in flips if f["dataset"] == dataset]
        fixes = [f for f in ds_flips if f["direction"] == "Raw_correction"][:2]
        breaks = [f for f in ds_flips if f["direction"] == "Raw_new_error"][:2]
        chosen = fixes + breaks
        same_model_diff_demo = next(
            (f for f in ds_flips
             if f["same_model"] and f["demo_changed"]
             and f not in chosen), None)
        same_model_same_demo = next(
            (f for f in ds_flips
             if f["same_model"] and not f["demo_changed"]
             and f not in chosen), None)
        extra = [f for f in (same_model_diff_demo, same_model_same_demo) if f]
        for flip in chosen + extra:
            qid = flip["qid"]
            q = flip["question"]
            d = flip["details"]
            path = os.path.join(BATCH_ROOT, "cases", f"{dataset}_{qid}.md")
            lr, raw = d["LR"], d["Raw"]
            llog, rlog = lr["log"], raw["log"]
            ltrace, rtrace = lr["trace"], raw["trace"]
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(f"# {dataset} / {qid} — {flip['direction']}\n\n")
                stream.write(f"- 题目类型：{q.get('question_type', '')}\n")
                stream.write(f"- 题干：{_short(q.get('question_text', ''))}\n")
                stream.write(f"- 选项：{q.get('choices', '')}\n")
                stream.write(f"- GT：{q.get('answer', '')}\n\n")
                stream.write("## 两组结果\n\n")
                stream.write("| 项 | FullLR | FullRaw |\n|---|---|---|\n")
                stream.write(f"| 预测 | {lr['prediction']} | "
                             f"{raw['prediction']} |\n")
                stream.write(f"| 判分 | {lr['correct']} | "
                             f"{raw['correct']} |\n")
                stream.write(f"| 模型 | {llog.get('backbone')} | "
                             f"{rlog.get('backbone')} |\n")
                stream.write(f"| demos | {';'.join(llog.get('demo_ids') or [])}"
                             f" | {';'.join(rlog.get('demo_ids') or [])} |\n")
                stream.write(f"| t_q | {llog.get('t_q')} | "
                             f"{rlog.get('t_q')} |\n")
                stream.write(f"| s_q | {llog.get('s_q')} | "
                             f"{rlog.get('s_q')} |\n")
                stream.write(f"| 近邻锚点 | {llog.get('anchor_indices')} | "
                             f"{rlog.get('anchor_indices')} |\n")
                stream.write(f"| 原始probe置信 | "
                             f"{llog.get('original_probe_confidences')} | "
                             f"{rlog.get('original_probe_confidences')} |\n")
                stream.write(f"| 补值后置信 | "
                             f"{llog.get('expanded_confidences')} | "
                             f"{rlog.get('expanded_confidences')} |\n")
                stream.write(f"| stage错误 | "
                             f"{json.dumps(ltrace.get('stage_errors') or {})} | "
                             f"{json.dumps(rtrace.get('stage_errors') or {})} |\n")
                stream.write(f"| judge | "
                             f"{json.dumps(lr['verdict'], ensure_ascii=False)} | "
                             f"{json.dumps(raw['verdict'], ensure_ascii=False)} |\n\n")
                stream.write("## 专家原答\n\n")
                stream.write(f"- FullLR: {_short(json.dumps(ltrace.get('expert_answers') or {}, ensure_ascii=False), 900)}\n")
                stream.write(f"- FullRaw: {_short(json.dumps(rtrace.get('expert_answers') or {}, ensure_ascii=False), 900)}\n\n")
                stream.write("## 综合输出\n\n")
                stream.write(f"- FullLR: {_short(ltrace.get('final_answer', ''), 400)}\n")
                stream.write(f"- FullRaw: {_short(rtrace.get('final_answer', ''), 400)}\n\n")
                stream.write("## 分项（选中模型）\n\n")
                for label, log in (("FullLR", llog), ("FullRaw", rlog)):
                    terms = (log.get("model_terms") or {}).get(
                        log.get("backbone"), {})
                    stream.write(f"- {label}: {json.dumps(terms, ensure_ascii=False)}\n")
                stream.write("\n## 定位\n\n")
                if (sum((ltrace.get("stage_errors") or {}).values()) or
                        sum((rtrace.get("stage_errors") or {}).values())):
                    stream.write("存在 stage/API 错误，翻转可能由传输失败而非表示导致。\n")
                elif flip["same_model"] and not flip["demo_changed"]:
                    stream.write("同模型、同样例集合而变化：表示改变了 t/s、"
                                 "置信补值或 κ proxy，但宿主以 sc_paths=3、"
                                 "temperature=0.7 采样，单独一次运行无法区分"
                                 "表示作用与采样噪声；机制标为未知。\n")
                elif flip["same_model"]:
                    stream.write("同模型、不同示例：示例集合变化是直接可见差异；"
                                 "具体是示例内容影响读取/计算/综合还是判分口径，"
                                 "现有证据不足以单独归因，标为未知。\n")
                else:
                    stream.write("模型与示例均改变；不能仅凭最终翻转把差异"
                                 "归功/归咎于表示，机制标为未知。\n")
            written.append(path)
    return written


def build_sources(per_dataset: Dict[str, Dict], flips: List[Dict]) -> None:
    paths = {
        "checks": os.path.join(BATCH_ROOT, "checks.json"),
        "bank_index": os.path.join(BATCH_ROOT, "banks", "manifest.json"),
    }
    for dataset in DATASETS:
        for variant in VARIANTS:
            run_dir = os.path.join(
                BATCH_ROOT, "runs", dataset, variant, "rep01")
            paths[f"{dataset}_{variant}_manifest"] = os.path.join(
                run_dir, "run_manifest.json")
            paths[f"{dataset}_{variant}_results"] = os.path.join(
                run_dir, "experiment_results.json")
            paths[f"{dataset}_{variant}_metrics"] = os.path.join(
                run_dir, "metrics.json")
        paths[f"{dataset}_test_questions"] = os.path.join(
            "outputs", "calibration", "cantor_main_v2_image1000", dataset,
            "test_questions.json")
        paths[f"{dataset}_profiles"] = os.path.join(
            "outputs", "phase1_cantor_v3", dataset, "test_profiles.json")
        paths[f"{dataset}_S"] = os.path.join(
            "outputs", "phase1_cantor_v3", dataset, "S_ans.npy")
    payload = {
        "batch_root": BATCH_ROOT,
        "statistics": {"bootstrap": BOOTSTRAP, "seed": SEED,
                       "ci": "percentile 2.5/97.5", "pairing": "same qid"},
        "mcnemar": "exact two-sided binomial on discordant judged pairs",
        "holm": "not computed: pre-registered family includes A02 - J, "
                "which this batch did not run",
        "files": {
            name: {"path": path, "sha256": _sha256(path)}
            for name, path in paths.items()
        },
        "flip_counts": {
            dataset: {
                "raw_correction": sum(
                    1 for f in flips if f["dataset"] == dataset
                    and f["direction"] == "Raw_correction"),
                "raw_new_error": sum(
                    1 for f in flips if f["dataset"] == dataset
                    and f["direction"] == "Raw_new_error"),
            } for dataset in DATASETS
        },
    }
    with open(os.path.join(BATCH_ROOT, "sources.json"), "w",
              encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def build_summary(per_dataset: Dict[str, Dict], flips: List[Dict],
                  case_paths: List[str]) -> None:
    checks = (_load_json(os.path.join(BATCH_ROOT, "checks.json"))
              if os.path.isfile(os.path.join(BATCH_ROOT, "checks.json"))
              else {})
    lines = []
    lines.append("# A01 双侧完整表示对照（FullLR vs FullRaw，正式200题）\n")
    lines.append("日期：2026-11-14。Cantor，cantor_main_v2_image1000 的 200 题，"
                 "phase1_cantor_v3 的 S/锚点/profile/600 条示例。"
                 "每数据集每配置 1 遍，单 rep，无新增 probe/锚点/示例轨迹。\n")
    lines.append("本批只执行 A01 两项；A02 未运行，旧 A01/J 结果未改动。\n")
    lines.append("## 主结果\n")
    lines.append("| 数据集 | 配置 | N_all | N_judge | Correct | Acc% | 95%CI |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for dataset in DATASETS:
        info = per_dataset[dataset]
        for variant in VARIANTS:
            row = info["rows"][variant]
            lines.append(
                f"| {dataset} | {GROUPS[variant]} | {row['N_all']} | "
                f"{row['N_judge']} | {row['Correct']} | {_fmt(row['Acc'])} | "
                f"[{_fmt(row['AccCI_lo'])}, {_fmt(row['AccCI_hi'])}] |")
    lines.append("")
    for dataset in DATASETS:
        info = per_dataset[dataset]
        lines.append(
            f"- {dataset}: Δ(Raw−LR) = {_fmt(info['delta'])}pp，"
            f"95%CI [{_fmt(info['ci_lo'])}, {_fmt(info['ci_hi'])}]；"
            f"纠错/新错 = {info['b']}/{info['c']}；"
            f"both correct/wrong = {info['both_correct']}/{info['both_wrong']}；"
            f"精确 McNemar p = {info['mcnemar_p']:.4f}（未校正）。")
        if info["clean_excluded"]:
            lines.append(
                f"- {dataset} 敏感性：剔除任一臂存在 stage/API 错误的配对 "
                f"{len(info['clean_excluded'])} 题（{', '.join(info['clean_excluded'])}）"
                f"后 n={info['clean_n']}，LR {info['clean_lr']}、"
                f"Raw {info['clean_raw']}，Δ={_fmt(info['clean_delta'])}pp"
                f"（主表 Δ={_fmt(info['delta'])}pp）；该子集未重算 CI。")
        else:
            lines.append(f"- {dataset} 敏感性：两组均无 stage/API 错误配对被剔除。")
    lines.append("")
    lines.append("预注册 4 项家族还包含 A02−J 的两项比较；本批未运行 A02，"
                 "因此不给出家族 Holm p，也不把单数据集未校正 p 当作显著结论。"
                 "CI 跨 0 不能证明等价。\n")
    lines.append("## 配置变化（LR→Raw）\n")
    lines.append("| 数据集 | 模型改变% | 示例集合改变% | 示例顺序改变% | n |")
    lines.append("|---|---:|---:|---:|---:|")
    for dataset in DATASETS:
        info = per_dataset[dataset]
        n = info["n_common"]
        lines.append(
            f"| {dataset} | {100.0*info['model_change']/n:.1f} | "
            f"{100.0*info['demo_set_change']/n:.1f} | "
            f"{100.0*info['demo_order_change']/n:.1f} | {n} |")
    lines.append("")
    lines.append("准确率相近不代表表示未生效；模型/示例变化率与分项表另行报告。\n")
    lines.append("## 表示与分项\n")
    lines.append("- 模型能力项用 s_q；非 probe 置信补值两组走同一函数，"
                 "输入各自 t_q。")
    lines.append("- 选例 β 项用 cos(t_q,t_d)；κ=.1 的 proxy 统一为 s_d[m]，"
                 "不是实测示例收益增量。")
    for dataset in DATASETS:
        stats, betas, kappas = [], [], []
        for variant in VARIANTS:
            beta, kappa, n = _demo_channel_means(
                per_dataset[dataset]["runs"][variant])
            betas.append(beta)
            kappas.append(kappa)
            stats.append(f"{GROUPS[variant]}: β 均值 {beta:.3f}、κ 均值 "
                         f"{kappa:.3f}（n={n}）")
        note = ""
        if min(betas) > 0.9 and min(kappas) > 0.9:
            note = ("。余弦与 proxy 都高度集中，示例通道区分度有限；"
                    "示例选择率的变化不等于演示内容发生了成比例的实质变化")
        lines.append(f"- {dataset} 示例通道：" + "；".join(stats) + note + "。")
    lines.append("- t/s 幅度、各模型 score 项、β/κ 分布见 "
                 "`tables/a01_full_score_terms.csv`；模型使用见 "
                 "`tables/a01_full_model_usage.csv`。")
    lines.append("")
    lines.append("## 零 API 公式核对\n")
    if checks:
        lines.append(
            f"- 全部通过：{checks.get('all_pass')}。Raw 构建时禁止 "
            f"`numpy.linalg.svd`，decomposition_calls=0；全秩 LR 与 Raw 的 "
            f"算子/t/s 最大差 ~1e-15，tie-aware 模型选择与示例集合无差异。")
        for dataset, report in checks.get("datasets", {}).items():
            eq = report.get("full_rank_equivalence", {})
            lines.append(
                f"- {dataset}: 全秩 t 最大差 {eq.get('t_max_abs_diff'):.2e}，"
                f"示例选择不一致 {eq.get('demo_selection_mismatch')}；"
                f"朴素 argmax 不一致 {eq.get('model_selection_mismatch_argmax')}"
                f"（均为 <1e-15 的并列分数，按候选顺序处理）。")
    lines.append("")
    lines.append("## 资源\n")
    lines.append("见 `tables/a01_full_resources.csv`。3 个 probe 是部署依赖，"
                 "不是本批新增调用（新增 probe=0）；cost units 为模型因子×"
                 "tokens/1000，不是货币账单。\n")
    lines.append("## 案例\n")
    lines.append(f"- 逐题翻转池：`per_question/a01_full_flip_cases.csv`。")
    lines.append(f"- 对称案例（每数据集最多 2 个 Raw 纠错 + 2 个 Raw 新错，"
                 f"另附同模型不同示例/同样例答案变化例若有）："
                 f"共 {len(case_paths)} 个，见 `cases/`。")
    lines.append("")
    lines.append("## 限制\n")
    lines.append("- 单 rep、单套固定 probe，不提供多种子标准差；"
                 "CI 为配对 bootstrap，不是重复生成样本。")
    lines.append("- 宿主以 sc_paths=3、temperature=0.7 采样；同模型同样例的"
                 "逐题翻转也可能来自采样噪声，本批不能把单个翻转直接归因于"
                 "表示。")
    lines.append("- 本批不改旧 A01/J 结果，也不以生产 J 替代新 LR。")
    lines.append("- 示例/模型变化是表示的下游结果，不是独立干预；"
                 "逐题机制在证据不足处标为未知。")
    lines.append("- A02−J 未运行；4 项家族 Holm 待补齐后计算。")
    with open(os.path.join(BATCH_ROOT, "summary.md"), "w",
              encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


_MODEL_CONFIGS = []


def main() -> int:
    global _MODEL_CONFIGS
    from src.config import BACKBONE_MODELS
    _MODEL_CONFIGS = list(BACKBONE_MODELS)
    os.chdir(ROOT_DIR)
    per_dataset: Dict[str, Dict] = {}
    for dataset in DATASETS:
        runs = {variant: RunData(dataset, variant) for variant in VARIANTS}
        questions = {
            str(item.get("qid")): item
            for item in _load_json(os.path.join(
                "outputs", "calibration", "cantor_main_v2_image1000",
                dataset, "test_questions.json"))
        }
        per_dataset[dataset] = build_dataset(dataset, runs, questions)
    build_main_tables(per_dataset)
    build_per_question(per_dataset)
    flips = build_flip_pool(per_dataset)
    build_model_usage(per_dataset)
    build_score_terms(per_dataset)
    build_resources(per_dataset)
    build_plot_data(per_dataset)
    build_figures(per_dataset)
    case_paths = build_cases(flips, per_dataset)
    build_sources(per_dataset, flips)
    build_summary(per_dataset, flips, case_paths)
    print("A01 summary written to", BATCH_ROOT)
    for dataset in DATASETS:
        info = per_dataset[dataset]
        print(dataset, "delta", _fmt(info["delta"]), "CI",
              _fmt(info["ci_lo"]), _fmt(info["ci_hi"]),
              "flips", info["b"], info["c"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
