"""Run the two CoT hosts on the formal test200, four cells concurrently.

A cell is one (dataset, host) pair running Base/R/S/J through the normal
``scripts/run_phase2.py`` pipeline (calibration_v3 protocol, frozen v5
parameters) against the CoT-generated 600-demo library.  No cache is shared
across cells.

Usage (mcot interpreter):
    C:\\Users\\Lee\\anaconda3\\envs\\mcot\\python.exe scripts\\run_formal_cot_main_parallel.py --dry-run
    C:\\Users\\Lee\\anaconda3\\envs\\mcot\\python.exe scripts\\run_formal_cot_main_parallel.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs/formal/formal_cot_main_v1_20261026"
LOG_DIR = ROOT / "outputs/logs"
PARAMS_DIR = ROOT / "outputs/calibration/formal_cot_main_params"
PHASE1_DIR = ROOT / "outputs/phase1_cot_demo600_v1"
TEST_DIR = ROOT / "outputs/calibration/cantor_main_v2_image1000"
GROUPS = ["Base", "R", "S", "J"]
HOSTS = ("ordinary_CoT", "CoT_SC")
DATASETS = ("mathvista", "scienceqa")
CELLS = [(ds, host) for ds in DATASETS for host in HOSTS]


def cell_paths(dataset: str, host: str) -> dict:
    rel_out = f"outputs/formal/formal_cot_main_v1_20261026/{dataset}/{host}/rep01"
    return {
        "out_dir": ROOT / rel_out,
        "rel_out": rel_out,
        "run_id": f"{dataset}_{host}_cotmain_rep01",
        "params": PARAMS_DIR / f"{dataset}__{host}.json",
        "test_file": TEST_DIR / dataset / "test_questions.json",
        "profile_cache": PHASE1_DIR / dataset / "test_profiles.json",
        "phase1_dir": PHASE1_DIR / dataset,
    }


def check_prereqs(workers: int) -> list[str]:
    problems = []
    for dataset, host in CELLS:
        p = cell_paths(dataset, host)
        for key in ("params", "test_file", "profile_cache"):
            if not p[key].is_file():
                problems.append(f"missing {key}: {p[key]}")
        if not p["phase1_dir"].is_dir():
            problems.append(f"missing phase1 dir: {p['phase1_dir']}")
        else:
            if not (p["phase1_dir"] / "demo_cantor_traces.json").is_file():
                problems.append(f"missing demo traces: {p['phase1_dir']}")
            if (p["phase1_dir"] / "demo_cantor_traces_v2.json").exists():
                problems.append(f"unexpected v2 demo traces: {p['phase1_dir']}")
        if p["out_dir"].exists() and any(p["out_dir"].iterdir()):
            problems.append(f"output dir not empty: {p['out_dir']}")
        if p["test_file"].is_file() and p["profile_cache"].is_file():
            qids = {item.get("qid") or item.get("id") for item in json.loads(
                p["test_file"].read_text(encoding="utf-8"))}
            cached = set(json.loads(
                p["profile_cache"].read_text(encoding="utf-8")).get("profiles") or {})
            if qids != cached:
                problems.append(
                    f"qid mismatch {dataset}/{host}: "
                    f"missing={len(qids - cached)} extra={len(cached - qids)}")
            if len(qids) != 200:
                problems.append(f"formal test expected 200 questions, got {len(qids)}")
    if workers < 1:
        problems.append("workers must be positive")
    return problems


def build_command(dataset: str, host: str, workers: int,
                  api_timeout: float, api_max_retries: int) -> list[str]:
    p = cell_paths(dataset, host)
    return [
        sys.executable, str(ROOT / "scripts/run_phase2.py"),
        "--protocol", "calibration_v3",
        "--dataset", dataset,
        "--host", host,
        "--model-pool-size", "6",
        "--groups", *GROUPS,
        "--test-file", str(p["test_file"]),
        "--phase1-dir", str(p["phase1_dir"]),
        "--profile-cache", str(p["profile_cache"]),
        "--calibration-params-file", str(p["params"]),
        "--out-dir", str(p["out_dir"]),
        "--run-id", p["run_id"],
        "--question-workers", str(workers),
        "--api-timeout", str(api_timeout),
        "--api-max-retries", str(api_max_retries),
    ]


def tail_summary(log_path: Path) -> str:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(log unreadable)"
    lines = [ln.strip() for ln in text.replace("\r", "\n").splitlines()]
    keep = [ln for ln in lines if "实验耗时" in ln or "Acc=" in ln
            or "Phase 2 完成" in ln or "Traceback" in ln or "Error" in ln]
    return "\n    ".join(keep[-12:]) if keep else "(no summary lines)"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8,
                        help="question workers per cell (default 8)")
    parser.add_argument("--api-timeout", type=float, default=180.0)
    parser.add_argument("--api-max-retries", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    problems = check_prereqs(args.workers)
    if problems:
        print("PRECHECK FAILED:")
        for item in problems:
            print(" -", item)
        return 2

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    commands = []
    for dataset, host in CELLS:
        p = cell_paths(dataset, host)
        p["out_dir"].mkdir(parents=True, exist_ok=True)
        commands.append((dataset, host, p,
                         build_command(dataset, host, args.workers,
                                       args.api_timeout, args.api_max_retries)))

    if args.dry_run:
        for dataset, host, p, cmd in commands:
            print(f"[dry-run] {dataset}/{host} workers={args.workers}")
            print("  " + " ".join(cmd))
        return 0

    started = time.time()
    procs = []
    for dataset, host, p, cmd in commands:
        log_path = LOG_DIR / f"{p['run_id']}_{stamp}.log"
        stream = open(log_path, "wb")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
        procs.append({"dataset": dataset, "host": host, "proc": proc,
                      "log": log_path, "stream": stream,
                      "t0": time.time()})
        print(f"[start] {dataset}/{host} pid={proc.pid} log={log_path}")

    last_beat = 0.0
    while any(item["proc"].poll() is None for item in procs):
        time.sleep(2.0)
        now = time.time()
        if now - last_beat >= 60.0:
            last_beat = now
            running = [f"{i['dataset']}/{i['host']}="
                       f"{(now - i['t0']) / 60:.0f}m"
                       for i in procs if i["proc"].poll() is None]
            print(f"[heartbeat] {(now - started) / 60:.0f}m | running: "
                  + (", ".join(running) if running else "none"), flush=True)

    failed = []
    for item in procs:
        code = item["proc"].wait()
        item["stream"].close()
        elapsed = (time.time() - item["t0"]) / 60
        item["elapsed"] = elapsed
        item["code"] = code
        status = "OK" if code == 0 else f"FAIL exit={code}"
        print(f"[done] {item['dataset']}/{item['host']} {status} "
              f"{elapsed:.1f}m log={item['log']}")
        print("    " + tail_summary(item["log"]))
        if code != 0:
            failed.append(f"{item['dataset']}/{item['host']}")

    print(f"\nTotal wall: {(time.time() - started) / 60:.1f}min")
    print("FAILED: " + (", ".join(failed) if failed else "none"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
