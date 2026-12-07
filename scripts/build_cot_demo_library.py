"""Build a 100-question CoT demo library the same way the Cantor library was built.

The construction pipeline is unchanged (scripts/run_phase1_m7.py +
src/offline/m7_demo_repository.py): same source profiles, same CLIP semantic
vectors, same SVD coordinates (coord_source="profile", neighbor_k=5), same
answer-matching rule, same quality 1.0/0.5, same model affinity, same output
files.  The only substitution is the trace generator: ordinary CoT on
DEMO_BUILD_BACKBONE with zero demos, instead of the four-stage Cantor engine.

Sampling: simple random without replacement, 100 of the 600 construction
questions, fixed seed.  The index/qid manifest is written next to the build.

Usage (mcot interpreter; the build makes API calls):
    C:\\Users\\Lee\\anaconda3\\envs\\mcot\\python.exe scripts\\build_cot_demo_library.py --dry-run
    C:\\Users\\Lee\\anaconda3\\envs\\mcot\\python.exe scripts\\build_cot_demo_library.py --dataset mathvista
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_SOURCE = ROOT / "outputs/phase1_cantor_v3"
DEFAULT_OUT_ROOT = ROOT / "outputs/phase1_cot_demo100_v1"
DEFAULT_SEED = 20261025

# Phase-1 products copied unchanged.  Demo artifacts are rebuilt.
COPY_FILES = (
    "P.npy", "S_ans.npy", "Uk.npy", "Vk.npy", "Z.npy",
    "anchor_embeddings.npy", "anchor_profiles.json",
    "anchor_profiles.panel.json", "anchor_questions.json",
    "cluster_labels.npy", "demo_profiles.json", "sigma_k.npy",
    "test_profiles.json", "train_questions.json",
)
OPTIONAL_COPY = ("P_route.npy", "model_bias.npy")
DEMO_FILES = ("demo_svd_coords.npy", "demo_semantic_vecs.npy",
              "demo_cantor_traces.json")


def sample_questions(dataset: str, train_q: list, n_demos: int, seed: int):
    if n_demos == len(train_q):
        return list(range(len(train_q))), list(train_q)
    rng = random.Random(f"{seed}:{dataset}")
    indices = sorted(rng.sample(range(len(train_q)), n_demos))
    return indices, [train_q[i] for i in indices]


def count_reusable(reuse_root: Path, dataset: str, sampled: list) -> tuple[int, int]:
    path = reuse_root / dataset / "demo_cantor_traces.json"
    if not path.is_file():
        raise FileNotFoundError(f"reuse library missing: {path}")
    rows = json.loads(path.read_text(encoding="utf-8"))
    available = {(row.get("question") or {}).get("qid")
                 for row in rows if row.get("trace")}
    wanted = {q["qid"] for q in sampled}
    return len(wanted & available), len(wanted - available)


def strip_final_answer(raw: str) -> str:
    matches = list(re.finditer(r"(?im)^\s*final\s+answer\s*[:：]", raw or ""))
    if matches:
        return (raw[:matches[-1].start()]).strip()
    return (raw or "").strip()


def _raw_for_reasoning(trace_dict: dict) -> str:
    for key in ("path_raw_answers", "all_raw_answers"):
        raws = trace_dict.get(key) or []
        for raw in reversed(raws):
            if str(raw or "").strip():
                return str(raw)
    return ""


def build_trace(question, prediction: str, trace_dict: dict, backbone: str):
    from src.common.data_structures import CantorTrace

    raw = _raw_for_reasoning(trace_dict)
    reasoning = strip_final_answer(raw)
    return CantorTrace(
        qid=question.qid,
        backbone=backbone,
        num_demos=0,
        expert_prior=None,
        image_summary="",
        principle_analysis=reasoning,
        decision_rationale="",
        sub_tasks=[],
        expert_answers={},
        supplementary_information="",
        final_answer=prediction,
        total_tokens=int(trace_dict.get("total_tokens", 0) or 0),
        total_cost=float(trace_dict.get("total_cost", 0.0) or 0.0),
        total_latency=float(trace_dict.get("total_latency", 0.0) or 0.0),
        decision_demo_count=0,
        expert_demo_hits=0,
        synthesis_demo_count=0,
        selected_demo_ids=[],
        demo_format="cot_ordinary_v1",
        stage_calls=dict(trace_dict.get("stage_calls") or {}),
        stage_tokens=dict(trace_dict.get("stage_tokens") or {}),
        stage_cost=dict(trace_dict.get("stage_cost") or {}),
        stage_latency=dict(trace_dict.get("stage_latency") or {}),
        stage_errors=dict(trace_dict.get("stage_errors") or {}),
        retry_count=int(trace_dict.get("retry_count", 0) or 0),
        requested_demo_count=0,
        decision_injected_demo_ids=[],
        expert_injected_demo_ids=[],
        synthesis_injected_demo_ids=[],
        demo_image_injected=False,
        demo_injection_mode="none",
        demo_truncation_occurred=bool(trace_dict.get("truncated")),
        demo_truncation_reason=("host_truncated"
                                if trace_dict.get("truncated") else None),
        synthesis_finish_reasons=list(trace_dict.get("finish_reasons") or []),
        synthesis_empty_retries=0,
        synthesis_answer_source=str(trace_dict.get("answer_source", "cot")),
    )


class CachedTraceEngine:
    """Same .run contract as CantorEngine; serves precomputed CoT traces."""

    def __init__(self, traces: dict):
        self._traces = traces

    def run(self, question, selected_backbone, selected_demos=None,
            expert_prior=None):
        if selected_demos:
            raise ValueError("CoT demo build must run zero-shot")
        return self._traces.get(question.qid)


def prepare_out_dir(source_dir: Path, out_dir: Path) -> None:
    stale = [name for name in DEMO_FILES + ("demo_cantor_traces_v2.json",)
             if (out_dir / name).exists()]
    if stale:
        raise SystemExit(f"[abort] demo artifacts already present: {stale}")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[resume] reusing prepared dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in COPY_FILES + OPTIONAL_COPY:
        src = source_dir / name
        if not src.is_file():
            if name in OPTIONAL_COPY:
                continue
            raise FileNotFoundError(f"missing phase1 product: {src}")
        shutil.copy2(src, out_dir / name)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["both", "mathvista", "scienceqa"],
                    default="both")
    ap.add_argument("--n-demos", type=int, default=100)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--workers", type=int, default=1,
                    help="question-level API concurrency (1 = Cantor-build order)")
    ap.add_argument("--source-phase1", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--reuse-from", type=Path, default=None,
                    help="phase1 root whose {dataset}/demo_cantor_traces.json "
                         "traces are reused instead of re-running CoT")
    ap.add_argument("--api-timeout", type=float, default=None)
    ap.add_argument("--api-max-retries", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    datasets = (["mathvista", "scienceqa"] if args.dataset == "both"
                else [args.dataset])
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

    plans = {}
    for dataset in datasets:
        source_dir = args.source_phase1 / dataset
        train_path = source_dir / "train_questions.json"
        if not train_path.is_file():
            raise FileNotFoundError(train_path)
        train_q = json.loads(train_path.read_text(encoding="utf-8"))
        if args.n_demos > len(train_q):
            raise SystemExit(f"n-demos {args.n_demos} > {len(train_q)}")
        indices, sampled = sample_questions(
            dataset, train_q, args.n_demos, args.seed)
        missing_images = [q["qid"] for q in sampled
                          if not q.get("image_path")
                          or not Path(q["image_path"]).is_file()]
        if missing_images:
            raise SystemExit(
                f"missing images in sample ({dataset}): {missing_images[:5]}")
        out_dir = args.out_root / dataset
        plans[dataset] = {
            "source_dir": source_dir, "out_dir": out_dir,
            "n_source": len(train_q),
            "indices": indices, "sampled": sampled,
            "types": Counter(q.get("question_type") for q in sampled),
            "solutions": sum(1 for q in sampled
                             if str((q.get("metadata") or {}).get("solution") or "").strip()),
        }
        print(f"[plan] {dataset}: n_source={len(train_q)} sample={len(sampled)} "
              f"types={dict(plans[dataset]['types'])} "
              f"with_solution={plans[dataset]['solutions']} "
              f"out={out_dir}")
        if args.reuse_from:
            n_reuse, n_missing = count_reusable(
                args.reuse_from, dataset, sampled)
            plans[dataset]["n_reuse"] = n_reuse
            plans[dataset]["n_missing"] = n_missing
            print(f"[plan] {dataset}: reuse_traces={n_reuse} "
                  f"new_calls={n_missing}")

        if args.dry_run:
            continue

    if args.dry_run:
        print("[dry-run] no API, no files written")
        return 0

    total_t0 = time.time()
    for dataset, plan in plans.items():
        build_one(dataset, plan, args)

    print(f"\n[build] all datasets done in {(time.time()-total_t0)/60:.1f} min")
    return 0


def build_one(dataset: str, plan: dict, args) -> None:
    source_dir = plan["source_dir"]
    out_dir = plan["out_dir"]
    indices = plan["indices"]
    sampled = plan["sampled"]

    prepare_out_dir(source_dir, out_dir)
    os.environ["MCOT_PHASE1_DIR"] = str(out_dir)

    from src.config import (
        BACKBONE_MODELS, DEMO_BUILD_BACKBONE, DEMO_COORD_SOURCE,
        DEMO_COORD_STRICT, SVD_MAPPER_NEIGHBOR_K, VLM_CLIENT_CONFIG,
    )
    from src.common.data_structures import CantorTrace, Question
    from src.offline.m2_multimodal_encoder import MultimodalEncoder
    from src.offline.m7_demo_repository import build_demo_repository
    from src.online.host_adapters import PromptHostAdapter, eligible_demo
    from src.utils.io_helper import IOHelper
    from src.utils.vlm_client import VLMClient

    questions = [Question.from_dict(q) for q in sampled]

    reuse_traces: dict[str, CantorTrace] = {}
    reuse_correct: dict[str, bool] = {}
    if args.reuse_from:
        reuse_path = args.reuse_from / dataset / "demo_cantor_traces.json"
        if not reuse_path.is_file():
            raise FileNotFoundError(f"reuse library missing: {reuse_path}")
        wanted = {q.qid for q in questions}
        for row in json.loads(reuse_path.read_text(encoding="utf-8")):
            qid = (row.get("question") or {}).get("qid")
            trace_dict = row.get("trace")
            if qid in wanted and trace_dict:
                reuse_traces[qid] = CantorTrace.from_dict(trace_dict)
                reuse_correct[qid] = bool(row.get("correctness"))
        print(f"[build] {dataset}: reused {len(reuse_traces)} traces, "
              f"{len(questions) - len(reuse_traces)} new CoT calls")

    vlm_config = dict(VLM_CLIENT_CONFIG)
    if args.api_timeout is not None:
        vlm_config["timeout_override"] = float(args.api_timeout)
    if args.api_max_retries is not None:
        vlm_config["max_retries"] = int(args.api_max_retries)
    client = VLMClient(config=vlm_config)
    adapter = PromptHostAdapter("ordinary_CoT", vlm_client=client,
                                max_tokens=2048)

    pending = [q for q in questions if q.qid not in reuse_traces]
    print(f"\n[build] {dataset}: {len(pending)} ordinary CoT calls "
          f"(backbone={DEMO_BUILD_BACKBONE}, workers={args.workers})")
    traces = dict(reuse_traces)
    records = []
    for q in questions:
        trace = reuse_traces.get(q.qid)
        if trace is None:
            continue
        records.append({
            "qid": q.qid, "status": "reused",
            "final_answer": trace.final_answer,
            "parse_status": "ok", "answer_source": "reused",
            "truncated": bool(trace.demo_truncation_occurred),
            "emergency_attempt": False,
            "tokens": int(trace.total_tokens),
            "cost": float(trace.total_cost),
            "latency": float(trace.total_latency),
            "reasoning_chars": len(trace.principle_analysis),
        })
    started = time.time()

    def run_one(q):
        try:
            prediction, trace_dict = adapter.run(
                q, DEMO_BUILD_BACKBONE, [], None)
        except Exception as exc:  # mirror the Cantor build's trace=None path
            return q.qid, None, {
                "qid": q.qid, "status": "exception", "error": repr(exc),
                "final_answer": "", "parse_status": "failure",
                "truncated": False, "emergency_attempt": False,
                "tokens": 0, "cost": 0.0, "latency": 0.0,
                "reasoning_chars": 0,
            }
        ok = (trace_dict.get("parse_status") == "ok"
              and bool(str(prediction or "").strip()))
        record = {
            "qid": q.qid,
            "status": "ok" if ok else "unresolved",
            "final_answer": str(prediction or ""),
            "parse_status": trace_dict.get("parse_status"),
            "answer_source": trace_dict.get("answer_source"),
            "truncated": bool(trace_dict.get("truncated")),
            "emergency_attempt": bool(trace_dict.get("emergency_attempt")),
            "tokens": int(trace_dict.get("total_tokens", 0) or 0),
            "cost": float(trace_dict.get("total_cost", 0.0) or 0.0),
            "latency": float(trace_dict.get("total_latency", 0.0) or 0.0),
        }
        if not ok:
            return q.qid, None, record
        trace = build_trace(q, prediction, trace_dict, DEMO_BUILD_BACKBONE)
        record["reasoning_chars"] = len(trace.principle_analysis)
        return q.qid, trace, record

    if args.workers == 1:
        for i, q in enumerate(pending, 1):
            qid, trace, record = run_one(q)
            traces[qid] = trace
            records.append(record)
            print(f"  [{i}/{len(pending)}] {qid} {record['status']} "
                  f"ans={record['final_answer'][:40]!r} "
                  f"reason_chars={record.get('reasoning_chars', 0)}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, q): q for q in pending}
            done = 0
            for fut in as_completed(futures):
                qid, trace, record = fut.result()
                traces[qid] = trace
                records.append(record)
                done += 1
                print(f"  [{done}/{len(pending)}] {qid} {record['status']} "
                      f"ans={record['final_answer'][:40]!r} "
                      f"reason_chars={record.get('reasoning_chars', 0)}")

    records.sort(key=lambda r: r["qid"])
    print(f"[build] {dataset}: traces ok={sum(t is not None for t in traces.values())}"
          f"/{len(questions)} in {(time.time()-started)/60:.1f} min "
          f"({len(reuse_traces)} reused, {len(pending)} new calls)")

    demo_profiles = IOHelper.load_json(
        out_dir / "demo_profiles.json").get("profiles", {})
    anchor_profiles = IOHelper.load_json(out_dir / "anchor_profiles.json")
    anchor_emb = IOHelper.load_array(out_dir / "anchor_embeddings.npy")
    Z = IOHelper.load_array(out_dir / "Z.npy")
    P = IOHelper.load_array(out_dir / "P.npy")
    model_list = BACKBONE_MODELS[:6]

    retriever = build_demo_repository(
        train_questions=questions,
        anchor_embeddings=anchor_emb,
        anchor_svd_coords=Z,
        encoder=MultimodalEncoder(),
        cantor_engine=CachedTraceEngine(traces),
        coord_source=DEMO_COORD_SOURCE,
        demo_profiles=demo_profiles,
        anchor_profiles=anchor_profiles,
        neighbor_k=SVD_MAPPER_NEIGHBOR_K,
        strict=DEMO_COORD_STRICT,
        model_capability_vectors=P,
        model_names=[m["name"] for m in model_list],
    )

    # Keep the original construction index in the ID, not the sample position.
    for pos, demo in enumerate(retriever.demos):
        original_index = indices[pos]
        demo.drid = f"demo_train_{original_index}"
        demo.metadata["train_index"] = original_index
        demo.metadata["sample_position"] = pos
        demo.metadata["cot_build"] = True

    IOHelper.save_array(retriever.get_svd_coords(),
                        out_dir / "demo_svd_coords.npy")
    IOHelper.save_array(retriever.get_semantic_vecs(),
                        out_dir / "demo_semantic_vecs.npy")
    IOHelper.save_json([d.to_dict() for d in retriever.demos],
                       out_dir / "demo_cantor_traces.json")

    cot_eligible = [d for d in retriever.demos if eligible_demo(d, "ordinary_CoT")]
    direct_eligible = [d for d in retriever.demos if eligible_demo(d, "DirectQA")]
    rationale_from_solution = sum(
        1 for d in retriever.demos
        if str((d.question.metadata or {}).get("solution") or "").strip())
    built_correct = {d.question.qid: bool(d.correctness)
                     for d in retriever.demos}
    reuse_mismatch = sorted(
        qid for qid, ok in reuse_correct.items()
        if qid in built_correct and built_correct[qid] != ok)
    new_records = [r for r in records if r["status"] != "reused"]
    summary = {
        "dataset": dataset,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_phase1": str(source_dir),
        "reuse_from": str(args.reuse_from) if args.reuse_from else None,
        "out_phase1": str(out_dir),
        "seed": args.seed,
        "sampling": ("all" if len(questions) == plan["n_source"]
                     else "simple_random_without_replacement"),
        "n_source": plan["n_source"],
        "n_sampled": len(questions),
        "sampled_indices": indices,
        "sampled_qids": [q.qid for q in questions],
        "question_type_counts": dict(plan["types"]),
        "demo_host": "ordinary_CoT",
        "build_backbone": DEMO_BUILD_BACKBONE,
        "coord_source": DEMO_COORD_SOURCE,
        "neighbor_k": SVD_MAPPER_NEIGHBOR_K,
        "trace_ok": sum(t is not None for t in traces.values()),
        "trace_failed": sum(t is None for t in traces.values()),
        "reused_traces": len(reuse_traces),
        "new_calls": len(pending),
        "reused_qids": sorted(reuse_traces),
        "reuse_correctness_mismatches": reuse_mismatch,
        "correct": sum(bool(d.correctness) for d in retriever.demos),
        "incorrect": sum(not bool(d.correctness) for d in retriever.demos),
        "quality_1_0": sum(d.quality_score == 1.0 for d in retriever.demos),
        "quality_0_5": sum(d.quality_score == 0.5 for d in retriever.demos),
        "eligible_ordinary_CoT": len(cot_eligible),
        "eligible_DirectQA": len(direct_eligible),
        "rationale_prefers_metadata_solution": rationale_from_solution,
        "truncated": sum(r.get("truncated", False) for r in records),
        "emergency": sum(r.get("emergency_attempt", False) for r in records),
        "unresolved": sum(r["status"] in ("unresolved", "exception")
                          for r in records),
        "tokens_new": sum(r.get("tokens", 0) for r in new_records),
        "cost_new": sum(r.get("cost", 0.0) for r in new_records),
        "tokens_reused": sum(t.total_tokens for t in reuse_traces.values()),
        "cost_reused": sum(t.total_cost for t in reuse_traces.values()),
        "total_tokens": sum(r.get("tokens", 0) for r in records),
        "total_cost": sum(r.get("cost", 0.0) for r in records),
        "records": records,
    }
    write_json(out_dir / "cot_build_manifest.json", summary)
    analysis_name = args.out_root.name.replace("phase1_", "")
    log_dir = ROOT / "outputs/analysis" / analysis_name
    write_json(log_dir / f"{dataset}_build_summary.json", summary)

    print(f"[build] {dataset}: correct={summary['correct']} "
          f"incorrect={summary['incorrect']} "
          f"eligible(CoT)={summary['eligible_ordinary_CoT']} "
          f"eligible(DirectQA)={summary['eligible_DirectQA']} "
          f"solution_rationale={summary['rationale_prefers_metadata_solution']}")
    print(f"[build] {dataset}: reused={summary['reused_traces']} "
          f"new_calls={summary['new_calls']} "
          f"new_cost={summary['cost_new']:.2f} "
          f"reused_cost={summary['cost_reused']:.2f} "
          f"truncated={summary['truncated']} unresolved={summary['unresolved']} "
          f"reuse_mismatch={len(summary['reuse_correctness_mismatches'])}")
    print(f"[build] wrote {out_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
