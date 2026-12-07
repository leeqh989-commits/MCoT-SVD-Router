"""
Phase2 管道 — 在线实验评估 (最简版)
加载 Phase1 产物 → 运行 B0-B5 + E-A1/E-A2 → 计算 Acc (统一 LLM judge)

用法:
    python scripts/run_phase2.py                       # 默认 8 组, 输出到 outputs/phase2
    python scripts/run_phase2.py --subset 30           # 调试: 只用前 30 道测试题
    python scripts/run_phase2.py --groups B0 B1 B3 B5 --out-dir outputs/phase2_rerun_A
                                                       # 拆组并行: 各进程写各自目录
"""
import argparse
import hashlib
import json
import os
import sys
import time
import numpy as np
from datetime import datetime, timezone
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    N_TEST_SUBSET, PHASE1_PRODUCTS as DEFAULT_PHASE1_PRODUCTS, PHASE2_DIR,
    BACKBONE_MODELS, PROBE_MODELS, VLM_CLIENT_CONFIG, DEMO_RENDER_MODE,
    SVD_MAPPER_NEIGHBOR_K,
)
from src.utils.io_helper import IOHelper
from src.utils import provider_stop
from src.common.data_structures import Question, Demonstration, DemoRetriever


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_run_manifest(
    out_dir: str,
    run_id: Optional[str],
    groups: List[str],
    test_questions: List[Question],
    protocol: str,
    dataset: str,
    phase1_products: dict,
    calibration_manifest_path: Optional[str] = None,
    host: str = "Cantor",
    model_pool_size: int = 6,
    calibration_params: Optional[dict] = None,
    profile_cache_path: Optional[str] = None,
    question_file: Optional[str] = None,
    runtime_cache_path: Optional[str] = None,
    judge_cache_path: Optional[str] = None,
    question_workers: int = 1,
    api_timeout: Optional[float] = None,
    api_max_retries: Optional[int] = None,
    semantic_cache_path: Optional[str] = None,
    candidate_parameters_path: Optional[str] = None,
    only_qids_file: Optional[str] = None,
    resume: bool = False,
) -> None:
    """Write the non-secret run metadata before any online call starts."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source_files = [
        os.path.join(root, "scripts", "run_phase2.py"),
        os.path.join(root, "src", "experiments", "m13_experiment_runner.py"),
        os.path.join(root, "src", "online", "cantor_engine.py"),
        os.path.join(root, "src", "evaluation", "m14_metrics_calculator.py"),
        os.path.join(root, "src", "online", "host_adapters.py"),
        os.path.join(root, "src", "online", "m10_demo_retriever.py"),
        os.path.join(root, "src", "online", "m11_model_router.py"),
        os.path.join(root, "src", "online", "a01_representation_contract.py"),
        os.path.join(root, "src", "online", "a01_full_representation.py"),
        os.path.join(root, "src", "config.py"),
        os.path.join(root, "src", "utils", "provider_stop.py"),
        os.path.join(root, "src", "utils", "vlm_client.py"),
        os.path.join(root, "src", "online", "m8_profile_builder.py"),
    ]
    phase1_hashes = {}
    for name, path in phase1_products.items():
        if isinstance(path, str) and os.path.isfile(path):
            phase1_hashes[name] = _sha256_file(path)
    qid_blob = "\n".join(q.qid for q in test_questions).encode("utf-8")
    manifest = {
        "recovery_format_version": 1,
        "provider_stop_file": getattr(_RECOVERY_STATE, "stop_file", None),
        "protocol_version": protocol,
        "dataset": dataset,
        "run_id": run_id or "adhoc",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "groups": groups,
        "host": host,
        "model_pool_size": model_pool_size,
        "model_pool": [m["name"] for m in BACKBONE_MODELS[:model_pool_size]],
        "probe_models": [m["name"] for m in PROBE_MODELS],
        "selected_parameters": calibration_params or {},
        "profile_cache_sha256": _sha256_file(profile_cache_path) if profile_cache_path and os.path.isfile(profile_cache_path) else None,
        "question_file_sha256": _sha256_file(question_file) if question_file and os.path.isfile(question_file) else None,
        "runtime_cache_path": runtime_cache_path,
        "judge_cache_path": judge_cache_path,
        "question_workers": question_workers,
        "api_timeout": api_timeout,
        "api_max_retries": api_max_retries,
        "test_count": len(test_questions),
        "test_qids_sha256": hashlib.sha256(qid_blob).hexdigest(),
        "only_qids_sha256": _sha256_file(only_qids_file) if only_qids_file and os.path.isfile(only_qids_file) else None,
        "phase1_hashes": phase1_hashes,
        "source_hashes": {
            os.path.relpath(path, root): _sha256_file(path)
            for path in source_files
            if os.path.isfile(path)
        },
        "calibration_policy": (
            "frozen_tune_candidate_test_evaluation_no_test_selection"
            if protocol == "candidate_test_v1" else
            "labeled_calibration_split_only" if protocol == "clean_cantor_v2" else "none"
        ),
    }
    if candidate_parameters_path:
        manifest["candidate_parameters_sha256"] = _sha256_file(candidate_parameters_path)
    if calibration_manifest_path and os.path.isfile(calibration_manifest_path):
        manifest["calibration_manifest_sha256"] = _sha256_file(calibration_manifest_path)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "run_manifest.json")
    if os.path.isfile(path):
        if not resume:
            raise FileExistsError("Run output exists; use --resume with identical inputs: " + path)
        with open(path, encoding="utf-8") as stream:
            previous = json.load(stream)
        if previous.get("recovery_format_version") != 1:
            raise ValueError("This legacy run has no recovery checkpoints; use a new output directory")
        keys = ("dataset", "host", "run_id", "groups", "model_pool", "probe_models",
                "selected_parameters", "profile_cache_sha256", "question_file_sha256",
                "test_qids_sha256", "phase1_hashes", "source_hashes")
        changed = [key for key in keys if manifest.get(key) != previous.get(key)]
        if changed:
            raise ValueError("Resume inputs/method changed: " + ", ".join(changed))
        with open(os.path.join(out_dir, "resume_attempts.jsonl"), "a", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, ensure_ascii=False) + "\n")
        return
    if resume:
        raise ValueError("--resume requires an existing recoverable run_manifest.json")
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _load_calibration_manifest(path: str, dataset: str, host: str,
                               model_pool_size: int, phase1_dir: str) -> dict:
    with open(path, encoding="utf-8") as stream:
        manifest = json.load(stream)
    # The frozen calibration grid is built on the Cantor/J routing protocol.
    # Its selected routing parameters are shared by the four Host adapters;
    # the formal run manifest records the actual Host separately.
    expected = {"dataset": dataset, "model_pool_size": model_pool_size, "status": "FROZEN"}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"calibration {key}: expected {value!r}, got {manifest.get(key)!r}")
    phase1_manifest = os.path.join(phase1_dir, "manifest.json")
    if not os.path.isfile(phase1_manifest):
        raise FileNotFoundError(f"Phase-1 manifest missing: {phase1_manifest}")
    expected_hash = manifest.get("phase1_manifest_sha256")
    if not expected_hash or _sha256_file(phase1_manifest) != expected_hash:
        raise ValueError("Phase-1 snapshot differs from frozen calibration")
    parameters = manifest.get("selected_parameters")
    if not isinstance(parameters, dict) or not {"demo_score", "model_score", "fixed_backbone"} <= parameters.keys():
        raise ValueError("calibration manifest lacks selected_parameters")
    return parameters


def _load_candidate_parameters(path: str, dataset: str, host: str,
                               model_pool_size: int) -> dict:
    with open(path, encoding="utf-8") as stream:
        candidate = json.load(stream)
    expected = {"dataset": dataset, "host": host,
                "model_pool_size": model_pool_size}
    for key, value in expected.items():
        if candidate.get(key) != value:
            raise ValueError(f"candidate {key}: expected {value!r}, got {candidate.get(key)!r}")
    parameters = candidate.get("selected_parameters")
    if not isinstance(parameters, dict) or not {"demo_score", "model_score", "fixed_backbone"} <= parameters.keys():
        raise ValueError("candidate lacks selected_parameters")
    return parameters


def _validate_profile_cache(path: str, questions: List[Question]) -> None:
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    expected_panel = [m["name"] for m in PROBE_MODELS]
    if payload.get("panel") != expected_panel:
        raise ValueError("frozen profile cache probe panel mismatch")
    profiles = payload.get("profiles") or {}
    expected_qids = {q.qid for q in questions}
    if set(profiles) != expected_qids:
        raise ValueError(f"frozen profile cache qids differ: missing={len(expected_qids-set(profiles))}, extra={len(set(profiles)-expected_qids)}")
    for qid, profile in profiles.items():
        for field in ("probe_cost_units", "probe_tokens_by_model", "probe_latency_by_model", "probe_error_by_model"):
            if field not in profile:
                raise ValueError(f"profile {qid} missing accounting field {field}")


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * quantile
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (pos - lower)


def _runtime_summary(data: dict) -> dict:
    predictions = data["predictions"]
    traces = data["cantor_traces"]
    routes = data["routing_logs"]
    n = len(predictions)
    if not (n == len(traces) == len(routes)):
        raise ValueError("runtime trace, routing log, and prediction counts differ")
    valid = parse_ok = api_error = 0
    host_cost = routing_cost = 0.0
    host_tokens = routing_tokens = host_calls = probe_calls = 0
    cost_covered = tokens_covered = 0
    latencies = []
    for prediction, trace, route in zip(predictions, traces, routes):
        stage_errors = sum(int(x) for x in (trace.get("stage_errors") or {}).values())
        probe_errors = route.get("probe_error_count")
        failed = stage_errors > 0 or (probe_errors or 0) > 0
        parsed = bool(str(prediction or "").strip()) and trace.get("parse_status", "ok") == "ok"
        parse_ok += int(parsed)
        valid += int(parsed and not failed)
        api_error += int(failed)
        host_cost += float(trace.get("total_cost", 0.0))
        host_tokens += int(trace.get("total_tokens", 0))
        host_calls += sum(int(x) for x in (trace.get("stage_calls") or {}).values())
        profile = route.get("profile") or {}
        probe_calls += len(profile.get("confidences", []))
        if not profile or route.get("probe_cost_units") is not None:
            cost_covered += 1
            routing_cost += float(route.get("probe_cost_units") or 0.0)
        if not profile or route.get("probe_tokens") is not None:
            tokens_covered += 1
            routing_tokens += int(route.get("probe_tokens") or 0)
        latencies.append(float(trace.get("total_latency", 0.0)) +
                         float(route.get("routing_wall_seconds", 0.0)))
    return {
        "ValidCompletionRate": valid / n if n else 0.0,
        "ParseSuccessRate": parse_ok / n if n else 0.0,
        # APIErrorRate covers routing/host provider failures.  Judge failures
        # are reported separately by M14 as JudgeApiErrorRate and reduce
        # JudgeCoverage; keeping both prevents the two denominators from being
        # conflated.
        "APIErrorRate": api_error / n if n else 0.0,
        "HostAPIErrorRate": api_error / n if n else 0.0,
        "AverageHostCostUnits": host_cost / n if n else 0.0,
        "AverageRoutingCostUnits": routing_cost / n if n and cost_covered == n else None,
        "AverageOnlineCostUnits": ((host_cost + routing_cost) / n
                                   if n and cost_covered == n else None),
        "CostCoverage": cost_covered / n if n else 0.0,
        "HostTokensPerQ": host_tokens / n if n else 0.0,
        "TotalTokensPerQ": ((host_tokens + routing_tokens) / n
                            if n and tokens_covered == n else None),
        "TokenCoverage": tokens_covered / n if n else 0.0,
        "HostCallsPerQ": host_calls / n if n else 0.0,
        "ProbeCallsPerQ": probe_calls / n if n else 0.0,
        "P50LatencySeconds": _percentile(latencies, 0.5),
        "P95LatencySeconds": _percentile(latencies, 0.95),
        "CostUnit": "normalized_model_factor_x_total_tokens_per_1000",
    }


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase2 在线实验 (最简版)")
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="仅用前 N 道测试题 (调试用); 默认取 config.N_TEST_SUBSET",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="测试集起始偏移 (配合 --subset 切换窗口)",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="要运行的实验组; 默认 DEFAULT_EXPERIMENTS (B0-B5 + E-A1/E-A2)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="输出目录; 默认 outputs/phase2 (并行拆组时请显式指定不同目录)",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="本次运行标识；用于逐题增量日志目录和审计记录",
    )
    parser.add_argument(
        "--protocol",
        choices=["historical", "clean_cantor_v1", "clean_cantor_v2", "calibration_v3", "candidate_test_v1"],
        default="historical",
        help="实验协议；clean_cantor_v1/v2 默认使用 Base/R/S/J 四组",
    )
    parser.add_argument(
        "--dataset",
        choices=["mathvista", "scienceqa"],
        default=None,
        help="数据集；v2 必须显式指定 mathvista 或 scienceqa",
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default=None,
        help="自定义 test qid 文件；v2 image1000 必须使用 split manifest 生成的 test_questions.json",
    )
    parser.add_argument(
        "--calibration-manifest",
        type=str,
        default=None,
        help="v2 已冻结 calibration 选择清单；默认按 dataset 定位",
    )
    parser.add_argument("--phase1-dir", default=None)
    parser.add_argument("--calibration-params-file", default=None,
                        help="calibration_v3 候选参数 JSON；不得从 test 结果产生")
    parser.add_argument("--profile-cache", default=None,
                        help="与当前题目集合精确对应的冻结 probe profile 缓存")
    parser.add_argument("--runtime-cache", default=None,
                        help="跨 calibration candidate 复用相同 Cantor 调用结果的共享缓存")
    parser.add_argument("--judge-cache", default=None,
                        help="跨 calibration candidate 复用相同 Judge 结果的共享缓存")
    parser.add_argument("--question-workers", type=int, default=1,
                        help="并行处理 calibration 题目数；默认 1，手动 calibration 可设为 4-8")
    parser.add_argument("--api-timeout", type=float, default=None,
                        help="覆盖 provider 单次请求 timeout（秒）")
    parser.add_argument("--api-max-retries", type=int, default=None,
                        help="覆盖 provider 重试次数")
    parser.add_argument("--semantic-cache", default=None,
                        help="跨 calibration candidate 复用 M2 query semantic vectors")
    parser.add_argument("--only-qids-file", default=None,
                        help="只跑文件中列出的 qid（修补单题级 provider 失败）；"
                             "需同时传入按该子集过滤的 --profile-cache")
    parser.add_argument("--no-trace-sidecar", action="store_true",
                        help="关闭 trace sidecar（默认在指定 --run-id 时启用：主 trace 保持轻量，"
                             "全量候选分项写入独立的压缩列式 sidecar）")
    parser.add_argument("--model-pool-size", type=int, choices=[3, 6], default=6)
    parser.add_argument("--engineering-smoke", action="store_true",
                        help="允许使用 construction/tune 小样本；不得进入正式结果表")
    parser.add_argument(
        "--host", choices=["DirectQA", "ordinary_CoT", "CoT_SC", "Cantor"],
        default="Cantor", help="主实验 Host；四组 Base/R/S/J 使用同一适配器",
    )
    parser.add_argument(
        "--probe-panel", nargs="+", default=None,
        help="只用列出的 probe（必须是当前面板的前缀）；B06 嵌套扫描用",
    )
    parser.add_argument("--fixed-backbone", default=None,
                        help="覆盖 Base 的固定 backbone（B02 逐模型对照用）")
    parser.add_argument("--demo-k", type=int, default=None,
                        help="覆盖固定示例数（B02 零示例对照用 demo_k=0）")
    parser.add_argument("--provider-stop-file", default=None,
                        help="Shared billing/auth stop marker for all processes in this batch")
    parser.add_argument("--resume", action="store_true",
                        help="Resume identical run; reuse completed questions and successful judgments")
    return parser.parse_args(argv)


def _run_phase2_impl(
    subset: Optional[int] = None,
    groups: Optional[List[str]] = None,
    out_dir: Optional[str] = None,
    offset: int = 0,
    run_id: Optional[str] = None,
    protocol: str = "historical",
    calibration_manifest_path: Optional[str] = None,
    dataset: Optional[str] = None,
    test_file: Optional[str] = None,
    phase1_dir: Optional[str] = None,
    model_pool_size: int = 6,
    host: str = "Cantor",
    engineering_smoke: bool = False,
    profile_cache_path: Optional[str] = None,
    calibration_params_file: Optional[str] = None,
    runtime_cache_path: Optional[str] = None,
    judge_cache_path: Optional[str] = None,
    question_workers: int = 1,
    api_timeout: Optional[float] = None,
    api_max_retries: Optional[int] = None,
    semantic_cache_path: Optional[str] = None,
    no_trace_sidecar: bool = False,
    only_qids_file: Optional[str] = None,
    probe_panel: Optional[List[str]] = None,
    fixed_backbone: Optional[str] = None,
    demo_k: Optional[int] = None,
    provider_stop_file: Optional[str] = None,
    resume: bool = False,
):
    from src.experiments.m13_experiment_runner import (
        M13ExperimentRunner,
        DEFAULT_EXPERIMENTS,
        CLEAN_MAIN_EXPERIMENTS,
    )
    if probe_panel:
        # The runner imports `config` (root) while this script imports
        # `src.config`; both load the same file as distinct module objects, so
        # the panel list must be truncated in both or the strict profile-cache
        # check disagrees with the runner.
        import src.config as _src_config
        import config as _legacy_config
        full_panel = [m["name"] for m in _src_config.PROBE_MODELS]
        if list(probe_panel) != full_panel[:len(probe_panel)]:
            raise ValueError(
                f"probe panel {probe_panel} must be a prefix of {full_panel}")
        k = len(probe_panel)
        _src_config.PROBE_MODELS[:] = _src_config.PROBE_MODELS[:k]
        _legacy_config.PROBE_MODELS[:] = _legacy_config.PROBE_MODELS[:k]
    out_dir = out_dir or PHASE2_DIR
    run_id = run_id or "phase2_recoverable"
    stop_file = provider_stop_file or os.path.join(out_dir, "STOP_PROVIDER.json")
    _RECOVERY_STATE.stop_file = os.path.abspath(stop_file)
    provider_stop.configure(stop_file, os.path.join(out_dir, "request_attempts.jsonl"))
    provider_stop.check()
    if judge_cache_path is None:
        judge_cache_path = os.path.join(out_dir, "judge_checkpoint.json")
    if model_pool_size not in {3, 6}:
        raise ValueError("model_pool_size must be 3 or 6")
    phase1_dir = phase1_dir or os.path.dirname(DEFAULT_PHASE1_PRODUCTS["train_questions"])
    profile_cache_path = profile_cache_path or os.path.join(phase1_dir, "test_profiles.json")
    PHASE1_PRODUCTS = {
        key: os.path.join(phase1_dir, os.path.basename(path))
        for key, path in DEFAULT_PHASE1_PRODUCTS.items()
    }
    if protocol == "clean_cantor_v2" and not engineering_smoke:
        gate_path = os.path.join("outputs", "formal_prereqs_audit_v3.json")
        if not os.path.isfile(gate_path):
            raise ValueError(
                "formal main run requires a current PASS gate; run "
                "scripts/verify_formal_prereqs.py first"
            )
        with open(gate_path, encoding="utf-8") as gate_stream:
            gate = json.load(gate_stream)
        if gate.get("status") != "PASS":
            raise ValueError(
                "formal main run blocked by outputs/formal_prereqs_audit_v3.json: "
                + "; ".join(gate.get("errors", []))
            )
        if subset is not None or offset != 0 or N_TEST_SUBSET is not None:
            raise ValueError("formal test must run the full registered split")
        if os.path.isdir(out_dir) and os.listdir(out_dir) and not resume:
            raise FileExistsError(f"formal output directory is not empty: {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    if protocol == "clean_cantor_v2" and not dataset:
        raise ValueError("clean_cantor_v2 requires --dataset mathvista or --dataset scienceqa")
    if protocol == "clean_cantor_v2" and not test_file:
        raise ValueError("clean_cantor_v2 requires --test-file from the dataset split manifest")
    dataset = (dataset or "mathvista").lower()
    if protocol == "candidate_test_v1":
        if not dataset or not test_file or not calibration_params_file:
            raise ValueError("candidate_test_v1 requires explicit dataset, test file and frozen candidate parameters")
        if subset is not None or offset != 0 or N_TEST_SUBSET is not None:
            raise ValueError("candidate_test_v1 requires the full 200-question split")
        if groups is not None and groups != CLEAN_MAIN_EXPERIMENTS:
            raise ValueError("candidate_test_v1 requires exactly Base/R/S/J")
        if os.listdir(out_dir) and not resume:
            raise FileExistsError(f"candidate test output directory is not empty: {out_dir}")
    if groups is None:
        groups = CLEAN_MAIN_EXPERIMENTS if protocol in {"clean_cantor_v1", "clean_cantor_v2", "calibration_v3", "candidate_test_v1"} else DEFAULT_EXPERIMENTS
    # A01 matched pair: one arm per process.  Sharing a process is technically
    # possible but the run manifest binds a single representation object, and
    # separate processes keep the two arms' source/input hashes independent.
    a01_full_groups = ("A01_FullLR_matched", "A01_FullRaw_matched")
    a01_full_hits = [g for g in groups if g in a01_full_groups]
    if a01_full_hits and len(groups) != 1:
        raise ValueError(
            "A01 matched groups must run one arm per process; got " + repr(groups))
    a01_full_variant = None
    if a01_full_hits:
        a01_full_variant = "LR" if groups[0] == "A01_FullLR_matched" else "Raw"
    if protocol == "clean_cantor_v2" and not engineering_smoke and groups != CLEAN_MAIN_EXPERIMENTS:
        raise ValueError("formal main run requires exactly Base/R/S/J in frozen order")
    calibration_params = None
    if protocol == "clean_cantor_v2":
        calibration_manifest_path = calibration_manifest_path or os.path.join(
            "outputs", "calibration", "cantor_main_v2_fast", dataset,
            "calibration_manifest.json"
        )
        if not os.path.isfile(calibration_manifest_path):
            raise FileNotFoundError(
                "clean_cantor_v2 requires a frozen calibration_manifest.json; "
                f"not found: {calibration_manifest_path}"
            )
        calibration_params = _load_calibration_manifest(
            calibration_manifest_path, dataset, host, model_pool_size, phase1_dir
        )
    elif protocol in {"calibration_v3", "candidate_test_v1"}:
        if not test_file or not calibration_params_file:
            raise ValueError("calibration_v3 requires --test-file and --calibration-params-file")
        calibration_params = _load_candidate_parameters(
            calibration_params_file, dataset, host, model_pool_size
        )
    if calibration_params is not None:
        if fixed_backbone is not None:
            calibration_params["fixed_backbone"] = fixed_backbone
        if demo_k is not None:
            calibration_params["demo_k"] = int(demo_k)

    print("=" * 60)
    print(f"Phase 2: 在线实验 | 组={groups}")
    print(f"  输出目录: {out_dir}")
    print("=" * 60)

    # ============ 加载 Phase1 产物 ============
    print("\n[加载] Phase1 产物...")
    from src.offline.m1_dataloader import load_dataset
    if test_file:
        with open(test_file, encoding="utf-8") as stream:
            test_q = [Question.from_dict(item) for item in json.load(stream)]
    else:
        _, test_q = load_dataset(dataset)

    # 调试子集: --subset 优先于 config.N_TEST_SUBSET
    if subset is None and N_TEST_SUBSET is not None:
        subset = N_TEST_SUBSET
    if offset > 0:
        test_q = test_q[offset:]
        print(f"  [窗口] 从第 {offset} 题开始")
    if subset is not None:
        test_q = test_q[:subset]
        print(f"  [调试] 测试集截断为 {len(test_q)} 题")
    if only_qids_file:
        with open(only_qids_file, encoding="utf-8") as stream:
            keep = set(json.load(stream))
        before = len(test_q)
        test_q = [q for q in test_q if q.qid in keep]
        missing = keep - {q.qid for q in test_q}
        if missing:
            raise ValueError(
                f"only-qids file lists {len(missing)} qids absent from the test file")
        print(f"  [修补] 仅重跑 {len(test_q)}/{before} 题 (only-qids)")
    print(f"  测试题: {len(test_q)}")
    if protocol == "clean_cantor_v2" and not engineering_smoke and len(test_q) != 200:
        raise ValueError(f"formal test expected 200 questions, got {len(test_q)}")
    if protocol == "clean_cantor_v2" and not engineering_smoke:
        _validate_profile_cache(profile_cache_path, test_q)
    if protocol == "candidate_test_v1" and len(test_q) != 200:
        raise ValueError(f"candidate test expected 200 questions, got {len(test_q)}")
    if protocol in {"calibration_v3", "candidate_test_v1"}:
        _validate_profile_cache(profile_cache_path, test_q)

    if a01_full_variant is not None:
        # Record/hash only the products this arm actually reads.  In particular
        # P/Z/U/sigma/demo_svd_coords are not even listed, so a Raw manifest
        # cannot imply a spectral input.
        _a01_phase1_keys = {
            "S_ans", "anchor_profiles", "anchor_profiles_panel",
            "anchor_embeddings", "anchor_questions",
            "demo_cantor_traces", "demo_cantor_traces_v2",
            "demo_semantic_vecs", "demo_profiles",
        }
        PHASE1_PRODUCTS = {
            key: path for key, path in PHASE1_PRODUCTS.items()
            if key in _a01_phase1_keys
        }

    _write_run_manifest(
        out_dir=out_dir,
        run_id=run_id,
        groups=groups,
        test_questions=test_q,
        protocol=protocol,
        dataset=dataset,
        phase1_products=PHASE1_PRODUCTS,
        calibration_manifest_path=calibration_manifest_path,
        host=host,
        model_pool_size=model_pool_size,
        calibration_params=calibration_params,
        profile_cache_path=profile_cache_path,
        question_file=test_file,
        runtime_cache_path=runtime_cache_path,
        question_workers=question_workers,
        semantic_cache_path=semantic_cache_path,
        api_timeout=api_timeout,
        api_max_retries=api_max_retries,
        judge_cache_path=judge_cache_path,
        candidate_parameters_path=calibration_params_file,
        only_qids_file=only_qids_file,
        resume=resume,
    )

    route_score_mode = (calibration_params or {}).get("route_score_mode", "corrected")
    if route_score_mode not in {"corrected", "legacy"}:
        raise ValueError(f"unsupported route_score_mode: {route_score_mode}")
    anchor_profiles = IOHelper.load_json(PHASE1_PRODUCTS["anchor_profiles"])
    anchor_embeddings = IOHelper.load_array(PHASE1_PRODUCTS["anchor_embeddings"])
    anchor_q = [
        Question.from_dict(q)
        for q in IOHelper.load_json(PHASE1_PRODUCTS["anchor_questions"])
    ]

    trace_path = PHASE1_PRODUCTS["demo_cantor_traces"]
    rejudged_path = os.path.join(
        os.path.dirname(trace_path), "demo_cantor_traces_v2.json")
    # Prefer the re-judged pool only when it was produced after the raw pool;
    # a fresh Phase-1 build already contains the corrected judge and must win.
    if (os.path.isfile(rejudged_path)
            and os.path.getmtime(rejudged_path) >= os.path.getmtime(trace_path)):
        trace_path = rejudged_path
        print(f"  demo pool: v2 re-judged ({os.path.basename(trace_path)})")
    demos_raw = IOHelper.load_json(trace_path)
    ds = IOHelper.load_array(PHASE1_PRODUCTS["demo_semantic_vecs"])

    demos = [Demonstration.from_dict(d) for d in demos_raw]
    for i, d in enumerate(demos):
        if i < len(ds):
            d.semantic_vec = ds[i]

    if a01_full_variant is not None:
        # Narrow loading branch: no P/Z/U/sigma, no demo_svd_coords, no SVD
        # compatibility cache.  LR builds its operator from S_ans inside the
        # representation; Raw uses the centered matrix directly.
        from src.online.a01_full_representation import (
            A01_FULL_RANK, A01FullRepresentation, demo_profile_order,
        )
        S_ans = IOHelper.load_array(PHASE1_PRODUCTS["S_ans"])
        demo_profile_payload = IOHelper.load_json(
            PHASE1_PRODUCTS["demo_profiles"])
        demo_profile_map = demo_profile_payload.get(
            "profiles", demo_profile_payload)
        ordered_demo_profiles = demo_profile_order(
            demos_raw, demo_profile_map)
        model_names = [m["name"] for m in BACKBONE_MODELS[:model_pool_size]]
        representation = A01FullRepresentation(
            variant=a01_full_variant,
            rank=int(A01_FULL_RANK[dataset]),
            score_matrix=S_ans,
            model_names=model_names,
            anchor_profiles=anchor_profiles,
            demo_profiles=ordered_demo_profiles,
            neighbor_k=int((calibration_params or {}).get(
                "neighbor_k", SVD_MAPPER_NEIGHBOR_K)),
            temperature=1.0,
        )
        retriever = DemoRetriever(
            demos=demos,
            demo_semantic_vecs=ds,
            demo_svd_coords=None,
            demo_quality_scores=None,
        )
        arm_repo = representation.build_demo_retriever(demos, ds)
        print(f"  A01 {a01_full_variant}: S{S_ans.shape}, "
              f"rank={representation.rank}, demos={len(retriever)}, "
              f"test={len(test_q)}, decomposition_calls="
              f"{representation.diagnostics.get('decomposition_calls')}")
        phase1_products = {
            "S_ans": S_ans,
            "anchor_profiles": anchor_profiles,
            "anchor_questions": anchor_q,
            "anchor_embeddings": anchor_embeddings,
            "demo_repository": retriever,
            "a01_full_representation": representation,
            "a01_full_demo_repository": arm_repo,
        }
    else:
        P = IOHelper.load_array(PHASE1_PRODUCTS["svd_P"])
        Z = IOHelper.load_array(PHASE1_PRODUCTS["svd_Z"])
        route_path = PHASE1_PRODUCTS.get("svd_P_route")
        U_route = (
            IOHelper.load_array(route_path)
            if route_path and os.path.isfile(route_path)
            else IOHelper.load_array(PHASE1_PRODUCTS["svd_U"])
        )
        S_ans = IOHelper.load_array(PHASE1_PRODUCTS["S_ans"])
        bias_path = PHASE1_PRODUCTS.get("model_bias")
        model_bias = (
            IOHelper.load_array(bias_path)
            if bias_path and os.path.isfile(bias_path)
            else np.asarray(S_ans, dtype=np.float64).mean(axis=1)
        )
        if route_score_mode == "legacy":
            U_route, model_bias = P, None
        dz = IOHelper.load_array(PHASE1_PRODUCTS["demo_svd_coords"])
        for i, d in enumerate(demos):
            if i < len(dz):
                d.svd_coord = dz[i]

        retriever = DemoRetriever(
            demos=demos,
            demo_semantic_vecs=ds,
            demo_svd_coords=dz,
            demo_quality_scores=None,
        )
        print(f"  P{P.shape}, Z{Z.shape}, demos={len(retriever)}, test={len(test_q)}")
        phase1_products = {
            "P": P,
            "Z": Z,
            # Standard rank-k route reconstruction: S_mean + U_k @ z_hat,
            # where z_hat is estimated in the existing Z = V_k Sigma_k space.
            "route_model_capability_vectors": U_route,
            "model_bias": model_bias,
            "route_score_mode": route_score_mode,
            "S_ans": S_ans,   # (L, K) 原始评分矩阵; 消融 1「去 SVD 能力空间」用
            "anchor_profiles": anchor_profiles,
            "anchor_questions": anchor_q,
            "anchor_embeddings": anchor_embeddings,
            "retriever": retriever,
            "svd_space": {"P": P, "Z": Z},
            "demo_repository": retriever,
            "model_capability_vectors": P,
        }

    # ============ 组装模块实例 ============
    from src.online.m8_profile_builder import build_profile
    from src.online.m9_svd_mapper import estimate_svd_coordinate
    from src.online.m10_demo_retriever import retrieve_demos
    from src.online.m11_model_router import route_single_backbone
    from src.online.m12_cantor_adapter import M12CantorAdapter
    from src.utils.vlm_client import VLMClient
    from src.online.host_adapters import PromptHostAdapter, eligible_demo

    if host != "Cantor":
        for demo in demos:
            demo.metadata["eligible_for_retrieval"] = eligible_demo(demo, host)

    vlm_config = dict(VLM_CLIENT_CONFIG)
    if api_timeout is not None:
        vlm_config["timeout_override"] = float(api_timeout)
    if api_max_retries is not None:
        vlm_config["max_retries"] = int(api_max_retries)
    shared_vlm_client = VLMClient(config=vlm_config)

    module_instances = {
        "M8": build_profile,
        "M9": estimate_svd_coordinate,
        "M10": retrieve_demos,
        "M11": route_single_backbone,
        "M12": M12CantorAdapter(vlm_client=shared_vlm_client) if host == "Cantor" else PromptHostAdapter(
            host,
            vlm_client=shared_vlm_client,
            sc_paths=int((calibration_params or {}).get("sc_paths", 3)),
            sc_temperature=float((calibration_params or {}).get("sc_temperature", 0.7)),
            max_tokens=int((calibration_params or {}).get("host_max_tokens", 2048)),
            demo_answer_guard=bool((calibration_params or {}).get("demo_answer_guard", False)),
            terminal_answer_parse=bool((calibration_params or {}).get("terminal_answer_parse", False)),
            demo_render_mode=str((calibration_params or {}).get(
                "demo_render_mode", DEMO_RENDER_MODE)),
        ),
    }

    if a01_full_variant is not None:
        # The A01 handler never consults M9; keeping it out of the dependency
        # map makes "Raw performs no decomposition" checkable at runtime.
        module_instances.pop("M9", None)

    # ============ M13: 运行实验 ============
    print(f"\n[M13] 运行实验: {groups}")
    print(f"  *** 每道测试题调用 Cantor 推理 API ***")

    runner = M13ExperimentRunner(
        phase1_products=phase1_products,
        test_questions=test_q,
        module_instances=module_instances,
        output_dir=out_dir,
        run_id=run_id,
        model_configs=BACKBONE_MODELS[:model_pool_size],
        host_id=host,
        calibration_params=calibration_params,
        profile_cache_path=profile_cache_path,
        strict_profile_cache=(protocol in {"calibration_v3", "candidate_test_v1"} or
                              (protocol == "clean_cantor_v2" and not engineering_smoke)),
        runtime_cache_path=runtime_cache_path,
        question_workers=question_workers,
        semantic_cache_path=semantic_cache_path,
        enable_trace_sidecar=(None if not no_trace_sidecar else False),
        resume=resume,
    )

    t0 = time.time()
    results = runner.run_all(exp_names=groups)
    elapsed = (time.time() - t0) / 60
    print(f"  实验耗时: {elapsed:.1f}min")

    # ============ M14: 计算 Acc (统一 LLM judge) ============
    print(f"\n[M14] 计算 Acc (统一 LLM judge)...")
    from src.evaluation.m14_metrics_calculator import M14MetricsCalculator

    calc = M14MetricsCalculator(judge_cache_path=judge_cache_path,
                                retry_failed_judgments=resume)
    all_metrics = {}
    verdict_dir = os.path.join(out_dir, "judge_verdicts")
    os.makedirs(verdict_dir, exist_ok=True)

    for label, data in results.items():
        if "predictions" not in data:
            continue
        def persist_verdict(verdict, current_label=label):
            path = os.path.join(verdict_dir, current_label + ".attempts.jsonl")
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps({"run_id": run_id, "group": current_label, **verdict},
                                        ensure_ascii=False) + "\n")
                stream.flush()
        calc.verdict_callback = persist_verdict
        m = calc.compute_all(
            predictions=data["predictions"],
            ground_truths=data["ground_truths"],
            questions=test_q,
            include_audit=True,
        )
        all_metrics[label] = m
        all_metrics[label].update(_runtime_summary(data))
        # Evaluation calls are accounted separately from the online answer
        # path.  If a provider supplies judge pricing, M14 contributes it;
        # otherwise the explicit zero is retained with a documented status.
        n_all = int(m.get("NAll", len(test_q)) or 0)
        judge_cost = float(m.get("JudgeCostUnits", 0.0) or 0.0)
        all_metrics[label]["AverageJudgeCostUnits"] = judge_cost / n_all if n_all else 0.0
        all_metrics[label]["AverageEndToEndCostUnits"] = (
            (float(all_metrics[label].get("AverageOnlineCostUnits") or 0.0) +
             all_metrics[label]["AverageJudgeCostUnits"])
            if all_metrics[label].get("AverageOnlineCostUnits") is not None else None
        )
        all_metrics[label]["JudgeCostAccounting"] = m.get(
            "JudgeCostAccounting", "provider_cost_field_or_zero_if_unavailable"
        )
        verdict_path = os.path.join(verdict_dir, f"{label}.jsonl")
        with open(verdict_path, "w", encoding="utf-8") as stream:
            for verdict in calc.get_last_judge_verdicts():
                record = {
                    "run_id": run_id or "adhoc",
                    "group": label,
                    **verdict,
                }
                json.dump(record, stream, ensure_ascii=False)
                stream.write("\n")
        statuses = {}
        for verdict in calc.get_last_judge_verdicts():
            status = verdict.get("status", "unknown")
            statuses[status] = statuses.get(status, 0) + 1
        all_metrics[label]["judge_status_counts"] = statuses
        all_metrics[label]["judge_model"] = calc._judge_model
        print(f"  {label}: Acc={m['Acc']:.4f}")

    IOHelper.save_json(all_metrics, os.path.join(out_dir, "metrics.json"))

    # ============ 报告 ============
    print(f"\n{'='*60}")
    print(calc.format_report(all_metrics))
    print(f"{'='*60}")
    print("Phase 2 完成!")

    return all_metrics


from types import SimpleNamespace
_RECOVERY_STATE = SimpleNamespace(stop_file=None)


def run_phase2(*args, **kwargs):
    out_dir = kwargs.get("out_dir") or (args[2] if len(args) > 2 else None) or PHASE2_DIR
    state_path = os.path.join(out_dir, "run_status.json")
    try:
        result = _run_phase2_impl(*args, **kwargs)
    except BaseException as exc:
        if os.path.isdir(out_dir):
            status = "interrupted_provider" if isinstance(exc, provider_stop.ProviderStopped) else "interrupted"
            with open(state_path, "w", encoding="utf-8") as stream:
                json.dump({"status": status, "exception_type": type(exc).__name__,
                           "stop_file": _RECOVERY_STATE.stop_file,
                           "time_utc": datetime.now(timezone.utc).isoformat()}, stream, indent=2)
        raise
    else:
        with open(state_path, "w", encoding="utf-8") as stream:
            json.dump({"status": "complete", "time_utc": datetime.now(timezone.utc).isoformat()}, stream)
        return result
    finally:
        provider_stop.configure()


if __name__ == "__main__":
    _a = _parse_args()
    run_phase2(
        subset=_a.subset,
        groups=_a.groups,
        out_dir=_a.out_dir,
        offset=_a.offset,
        run_id=_a.run_id,
        protocol=_a.protocol,
        calibration_manifest_path=_a.calibration_manifest,
        dataset=_a.dataset,
        test_file=_a.test_file,
        phase1_dir=_a.phase1_dir,
        model_pool_size=_a.model_pool_size,
        host=_a.host,
        engineering_smoke=_a.engineering_smoke,
        profile_cache_path=_a.profile_cache,
        calibration_params_file=_a.calibration_params_file,
        runtime_cache_path=_a.runtime_cache,
        judge_cache_path=_a.judge_cache,
        question_workers=_a.question_workers,
        api_timeout=_a.api_timeout,
        api_max_retries=_a.api_max_retries,
        semantic_cache_path=_a.semantic_cache,
        no_trace_sidecar=_a.no_trace_sidecar,
        only_qids_file=_a.only_qids_file,
        probe_panel=_a.probe_panel,
        fixed_backbone=_a.fixed_backbone,
        demo_k=_a.demo_k,
        provider_stop_file=_a.provider_stop_file,
        resume=_a.resume,
    )
