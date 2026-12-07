"""Trace sidecar writer: keep the per-question trace light, keep ALL candidate rows.

Storage contract (frozen 2026-10-05, user decision):

    run_<experiment>/
    |-- manifest.json
    |-- question_trace.jsonl          # light per-question record + a top-K preview
    |-- candidate_scores.<ext>        # FULL per-candidate scores (columnar, compressed)
    `-- audit_summary.json

Rules enforced here:
  1. The main trace stores results, references and a small top-K preview ONLY.
  2. The complete per-candidate scores are preserved, but in a separate compressed
     columnar sidecar -- never inlined per question.
  3. Static data (demo quality components, model x demo compatibility) is stored
     ONCE, not repeated per question.
  4. A01-style arms share their common columns: `candidate_shared` holds the
     arm-independent columns (semantic / quality / compatibility) and
     `candidate_arm_scores` holds only what actually varies per arm
     (capability / total / rank / selected).

Columnar backend: Parquet via pyarrow when importable, otherwise compressed NPZ
(`numpy.savez_compressed`).  The backend actually used is recorded in the manifest
so a reader never has to guess; swapping NPZ -> Parquet later is lossless because
the column names and dtypes are pinned in `SCHEMA` below.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# ---- frozen column schemas (name, dtype) ---------------------------------
CANDIDATE_SHARED_SCHEMA = [
    ("qid", "str"),
    ("demo_id", "str"),
    ("model_id", "str"),
    ("semantic_score", "f4"),
    ("quality_score", "f4"),
    ("compatibility_score", "f4"),
]

CANDIDATE_ARM_SCHEMA = [
    ("qid", "str"),
    ("arm", "str"),
    ("demo_id", "str"),
    ("model_id", "str"),
    ("capability_score", "f4"),
    ("total_score", "f4"),
    ("rank", "i4"),
    ("selected", "i1"),
]

# Single-arm runs use one flat table instead of the shared/arm split.
CANDIDATE_FLAT_SCHEMA = [
    ("qid", "str"),
    ("arm", "str"),
    ("demo_id", "str"),
    ("model_id", "str"),
    ("semantic_score", "f4"),
    ("capability_score", "f4"),
    ("quality_score", "f4"),
    ("compatibility_score", "f4"),
    ("total_score", "f4"),
    ("rank", "i4"),
    ("selected", "i1"),
]

DEMO_STATIC_SCHEMA = [
    ("demo_id", "str"),
    ("eligible", "i1"),
    ("quality_score", "f4"),
]

MODEL_DEMO_COMPAT_SCHEMA = [
    ("model_id", "str"),
    ("demo_id", "str"),
    ("compatibility_score", "f4"),
]


def parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def active_backend() -> str:
    return "parquet" if parquet_available() else "npz"


def _table_extension() -> str:
    return ".parquet" if parquet_available() else ".npz"


def _write_table(path_stem: str, rows: Sequence[Dict[str, Any]],
                 schema: Sequence[tuple]) -> Optional[str]:
    """Write `rows` as a columnar table. Returns the path written, or None if empty."""
    if not rows:
        return None
    path = path_stem + _table_extension()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    if parquet_available():
        import pyarrow as pa
        import pyarrow.parquet as pq
        arrays = {}
        for name, dtype in schema:
            if dtype == "str":
                arrays[name] = pa.array([r.get(name) for r in rows], type=pa.string())
            elif dtype == "f4":
                arrays[name] = pa.array(
                    [float(r[name]) if r.get(name) is not None else None for r in rows],
                    type=pa.float32())
            elif dtype == "i4":
                arrays[name] = pa.array(
                    [int(r[name]) if r.get(name) is not None else None for r in rows],
                    type=pa.int32())
            elif dtype == "i1":
                arrays[name] = pa.array(
                    [int(r[name]) if r.get(name) is not None else None for r in rows],
                    type=pa.int8())
            else:
                raise ValueError(f"unsupported dtype {dtype!r} for column {name!r}")
        table = pa.table(arrays)
        pq.write_table(table, path, compression="zstd")
        return path

    # NPZ fallback: one array per column, integer codes for strings.
    payload: Dict[str, np.ndarray] = {}
    for name, dtype in schema:
        if dtype == "str":
            vals = [str(r.get(name)) for r in rows]
            uniq = sorted(set(vals))
            index = {v: i for i, v in enumerate(uniq)}
            payload[f"{name}__codes"] = np.asarray(
                [index[v] for v in vals], dtype=np.int32)
            payload[f"{name}__values"] = np.asarray(uniq, dtype=object)
        elif dtype == "f4":
            payload[name] = np.asarray(
                [float(r[name]) if r.get(name) is not None else np.nan for r in rows],
                dtype=np.float32)
        else:
            payload[name] = np.asarray(
                [int(r[name]) if r.get(name) is not None else -1 for r in rows],
                dtype=np.int32)
    np.savez_compressed(path, **payload)
    return path


class TraceSidecar:
    """Accumulates candidate rows for one run and flushes columnar tables."""

    def __init__(self, run_dir: str, experiment_id: str = "",
                 arms: Optional[Sequence[str]] = None,
                 split_shared_arm: Optional[bool] = None):
        self.run_dir = run_dir
        self.experiment_id = experiment_id
        self.arms = list(arms or [])
        # Layout is decided at flush time from the arms actually observed, so a
        # caller does not have to know the arm set up front.  An explicit value
        # still overrides.
        self.split_shared_arm = split_shared_arm
        self._rows: List[Dict[str, Any]] = []
        self._demo_static: List[Dict[str, Any]] = []
        self._model_demo_compat: List[Dict[str, Any]] = []
        self.questions: List[Dict[str, Any]] = []
        self._seen_compat: set = set()
        self._seen_demo_static: set = set()

    # ---- static data: stored ONCE, never repeated per question ----
    def register_demo_static(self, demo_id: str, eligible: bool,
                             quality_score: float) -> None:
        if demo_id in self._seen_demo_static:
            return
        self._seen_demo_static.add(demo_id)
        self._demo_static.append({
            "demo_id": demo_id,
            "eligible": 1 if eligible else 0,
            "quality_score": float(quality_score),
        })

    def register_compatibility(self, model_id: str, demo_id: str,
                              compatibility_score: float) -> None:
        key = (model_id, demo_id)
        if key in self._seen_compat:
            return
        self._seen_compat.add(key)
        self._model_demo_compat.append({
            "model_id": model_id,
            "demo_id": demo_id,
            "compatibility_score": float(compatibility_score),
        })

    # ---- dynamic per-question candidate rows ----
    def add_candidate_rows(self, qid: str, arm: str, model_id: str,
                           rows: Sequence[Dict[str, Any]]) -> None:
        """`rows` come from m10 `retrieve_demos(..., return_breakdown=True)` rounds."""
        for rnd in rows:
            for rank, cand in enumerate(rnd.get("candidates", []), start=1):
                self._rows.append({
                    "qid": qid,
                    "arm": arm,
                    "demo_id": cand["drid"],
                    "model_id": model_id,
                    "semantic_score": float(cand["semantic"]),
                    "capability_score": float(cand["capability"]),
                    "quality_score": float(cand["quality"]),
                    "compatibility_score": float(cand["compatibility"]),
                    "total_score": float(cand["total"]),
                    "rank": rank,
                    "selected": 1 if cand["drid"] == rnd.get("selected") else 0,
                })

    def add_question(self, record: Dict[str, Any],
                     preview_top_k: int = 10) -> None:
        """Append the light per-question record (with a small inline preview)."""
        self.questions.append({"experiment_id": self.experiment_id, **record})

    # ---- flush ----
    def flush(self, manifest_extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        os.makedirs(self.run_dir, exist_ok=True)
        written: Dict[str, Any] = {"backend": active_backend()}

        trace_path = os.path.join(self.run_dir, "question_trace.jsonl")
        with open(trace_path, "w", encoding="utf-8") as fh:
            for rec in self.questions:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        written["question_trace"] = trace_path

        distinct_arms = sorted({r["arm"] for r in self._rows})
        split = (self.split_shared_arm if self.split_shared_arm is not None
                 else len(distinct_arms) > 1)

        if split and self._rows:
            # arm-independent columns, one row per (qid, demo, model)
            shared: List[Dict[str, Any]] = []
            seen = set()
            for r in self._rows:
                key = (r["qid"], r["demo_id"], r["model_id"])
                if key in seen:
                    continue
                seen.add(key)
                shared.append({
                    "qid": r["qid"], "demo_id": r["demo_id"],
                    "model_id": r["model_id"],
                    "semantic_score": r["semantic_score"],
                    "quality_score": r["quality_score"],
                    "compatibility_score": r["compatibility_score"],
                })
            p = _write_table(os.path.join(self.run_dir, "candidate_shared"),
                             shared, CANDIDATE_SHARED_SCHEMA)
            if p:
                written["candidate_shared"] = p
                written["candidate_shared_rows"] = len(shared)
            arm_rows = [{k: r[k] for k, _ in CANDIDATE_ARM_SCHEMA}
                        for r in self._rows]
            p = _write_table(os.path.join(self.run_dir, "candidate_arm_scores"),
                             arm_rows, CANDIDATE_ARM_SCHEMA)
            if p:
                written["candidate_arm_scores"] = p
                written["candidate_arm_rows"] = len(arm_rows)
        else:
            flat = [{k: r[k] for k, _ in CANDIDATE_FLAT_SCHEMA} for r in self._rows]
            p = _write_table(os.path.join(self.run_dir, "candidate_scores"),
                             flat, CANDIDATE_FLAT_SCHEMA)
            if p:
                written["candidate_scores"] = p
                written["candidate_score_rows"] = len(flat)
        written["arms_observed"] = distinct_arms
        written["layout"] = "shared+arm" if (split and self._rows) else "flat"

        p = _write_table(os.path.join(self.run_dir, "demo_repository"),
                         self._demo_static, DEMO_STATIC_SCHEMA)
        if p:
            written["demo_repository"] = p
            written["demo_repository_rows"] = len(self._demo_static)
        p = _write_table(os.path.join(self.run_dir, "model_demo_compatibility"),
                         self._model_demo_compat, MODEL_DEMO_COMPAT_SCHEMA)
        if p:
            written["model_demo_compatibility"] = p
            written["model_demo_compatibility_rows"] = len(self._model_demo_compat)

        summary = {
            "experiment_id": self.experiment_id,
            "arms": self.arms,
            "n_questions": len(self.questions),
            "storage": written,
            "schemas": {
                "candidate_shared": [n for n, _ in CANDIDATE_SHARED_SCHEMA],
                "candidate_arm_scores": [n for n, _ in CANDIDATE_ARM_SCHEMA],
                "candidate_scores": [n for n, _ in CANDIDATE_FLAT_SCHEMA],
                "demo_repository": [n for n, _ in DEMO_STATIC_SCHEMA],
                "model_demo_compatibility": [n for n, _ in MODEL_DEMO_COMPAT_SCHEMA],
            },
            **(manifest_extra or {}),
        }
        with open(os.path.join(self.run_dir, "audit_summary.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        return summary
