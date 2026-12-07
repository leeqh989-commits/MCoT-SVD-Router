"""End-to-end test: the runner writes the light trace + full candidate sidecar.

Storage contract (2026-10-05): main trace stays light, ALL per-candidate scores
go to a separate compressed columnar sidecar, static data is stored once.
"""
import json
import os
import shutil
import unittest
from types import SimpleNamespace

import numpy as np

from src.experiments.m13_experiment_runner import M13ExperimentRunner
from src.experiments.trace_sidecar import TraceSidecar

_WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRATCH = os.path.join(_WORKSPACE, "outputs", "_test_runner_sidecar")


class _FakeDemo:
    def __init__(self, drid, affinity=None, eligible=True):
        self.drid = drid
        self.model_affinity = affinity or {}
        self.trace = {"x": 1} if eligible else None
        self.metadata = {"eligible_for_retrieval": eligible}

    @property
    def quality(self):
        return 0.9


class _FakeRepo:
    def __init__(self, n=5):
        self.demos = [_FakeDemo(f"d{i}", affinity={"Qwen3-VL": 0.1 * i}) for i in range(n)]

    def get_quality_scores(self):
        return np.linspace(0.5, 1.0, len(self.demos))

    def get_semantic_vecs(self):
        return np.eye(len(self.demos), 4, dtype=np.float32)

    def get_svd_coords(self):
        return np.eye(len(self.demos), 3, dtype=np.float32)


class RunnerSidecarTests(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_SCRATCH, ignore_errors=True)
        os.makedirs(_SCRATCH, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(_SCRATCH, ignore_errors=True)

    def _runner(self, enable):
        r = object.__new__(M13ExperimentRunner)
        r.enable_trace_sidecar = enable
        r._trace_sidecar = None
        r._trace_sidecar_lock = __import__("threading").RLock()
        r.output_dir = _SCRATCH
        r.run_id = "unit_run"
        r.host_id = "Cantor"
        r.test_questions = [1, 2]
        r.demo_repository = _FakeRepo()
        return r

    def test_static_facts_registered_once(self):
        r = self._runner(True)
        sc = r._sidecar()
        self.assertIsInstance(sc, TraceSidecar)
        # calling twice must not duplicate rows
        r._register_static_demo_facts(sc)
        r._register_static_demo_facts(sc)
        summary = sc.flush()
        self.assertEqual(summary["storage"]["demo_repository_rows"], 5)
        self.assertEqual(summary["storage"]["model_demo_compatibility_rows"], 5)

    def test_disabled_runner_writes_nothing(self):
        r = self._runner(False)
        self.assertIsNone(r._sidecar())
        r._record_candidate_demos("q1", "J", "Qwen3-VL", [])
        r._record_question_trace("q1", "J", "Qwen3-VL", ["d1"], 5)
        r._flush_trace_sidecar()
        self.assertEqual(os.listdir(_SCRATCH), [])

    def test_breakdown_goes_to_sidecar_not_inline(self):
        r = self._runner(True)
        breakdown = [{
            "round": 0, "selected": "d1", "n_candidates": 3,
            "candidates": [
                {"drid": "d1", "semantic": 0.9, "capability": 0.3, "diversity": 0.0,
                 "quality": 0.5, "compatibility": 0.1, "total": 0.8},
                {"drid": "d2", "semantic": 0.8, "capability": 0.2, "diversity": 0.0,
                 "quality": 0.6, "compatibility": 0.2, "total": 0.7},
                {"drid": "d3", "semantic": 0.7, "capability": 0.1, "diversity": 0.0,
                 "quality": 0.7, "compatibility": 0.3, "total": 0.6},
            ],
        }]
        # two arms -> the shared/arm column split must engage
        n = r._record_candidate_demos("q1", "A01_FullJ", "Qwen3-VL", breakdown)
        r._record_candidate_demos("q1", "A01_Raw", "Qwen3-VL", breakdown)
        r._record_question_trace("q1", "A01_FullJ", "Qwen3-VL", ["d1"], n)
        r._flush_trace_sidecar()

        # light main trace only
        with open(os.path.join(_SCRATCH, "question_trace.jsonl"), encoding="utf-8") as fh:
            rec = json.loads(fh.readline())
        self.assertNotIn("candidates", rec)
        self.assertNotIn("semantic_score", rec)
        self.assertEqual(rec["candidate_count"], 3)

        # full candidate rows recoverable from the sidecar
        summary = json.load(open(os.path.join(_SCRATCH, "audit_summary.json"),
                                 encoding="utf-8"))
        storage = summary["storage"]
        self.assertEqual(storage["layout"], "shared+arm")
        # shared rows are deduplicated across arms: 3 demos, not 6
        self.assertEqual(storage["candidate_shared_rows"], 3)
        self.assertEqual(storage["candidate_arm_rows"], 6)
        self.assertEqual(storage["arms_observed"], ["A01_FullJ", "A01_Raw"])
        self.assertIn(storage["backend"], ("parquet", "npz"))

    def test_single_arm_uses_flat_layout(self):
        r = self._runner(True)
        breakdown = [{
            "round": 0, "selected": "d1", "n_candidates": 2,
            "candidates": [
                {"drid": "d1", "semantic": 0.9, "capability": 0.3, "diversity": 0.0,
                 "quality": 0.5, "compatibility": 0.1, "total": 0.8},
                {"drid": "d2", "semantic": 0.8, "capability": 0.2, "diversity": 0.0,
                 "quality": 0.6, "compatibility": 0.2, "total": 0.7},
            ],
        }]
        r._record_candidate_demos("q1", "J", "Qwen3-VL", breakdown)
        r._flush_trace_sidecar()
        summary = json.load(open(os.path.join(_SCRATCH, "audit_summary.json"),
                                 encoding="utf-8"))
        self.assertEqual(summary["storage"]["layout"], "flat")
        self.assertEqual(summary["storage"]["candidate_score_rows"], 2)
        self.assertNotIn("candidate_shared_rows", summary["storage"])


if __name__ == "__main__":
    unittest.main()
