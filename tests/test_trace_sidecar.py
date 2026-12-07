"""Tests for the trace sidecar storage contract.

Contract (user decision, 2026-10-05):
  * main per-question trace stays light and carries only a reference + preview;
  * ALL per-candidate scores are preserved in a separate columnar sidecar;
  * static data (demo quality, model x demo compatibility) is stored ONCE;
  * multi-arm experiments split shared vs arm-varying columns.
"""
import json
import os
import shutil
import unittest

import numpy as np

from src.experiments.trace_sidecar import (
    TraceSidecar,
    active_backend,
    parquet_available,
)

# NOTE: the DSH file sandbox denies writes to the system temp directory, so the
# test scratch space must live inside the workspace.
_WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRATCH_ROOT = os.path.join(_WORKSPACE, "outputs", "_test_sidecar_tmp")


def _round(demo_ids, selected, score_offset=0.0):
    cands = []
    for i, d in enumerate(demo_ids):
        cands.append({
            "drid": d,
            "semantic": 0.5 + 0.01 * i,
            "capability": 0.2 + 0.01 * i + score_offset,
            "diversity": 0.1 * i,
            "quality": 0.9,
            "compatibility": 0.3,
            "total": 0.8 - 0.01 * i,
        })
    return {"round": 0, "selected": selected, "n_candidates": len(cands),
            "candidates": cands}


class TraceSidecarTests(unittest.TestCase):
    def setUp(self):
        os.makedirs(_SCRATCH_ROOT, exist_ok=True)
        self.tmp = os.path.join(_SCRATCH_ROOT, f"case_{id(self)}")
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.makedirs(self.tmp, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_single_arm_writes_flat_table_and_light_trace(self):
        sc = TraceSidecar(self.tmp, experiment_id="A02", arms=["J"])
        sc.add_candidate_rows("q1", "J", "Qwen3-VL", [_round(["d1", "d2"], "d1")])
        sc.add_question({"qid": "q1", "selected_model": "Qwen3-VL",
                         "selected_demo_ids": ["d1"], "candidate_count": 2,
                         "candidate_scores_ref": {"file": "candidate_scores"}})
        summary = sc.flush()

        self.assertIn("candidate_scores", summary["storage"])
        self.assertEqual(summary["storage"]["candidate_score_rows"], 2)

        # the main trace must be light: no per-candidate score columns inlined
        with open(os.path.join(self.tmp, "question_trace.jsonl"), encoding="utf-8") as fh:
            rec = json.loads(fh.readline())
        self.assertEqual(rec["qid"], "q1")
        self.assertNotIn("candidates", rec)
        self.assertNotIn("semantic_score", rec)

        # and the full candidate rows must be recoverable
        loaded = self._read_table(summary["storage"]["candidate_scores"])
        self.assertEqual(len(loaded["demo_id"]), 2)
        self.assertIn("capability_score", loaded)
        self.assertIn("total_score", loaded)
        self.assertEqual(sorted(loaded["demo_id"]), ["d1", "d2"])

    def test_multi_arm_splits_shared_and_arm_columns(self):
        sc = TraceSidecar(self.tmp, experiment_id="A01",
                          arms=["FullJ", "Raw", "NoCap"])
        for i, arm in enumerate(("FullJ", "Raw", "NoCap")):
            sc.add_candidate_rows("q1", arm, "Qwen3-VL",
                                  [_round(["d1", "d2"], "d1", score_offset=i)])
        summary = sc.flush()

        # shared table: one row per (qid, demo, model) -- NOT per arm
        self.assertEqual(summary["storage"]["candidate_shared_rows"], 2)
        # arm table: one row per (qid, arm, demo, model)
        self.assertEqual(summary["storage"]["candidate_arm_rows"], 6)

        shared = self._read_table(summary["storage"]["candidate_shared"])
        arm = self._read_table(summary["storage"]["candidate_arm_scores"])
        # the arm-independent columns live only in the shared table
        self.assertIn("semantic_score", shared)
        self.assertNotIn("capability_score", shared)
        # and the arm-varying columns live only in the arm table
        self.assertIn("capability_score", arm)
        self.assertNotIn("semantic_score", arm)
        # the shared rows must be identical across arms by construction
        self.assertEqual(len(set(shared["semantic_score"])), 2)

    def test_static_tables_are_stored_once_not_per_question(self):
        sc = TraceSidecar(self.tmp, experiment_id="A01", arms=["FullJ", "Raw"])
        for arm in ("FullJ", "Raw"):
            for qid in ("q1", "q2", "q3"):
                sc.add_candidate_rows(qid, arm, "Qwen3-VL",
                                      [_round(["d1", "d2"], "d1")])
        # registering the same static facts many times must not duplicate rows
        for _ in range(3):
            for qid in ("q1", "q2", "q3"):
                sc.register_demo_static("d1", True, 0.9)
                sc.register_demo_static("d2", True, 0.8)
                for model in ("Qwen3-VL", "GLM-4.5V"):
                    sc.register_compatibility(model, "d1", 0.3)
                    sc.register_compatibility(model, "d2", 0.4)
        summary = sc.flush()

        self.assertEqual(summary["storage"]["demo_repository_rows"], 2)
        self.assertEqual(summary["storage"]["model_demo_compatibility_rows"], 4)
        demo = self._read_table(summary["storage"]["demo_repository"])
        self.assertEqual(sorted(demo["demo_id"]), ["d1", "d2"])

    def test_backend_is_recorded(self):
        sc = TraceSidecar(self.tmp, experiment_id="x", arms=["J"])
        sc.add_candidate_rows("q1", "J", "m", [_round(["d1"], "d1")])
        summary = sc.flush()
        self.assertEqual(summary["storage"]["backend"], active_backend())
        self.assertIn(summary["storage"]["backend"], ("parquet", "npz"))
        # and the schema is pinned regardless of backend
        self.assertEqual(
            summary["schemas"]["candidate_scores"][:4],
            ["qid", "arm", "demo_id", "model_id"])

    # ---- helper: read whichever columnar backend was used ----
    def _read_table(self, path):
        if path.endswith(".parquet"):
            import pyarrow.parquet as pq
            table = pq.read_table(path)
            return {name: table.column(name).to_pylist()
                    for name in table.column_names}
        data = np.load(path, allow_pickle=True)
        out = {}
        for key in data.files:
            if key.endswith("__codes"):
                stem = key[: -len("__codes")]
                codes = data[key]
                values = data[f"{stem}__values"]
                out[stem] = [values[c] for c in codes]
            elif not key.endswith("__values"):
                out[key] = data[key].tolist()
        return out


if __name__ == "__main__":
    unittest.main()
