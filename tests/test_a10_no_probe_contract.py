"""A10 contract tests: w/o online probe.

Treatment keeps every OFFLINE asset (anchors, S_ans, SVD space P/Z, demo bank,
Host) and removes only the test-time probe.  The replacement signal is the
pre-frozen no-probe fallback:

    z* = estimate_svd_coordinate_from_similarity(cos(sem, anchor_embeddings), Z, k)

Hard acceptance: zero online probe builds.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from src.experiments.m13_experiment_runner import M13ExperimentRunner

QUESTION = SimpleNamespace(qid="q_a10_test", task_type="visual_recognition",
                           image_path=None)

PROBE_NAMES = ["p0", "p1", "p2"]


class _M8:
    """Probe builder that counts how often it is actually invoked."""

    def __init__(self):
        self.calls = 0

    def __call__(self, question):
        self.calls += 1
        raise AssertionError("A10 must not build a probe profile")


class _M11:
    def __init__(self):
        self.seen_profiles = []

    def __call__(self, z_route, profile, P, model_configs, probe_model_names=None,
                 capability_scores=None, **weights):
        self.seen_profiles.append((profile, capability_scores))
        return {"selected_backbone": "m0",
                "routing_scores": {"m0": 1.0, "m1": 0.5}}


class _M9:
    def __call__(self, profile, anchor_profiles, anchor_coords, neighbor_k=5):
        return np.array([0.4, -0.1])


def _make_runner():
    r = object.__new__(M13ExperimentRunner)
    r._probe_build_count = 0
    r.module_instances = {"M8": _M8(), "M9": _M9(), "M11": _M11()}
    r.anchor_profiles = [
        {"confidences": [0.8, 0.6, 1.0], "slot_ok": [True, True, True]},
        {"confidences": [0.9, 0.4, 0.5], "slot_ok": [True, False, True]},
    ]
    r.anchor_svd_coords = np.eye(2, 2, dtype=np.float64)
    r.anchor_embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    r.anchor_score_matrix = np.ones((2, 2), dtype=np.float64)
    r.model_configs = [{"name": "m0", "cost": 1.0, "latency": 1.0},
                       {"name": "m1", "cost": 2.0, "latency": 2.0}]
    r.model_capability_vectors = np.ones((2, 2), dtype=np.float64)
    r.probe_model_names = PROBE_NAMES
    r.model_weights = {"eta": 0.1, "lambda_": 0.1, "mu": 0.2}
    r.neighbor_k = 1
    r.demo_top_k = 1
    r.demo_weights = {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0,
                      "kappa": 0.1}
    r.enable_trace_sidecar = False
    r._trace_sidecar = None
    r._frozen_conf_mean = None
    r.demo_repository = SimpleNamespace(demos=[])
    r._get_semantic_vector = lambda q: np.array([1.0, 0.0], dtype=np.float32)
    r._demo_query_coord = lambda q, z_route, m9: np.array([0.4, -0.1])
    # the no-probe path must never reach for a probe-backed profile
    r._get_profile = lambda q: (_ for _ in ()).throw(
        AssertionError("A10 must not call _get_profile"))
    r._retrieve_demos = lambda *a, **kw: (["d0"], ["d0"])
    return r


class A10ContractTests(unittest.TestCase):
    def test_zero_probe_calls_is_enforced(self):
        r = _make_runner()
        out = r._route_a10_noprobe(QUESTION, 0, {})[3]
        self.assertFalse(out["probe_enabled"])
        self.assertEqual(out["probe_calls"], 0)
        self.assertEqual(out["probe_cost"], 0.0)
        self.assertEqual(r._probe_build_count, 0)
        self.assertEqual(r.module_instances["M8"].calls, 0)

    def test_fallback_is_pre_frozen_and_identical_for_every_question(self):
        r = _make_runner()
        p1 = r._a10_fallback_profile()
        p2 = r._a10_fallback_profile()
        self.assertEqual(p1, p2)
        self.assertEqual(p1["source"], "a10_no_probe_fallback")
        # confidence is the construction-anchor mean, not a test-time quantity
        expected = float(np.mean([0.8, 0.6, 1.0, 0.9, 0.5]))
        self.assertAlmostEqual(p1["confidences"][0], expected, places=9)
        self.assertEqual(r._frozen_mean_confidence(), expected)

    def test_offline_capability_space_is_still_consumed(self):
        """Removing the probe must NOT remove the offline capability module."""
        r = _make_runner()
        out = r._route_a10_noprobe(QUESTION, 0, {})[3]
        # production capability channel (capability_scores=None) still used
        profiles, caps = r.module_instances["M11"].seen_profiles[0]
        self.assertIsNone(caps)
        # and the coordinate came from the semantic-to-anchor fallback
        fb = out["fallback_profile"]
        self.assertEqual(fb["coord_source"], "clip_semantic_to_anchor_embeddings")
        self.assertEqual(fb["estimator"], "estimate_svd_coordinate_from_similarity")
        self.assertIn("z_route", out)

    def test_m8_is_not_a_declared_dependency(self):
        from src.experiments.m13_experiment_runner import EXPERIMENT_DEPENDENCIES
        self.assertIn("A10_noprobe", EXPERIMENT_DEPENDENCIES)
        self.assertNotIn("M8", EXPERIMENT_DEPENDENCIES["A10_noprobe"])

    def test_probe_call_guard_raises_if_a_probe_sneaks_in(self):
        """If anything triggers a probe build, A10 must fail loudly."""
        r = _make_runner()
        original = r._get_semantic_vector

        def sneaky(q):
            r._probe_build_count += 1
            return original(q)

        r._get_semantic_vector = sneaky
        with self.assertRaises(AssertionError):
            r._route_a10_noprobe(QUESTION, 0, {})


if __name__ == "__main__":
    unittest.main()
