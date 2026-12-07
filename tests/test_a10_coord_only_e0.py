"""E0 tests for the A10 decomposition control (`A10_coord_only`).

The decomposition must be a clean 2x2:

    2x2                        coord = profile     coord = semantic
    probe confidences          J                   A10_coord_only
    frozen constant conf.      (n/a)               A10_noprobe

so `A10_coord_only` vs `J` isolates the COORDINATE SOURCE, and
`A10_noprobe` vs `A10_coord_only` isolates USING THE PROBE.

These tests are offline (no network, no provider clients).
"""
import unittest
from types import SimpleNamespace

import numpy as np

from src.experiments.m13_experiment_runner import (
    EXPERIMENT_DEPENDENCIES,
    M13ExperimentRunner,
)

QUESTION = SimpleNamespace(qid="q_a10c", task_type="visual_recognition")

ANCHOR_PROFILES = [
    {"confidences": [0.9, 0.9, 0.9], "slot_ok": [True] * 3, "agreement": 1.0,
     "answers": ["A"] * 3},
    {"confidences": [0.10, 0.10, 0.10], "slot_ok": [True] * 3, "agreement": 1.0,
     "answers": ["B"] * 3},
]
ANCHOR_EMB = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
ANCHOR_Z = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
QUERY_SEM = np.array([1.0, 0.0], dtype=np.float64)          # -> anchor 0
QUERY_PROFILE = {"confidences": [0.10, 0.10, 0.10], "slot_ok": [True] * 3,
                 "agreement": 1.0, "answers": ["B"] * 3}     # -> anchor 1


class _M8:
    def __init__(self):
        self.calls = 0

    def __call__(self, question):
        self.calls += 1
        return dict(QUERY_PROFILE)


class _M9:
    def __call__(self, profile, anchor_profiles, anchor_coords, neighbor_k=5):
        c = profile["confidences"][0]
        w = np.array([c, 1.0 - c])
        w = w / w.sum()
        return (w[:, None] * anchor_coords).sum(axis=0)


class _M11:
    def __init__(self):
        self.seen = []

    def __call__(self, z_route, profile, P, model_configs, probe_model_names=None,
                 capability_scores=None, **weights):
        self.seen.append((list(np.asarray(z_route)), list(profile["confidences"])))
        return {"selected_backbone": model_configs[0]["name"],
                "routing_scores": {m["name"]: float(np.asarray(z_route)[0])
                                   for m in model_configs}}


def _runner():
    r = object.__new__(M13ExperimentRunner)
    r._probe_build_count = 0
    r.module_instances = {"M8": _M8(), "M9": _M9(), "M11": _M11()}
    r.anchor_profiles = ANCHOR_PROFILES
    r.anchor_embeddings = ANCHOR_EMB
    r.anchor_svd_coords = ANCHOR_Z
    r.anchor_score_matrix = np.ones((1, 2))
    r.model_configs = [{"name": "m0", "cost": 1.0, "latency": 1.0}]
    r.model_capability_vectors = np.ones((1, 2))
    r.probe_model_names = ["m0"]
    r.model_weights = {"eta": 0.1, "lambda_": 0.1, "mu": 0.2}
    r.neighbor_k = 2
    r.route_coord_source = "profile"
    r.enable_profile_cache = False
    r.strict_profile_cache = False
    r.profile_cache_path = None
    r._disk_profile_cache = None
    r._profile_cache = {}
    r._profile_cache_lock = __import__("threading").RLock()
    r.demo_top_k = 1
    r.demo_weights = {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0,
                      "kappa": 0.1}
    r.demo_repository = SimpleNamespace(demos=[])
    r.host_id = "Cantor"
    r.semantic_cache_path = None
    r._semantic_cache = {}
    r.enable_trace_sidecar = False
    r._trace_sidecar = None
    r._frozen_conf_mean = None
    r._get_semantic_vector = lambda q: QUERY_SEM
    r._demo_query_coord = lambda q, z_route, m9: np.asarray(z_route)
    r._retrieve_demos = lambda *a, **kw: (["d0"], ["d0"])
    r._build_expert_prior = lambda z, q: None
    return r


class A10CoordOnlyE0Tests(unittest.TestCase):
    def test_registered_and_needs_the_probe(self):
        self.assertIn("A10_coord_only", EXPERIMENT_DEPENDENCIES)
        # it must declare M8: this arm is NOT probe-free
        self.assertIn("M8", EXPERIMENT_DEPENDENCIES["A10_coord_only"])

    def test_it_actually_calls_the_probe(self):
        r = _runner()
        out = r._route_a10_coord_only(QUESTION, 0, {})[3]
        self.assertEqual(out["probe_enabled"], True)
        self.assertEqual(out["probe_calls"], 1)
        self.assertEqual(r.module_instances["M8"].calls, 1)
        self.assertEqual(out["route_coord_source"], "semantic")
        self.assertIsNone(out["fallback_profile"])

    def test_coordinate_comes_from_semantics_not_the_profile(self):
        """vs J: only the coordinate source differs (probe still used)."""
        r = _runner()
        out = r._route_a10_coord_only(QUESTION, 0, {})[3]
        z = np.asarray(out["z_route"])
        # semantics points at anchor 0; the probe profile would point at anchor 1
        self.assertGreater(z[0], z[1])
        # the nuisance channel still sees the MEASURED probe confidences
        self.assertEqual(list(out["profile"]["confidences"]), [0.10, 0.10, 0.10])

    def test_frozen_fallback_differs_from_measured_profile(self):
        """vs A10_noprobe: the confidence channel differs."""
        r = _runner()
        coord_only = r._route_a10_coord_only(QUESTION, 0, {})[3]
        noprobe = r._route_a10_noprobe(QUESTION, 0, {})[3]
        self.assertNotEqual(list(coord_only["profile"]["confidences"]),
                            list(noprobe["profile"]["confidences"]))
        self.assertEqual(noprobe["probe_calls"], 0)
        self.assertEqual(coord_only["probe_calls"], 1)
        # ...but both route from the same semantic coordinate
        np.testing.assert_allclose(np.asarray(coord_only["z_route"]),
                                   np.asarray(noprobe["z_route"]), atol=1e-12)

    def test_same_coordinate_as_noprobe_different_from_profile_source(self):
        """The 2x2 is clean: coord source and probe usage move independently."""
        r = _runner()
        coord_only = r._route_a10_coord_only(QUESTION, 0, {})[3]
        r2 = _runner()
        j_like = r2._route_backbone_and_z(QUESTION, 0, {})[3]
        # J (profile coordinate) must point the other way
        zj = np.asarray(j_like["z_route"])
        self.assertGreater(zj[1], zj[0])
        self.assertNotEqual(j_like["route_coord_source"], "semantic")

    def test_requires_anchor_embeddings(self):
        r = _runner()
        r.anchor_embeddings = None
        with self.assertRaises(RuntimeError):
            r._route_a10_coord_only(QUESTION, 0, {})


if __name__ == "__main__":
    unittest.main()
