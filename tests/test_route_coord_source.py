"""Tests for ROUTE_COORD_SOURCE (audit F5's missing routing coordinate switch).

  * default "profile" must reproduce the previous behaviour exactly;
  * "semantic" must actually change the coordinate (i.e. the switch is not a no-op);
  * both must go through the SAME top-k estimator, differing only in the
    similarity source.

Offline: no network, no provider clients.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from src.config import ROUTE_COORD_SOURCE, ROUTE_COORD_SOURCE_VALUES
from src.experiments.m13_experiment_runner import M13ExperimentRunner

QUESTION = SimpleNamespace(qid="q_route_src", task_type="visual_recognition")

# two anchors, orthogonal CLIP embeddings
ANCHOR_EMB = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
ANCHOR_Z = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
ANCHOR_PROFILES = [
    {"confidences": [0.9, 0.9, 0.9], "slot_ok": [True] * 3, "agreement": 1.0},
    {"confidences": [0.2, 0.2, 0.2], "slot_ok": [True] * 3, "agreement": 1.0},
]
# query semantics → strongly anchor 0; probe profile → strongly anchor 1
QUERY_SEM = np.array([1.0, 0.02], dtype=np.float64)
QUERY_PROFILE = {"confidences": [0.05, 0.05, 0.05], "slot_ok": [True] * 3,
                 "agreement": 1.0}


class _M9:
    """Stand-in for M9: returns whichever anchor the profile is closest to."""

    def __call__(self, profile, anchor_profiles, anchor_coords, neighbor_k=5):
        vec = np.array([profile["confidences"][0], 1.0 - profile["confidences"][0]])
        sims = np.array([
            float(vec @ np.array([ap["confidences"][0], 1.0 - ap["confidences"][0]]))
            for ap in anchor_profiles])
        w = np.exp(sims - sims.max())
        w = w / w.sum()
        return (w[:, None] * anchor_coords).sum(axis=0)


class _M11:
    def __call__(self, z_route, profile, P, model_configs, probe_model_names=None,
                 capability_scores=None, **weights):
        return {"selected_backbone": model_configs[0]["name"],
                "routing_scores": {m["name"]: float(z_route[0]) for m in model_configs}}


def _runner(coord_source):
    r = object.__new__(M13ExperimentRunner)
    r.module_instances = {"M9": _M9(), "M11": _M11()}
    r.anchor_profiles = ANCHOR_PROFILES
    r.anchor_embeddings = ANCHOR_EMB
    r.anchor_svd_coords = ANCHOR_Z
    r.anchor_score_matrix = np.ones((1, 2))
    r.model_configs = [{"name": "m0", "cost": 1.0, "latency": 1.0}]
    r.model_capability_vectors = np.ones((1, 2))
    r.probe_model_names = ["m0"]
    r.model_weights = {"eta": 0.1, "lambda_": 0.1, "mu": 0.2}
    r.neighbor_k = 2
    r.route_coord_source = coord_source
    r.semantic_cache_path = None
    r._semantic_cache = {}
    r.enable_profile_cache = False
    r.strict_profile_cache = False
    r.profile_cache_path = None
    r._disk_profile_cache = None
    r._profile_cache = {}
    r._profile_cache_lock = __import__("threading").RLock()
    r.host_id = "Cantor"
    r.semantic_cache_path = None
    r._get_profile = lambda q: dict(QUERY_PROFILE)
    r._get_semantic_vector = lambda q: QUERY_SEM
    r._build_expert_prior = lambda z, q: None
    return r


class RouteCoordSourceTests(unittest.TestCase):
    def test_default_is_profile(self):
        self.assertEqual(ROUTE_COORD_SOURCE, "profile")
        self.assertEqual(ROUTE_COORD_SOURCE_VALUES, ("profile", "semantic"))

    def test_profile_path_labels_itself_and_matches_m9(self):
        r = _runner("profile")
        log = {}
        _, z, _, log = r._route_backbone_and_z(QUESTION, 0, log)
        self.assertEqual(log["route_coord_source"], "profile")
        expected = _M9()(QUERY_PROFILE, ANCHOR_PROFILES, ANCHOR_Z, neighbor_k=2)
        np.testing.assert_allclose(z, expected, atol=0)

    def test_semantic_path_changes_the_coordinate(self):
        r_prof = _runner("profile")
        r_sem = _runner("semantic")
        z_prof = r_prof._route_backbone_and_z(QUESTION, 0, {})[1]
        z_sem, log = None, {}
        _, z_sem, _, log = r_sem._route_backbone_and_z(QUESTION, 0, {})
        self.assertEqual(log["route_coord_source"], "semantic")
        # not a no-op: the two sources must disagree on this constructed case
        self.assertFalse(np.allclose(z_prof, z_sem, atol=1e-9),
                         "semantic coordinate must differ from the profile one")
        # and semantics points at anchor 0 while the profile points at anchor 1
        self.assertGreater(z_sem[0], z_sem[1])
        self.assertGreater(z_prof[1], z_prof[0])

    def test_semantic_requires_anchor_embeddings(self):
        r = _runner("semantic")
        r.anchor_embeddings = None
        with self.assertRaises(RuntimeError):
            r._route_backbone_and_z(QUESTION, 0, {})


if __name__ == "__main__":
    unittest.main()
