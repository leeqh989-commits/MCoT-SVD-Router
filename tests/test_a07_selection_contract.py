"""A07 contract tests: joint vs independent (model, demo set) selection.

Control  A07_joint        -- couples the model and the demo set through a joint
                             objective; the demo ranking IS allowed to read the
                             selected model.
Treatment A07_independent -- demo ranking must NOT read the selected model, the
                             model-affinity table, or the joint objective.

These tests are offline (no network, no provider clients).
"""
import unittest
from types import SimpleNamespace

import numpy as np

from src.experiments.m13_experiment_runner import M13ExperimentRunner


class _Demo:
    """Demo whose model_affinity access is observable (and can be poisoned)."""

    def __init__(self, drid, affinity, poison=False):
        self.drid = drid
        self._affinity = affinity
        self._poison = poison
        self.trace = {"q": drid}
        self.metadata = {"eligible_for_retrieval": True}
        self.affinity_reads = 0

    @property
    def model_affinity(self):
        if self._poison:
            raise AssertionError(
                "independent branch must not read model_affinity")
        self.affinity_reads += 1
        return self._affinity


class _Repo:
    def __init__(self, demos):
        self.demos = demos

    def get_quality_scores(self):
        return np.linspace(0.5, 1.0, len(self.demos))

    def get_semantic_vecs(self):
        return np.eye(len(self.demos), 4, dtype=np.float32)

    def get_svd_coords(self):
        return np.eye(len(self.demos), 3, dtype=np.float32)


MODELS = [{"name": "m0", "cost": 1.0, "latency": 1.0},
          {"name": "m1", "cost": 2.0, "latency": 2.0}]

# Minimal stand-in for src.common.data_structures.Question; the route handlers
# only need `.qid` plus whatever _get_profile/_get_semantic_vector consume,
# and both of those are stubbed in _make_runner.
QUESTION = SimpleNamespace(qid="q_a07_test", task_type="visual_recognition")


class _M11:
    """Deterministic model router: m1 always scores highest."""

    def __init__(self):
        self.calls = []

    def __call__(self, z_route, profile, P, model_configs, probe_model_names=None,
                 capability_scores=None, **weights):
        self.calls.append({"capability_scores": capability_scores})
        return {"selected_backbone": "m1",
                "routing_scores": {"m0": 0.10, "m1": 0.90}}


class _M9:
    def __call__(self, profile, anchor_profiles, anchor_coords, neighbor_k=5):
        return np.array([0.3, -0.2], dtype=np.float64)


def _make_runner(repo, controller):
    r = object.__new__(M13ExperimentRunner)
    r.module_instances = {"M9": _M9(), "M11": _M11()}
    r.anchor_profiles = [{"confidences": [0.5, 0.5, 0.5], "slot_ok": [True] * 3,
                          "agreement": 1.0} for _ in range(3)]
    r.anchor_svd_coords = np.eye(3, 2, dtype=np.float64)
    r.anchor_score_matrix = np.ones((2, 3), dtype=np.float64)
    r.model_configs = MODELS
    r.model_capability_vectors = np.ones((2, 2), dtype=np.float64)
    r.probe_model_names = ["m0", "m1"]
    r.model_weights = {"eta": 0.1, "lambda_": 0.1, "mu": 0.2}
    r.neighbor_k = 2
    r.demo_top_k = 2
    r.demo_weights = {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0,
                      "kappa": 0.1}
    r.demo_repository = repo
    r._profile_cache = {}
    r.enable_profile_cache = False
    r.enable_trace_sidecar = False
    r._trace_sidecar = None
    r._get_profile = lambda q: {"confidences": [1.0, 1.0, 1.0],
                                "slot_ok": [True] * 3, "agreement": 1.0}
    r._get_semantic_vector = lambda q: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    r._demo_query_coord = lambda q, z_route, m9: np.array([0.3, -0.2])
    r._retrieve_demos = controller
    return r


class A07ContractTests(unittest.TestCase):
    def _controller(self, seen):
        """Fake retrieve_demos recording whether the model was consulted."""
        def retrieve(sem_star, z_hat, repo, top_k=3, alpha=0.4, beta=0.4,
                     gamma=0.1, delta=0.1, kappa=0.0, selected_backbone=None,
                     compatibility_mode="independent", return_breakdown=False):
            # Emulate the real contract: the compatibility term may only be used
            # when the mode is model-conditioned.
            if compatibility_mode == "joint_proxy":
                if not selected_backbone:
                    raise ValueError("joint_proxy requires selected_backbone")
                for d in repo.demos:
                    _ = d.model_affinity[selected_backbone]   # may be poisoned
            seen.append({"mode": compatibility_mode, "backbone": selected_backbone})
            ids = [d.drid for d in repo.demos[:top_k]]
            demos = list(repo.demos[:top_k])
            if not return_breakdown:
                return ids, demos
            breakdown = [{
                "round": 0, "selected": ids[0], "n_candidates": len(repo.demos),
                "candidates": [
                    {"drid": d.drid, "semantic": 0.5, "capability": 0.1,
                     "diversity": 0.0, "quality": 0.5, "compatibility": 0.2,
                     "total": 0.5 - 0.01 * i}
                    for i, d in enumerate(repo.demos)
                ]}]
            return ids, demos, breakdown
        return retrieve

    def test_independent_branch_never_reads_model_affinity(self):
        """The audit point of A07: independent must not read the joint machinery."""
        demos = [_Demo(f"d{i}", {"m0": 1.0, "m1": 2.0}, poison=True) for i in range(5)]
        seen = []
        r = _make_runner(_Repo(demos), self._controller(seen))
        log = {}
        backbone, selected, _, out = r._route_a07_independent(QUESTION, 0, log)

        # mode must be independent, so the poisoned affinity is never touched
        self.assertTrue(all(s["mode"] == "independent" for s in seen))
        self.assertFalse(out["demo_decision_trace"]["reads_model_affinity"])
        self.assertEqual(out["selection_mode"], "independent")
        # and it must use the production model choice, not a joint argmax
        self.assertEqual(backbone, "m1")

    def test_joint_branch_does_read_the_model_conditioned_term(self):
        """Proving the joint switch is not a no-op."""
        demos = [_Demo(f"d{i}", {"m0": 1.0, "m1": 2.0}) for i in range(5)]
        seen = []
        r = _make_runner(_Repo(demos), self._controller(seen))
        log = {}
        backbone, selected, _, out = r._route_a07_joint(QUESTION, 0, log)

        # it must evaluate every candidate model pair
        self.assertEqual(len(seen), len(MODELS))
        self.assertTrue(all(s["mode"] == "joint_proxy" for s in seen))
        self.assertEqual(sorted(s["backbone"] for s in seen), ["m0", "m1"])
        # and the affinity table must actually have been consulted
        self.assertTrue(all(d.affinity_reads > 0 for d in demos))
        self.assertEqual(out["selection_mode"], "joint")

    def test_joint_and_independent_can_disagree(self):
        """If the two arms were always identical the contrast would be empty."""
        demos = [_Demo(f"d{i}", {"m0": 1.0, "m1": 2.0}) for i in range(5)]
        seen = []
        r = _make_runner(_Repo(demos), self._controller(seen))

        j = r._route_a07_joint(QUESTION, 0, {})[3]
        i = r._route_a07_independent(QUESTION, 0, {})[3]
        self.assertNotEqual(j["selection_mode"], i["selection_mode"])
        self.assertIn("model_decision_trace", j)
        self.assertNotIn("model_decision_trace", i)
        self.assertEqual(i["demo_compatibility_weight"], 0.0)

    def test_joint_trace_reports_both_objective_terms(self):
        demos = [_Demo(f"d{i}", {"m0": 1.0, "m1": 2.0}) for i in range(5)]
        r = _make_runner(_Repo(demos), self._controller([]))
        out = r._route_a07_joint(QUESTION, 0, {})[3]
        trace = out["model_decision_trace"]
        self.assertEqual(len(trace), len(MODELS))
        for row in trace:
            self.assertAlmostEqual(
                row["joint_score"], row["model_score"] + row["demo_total"], places=9)
        # the winning pair must be one of the evaluated pairs
        winner = out["demo_decision_trace"]["bound_backbone"]
        self.assertIn(winner, [row["model"] for row in trace])
        self.assertEqual(
            out["joint_model_term"] + out["joint_demo_term"],
            max(row["joint_score"] for row in trace),
        )


if __name__ == "__main__":
    unittest.main()

