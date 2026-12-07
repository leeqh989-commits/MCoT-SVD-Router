import unittest

import numpy as np

from src.offline.m6_svd_space import svd_decompose
from src.online.m11_model_router import compute_model_scores


class ModelRouterBiasTests(unittest.TestCase):
    def setUp(self):
        self.S = np.array([
            [0.95, 0.90, 0.85, 0.90, 0.95],
            [0.20, 0.30, 0.80, 0.70, 0.25],
            [0.60, 0.55, 0.50, 0.65, 0.70],
        ], dtype=np.float64)
        self.svd = svd_decompose(self.S, k=2)
        self.models = [
            {"name": f"m{i}", "cost": 0.0, "latency": 0.0}
            for i in range(self.S.shape[0])
        ]
        self.profile = {"confidences": [1.0, 1.0, 1.0]}

    def test_standard_route_score_is_mean_plus_rank_k_reconstruction(self):
        z_hat = self.svd["Z"].mean(axis=0)
        scores = compute_model_scores(
            z_hat=z_hat,
            profile=self.profile,
            model_capability_vectors=self.svd["P_route"],
            model_configs=self.models,
            eta=0.0,
            lambda_=0.0,
            mu=0.0,
            model_bias=self.svd["model_bias"],
        )
        expected = self.svd["model_bias"] + self.svd["P_route"] @ z_hat
        np.testing.assert_allclose(scores, expected, atol=1e-12)

    def test_external_capability_scores_are_not_given_bias_twice(self):
        z_hat = self.svd["Z"].mean(axis=0)
        supplied = np.array([0.1, 0.7, 0.4])
        scores = compute_model_scores(
            z_hat=z_hat,
            profile=self.profile,
            model_capability_vectors=self.svd["P_route"],
            model_configs=self.models,
            eta=0.0,
            lambda_=0.0,
            mu=0.0,
            capability_scores=supplied,
            model_bias=self.svd["model_bias"],
        )
        np.testing.assert_allclose(scores, supplied, atol=0.0)

    def test_bias_shape_must_match_model_count(self):
        with self.assertRaises(ValueError):
            compute_model_scores(
                z_hat=self.svd["Z"].mean(axis=0),
                profile=self.profile,
                model_capability_vectors=self.svd["P_route"],
                model_configs=self.models,
                model_bias=np.array([0.1]),
            )


if __name__ == "__main__":
    unittest.main()
