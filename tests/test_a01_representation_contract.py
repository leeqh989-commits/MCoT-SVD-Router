"""E0 static tests for the three-arm A01 capability-representation contract.

Contract: E0契约_A01_A02_20261005.md §1 / §5.
These tests are offline: no network, no provider clients, no probes.
"""
import unittest

import numpy as np

from src.online.a01_representation_contract import A01_ARMS, matched_scores


class A01RepresentationContractTests(unittest.TestCase):
    def setUp(self):
        self.S = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], float)
        self.profile = {'confidences': [0.7, 0.8], 'slot_ok': [True, True],
                        'agreement': 0.5}
        self.anchors = [{'confidences': [0.7 + i * .02, 0.8 - i * .02],
                         'slot_ok': [True, True], 'agreement': 0.5} for i in range(4)]
        self.models = [{'name': str(i), 'cost': i + 1, 'latency': i + 2} for i in range(3)]
        self.weights = {'eta': 0.1, 'lambda_': 0.1, 'mu': 0.2}

    def score(self, rank=2):
        return matched_scores(self.profile, self.anchors, self.S, self.models,
                              ['0', '1'], self.weights, neighbor_k=3, rank=rank)

    # ---- contract §5.1: exactly three arms, and every switch is not a no-op ----
    def test_exactly_three_arms(self):
        x = self.score(2)
        self.assertEqual(tuple(x['capability_scores'].keys()), A01_ARMS)
        self.assertEqual(A01_ARMS, ('FullJ', 'Raw', 'NoCap'))

    def test_nocap_is_zero_and_is_a_no_op_for_capability(self):
        x = self.score(2)
        np.testing.assert_allclose(x['capability_scores']['NoCap'], 0.0, atol=0)
        # NoCap's model scores are exactly the shared nuisance channel.
        np.testing.assert_allclose(
            np.array(x['model_scores']['NoCap']),
            np.array(x['common_nuisance']), atol=1e-12)

    def test_fullj_and_raw_actually_differ(self):
        """If this ever becomes equality the switch is a no-op and E0 must fail."""
        x = self.score(1)
        fullj = np.array(x['capability_scores']['FullJ'])
        raw = np.array(x['capability_scores']['Raw'])
        self.assertFalse(np.allclose(fullj, raw, atol=1e-9),
                         "FullJ and Raw must not be the same operator")
        # FullJ is the row-mean plus truncated rank-k reconstruction.
        self.assertGreater(np.abs(fullj).mean(), 0.0)

    # ---- contract §5.2: FullJ matches the corrected production route ----
    def test_fullj_equals_production_operator(self):
        """mean + U_k @ (V_k Sigma_k)^T must reproduce FullJ."""
        x = self.score(2)
        S = self.S
        centered = S - S.mean(axis=1, keepdims=True)
        U, s, Vt = np.linalg.svd(centered, full_matrices=False)
        k = 2
        P_route = U[:, :k]
        Z = Vt[:k, :].T * s[:k]
        bias = S.mean(axis=1)
        op = bias[:, None] + P_route @ Z.T
        idx = x['anchor_indices']
        w = np.array(x['anchor_weights'])
        np.testing.assert_allclose(
            x['capability_scores']['FullJ'], (op[:, idx] @ w), atol=1e-10)
        # The route reconstructs the row mean as well as the centered interaction.
        centered = S - bias[:, None]
        plain_centered = (U[:, :k] * s[:k]) @ Vt[:k, :]
        np.testing.assert_allclose(op, bias[:, None] + plain_centered, atol=1e-10)
        self.assertFalse(np.allclose(op, plain_centered, atol=1e-9))
        self.assertLess(x['operator_identity_check'], 1e-9)

    # ---- contract §1: nuisance identical across arms; anchors shared ----
    def test_nuisance_and_anchors_are_identical_between_arms(self):
        x = self.score(1)
        for arm in A01_ARMS:
            lhs = np.array(x['model_scores'][arm]) - np.array(x['capability_scores'][arm])
            np.testing.assert_allclose(lhs, np.array(x['common_nuisance']), atol=1e-12)
        self.assertAlmostEqual(x['common_confidences'][2], 0.75)
        self.assertEqual(len(x['anchor_indices']), len(x['anchor_weights']))

    # ---- contract §1.1: the scale imbalance is reported, not hidden ----
    def test_scale_diagnostics_are_reported(self):
        x = self.score(1)
        self.assertIn('capability_scale', x)
        self.assertIn('nuisance_scale', x)
        self.assertIn('capability_nuisance_balance', x)
        for arm in A01_ARMS:
            self.assertIsNotNone(x['capability_nuisance_balance'][arm])

    def test_invalid_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            self.score(99)

    def test_operator_identity_per_arm_is_labelled(self):
        x = self.score(2)
        self.assertEqual(x['capability_operator']['FullJ'],
                         'production_mean_plus_Uk_Sk_VkT')
        self.assertNotEqual(x['capability_operator']['FullJ'],
                            x['capability_operator']['Raw'])


if __name__ == '__main__':
    unittest.main()
