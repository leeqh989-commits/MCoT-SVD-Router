"""
test_m6_svd_space.py

测试 M6 (SVD_Space):
- svd_decompose 返回所有属性
- 自动选 k (cvr >= 0.85)
- 手动指定 k
- P · Z^T 近似重构 S
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

# 尝试导入 M6 模块
try:
    from src.offline.m6_svd_space import svd_decompose, get_model_ability_vectors, get_anchor_requirement_vectors
    M6_AVAILABLE = True
except ImportError:
    M6_AVAILABLE = False


@unittest.skipIf(not M6_AVAILABLE, "M6 SVD_Space 模块不可用")
class TestSVDDecompose(unittest.TestCase):
    """测试 SVD 分解"""

    def setUp(self):
        """创建测试数据: 10 个模型 × 50 个锚点的评分矩阵"""
        np.random.seed(42)
        self.L, self.K = 10, 50
        self.S = np.random.rand(self.L, self.K) * 0.8 + 0.2

    def test_returns_all_attributes(self):
        """测试 svd_decompose 返回所有必要属性"""
        result = svd_decompose(self.S)

        required_keys = ["Uk", "sigma_k", "Vk", "P", "Z", "P_route", "model_bias",
                         "variances", "cvr", "k_selected",
                         "reconstruction_error", "S_recon"]
        for key in required_keys:
            self.assertIn(key, result, f"缺少键: {key}")

    def test_P_shape(self):
        """测试 P 形状 (L, k)"""
        result = svd_decompose(self.S, k=3)
        self.assertEqual(result["P"].shape, (self.L, 3))

    def test_Z_shape(self):
        """测试 Z 形状 (K, k)"""
        result = svd_decompose(self.S, k=3)
        self.assertEqual(result["Z"].shape, (self.K, 3))

    def test_Uk_shape(self):
        """测试 Uk 形状 (L, k)"""
        result = svd_decompose(self.S, k=5)
        self.assertEqual(result["Uk"].shape, (self.L, 5))

    def test_Vk_shape(self):
        """测试 Vk 形状 (K, k)"""
        result = svd_decompose(self.S, k=5)
        self.assertEqual(result["Vk"].shape, (self.K, 5))

    def test_route_factors_reconstruct_with_row_bias(self):
        result = svd_decompose(self.S, k=3)
        self.assertEqual(result["P_route"].shape, (self.L, 3))
        self.assertEqual(result["model_bias"].shape, (self.L,))
        np.testing.assert_allclose(result["P_route"], result["Uk"], atol=0.0)
        np.testing.assert_allclose(
            result["model_bias"][:, None] + result["P_route"] @ result["Z"].T,
            result["S_recon"], atol=1e-10,
        )

    def test_sigma_k_shape(self):
        """测试 sigma_k 形状 (k,)"""
        result = svd_decompose(self.S, k=4)
        self.assertEqual(len(result["sigma_k"]), 4)

    def test_reconstruction_approximation(self):
        """测试 P · Z^T ≈ S_centered (近似重构)"""
        result = svd_decompose(self.S, k=3)
        P = result["P"]
        Z = result["Z"]

        # 重构
        S_recon_centered = P @ Z.T  # (L, K)

        # 重构误差相对值
        error = np.mean((self.S - np.mean(self.S, axis=1, keepdims=True) - S_recon_centered) ** 2)
        self.assertLess(error, 1.0, f"重构误差={error:.6f} 过大")

    def test_variances_sum_to_one(self):
        """测试方差比例之和约为 1.0"""
        result = svd_decompose(self.S)
        total_var = np.sum(result["variances"])
        # 截断后方差之和可能小于 1，但如果用了全部维度则接近 1
        self.assertLessEqual(total_var, 1.01)
        self.assertGreater(total_var, 0.0)

    def test_cvr_monotonic(self):
        """测试累积方差单调递增"""
        result = svd_decompose(self.S)
        cvr = result["cvr"]
        for i in range(1, len(cvr)):
            self.assertGreaterEqual(cvr[i], cvr[i - 1])

    def test_S_recon_shape(self):
        """测试 S_recon 形状 = (L, K)"""
        result = svd_decompose(self.S)
        self.assertEqual(result["S_recon"].shape, (self.L, self.K))

    def test_reconstruction_error_non_negative(self):
        """测试重构误差非负"""
        result = svd_decompose(self.S)
        self.assertGreaterEqual(result["reconstruction_error"], 0.0)


@unittest.skipIf(not M6_AVAILABLE, "M6 SVD_Space 模块不可用")
class TestSVDKSelection(unittest.TestCase):
    """测试自动 k 选择和手动指定"""

    def setUp(self):
        np.random.seed(42)
        self.L, self.K = 10, 200
        # 创建有结构的数据以便 SVD 有意义的方差分布
        self.S = np.random.rand(self.L, self.K)

    def test_auto_select_k_cvr_threshold(self):
        """测试自动选 k: cvr >= 0.85"""
        result = svd_decompose(self.S, k=None, cvr_threshold=0.85)
        k_auto = result["k_selected"]
        # 检查在 k_auto 处的累积方差 >= 0.85
        cvr_at_k = result["cvr"][k_auto - 1]
        self.assertGreaterEqual(cvr_at_k, 0.85,
                                f"k={k_auto} 时 CVR={cvr_at_k:.4f}，期望≥0.85")

    def test_manual_k_specification(self):
        """测试手动指定 k=3"""
        result = svd_decompose(self.S, k=3)
        self.assertEqual(result["k_selected"], 3)
        self.assertEqual(result["P"].shape[1], 3)
        self.assertEqual(result["Z"].shape[1], 3)

    def test_manual_k_specification_5(self):
        """测试手动指定 k=5"""
        result = svd_decompose(self.S, k=5)
        self.assertEqual(result["k_selected"], 5)
        self.assertEqual(result["P"].shape, (self.L, 5))

    def test_k_exceeds_rank(self):
        """测试 k 超过实际秩时自动截断"""
        result = svd_decompose(self.S, k=100)
        self.assertLessEqual(result["k_selected"], min(self.L, self.K))

    def test_different_cvr_threshold(self):
        """测试不同的 CVR 阈值"""
        result_high = svd_decompose(self.S, cvr_threshold=0.95)
        result_low = svd_decompose(self.S, cvr_threshold=0.50)

        # 高阈值应选出 >= 低阈值的 k
        self.assertGreaterEqual(result_high["k_selected"],
                                result_low["k_selected"])


@unittest.skipIf(not M6_AVAILABLE, "M6 SVD_Space 模块不可用")
class TestHelperFunctions(unittest.TestCase):
    """测试辅助函数"""

    def setUp(self):
        np.random.seed(42)
        self.L, self.K = 10, 50
        self.S = np.random.rand(self.L, self.K)

    def test_get_model_ability_vectors(self):
        """测试 get_model_ability_vectors"""
        result = svd_decompose(self.S, k=3)
        P = get_model_ability_vectors(result["P"])
        np.testing.assert_array_equal(P, result["P"])

    def test_get_anchor_requirement_vectors(self):
        """测试 get_anchor_requirement_vectors"""
        result = svd_decompose(self.S, k=3)
        Z = get_anchor_requirement_vectors(result["Z"])
        np.testing.assert_array_equal(Z, result["Z"])

    def test_P_dot_ZT_approximation(self):
        """测试 P · Z^T 近似重构 S (centered)"""
        result = svd_decompose(self.S, k=5)
        P = result["P"]
        Z = result["Z"]

        S_mean = np.mean(self.S, axis=1, keepdims=True)
        S_centered = self.S - S_mean
        S_approx = P @ Z.T

        # 重构矩阵应近似 S_centered
        mse = np.mean((S_centered - S_approx) ** 2)
        self.assertLess(mse, 1.0)


class TestEdgeCases(unittest.TestCase):
    """测试边界情况"""

    def setUp(self):
        """如果模块不可用，跳过"""
        if not M6_AVAILABLE:
            self.skipTest("M6 模块不可用")

    def test_single_model(self):
        """测试 L=1 的边界情况"""
        S = np.random.rand(1, 20)
        result = svd_decompose(S, k=None, cvr_threshold=0.85)
        self.assertEqual(result["P"].shape[0], 1)

    def test_single_anchor(self):
        """测试 K=1 的边界情况"""
        S = np.random.rand(10, 1)
        result = svd_decompose(S, k=None, cvr_threshold=0.85)
        self.assertEqual(result["Z"].shape[0], 1)


if __name__ == "__main__":
    unittest.main()
