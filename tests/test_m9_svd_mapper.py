"""
test_m9_svd_mapper.py

测试 M9 (SVD_Mapper):
- estimate_svd_coordinate 返回 (k,) 向量
- 近邻估计方法的合理性
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tests.test_helpers import create_mock_anchor_profiles

# 尝试导入 M9 模块
try:
    from src.online.m9_svd_mapper import estimate_svd_coordinate
    M9_AVAILABLE = True
except ImportError:
    M9_AVAILABLE = False


@unittest.skipIf(not M9_AVAILABLE, "M9 SVD_Mapper 模块不可用")
class TestSVDMapper(unittest.TestCase):
    """测试 SVD 映射器"""

    def setUp(self):
        """创建测试数据"""
        np.random.seed(42)
        self.K = 50
        self.k_svd = 5

        # 创建锚点 profiles
        self.anchor_profiles = create_mock_anchor_profiles(k=self.K)

        # 创建锚点 SVD 坐标
        self.anchor_svd_coords = np.random.randn(self.K, self.k_svd).astype(np.float64)

        # 创建新题 profile
        self.new_profile = {
            "confidences": [0.75, 0.82, 0.68],
            "answers": ["A", "A", "B"],
            "agreement": 0.67,
            "entropy": 0.85,
            "format_stable": True,
            "visual_ground": 0.72,
            "cost_per_model": [0.3, 0.5, 0.2],
        }

    def test_estimate_returns_correct_shape(self):
        """测试 estimate_svd_coordinate 返回 (k,) 向量"""
        z_hat = estimate_svd_coordinate(
            new_profile=self.new_profile,
            anchor_profiles=self.anchor_profiles,
            anchor_svd_coords=self.anchor_svd_coords,
            neighbor_k=5,
        )
        self.assertIsInstance(z_hat, np.ndarray)
        self.assertEqual(z_hat.shape, (self.k_svd,))

    def test_different_neighbor_k(self):
        """测试不同的 neighbor_k 值"""
        for nk in [1, 3, 5, 10]:
            z_hat = estimate_svd_coordinate(
                new_profile=self.new_profile,
                anchor_profiles=self.anchor_profiles,
                anchor_svd_coords=self.anchor_svd_coords,
                neighbor_k=nk,
            )
            self.assertEqual(z_hat.shape, (self.k_svd,))

    def test_neighbor_k_exceeds_K(self):
        """测试 neighbor_k > K 时自动截断"""
        z_hat = estimate_svd_coordinate(
            new_profile=self.new_profile,
            anchor_profiles=self.anchor_profiles,
            anchor_svd_coords=self.anchor_svd_coords,
            neighbor_k=100,  # > K=50
        )
        self.assertEqual(z_hat.shape, (self.k_svd,))

    def test_different_temperature(self):
        """测试不同的 temperature 参数"""
        z_low = estimate_svd_coordinate(
            new_profile=self.new_profile,
            anchor_profiles=self.anchor_profiles,
            anchor_svd_coords=self.anchor_svd_coords,
            temperature=0.1,
        )
        z_high = estimate_svd_coordinate(
            new_profile=self.new_profile,
            anchor_profiles=self.anchor_profiles,
            anchor_svd_coords=self.anchor_svd_coords,
            temperature=10.0,
        )
        # 不同温度下结果可能不同，但都不是 NaN
        self.assertFalse(np.any(np.isnan(z_low)))
        self.assertFalse(np.any(np.isnan(z_high)))
        self.assertEqual(z_low.shape, (self.k_svd,))
        self.assertEqual(z_high.shape, (self.k_svd,))

    def test_output_is_finite(self):
        """测试输出值都是有限值"""
        z_hat = estimate_svd_coordinate(
            new_profile=self.new_profile,
            anchor_profiles=self.anchor_profiles,
            anchor_svd_coords=self.anchor_svd_coords,
        )
        self.assertTrue(np.all(np.isfinite(z_hat)),
                        f"存在非有限值: {z_hat}")

    def test_deterministic_result(self):
        """测试相同输入产生相同输出"""
        z1 = estimate_svd_coordinate(
            new_profile=self.new_profile,
            anchor_profiles=self.anchor_profiles,
            anchor_svd_coords=self.anchor_svd_coords,
        )
        z2 = estimate_svd_coordinate(
            new_profile=self.new_profile,
            anchor_profiles=self.anchor_profiles,
            anchor_svd_coords=self.anchor_svd_coords,
        )
        np.testing.assert_array_almost_equal(z1, z2, decimal=10)

    def test_small_K(self):
        """测试小 K 值边界情况"""
        small_profiles = self.anchor_profiles[:3]
        small_coords = self.anchor_svd_coords[:3]
        z_hat = estimate_svd_coordinate(
            new_profile=self.new_profile,
            anchor_profiles=small_profiles,
            anchor_svd_coords=small_coords,
            neighbor_k=5,
        )
        self.assertEqual(z_hat.shape, (self.k_svd,))

    def test_profile_with_low_confidence(self):
        """测试低置信度 profile"""
        low_conf_profile = {
            "confidences": [0.1, 0.15, 0.2],
            "answers": ["C", "D", "C"],
            "agreement": 0.0,
            "entropy": 1.5,
            "format_stable": False,
            "visual_ground": 0.1,
        }
        z_hat = estimate_svd_coordinate(
            new_profile=low_conf_profile,
            anchor_profiles=self.anchor_profiles,
            anchor_svd_coords=self.anchor_svd_coords,
        )
        self.assertTrue(np.all(np.isfinite(z_hat)))


@unittest.skipIf(not M9_AVAILABLE, "M9 SVD_Mapper 模块不可用")
class TestSVDMapperEdgeCases(unittest.TestCase):
    """测试边界情况"""

    def test_empty_anchor_profiles_raises(self):
        """测试空锚点列表抛出 ValueError"""
        with self.assertRaises(ValueError):
            estimate_svd_coordinate(
                new_profile={"confidences": [0.5], "answers": ["A"]},
                anchor_profiles=[],
                anchor_svd_coords=np.array([]),
            )

    def test_single_anchor(self):
        """测试单个锚点"""
        profile = create_mock_anchor_profiles(k=1)
        coords = np.random.randn(1, 3).astype(np.float64)
        z_hat = estimate_svd_coordinate(
            new_profile={"confidences": [0.7], "answers": ["B"],
                         "agreement": 1.0, "entropy": 0.0,
                         "format_stable": True, "visual_ground": 0.5},
            anchor_profiles=profile,
            anchor_svd_coords=coords,
        )
        self.assertEqual(z_hat.shape, (3,))


if __name__ == "__main__":
    unittest.main()
