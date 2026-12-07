"""
test_m11_model_router.py

测试 M11 (ModelRouter):
- route 返回有效模型名
- routing_scores 包含所有模型
- selected_backbone 是 scoring 最高的
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tests.test_helpers import create_mock_questions

# 尝试导入 M11 模块（可能尚未创建）
try:
    from src.online.model_router import ModelRouter
    M11_AVAILABLE = True
except ImportError:
    M11_AVAILABLE = False


@unittest.skipIf(not M11_AVAILABLE, "M11 ModelRouter 模块尚未创建")
class TestModelRouter(unittest.TestCase):
    """测试模型路由器"""

    def setUp(self):
        """创建测试数据"""
        np.random.seed(42)
        self.L = 10
        self.k = 5

        # SVD 坐标
        self.z_hat = np.random.randn(self.k).astype(np.float64)

        # 模型能力向量 P (L, k)
        self.P = np.random.randn(self.L, self.k).astype(np.float64)

        # 模型配置（名称、成本、延迟）
        self.model_configs = [
            {"name": f"Model_{i}", "cost": np.random.uniform(0.3, 4.0),
             "latency": np.random.uniform(0.3, 4.0)}
            for i in range(self.L)
        ]

        # Profile
        self.profile = {
            "confidences": [0.75, 0.82, 0.68],
            "answers": ["A", "A", "B"],
            "agreement": 0.67,
            "entropy": 0.85,
            "format_stable": True,
            "visual_ground": 0.72,
        }

        self.router = ModelRouter(
            model_capability_vectors=self.P,
            model_configs=self.model_configs,
        )

    def test_route_returns_valid_model_name(self):
        """测试 route 返回有效模型名"""
        model_name = self.router.route(self.z_hat, self.profile)
        valid_names = [cfg["name"] for cfg in self.model_configs]
        self.assertIn(model_name, valid_names)

    def test_routing_scores_includes_all_models(self):
        """测试 routing_scores 包含所有模型"""
        scores = self.router.route(self.z_hat, self.profile, return_scores=True)
        routing_scores = scores["routing_scores"]

        for cfg in self.model_configs:
            self.assertIn(cfg["name"], routing_scores,
                          f"routing_scores 缺少模型: {cfg['name']}")

    def test_selected_backbone_is_highest_scoring(self):
        """测试 selected_backbone 是 scoring 最高的"""
        scores = self.router.route(self.z_hat, self.profile, return_scores=True)
        routing_scores = scores["routing_scores"]
        selected = scores["selected_backbone"]

        # 确认 selected 的分数 >= 其他所有模型
        selected_score = routing_scores[selected]
        for name, score in routing_scores.items():
            self.assertGreaterEqual(selected_score, score - 1e-8,
                                    f"{selected}({selected_score:.4f}) < {name}({score:.4f})")

    def test_routing_scores_are_finite(self):
        """测试 routing_scores 都是有限值"""
        scores = self.router.route(self.z_hat, self.profile, return_scores=True)
        routing_scores = scores["routing_scores"]
        for name, score in routing_scores.items():
            self.assertTrue(np.isfinite(score),
                            f"模型 {name} 得分 {score} 非有限值")

    def test_deterministic_routing(self):
        """测试相同输入产生相同路由结果"""
        result1 = self.router.route(self.z_hat, self.profile, return_scores=True)
        result2 = self.router.route(self.z_hat, self.profile, return_scores=True)

        self.assertEqual(result1["selected_backbone"], result2["selected_backbone"])
        for name in result1["routing_scores"]:
            self.assertAlmostEqual(
                result1["routing_scores"][name],
                result2["routing_scores"][name],
                places=8,
            )

    def test_different_z_hat_different_routing(self):
        """测试不同 SVD 坐标可能导致不同的路由结果（不一定）"""
        z_hat_2 = np.ones(self.k) * 10.0  # 极端值
        result1 = self.router.route(self.z_hat, self.profile, return_scores=True)
        result2 = self.router.route(z_hat_2, self.profile, return_scores=True)

        # 至少两组的 selected_backbone 都是合法模型名
        valid_names = [cfg["name"] for cfg in self.model_configs]
        self.assertIn(result1["selected_backbone"], valid_names)
        self.assertIn(result2["selected_backbone"], valid_names)


@unittest.skipIf(not M11_AVAILABLE, "M11 ModelRouter 模块尚未创建")
class TestModelRouterCostAwareness(unittest.TestCase):
    """测试成本感知功能"""

    def setUp(self):
        np.random.seed(42)
        self.k = 5

        self.z_hat = np.random.randn(self.k).astype(np.float64)

        # 构建能力向量：让廉价模型和昂贵模型能力相同
        self.P = np.ones((2, self.k), dtype=np.float64) * 0.8

        self.model_configs = [
            {"name": "Cheap_Model", "cost": 0.1, "latency": 0.1},
            {"name": "Expensive_Model", "cost": 10.0, "latency": 10.0},
        ]

        self.profile = {
            "confidences": [0.8, 0.8],
            "answers": ["A", "A"],
            "agreement": 1.0,
            "entropy": 0.0,
            "format_stable": True,
            "visual_ground": 0.8,
        }

    def test_cost_penalty_favors_cheaper(self):
        """测试成本惩罚倾向于更便宜的模型（能力相同时）"""
        router = ModelRouter(
            model_capability_vectors=self.P,
            model_configs=self.model_configs,
        )
        scores = router.route(self.z_hat, self.profile, return_scores=True)
        routing_scores = scores["routing_scores"]

        # 能力相同时，廉价模型应得分更高
        self.assertGreater(
            routing_scores["Cheap_Model"],
            routing_scores["Expensive_Model"],
        )


if __name__ == "__main__":
    unittest.main()
