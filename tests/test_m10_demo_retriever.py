"""
test_m10_demo_retriever.py

测试 M10 (DemoRetriever):
- retrieve 返回 top_k 个 demo
- 返回的 demo 不重复
- alpha=1.0, beta=0 的模式 (仅语义)
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tests.test_helpers import create_mock_demo_repository

# 尝试导入 M10 模块
try:
    from src.online.m10_demo_retriever import retrieve_demos
    M10_AVAILABLE = True
except ImportError:
    M10_AVAILABLE = False


@unittest.skipIf(not M10_AVAILABLE, "M10 DemoRetriever 模块不可用")
class TestDemoRetriever(unittest.TestCase):
    """测试 Demo 检索器"""

    def setUp(self):
        """创建测试数据"""
        np.random.seed(42)
        self.demo_repo = create_mock_demo_repository(n=50)

        # 新题的 M2 CLIP 语义向量和 SVD 坐标
        self.sem_star = np.random.randn(768).astype(np.float32)
        self.sem_star = self.sem_star / (np.linalg.norm(self.sem_star) + 1e-12)
        self.z_hat = np.random.randn(5).astype(np.float32)

    def test_retrieve_returns_top_k_demos(self):
        """测试 retrieve 返回 top_k 个 demo"""
        top_k = 3
        demo_ids, selected_demos = retrieve_demos(
            sem_star=self.sem_star,
            z_hat=self.z_hat,
            demo_repository=self.demo_repo,
            top_k=top_k,
        )
        self.assertEqual(len(demo_ids), top_k)
        self.assertEqual(len(selected_demos), top_k)

    def test_retrieve_small_top_k(self):
        """测试 top_k=1"""
        demo_ids, selected_demos = retrieve_demos(
            sem_star=self.sem_star,
            z_hat=self.z_hat,
            demo_repository=self.demo_repo,
            top_k=1,
        )
        self.assertEqual(len(demo_ids), 1)
        self.assertEqual(len(selected_demos), 1)

    def test_retrieved_demos_not_duplicated(self):
        """测试返回的 demo 不重复"""
        top_k = 5
        demo_ids, selected_demos = retrieve_demos(
            sem_star=self.sem_star,
            z_hat=self.z_hat,
            demo_repository=self.demo_repo,
            top_k=top_k,
        )
        # demo_ids 不应有重复
        self.assertEqual(len(demo_ids), len(set(demo_ids)))

        # selected_demos 的 drid 不应有重复
        drids = [d.drid for d in selected_demos]
        self.assertEqual(len(drids), len(set(drids)))

    def test_semantic_only_mode(self):
        """测试 alpha=1.0, beta=0 的模式 (仅语义)"""
        top_k = 3
        demo_ids, selected_demos = retrieve_demos(
            sem_star=self.sem_star,
            z_hat=self.z_hat,
            demo_repository=self.demo_repo,
            top_k=top_k,
            alpha=1.0,
            beta=0.0,
            gamma=0.0,
            delta=0.0,
        )
        self.assertEqual(len(demo_ids), top_k)

    def test_capability_only_mode(self):
        """测试 alpha=0, beta=1.0 的模式 (仅能力)"""
        top_k = 3
        demo_ids, selected_demos = retrieve_demos(
            sem_star=self.sem_star,
            z_hat=self.z_hat,
            demo_repository=self.demo_repo,
            top_k=top_k,
            alpha=0.0,
            beta=1.0,
            gamma=0.0,
            delta=0.0,
        )
        self.assertEqual(len(demo_ids), top_k)

    def test_different_result_modes(self):
        """测试不同模式下检索结果可能不同（但不一定）"""
        top_k = 3
        ids_sem, _ = retrieve_demos(
            sem_star=self.sem_star, z_hat=self.z_hat,
            demo_repository=self.demo_repo, top_k=top_k,
            alpha=1.0, beta=0.0, gamma=0.0, delta=0.0,
        )
        ids_cap, _ = retrieve_demos(
            sem_star=self.sem_star, z_hat=self.z_hat,
            demo_repository=self.demo_repo, top_k=top_k,
            alpha=0.0, beta=1.0, gamma=0.0, delta=0.0,
        )
        # 至少返回正确数量的结果（不要求结果必然不同）
        self.assertEqual(len(ids_sem), top_k)
        self.assertEqual(len(ids_cap), top_k)

    def test_retrieved_demos_are_from_repository(self):
        """测试返回的 demo 来自仓库"""
        top_k = 5
        demo_ids, selected_demos = retrieve_demos(
            sem_star=self.sem_star,
            z_hat=self.z_hat,
            demo_repository=self.demo_repo,
            top_k=top_k,
        )
        all_repo_ids = {d.drid for d in self.demo_repo.demos}
        for did in demo_ids:
            self.assertIn(did, all_repo_ids)

    def test_deterministic_retrieval(self):
        """测试相同输入产生相同检索结果"""
        ids_1, _ = retrieve_demos(
            sem_star=self.sem_star, z_hat=self.z_hat,
            demo_repository=self.demo_repo, top_k=3,
        )
        ids_2, _ = retrieve_demos(
            sem_star=self.sem_star, z_hat=self.z_hat,
            demo_repository=self.demo_repo, top_k=3,
        )
        self.assertEqual(ids_1, ids_2)

    def test_top_k_exceeds_repo_size(self):
        """测试 top_k 超过仓库大小时返回全部"""
        repo_size = len(self.demo_repo)
        demo_ids, selected_demos = retrieve_demos(
            sem_star=self.sem_star,
            z_hat=self.z_hat,
            demo_repository=self.demo_repo,
            top_k=repo_size + 10,
        )
        self.assertLessEqual(len(demo_ids), repo_size)

    def test_with_diversity_weight(self):
        """测试多样性权重非零"""
        demo_ids, selected_demos = retrieve_demos(
            sem_star=self.sem_star,
            z_hat=self.z_hat,
            demo_repository=self.demo_repo,
            top_k=5,
            alpha=0.3,
            beta=0.3,
            gamma=0.2,
            delta=0.2,
        )
        self.assertEqual(len(demo_ids), 5)
        # 检查无重复
        self.assertEqual(len(demo_ids), len(set(demo_ids)))

    def test_joint_proxy_uses_construction_model_affinity(self):
        """Canonical joint_proxy must read the selected backbone affinity."""
        for i, demo in enumerate(self.demo_repo.demos):
            demo.model_affinity["model_0"] = float(i)
        demo_ids, _ = retrieve_demos(
            sem_star=self.sem_star,
            z_hat=self.z_hat,
            demo_repository=self.demo_repo,
            top_k=1,
            alpha=0.0,
            beta=0.0,
            gamma=0.0,
            delta=0.0,
            kappa=1.0,
            selected_backbone="model_0",
            compatibility_mode="joint_proxy",
        )
        self.assertEqual(demo_ids, ["demo_49"])

    def test_joint_calibrated_requires_independent_table(self):
        """Calibrated mode must not silently fall back to proxy affinity."""
        with self.assertRaises(NotImplementedError):
            retrieve_demos(
                sem_star=self.sem_star,
                z_hat=self.z_hat,
                demo_repository=self.demo_repo,
                top_k=1,
                selected_backbone="model_0",
                compatibility_mode="joint_calibrated",
            )


@unittest.skipIf(not M10_AVAILABLE, "M10 DemoRetriever 模块不可用")
class TestDemoRetrieverEdgeCases(unittest.TestCase):
    """测试边界情况"""

    def test_empty_repository(self):
        """测试空仓库"""
        from src.common.data_structures import DemoRetriever, Demonstration
        empty_repo = DemoRetriever(demos=[])
        sem_star = np.random.randn(768).astype(np.float32)
        z_hat = np.random.randn(5).astype(np.float32)

        demo_ids, selected_demos = retrieve_demos(
            sem_star=sem_star,
            z_hat=z_hat,
            demo_repository=empty_repo,
            top_k=3,
        )
        self.assertEqual(len(demo_ids), 0)
        self.assertEqual(len(selected_demos), 0)


if __name__ == "__main__":
    unittest.main()
