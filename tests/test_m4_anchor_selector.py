"""
test_m4_anchor_selector.py

测试 M4 (AnchorSelector):
- select 返回正确数量的锚点
- cluster_labels 形状
- 覆盖率指标合理性
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tests.test_helpers import create_mock_questions

# 尝试导入 M4 模块
try:
    from src.offline.m4_anchor_selector import AnchorSelector
    M4_AVAILABLE = True
except ImportError:
    M4_AVAILABLE = False


class MockEncoder:
    """模拟多模态编码器，用于测试锚点选择器"""
    def __init__(self, dim: int = 768):
        self.dim = dim

    def encode(self, questions):
        N = len(questions)
        rng = np.random.RandomState(42)
        embeddings = rng.randn(N, self.dim).astype(np.float32)
        # L2 归一化
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return embeddings / norms


@unittest.skipIf(not M4_AVAILABLE, "M4 AnchorSelector 模块不可用")
class TestAnchorSelector(unittest.TestCase):
    """测试锚点聚类选择器"""

    def setUp(self):
        """创建测试数据"""
        self.train_questions = create_mock_questions(n=300)
        self.K = 10  # 使用较小的 K 加速测试
        self.encoder = MockEncoder(dim=768)
        self.selector = AnchorSelector(K=self.K, seed=42)

    def test_select_returns_correct_num_anchors(self):
        """测试 select 返回正确数量的锚点"""
        result = self.selector.select(self.train_questions, self.encoder)
        self.assertEqual(len(result["anchor_questions"]), self.K)
        self.assertEqual(len(result["anchor_indices"]), self.K)
        self.assertEqual(result["anchor_embeddings"].shape[0], self.K)

    def test_cluster_labels_shape(self):
        """测试 cluster_labels 形状正确"""
        result = self.selector.select(self.train_questions, self.encoder)
        N = len(self.train_questions)
        self.assertEqual(result["cluster_labels"].shape, (N,))

    def test_cluster_labels_valid(self):
        """测试 cluster_labels 值在合法范围内"""
        result = self.selector.select(self.train_questions, self.encoder)
        labels = result["cluster_labels"]
        self.assertTrue(np.all(labels >= 0))
        self.assertTrue(np.all(labels < self.K))

    def test_anchor_embeddings_shape(self):
        """测试 anchor_embeddings 形状为 (K, 768)"""
        result = self.selector.select(self.train_questions, self.encoder)
        self.assertEqual(result["anchor_embeddings"].shape, (self.K, 768))

    def test_anchor_indices_valid(self):
        """测试锚点索引在合法范围内"""
        result = self.selector.select(self.train_questions, self.encoder)
        indices = result["anchor_indices"]
        N = len(self.train_questions)
        self.assertTrue(np.all(indices >= 0))
        self.assertTrue(np.all(indices < N))
        self.assertEqual(len(set(indices)), self.K)  # 无重复

    def test_coverage_metrics_reasonable(self):
        """测试覆盖率指标合理性"""
        result = self.selector.select(self.train_questions, self.encoder)
        metrics = result["coverage_metrics"]

        self.assertIn("mean_nearest_distance", metrics)
        self.assertIn("outlier_rate", metrics)
        self.assertIn("intra_cluster_distance", metrics)
        self.assertIn("inter_cluster_distance", metrics)

        # 距离应在 [0, 2] 范围内（余弦距离）
        self.assertGreaterEqual(metrics["mean_nearest_distance"], 0.0)
        self.assertLessEqual(metrics["mean_nearest_distance"], 2.0)

        # 离群率在 [0, 1]
        self.assertGreaterEqual(metrics["outlier_rate"], 0.0)
        self.assertLessEqual(metrics["outlier_rate"], 1.0)

    def test_small_K(self):
        """测试 K=1 边界情况"""
        selector = AnchorSelector(K=1, seed=42)
        result = selector.select(self.train_questions[:50], self.encoder)
        self.assertEqual(len(result["anchor_questions"]), 1)
        self.assertEqual(result["cluster_labels"].max(), 0)

    def test_K_larger_than_N(self):
        """测试 K > N 时自动截断"""
        small_questions = self.train_questions[:5]
        selector = AnchorSelector(K=20, seed=42)
        result = selector.select(small_questions, self.encoder)
        # 实际锚点数不超过题目数
        self.assertLessEqual(len(result["anchor_questions"]), len(small_questions))


@unittest.skipIf(not M4_AVAILABLE, "M4 AnchorSelector 模块不可用")
class TestRandomAnchorStrategy(unittest.TestCase):
    """测试消融 E-A1 的『随机锚点』策略 (2026-09-19 加)。

    要点: 随机策略必须 (a) 抽到恰好 K 个、无重复; (b) 可复现;
          (c) cluster_labels 明确为 -1 (表示"无簇归属");
          (d) 覆盖率指标与 cluster 策略**同定义**, 从而可对照 ——
              随机锚点的 mean_nearest_distance 必须不优于聚类代表性锚点,
              这正是"消融确实生效"的证据。
    """

    def setUp(self):
        self.train_questions = create_mock_questions(n=300)
        self.K = 10
        self.encoder = MockEncoder(dim=768)
        self.selector = AnchorSelector(K=self.K, seed=20260919, strategy="random")

    def test_random_returns_K_unique_anchors(self):
        r = self.selector.select(self.train_questions, self.encoder)
        self.assertEqual(len(r["anchor_questions"]), self.K)
        self.assertEqual(r["anchor_embeddings"].shape[0], self.K)
        idx = r["anchor_indices"]
        self.assertEqual(len(set(idx.tolist())), self.K)   # 无重复
        self.assertTrue(np.all(idx >= 0))
        self.assertTrue(np.all(idx < len(self.train_questions)))

    def test_random_is_reproducible_and_seed_sensitive(self):
        r1 = self.selector.select(self.train_questions, self.encoder)
        r2 = AnchorSelector(K=self.K, seed=20260919,
                            strategy="random").select(self.train_questions, self.encoder)
        np.testing.assert_array_equal(r1["anchor_indices"], r2["anchor_indices"])
        r3 = AnchorSelector(K=self.K, seed=7,
                            strategy="random").select(self.train_questions, self.encoder)
        self.assertFalse(np.array_equal(r1["anchor_indices"], r3["anchor_indices"]))

    def test_random_labels_are_minus_one(self):
        r = self.selector.select(self.train_questions, self.encoder)
        labels = r["cluster_labels"]
        self.assertEqual(labels.shape, (len(self.train_questions),))
        self.assertTrue(np.all(labels == -1))

    def test_random_embeddings_match_indices(self):
        """anchor_embeddings 必须就是训练集对应行的嵌入 (不能错位)。"""
        emb = self.encoder.encode(self.train_questions)
        r = self.selector.select(self.train_questions, self.encoder)
        np.testing.assert_allclose(r["anchor_embeddings"], emb[r["anchor_indices"]],
                                   rtol=0, atol=0)

    def test_random_coverage_is_not_better_than_cluster(self):
        """随机锚点的覆盖必须不优于聚类代表性锚点 (同定义, 可对照)。"""
        rand = self.selector.select(self.train_questions, self.encoder)["coverage_metrics"]
        clus = AnchorSelector(K=self.K, seed=42,
                              strategy="cluster").select(
            self.train_questions, self.encoder)["coverage_metrics"]
        for key in ("mean_nearest_distance", "outlier_rate"):
            self.assertIn(key, rand)
            self.assertIn(key, clus)
        self.assertGreaterEqual(rand["mean_nearest_distance"],
                                clus["mean_nearest_distance"] - 1e-9)
        self.assertEqual(rand["strategy"], "random")
        self.assertEqual(clus["strategy"], "cluster")
        self.assertIn("anchor_mean_pairwise_distance", rand)
        self.assertIn("anchor_mean_pairwise_distance", clus)

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):
            AnchorSelector(K=5, strategy="knn")


@unittest.skipIf(not M4_AVAILABLE, "M4 AnchorSelector 模块不可用")
class TestCentroidAnchorStrategy(unittest.TestCase):
    """测试 E-A1 的强操纵版『全局质心最近 K 个』(2026-09-19 加)。

    为什么需要它: 实测 N/K=800/200=4、中位簇只有 3 道题, 所以『均匀随机』
    只让平均最近距离变差 11.2% —— 这么小的操纵几乎不可能在 6.5pp 的可检测线下
    看到效果。centroid 版把同一个指标变差 66.6%, 而 K / 候选池 / 下游全不变,
    两者一起构成一条剂量-反应曲线。
    """

    def setUp(self):
        self.train_questions = create_mock_questions(n=300)
        self.K = 10
        self.encoder = MockEncoder(dim=768)
        self.selector = AnchorSelector(K=self.K, seed=20260919, strategy="centroid")

    def test_centroid_returns_K_unique_sorted(self):
        r = self.selector.select(self.train_questions, self.encoder)
        idx = r["anchor_indices"]
        self.assertEqual(len(set(idx.tolist())), self.K)
        self.assertEqual(r["anchor_embeddings"].shape[0], self.K)
        self.assertTrue(np.all(np.diff(idx) > 0))          # 升序且无重复

    def test_centroid_is_deterministic(self):
        """按全局质心排序, 与 seed 无关 —— 两次结果必须完全一致。"""
        a = self.selector.select(self.train_questions, self.encoder)["anchor_indices"]
        b = AnchorSelector(K=self.K, seed=7, strategy="centroid").select(
            self.train_questions, self.encoder)["anchor_indices"]
        np.testing.assert_array_equal(a, b)

    def test_centroid_labels_minus_one_and_strategy_tag(self):
        r = self.selector.select(self.train_questions, self.encoder)
        self.assertTrue(np.all(r["cluster_labels"] == -1))
        self.assertEqual(r["coverage_metrics"]["strategy"], "centroid")

    def test_centroid_covers_center_better_than_random(self):
        """质心附近的锚点集合, 对"靠近质心的题"覆盖应优于均匀随机。"""
        emb = self.encoder.encode(self.train_questions)
        u = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        cent = self.selector.select(self.train_questions, self.encoder)["anchor_indices"]
        rnd = AnchorSelector(K=self.K, seed=20260919, strategy="random").select(
            self.train_questions, self.encoder)["anchor_indices"]
        g = u.mean(axis=0)
        g = g / np.linalg.norm(g)
        close = np.argsort(-(u @ g))[:self.K]              # 最靠近质心的 K 道题
        d_cent = 1.0 - (u[close] @ u[cent].T).max(axis=1)
        d_rand = 1.0 - (u[close] @ u[rnd].T).max(axis=1)
        self.assertLessEqual(d_cent.mean(), d_rand.mean())


if __name__ == "__main__":
    unittest.main()
