"""
test_m7_demo_repository.py

测试 M7 (DemoRepository):
- build 返回 DemoRetriever 对象
- 无引擎时 demos 只含向量表示
- 有共享 CantorEngine 时 demos 写入标准 CantorTrace
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.common.data_structures import DemoRetriever, CantorTrace
from tests.test_helpers import create_mock_questions

try:
    from src.offline.m7_demo_repository import build_demo_repository
    M7_AVAILABLE = True
except ImportError:
    M7_AVAILABLE = False


class MockEncoder:
    """模拟 M2 编码器: 返回 (N, 768) L2 归一化随机向量。"""

    def encode(self, questions):
        vecs = np.random.randn(len(questions), 768).astype(np.float32)
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)


class FakeCantorEngine:
    """模拟共享 CantorEngine: 返回固定标准 CantorTrace。"""

    def run(self, question, selected_backbone, selected_demos=None, expert_prior=None):
        return CantorTrace(
            qid=question.qid,
            backbone=selected_backbone,
            num_demos=len(selected_demos or []),
            decision_rationale="Rationale: need visual analysis",
            sub_tasks=[("VisionIQ Analyst", "Analyze the image content.")],
            expert_answers={"VisionIQ Analyst": "The key observation is X."},
            supplementary_information="Rationale: need visual analysis\n- VisionIQ Analyst ...",
            final_answer="A",
        )


class FailingCantorEngine:
    """模拟建库失败的引擎。"""

    def run(self, question, selected_backbone, selected_demos=None, expert_prior=None):
        raise RuntimeError("API unavailable")


@unittest.skipIf(not M7_AVAILABLE, "M7 DemoRepository 模块不可用")
class TestDemoRepositoryBuild(unittest.TestCase):
    """测试 Demo 仓库构建"""

    def setUp(self):
        """创建测试数据"""
        np.random.seed(42)
        self.N_train = 30
        self.K_anchor = 10
        self.k_svd = 5

        self.train_questions = create_mock_questions(n=self.N_train)
        self.encoder = MockEncoder()

        # 模拟锚点数据 (来自 M4/M6)
        self.anchor_embeddings = np.random.randn(self.K_anchor, 768).astype(np.float32)
        self.anchor_embeddings = self.anchor_embeddings / (
            np.linalg.norm(self.anchor_embeddings, axis=1, keepdims=True) + 1e-12
        )
        self.anchor_svd_coords = np.random.randn(self.K_anchor, self.k_svd).astype(np.float32)

    def _build(self, engine=None, coord_source="semantic", demo_profiles=None,
               anchor_profiles=None, strict=True):
        """默认用 coord_source='semantic' 保住原有断言（形状/长度等不依赖坐标来源）。

        注: 'semantic' 是已废弃的旧行为(坐标会塌缩)，此处仅用于让既有用例继续有效；
        profile 路径另有专门的用例。
        """
        return build_demo_repository(
            train_questions=self.train_questions,
            anchor_embeddings=self.anchor_embeddings,
            anchor_svd_coords=self.anchor_svd_coords,
            encoder=self.encoder,
            cantor_engine=engine,
            coord_source=coord_source,
            demo_profiles=demo_profiles,
            anchor_profiles=anchor_profiles,
            strict=strict,
        )

    # ---------------- profile 路径 (2026-09 修正) ----------------

    @staticmethod
    def _mock_profile(seed):
        rng = np.random.default_rng(seed)
        return {
            "confidences": [float(v) for v in rng.uniform(0.2, 1.0, 3)],
            "answers": ["A", "B", "A"],
            "agreement": float(rng.uniform(0.3, 1.0)),
            "entropy": float(rng.uniform(0.0, 1.0)),
            "format_stable": True,
            "visual_ground": float(rng.uniform(0.0, 1.0)),
        }

    def _mock_profiles(self):
        demo = {q.qid: self._mock_profile(i) for i, q in enumerate(self.train_questions)}
        anchors = [self._mock_profile(1000 + i) for i in range(self.K_anchor)]
        return demo, anchors

    def test_profile_requires_demo_profiles(self):
        """coord_source='profile' 缺 demo_profiles 时必须报错"""
        with self.assertRaises(ValueError):
            self._build(coord_source="profile")

    def test_profile_requires_anchor_profiles(self):
        """coord_source='profile' 缺 anchor_profiles 时必须报错"""
        demo_profiles, _ = self._mock_profiles()
        with self.assertRaises(ValueError):
            self._build(coord_source="profile", demo_profiles=demo_profiles)

    def test_profile_path_builds_and_is_healthy(self):
        """profile 路径能建库，且坐标不塌缩"""
        demo_profiles, anchor_profiles = self._mock_profiles()
        retriever = self._build(
            engine=FakeCantorEngine(),
            coord_source="profile",
            demo_profiles=demo_profiles,
            anchor_profiles=anchor_profiles,
        )
        coords = retriever.get_svd_coords()
        self.assertEqual(coords.shape, (self.N_train, self.k_svd))
        # 不能是近乎零向量（旧 semantic 配方会塌到 3% 量级）
        self.assertGreater(float(np.abs(coords).mean()), 1e-3)

    def test_profile_strict_raises_on_missing_demo(self):
        """strict=True 时缺某条 demo 的 profile 必须报错"""
        demo_profiles, anchor_profiles = self._mock_profiles()
        demo_profiles.pop(self.train_questions[0].qid)
        with self.assertRaises(RuntimeError):
            self._build(coord_source="profile", demo_profiles=demo_profiles,
                        anchor_profiles=anchor_profiles)

    def test_profile_non_strict_falls_back_to_nearest_anchor(self):
        """strict=False 时缺 profile 的 demo 回退到最近锚点坐标（=某条真实锚点坐标）"""
        demo_profiles, anchor_profiles = self._mock_profiles()
        missing_qid = self.train_questions[0].qid
        demo_profiles.pop(missing_qid)
        retriever = self._build(
            coord_source="profile", demo_profiles=demo_profiles,
            anchor_profiles=anchor_profiles, strict=False,
        )
        self.assertEqual(retriever.get_svd_coords().shape,
                         (self.N_train, self.k_svd))
        row = retriever.get_svd_coords()[0]
        d = np.linalg.norm(self.anchor_svd_coords - row[None, :], axis=1).min()
        self.assertLess(float(d), 1e-6)

    def test_unknown_coord_source_raises(self):
        with self.assertRaises(ValueError):
            self._build(coord_source="bogus")

    # ---------------- 既有行为 ----------------

    def test_build_returns_demo_retriever(self):
        """测试 build 返回 DemoRetriever 对象"""
        retriever = self._build()
        self.assertIsInstance(retriever, DemoRetriever)

    def test_demos_list_length(self):
        """测试 demos 列表长度 = N_train"""
        retriever = self._build()
        self.assertEqual(len(retriever.demos), self.N_train)

    def test_vector_shapes(self):
        """测试语义/SVD 向量矩阵形状"""
        retriever = self._build()
        self.assertEqual(retriever.get_semantic_vecs().shape, (self.N_train, 768))
        self.assertEqual(retriever.get_svd_coords().shape, (self.N_train, self.k_svd))
        self.assertEqual(len(retriever.get_quality_scores()), self.N_train)

    def test_demo_quality_scores_range(self):
        """测试 quality_scores 在合理范围"""
        retriever = self._build()
        scores = retriever.get_quality_scores()
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))

    def test_without_engine_trace_is_none(self):
        """无引擎时 demo 不含 CantorTrace"""
        retriever = self._build()
        for demo in retriever.demos:
            self.assertIsNone(demo.trace)

    def test_with_engine_trace_populated(self):
        """有引擎时 demo 写入标准 4 阶段 CantorTrace"""
        retriever = self._build(engine=FakeCantorEngine())
        for demo in retriever.demos:
            self.assertIsNotNone(demo.trace)
            self.assertGreater(demo.trace.decision_rationale, "")
            self.assertEqual(demo.trace.sub_tasks[0][0], "VisionIQ Analyst")
            self.assertIn("VisionIQ Analyst", demo.trace.expert_answers)
            self.assertEqual(demo.trace.final_answer, "A")
            self.assertTrue(demo.metadata.get("cantor_real", False))

    def test_engine_failure_falls_back(self):
        """引擎失败时降级为空 trace 的 demo"""
        retriever = self._build(engine=FailingCantorEngine())
        for demo in retriever.demos:
            self.assertIsNone(demo.trace)
            self.assertFalse(demo.metadata.get("cantor_real", True))

    def test_demo_serialization_contains_trace(self):
        """to_dict 序列化包含标准 trace"""
        retriever = self._build(engine=FakeCantorEngine())
        data = retriever.demos[0].to_dict()
        self.assertIn("trace", data)
        self.assertIn("decision_rationale", data["trace"])
        self.assertIn("sub_tasks", data["trace"])
        self.assertIn("expert_answers", data["trace"])
        self.assertIn("final_answer", data["trace"])


if __name__ == "__main__":
    unittest.main()
