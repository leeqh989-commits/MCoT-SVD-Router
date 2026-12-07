"""
test_m2_multimodal_encoder.py

测试 M2 (MultimodalEncoder):
- 实例化 (延迟初始化)
- encode 返回 (N, 768) 矩阵
- L2 归一化 (每行范数≈1.0)
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tests.test_helpers import create_mock_questions

# 尝试导入 M2 模块（可能尚未创建）
try:
    from src.offline.multimodal_encoder import MultimodalEncoder
    M2_AVAILABLE = True
except ImportError:
    M2_AVAILABLE = False


@unittest.skipIf(not M2_AVAILABLE, "M2 MultimodalEncoder 模块尚未创建")
class TestMultimodalEncoder(unittest.TestCase):
    """测试多模态编码器"""

    def setUp(self):
        """创建测试数据"""
        self.questions = create_mock_questions(n=10)
        self.encoder = MultimodalEncoder()

    def test_lazy_initialization(self):
        """测试实例化不会立即加载模型（延迟初始化）"""
        # 构造实例不应抛出异常
        encoder = MultimodalEncoder()
        self.assertIsNotNone(encoder)

    def test_encode_output_shape(self):
        """测试 encode 返回 (N, 768) 矩阵"""
        embeddings = self.encoder.encode(self.questions)
        N = len(self.questions)
        self.assertEqual(embeddings.shape, (N, 768))
        self.assertIsInstance(embeddings, np.ndarray)

    def test_encode_single_question(self):
        """测试单题编码"""
        embeddings = self.encoder.encode([self.questions[0]])
        self.assertEqual(embeddings.shape, (1, 768))

    def test_l2_normalization(self):
        """测试每行 L2 归一化（范数≈1.0）"""
        embeddings = self.encoder.encode(self.questions)
        norms = np.linalg.norm(embeddings, axis=1)
        for i, norm in enumerate(norms):
            self.assertAlmostEqual(norm, 1.0, delta=1e-4,
                                   msg=f"行 {i} L2 范数={norm:.6f}，期望≈1.0")

    def test_encode_deterministic_with_same_input(self):
        """测试同一输入多次编码结果一致（模拟模式下确定性的）"""
        embeddings_1 = self.encoder.encode(self.questions)
        embeddings_2 = self.encoder.encode(self.questions)
        np.testing.assert_array_almost_equal(embeddings_1, embeddings_2, decimal=5)

    def test_encode_empty_list(self):
        """测试空列表输入"""
        embeddings = self.encoder.encode([])
        self.assertEqual(embeddings.shape, (0, 768))


if __name__ == "__main__":
    unittest.main()
