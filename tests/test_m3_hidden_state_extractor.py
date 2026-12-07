"""
test_m3_hidden_state_extractor.py

测试 M3 (HiddenStateExtractor):
- extract 返回 (N, 4096) 矩阵
- L2 归一化
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tests.test_helpers import create_mock_questions

# 尝试导入 M3 模块
try:
    from src.offline.m3_hidden_state_extractor import HiddenStateExtractor
    M3_AVAILABLE = True
except ImportError:
    M3_AVAILABLE = False


@unittest.skipIf(not M3_AVAILABLE, "M3 HiddenStateExtractor 模块不可用")
class TestHiddenStateExtractor(unittest.TestCase):
    """测试 Hidden-State 提取器"""

    def setUp(self):
        """创建测试数据"""
        self.questions = create_mock_questions(n=10)
        self.extractor = HiddenStateExtractor()

    def test_extract_output_shape(self):
        """测试 extract 返回 (N, 4096) 矩阵"""
        hidden_states = self.extractor.extract(self.questions)
        N = len(self.questions)
        self.assertEqual(hidden_states.shape, (N, 4096))
        self.assertIsInstance(hidden_states, np.ndarray)

    def test_extract_single_question(self):
        """测试单题提取"""
        hidden = self.extractor.extract([self.questions[0]])
        self.assertEqual(hidden.shape, (1, 4096))

    def test_l2_normalization(self):
        """测试每行 L2 归一化（范数≈1.0）"""
        hidden_states = self.extractor.extract(self.questions)
        norms = np.linalg.norm(hidden_states, axis=1)
        for i, norm in enumerate(norms):
            self.assertAlmostEqual(norm, 1.0, delta=1e-4,
                                   msg=f"行 {i} L2 范数={norm:.6f}，期望≈1.0")

    def test_extract_deterministic(self):
        """测试模拟模式下提取结果可复现"""
        h1 = self.extractor.extract(self.questions)
        h2 = self.extractor.extract(self.questions)
        np.testing.assert_array_almost_equal(h1, h2, decimal=5)

    def test_extract_empty_list(self):
        """测试空列表输入"""
        hidden = self.extractor.extract([])
        self.assertEqual(hidden.shape, (0, 4096))

    def test_different_model_name(self):
        """测试覆盖 model_name 参数"""
        hidden = self.extractor.extract(self.questions, model_name="Qwen2.5-VL-72B")
        self.assertEqual(hidden.shape, (len(self.questions), 4096))


if __name__ == "__main__":
    unittest.main()
