"""
test_m5_model_evaluator.py

测试 M5 (ModelEvaluator):
- evaluate 返回多矩阵 (S_ans, S_expert, S_fmt, S_cost, S_combined)
- S_combined 形状 (L, K)
- anchor_profiles 长度 = K
- zero_shot 和 light_cantor 模式
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tests.test_helpers import create_mock_questions

# 尝试导入 M5 模块（可能尚未创建）
try:
    from src.offline.model_evaluator import ModelEvaluator
    M5_AVAILABLE = True
except ImportError:
    M5_AVAILABLE = False


@unittest.skipIf(not M5_AVAILABLE, "M5 ModelEvaluator 模块尚未创建")
class TestModelEvaluatorBasic(unittest.TestCase):
    """测试模型评测器基本功能"""

    def setUp(self):
        """创建测试数据"""
        self.anchor_questions = create_mock_questions(n=20)
        self.model_list = ["Model_A", "Model_B", "Model_C"]
        self.evaluator = ModelEvaluator(model_list=self.model_list)

    def test_evaluate_returns_all_matrices(self):
        """测试 evaluate 返回多矩阵"""
        L = len(self.model_list)
        K = len(self.anchor_questions)

        result = self.evaluator.evaluate(self.anchor_questions)

        self.assertIn("S_ans", result)
        self.assertIn("S_expert", result)
        self.assertIn("S_fmt", result)
        self.assertIn("S_cost", result)
        self.assertIn("S_combined", result)

    def test_S_combined_shape(self):
        """测试 S_combined 形状 (L, K)"""
        L = len(self.model_list)
        K = len(self.anchor_questions)

        result = self.evaluator.evaluate(self.anchor_questions)
        self.assertEqual(result["S_combined"].shape, (L, K))

    def test_all_score_matrices_shape(self):
        """测试所有评分矩阵形状一致"""
        L = len(self.model_list)
        K = len(self.anchor_questions)

        result = self.evaluator.evaluate(self.anchor_questions)
        for key in ["S_ans", "S_expert", "S_fmt", "S_cost", "S_combined"]:
            self.assertEqual(result[key].shape, (L, K),
                             msg=f"{key} 形状应=(L, K)")

    def test_scores_in_valid_range(self):
        """测试评分在 [0, 1] 范围"""
        result = self.evaluator.evaluate(self.anchor_questions)
        S = result["S_combined"]
        self.assertTrue(np.all(S >= 0.0))
        self.assertTrue(np.all(S <= 1.0))


@unittest.skipIf(not M5_AVAILABLE, "M5 ModelEvaluator 模块尚未创建")
class TestAnchorProfiles(unittest.TestCase):
    """测试锚点 Profile 构建"""

    def setUp(self):
        self.anchor_questions = create_mock_questions(n=20)
        self.model_list = ["Model_A", "Model_B", "Model_C"]
        self.evaluator = ModelEvaluator(model_list=self.model_list)

    def test_anchor_profiles_length(self):
        """测试 anchor_profiles 长度 = K"""
        K = len(self.anchor_questions)
        result = self.evaluator.evaluate(self.anchor_questions)
        self.assertEqual(len(result["anchor_profiles"]), K)

    def test_profile_fields(self):
        """测试每个 profile 包含必要字段"""
        result = self.evaluator.evaluate(self.anchor_questions)
        for profile in result["anchor_profiles"]:
            self.assertIn("confidences", profile)
            self.assertIn("answers", profile)
            self.assertIn("agreement", profile)
            self.assertIn("entropy", profile)
            self.assertIn("format_stable", profile)
            self.assertIn("visual_ground", profile)

    def test_confidences_length(self):
        """测试 confidences 长度 = L"""
        L = len(self.model_list)
        result = self.evaluator.evaluate(self.anchor_questions)
        for profile in result["anchor_profiles"]:
            self.assertEqual(len(profile["confidences"]), L)


@unittest.skipIf(not M5_AVAILABLE, "M5 ModelEvaluator 模块尚未创建")
class TestEvaluationModes(unittest.TestCase):
    """测试不同评测模式"""

    def setUp(self):
        self.anchor_questions = create_mock_questions(n=10)
        self.model_list = ["Model_A", "Model_B"]

    def test_zero_shot_mode(self):
        """测试 zero_shot 模式"""
        evaluator = ModelEvaluator(model_list=self.model_list, mode="zero_shot")
        result = evaluator.evaluate(self.anchor_questions)
        self.assertIn("S_combined", result)
        L, K = len(self.model_list), len(self.anchor_questions)
        self.assertEqual(result["S_combined"].shape, (L, K))

    def test_light_cantor_mode(self):
        """测试 light_cantor 模式"""
        evaluator = ModelEvaluator(model_list=self.model_list, mode="light_cantor")
        result = evaluator.evaluate(self.anchor_questions)
        self.assertIn("S_combined", result)
        L, K = len(self.model_list), len(self.anchor_questions)
        self.assertEqual(result["S_combined"].shape, (L, K))


if __name__ == "__main__":
    unittest.main()
