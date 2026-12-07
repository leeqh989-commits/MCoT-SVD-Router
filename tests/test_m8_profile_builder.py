"""
test_m8_profile_builder.py

测试 M8 (ProfileBuilder):
- build_profile 返回合法 Dict
- profile 包含所有必需字段
- confidences 长度为 3
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tests.test_helpers import create_mock_questions

# 尝试导入 M8 模块（可能尚未创建）
try:
    from src.online.profile_builder import ProfileBuilder
    M8_AVAILABLE = True
except ImportError:
    M8_AVAILABLE = False


@unittest.skipIf(not M8_AVAILABLE, "M8 ProfileBuilder 模块尚未创建")
class TestProfileBuilder(unittest.TestCase):
    """测试 Profile 构建器"""

    def setUp(self):
        """创建测试数据"""
        self.questions = create_mock_questions(n=10)
        self.question = self.questions[0]
        self.probe_models = ["ProbeModel_A", "ProbeModel_B", "ProbeModel_C"]
        self.builder = ProfileBuilder(probe_models=self.probe_models)

    def test_build_profile_returns_dict(self):
        """测试 build_profile 返回合法 Dict"""
        profile = self.builder.build_profile(self.question)
        self.assertIsInstance(profile, dict)

    def test_profile_required_fields(self):
        """测试 profile 包含所有必需字段"""
        profile = self.builder.build_profile(self.question)

        required_fields = [
            "confidences",
            "answers",
            "agreement",
            "entropy",
            "format_stable",
            "visual_ground",
        ]
        for field in required_fields:
            self.assertIn(field, profile, f"缺少必需字段: {field}")

    def test_confidences_length(self):
        """测试 confidences 长度为 3"""
        profile = self.builder.build_profile(self.question)
        self.assertEqual(len(profile["confidences"]), 3)

    def test_confidences_range(self):
        """测试 confidences 在 [0, 1] 范围"""
        profile = self.builder.build_profile(self.question)
        for conf in profile["confidences"]:
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)

    def test_answers_length(self):
        """测试 answers 长度为 3"""
        profile = self.builder.build_profile(self.question)
        self.assertEqual(len(profile["answers"]), 3)

    def test_agreement_range(self):
        """测试 agreement 在 [0, 1] 范围"""
        profile = self.builder.build_profile(self.question)
        self.assertGreaterEqual(profile["agreement"], 0.0)
        self.assertLessEqual(profile["agreement"], 1.0)

    def test_entropy_non_negative(self):
        """测试 entropy 非负"""
        profile = self.builder.build_profile(self.question)
        self.assertGreaterEqual(profile["entropy"], 0.0)

    def test_format_stable_is_bool(self):
        """测试 format_stable 是布尔类型"""
        profile = self.builder.build_profile(self.question)
        self.assertIsInstance(profile["format_stable"], bool)

    def test_visual_ground_range(self):
        """测试 visual_ground 在 [0, 1] 范围"""
        profile = self.builder.build_profile(self.question)
        self.assertGreaterEqual(profile["visual_ground"], 0.0)
        self.assertLessEqual(profile["visual_ground"], 1.0)

    def test_build_profile_multiple_questions(self):
        """测试多个题目分别构建 profile"""
        profiles = []
        for q in self.questions:
            profile = self.builder.build_profile(q)
            profiles.append(profile)
            self.assertIsInstance(profile, dict)
        self.assertEqual(len(profiles), len(self.questions))

    def test_free_form_question_profile(self):
        """测试 free_form 题目的 profile"""
        from src.common.data_structures import Question
        free_q = Question(
            qid="free_test",
            image_path=None,
            question_text="请解释质能方程 E=mc^2 的意义",
            choices=[],
            answer="能量等于质量乘以光速的平方",
            question_type="free_form",
            task_type="科学推理",
        )
        profile = self.builder.build_profile(free_q)
        self.assertIsInstance(profile, dict)
        self.assertIn("confidences", profile)


if __name__ == "__main__":
    unittest.main()
