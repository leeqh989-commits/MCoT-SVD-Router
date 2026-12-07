"""
test_m1_dataloader.py

测试 M1 (DataLoader):
- 数据集目录不存在时抛出 FileNotFoundError
- 用模拟数据创建 Question 对象
- to_dict / from_dict 序列化
"""
import unittest
import sys
import os

# 确保项目根目录在路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.common.data_structures import Question
from tests.test_helpers import create_mock_questions

# 尝试导入 M1 模块（可能尚未创建）
try:
    from src.offline.data_loader import DataLoader
    M1_AVAILABLE = True
except ImportError:
    M1_AVAILABLE = False


@unittest.skipIf(not M1_AVAILABLE, "M1 DataLoader 模块尚未创建")
class TestDataLoaderFileNotFound(unittest.TestCase):
    """测试数据集目录不存在时抛出 FileNotFoundError"""

    def setUp(self):
        self.loader = DataLoader()

    def test_missing_directory_raises_error(self):
        """测试不存在的目录抛出 FileNotFoundError"""
        fake_dir = os.path.join(os.path.dirname(__file__), "__nonexistent_dir__")
        with self.assertRaises(FileNotFoundError):
            self.loader.load(fake_dir)


class TestQuestionMockCreation(unittest.TestCase):
    """测试用模拟数据创建 Question 对象"""

    def setUp(self):
        self.questions = create_mock_questions(n=10)

    def test_question_count(self):
        """测试创建的题目数量正确"""
        self.assertEqual(len(self.questions), 10)

    def test_question_attributes(self):
        """测试 Question 对象包含所有必要属性"""
        q = self.questions[0]
        self.assertTrue(hasattr(q, "qid"))
        self.assertTrue(hasattr(q, "image_path"))
        self.assertTrue(hasattr(q, "question_text"))
        self.assertTrue(hasattr(q, "choices"))
        self.assertTrue(hasattr(q, "answer"))
        self.assertTrue(hasattr(q, "question_type"))
        self.assertTrue(hasattr(q, "task_type"))
        self.assertTrue(hasattr(q, "domain"))
        self.assertTrue(hasattr(q, "difficulty"))
        self.assertTrue(hasattr(q, "metadata"))

    def test_question_qid_format(self):
        """测试 qid 格式"""
        q = self.questions[5]
        self.assertIn("mock_q_", q.qid)

    def test_question_type(self):
        """测试 question_type 为 multi_choice"""
        for q in self.questions:
            self.assertEqual(q.question_type, "multi_choice")

    def test_difficulty_range(self):
        """测试难度在 0~1 范围内"""
        for q in self.questions:
            self.assertGreaterEqual(q.difficulty, 0.0)
            self.assertLessEqual(q.difficulty, 1.0)


class TestQuestionSerialization(unittest.TestCase):
    """测试 to_dict / from_dict 序列化"""

    def setUp(self):
        self.question = Question(
            qid="test_serial",
            image_path=None,
            question_text="序列化测试题目",
            choices=["A", "B", "C", "D"],
            answer="B",
            question_type="multi_choice",
            task_type="数学推导",
            domain="math",
            difficulty=0.6,
            metadata={"source": "test"},
        )

    def test_to_dict(self):
        """测试 to_dict 返回合法字典"""
        d = self.question.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d["qid"], "test_serial")
        self.assertEqual(d["question_text"], "序列化测试题目")
        self.assertEqual(d["answer"], "B")
        self.assertEqual(d["choices"], ["A", "B", "C", "D"])

    def test_from_dict(self):
        """测试 from_dict 重建 Question 对象"""
        d = self.question.to_dict()
        q2 = Question.from_dict(d)
        self.assertEqual(q2.qid, self.question.qid)
        self.assertEqual(q2.question_text, self.question.question_text)
        self.assertEqual(q2.answer, self.question.answer)
        self.assertEqual(q2.choices, self.question.choices)
        self.assertEqual(q2.question_type, self.question.question_type)
        self.assertEqual(q2.task_type, self.question.task_type)
        self.assertEqual(q2.domain, self.question.domain)
        self.assertAlmostEqual(q2.difficulty, self.question.difficulty)

    def test_roundtrip_consistency(self):
        """测试 to_dict → from_dict 往返一致性"""
        d = self.question.to_dict()
        q2 = Question.from_dict(d)
        self.assertEqual(self.question, q2)

    def test_from_dict_defaults(self):
        """测试 from_dict 对缺失字段使用默认值"""
        minimal_dict = {
            "qid": "minimal",
            "question_text": "minimal question",
            "answer": "C",
        }
        q = Question.from_dict(minimal_dict)
        self.assertEqual(q.choices, [])
        self.assertEqual(q.question_type, "multi_choice")
        self.assertEqual(q.task_type, "unknown")
        self.assertEqual(q.domain, "general")
        self.assertAlmostEqual(q.difficulty, 0.5)

    def test_empty_choices_for_free_form(self):
        """测试 free_form 类型题目 choices 为空"""
        q = Question(
            qid="free_form_q",
            image_path=None,
            question_text="解释牛顿第二定律",
            choices=[],
            answer="F = ma",
            question_type="free_form",
        )
        d = q.to_dict()
        q2 = Question.from_dict(d)
        self.assertEqual(q2.choices, [])
        self.assertEqual(q2.question_type, "free_form")


if __name__ == "__main__":
    unittest.main()
