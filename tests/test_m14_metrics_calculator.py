"""
test_m14_metrics_calculator.py

测试 M14 (M14MetricsCalculator, 最简版):
- compute_all 只返回 Acc 一个指标
- Acc 统一使用 LLM judge 语义判定 (所有题型都调 judge, 多选也走 judge)
- judge 用桩对象替换, 测试不产生任何网络调用
- format_report 只渲染实际存在的指标列
"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.data_structures import Question
from src.evaluation.m14_metrics_calculator import (
    M14MetricsCalculator,
    compute_metrics,
)


def make_mc_questions(answers):
    return [
        Question(
            qid=f"mc_{i}",
            image_path=None,
            question_text=f"多选题目 {i}",
            choices=["A", "B", "C", "D"],
            answer=answers[i],
            question_type="multi_choice",
        )
        for i in range(len(answers))
    ]


def make_ff_questions(answers):
    return [
        Question(
            qid=f"ff_{i}",
            image_path=None,
            question_text=f"自由回答 {i}",
            choices=[],
            answer=answers[i],
            question_type="free_form",
        )
        for i in range(len(answers))
    ]


# ----------------------------------------------------------------------
# LLM judge 桩 (无网络)
# ----------------------------------------------------------------------

class _JudgeMessage:
    def __init__(self, content: str):
        self.content = content


class _JudgeChoice:
    def __init__(self, content: str):
        self.message = _JudgeMessage(content)


class _JudgeResponse:
    def __init__(self, content: str):
        self.choices = [_JudgeChoice(content)]


class _JudgeCompletions:
    def __init__(self, contents):
        # contents: 依次返回的判定结果, 循环取用
        self.contents = list(contents)
        self.calls = 0

    def create(self, **kwargs):
        content = self.contents[self.calls % len(self.contents)]
        self.calls += 1
        return _JudgeResponse(content)


class _JudgeChat:
    def __init__(self, contents):
        self.completions = _JudgeCompletions(contents)


class _JudgeClient:
    def __init__(self, contents):
        self.chat = _JudgeChat(contents)


def make_calculator(judge_contents=None):
    """构造计算器并把 judge client 替换为桩 (无网络)。"""
    calc = M14MetricsCalculator(judge_api_config={"api_key": "", "model": "stub"})
    calc._judge_client = _JudgeClient(judge_contents or ["YES"])
    return calc


# ----------------------------------------------------------------------
# 测试
# ----------------------------------------------------------------------

class TestComputeAllMinimal(unittest.TestCase):
    def test_compute_all_returns_only_acc(self):
        calc = make_calculator(["YES"])
        questions = make_mc_questions(["A", "B"])
        result = calc.compute_all(["A", "B"], ["A", "B"], questions)
        self.assertEqual(set(result.keys()), {"Acc"})

    def test_empty_inputs(self):
        calc = make_calculator()
        result = calc.compute_all([], [], [])
        self.assertEqual(result, {"Acc": 0.0})

    def test_mismatched_lengths_do_not_crash(self):
        calc = make_calculator(["YES"])
        questions = make_mc_questions(["A", "B", "C"])
        result = calc.compute_all(
            predictions=["A", "B"],
            ground_truths=["A", "B", "C"],
            questions=questions,
        )
        self.assertIn("Acc", result)


class TestAccUniformJudge(unittest.TestCase):
    def test_judge_yes_counts_correct_for_multi_choice(self):
        """统一口径: 多选也走 judge, judge 判 YES 即对。"""
        calc = make_calculator(["YES", "YES", "NO"])
        questions = make_mc_questions(["A", "B", "C"])
        acc = calc.compute_acc(["A", "B", "X"], [q.answer for q in questions], questions)
        self.assertAlmostEqual(acc, 2 / 3, delta=1e-6)
        # judge 被调用 3 次 (每道多选都调)
        self.assertEqual(calc._judge_client.chat.completions.calls, 3)

    def test_judge_no_counts_wrong(self):
        calc = make_calculator(["YES", "NO"])
        questions = make_ff_questions(["3", "42"])
        acc = calc.compute_acc(["三", "100"], ["3", "42"], questions)
        self.assertAlmostEqual(acc, 0.5, delta=1e-6)

    def test_judge_called_for_every_question(self):
        """统一口径: 多选+free_form 混合时, judge 调用次数 = 总题数。"""
        calc = make_calculator(["YES"])
        questions = make_mc_questions(["A", "B"]) + make_ff_questions(["7", "x"])
        preds = ["A", "B", "seven", "x"]
        gts = [q.answer for q in questions]
        acc = calc.compute_acc(preds, gts, questions)
        self.assertAlmostEqual(acc, 1.0, delta=1e-6)
        self.assertEqual(calc._judge_client.chat.completions.calls, len(questions))

    def test_empty_prediction_is_wrong_without_judge_call(self):
        calc = make_calculator(["YES"])
        questions = make_mc_questions(["A", "A"])
        acc = calc.compute_acc(["", "A"], ["A", "A"], questions)
        self.assertAlmostEqual(acc, 0.5, delta=1e-6)
        # 空预测直接判错, 不浪费 judge 调用
        self.assertEqual(calc._judge_client.chat.completions.calls, 1)


class TestJudgeFailureHandling(unittest.TestCase):
    def test_judge_api_failure_is_conservative_false(self):
        class BrokenClient:
            class _BrokenCompletions:
                @staticmethod
                def create(**kwargs):
                    raise RuntimeError("network down")

            chat = type("_c", (), {"completions": _BrokenCompletions()})()

        calc = make_calculator()
        calc._judge_client = BrokenClient()
        questions = make_ff_questions(["3"])
        acc = calc.compute_acc(["三"], ["3"], questions)
        self.assertEqual(acc, 0.0)


class TestReportAndConvenience(unittest.TestCase):
    def test_format_report_only_shows_acc(self):
        calc = make_calculator(["YES", "NO", "YES", "NO"])
        questions = make_mc_questions(["A", "B"])
        m1 = calc.compute_all(["A", "B"], ["A", "B"], questions)
        m2 = calc.compute_all(["A", "X"], ["A", "B"], questions)
        report = calc.format_report({"B0": m1, "B5": m2})
        self.assertIn("Acc", report)
        self.assertNotIn("Cost", report)
        self.assertNotIn("Stability", report)

    def test_convenience_compute_metrics(self):
        """便捷函数内部会实例化真实 OpenAI client, 用 mock 替换为桩避免网络。"""
        questions = make_mc_questions(["A", "B", "C"])

        fake_client = _JudgeClient(["YES", "YES", "YES"])
        with mock.patch(
            "src.evaluation.m14_metrics_calculator.OpenAI",
            return_value=fake_client,
        ):
            metrics = compute_metrics(
                predictions=["A", "B", "C"],
                ground_truths=["A", "B", "C"],
                questions=questions,
                judge_api_config={"api_key": "", "model": "stub"},
            )
        self.assertEqual(metrics, {"Acc": 1.0})
        # OpenAI 被 mock 掉, 每次调用都走桩
        self.assertEqual(fake_client.chat.completions.calls, len(questions))

    def test_legacy_metric_helpers_still_present(self):
        """最简版不再输出, 但计算实现保留供后续扩展。"""
        calc = make_calculator()
        self.assertTrue(callable(calc.compute_format_fail))
        self.assertTrue(callable(calc.compute_cost))
        self.assertTrue(callable(calc.compute_stability))
        self.assertTrue(callable(calc.compute_utility))


if __name__ == "__main__":
    unittest.main()
