"""
test_cantor_engine.py

测试共享 CantorEngine (严格 4 阶段传统 Cantor):
- 返回标准 CantorTrace
- 决策 JSON 解析与兜底
- Summary 纯代码汇总
- 元数据累计
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.data_structures import Question, CantorTrace

try:
    from src.online.cantor_engine import CantorEngine, TASK_TO_EXPERT
    ENGINE_AVAILABLE = True
except ImportError:
    ENGINE_AVAILABLE = False


class FakeVLMClient:
    """模拟 VLM 客户端。"""

    def __init__(self):
        self.calls = 0

    def call_with_image(self, model_name, system_prompt, user_prompt, image_path, max_tokens=None):
        self.calls += 1
        if "JSON" in system_prompt:
            answer = (
                '{"decision": "Rationale: need OCR and counting", '
                '"sub-tasks": ['
                '"TextIntel Extractor: read values", '
                '"ObjectQuant Locator: count objects"]}'
            )
        else:
            answer = "B"
        return {
            "answer": answer,
            "tokens_used": 15,
            "cost": 0.002,
            "latency": 0.05,
        }


class FailingFinalVLMClient(FakeVLMClient):
    """模拟: 阶段4 最终合成调用失败 (决策/专家正常)。"""

    def call_with_image(self, model_name, system_prompt, user_prompt, image_path, max_tokens=None):
        self.calls += 1
        # 决策 1 次 + 专家 2 次后, 第 4 次(合成)抛错
        if self.calls >= 4:
            raise RuntimeError("mock final synthesis failure")
        return super().call_with_image(
            model_name, system_prompt, user_prompt, image_path, max_tokens=max_tokens
        )


class ScriptedFinalVLMClient(FakeVLMClient):
    """合成阶段按脚本返回 (answer, finish_reason), 决策/专家仍用默认输出。"""

    def __init__(self, finals):
        super().__init__()
        self.finals = list(finals)

    def call_with_image(self, model_name, system_prompt, user_prompt, image_path, max_tokens=None):
        if "JSON" in system_prompt:
            return super().call_with_image(
                model_name, system_prompt, user_prompt, image_path, max_tokens=max_tokens
            )
        if "Final Answer" in system_prompt:
            self.calls += 1
            answer, finish_reason = self.finals.pop(0)
            return {
                "answer": answer,
                "tokens_used": 10,
                "cost": 0.001,
                "latency": 0.01,
                "finish_reason": finish_reason,
            }
        return super().call_with_image(
            model_name, system_prompt, user_prompt, image_path, max_tokens=max_tokens
        )


@unittest.skipIf(not ENGINE_AVAILABLE, "CantorEngine 模块不可用")
class TestCantorEngine(unittest.TestCase):
    """测试共享 Cantor 引擎"""

    def setUp(self):
        self.question = Question(
            qid="engine_q",
            image_path=None,
            question_text="统计图中 A/B 的数量并作答。",
            choices=["A. 1", "B. 2", "C. 3", "D. 4"],
            answer="B",
            question_type="multi_choice",
            task_type="图表分析",
        )
        self.fake_client = FakeVLMClient()
        self.engine = CantorEngine(vlm_client=self.fake_client)

    def test_run_returns_cantor_trace(self):
        """测试 run 返回标准 CantorTrace"""
        trace = self.engine.run(
            question=self.question,
            selected_backbone="InternVL3-8B",
            selected_demos=[],
        )
        self.assertIsInstance(trace, CantorTrace)
        self.assertEqual(trace.qid, "engine_q")
        self.assertEqual(trace.backbone, "InternVL3-8B")
        self.assertIn("Rationale", trace.decision_rationale)
        self.assertEqual(len(trace.sub_tasks), 2)
        self.assertEqual(set(trace.expert_answers.keys()), {"TextIntel Extractor", "ObjectQuant Locator"})
        self.assertIn("TextIntel Extractor", trace.supplementary_information)
        self.assertEqual(trace.final_answer, "B")

    def test_stage_call_count_and_meta(self):
        """测试 4 阶段调用次数与元数据累计"""
        trace = self.engine.run(
            question=self.question,
            selected_backbone="InternVL3-8B",
            selected_demos=[],
        )
        # 1 决策 + 2 专家 + 1 合成
        self.assertEqual(self.fake_client.calls, 4)
        self.assertEqual(trace.total_tokens, 4 * 15)
        self.assertAlmostEqual(trace.total_cost, 4 * 0.002, places=6)
        self.assertGreater(trace.total_latency, 0.0)

    def test_parse_decision_fallback(self):
        """测试非 JSON 输出退化为正则提取"""
        image_summary, principle_analysis, rationale, sub_tasks = (
            CantorEngine._parse_decision(
                "Some text\nChartSense Expert: read the trend\n"
                "TextIntel Extractor: read labels"
            )
        )
        self.assertEqual(image_summary, "")
        self.assertEqual(principle_analysis, "")
        self.assertIn("Some text", rationale)
        self.assertEqual(sub_tasks[0][0], "ChartSense Expert")
        self.assertEqual(sub_tasks[0][1], "read the trend")

    def test_fallback_subtasks_uses_task_type(self):
        """测试兜底子任务按 task_type 选专家"""
        q = Question(
            qid="fallback_q",
            image_path=None,
            question_text="test",
            choices=[],
            answer="x",
            question_type="free_form",
            task_type="OCR提取",
        )
        sub_tasks = CantorEngine._fallback_subtasks(q)
        self.assertEqual(sub_tasks, [("TextIntel Extractor", "Analyze the image and answer: test")])

    def test_build_summary_is_code_only(self):
        """测试 Summary 纯代码拼接"""
        summary = CantorEngine._build_summary(
            rationale="Rationale: x",
            sub_tasks=[("VisionIQ Analyst", "task1")],
            expert_answers={"VisionIQ Analyst": "answer1"},
        )
        self.assertIn("Rationale: x", summary)
        self.assertIn("task1", summary)
        self.assertIn("answer1", summary)

    def test_final_synthesis_failure_does_not_crash(self):
        """阶段4 连续失败时应从专家答案兜底, 而不是输出空答案。"""
        engine = CantorEngine(vlm_client=FailingFinalVLMClient())
        trace = engine.run(
            question=self.question,
            selected_backbone="InternVL3-8B",
            selected_demos=[],
        )
        self.assertIsInstance(trace, CantorTrace)
        self.assertEqual(trace.final_answer, "B")  # 专家共识兜底
        self.assertEqual(trace.synthesis_answer_source, "expert_consensus")
        self.assertEqual(trace.stage_errors["synthesis"], 3)
        self.assertGreater(trace.total_tokens, 0)  # 前 3 阶段 token 仍累计

    def test_empty_synthesis_is_retried_not_accepted(self):
        """空答案/截断不能因 len<=60 被当成合规输出, 必须重试。"""
        client = ScriptedFinalVLMClient([
            ("", "length"),
            ("Final Answer: B", "stop"),
        ])
        engine = CantorEngine(vlm_client=client)
        trace = engine.run(
            question=self.question,
            selected_backbone="InternVL3-8B",
            selected_demos=[],
        )
        self.assertEqual(trace.final_answer, "Final Answer: B")
        self.assertEqual(trace.synthesis_finish_reasons, ["length", "stop"])
        self.assertEqual(trace.synthesis_empty_retries, 1)
        self.assertEqual(trace.synthesis_answer_source, "synthesis")

    def test_all_empty_synthesis_falls_back_to_expert_consensus(self):
        """三次合成都为空时用专家答案兜底, 绝不返回空串。"""
        client = ScriptedFinalVLMClient([
            ("", "length"),
            ("", "length"),
            ("", "length"),
        ])
        engine = CantorEngine(vlm_client=client)
        trace = engine.run(
            question=self.question,
            selected_backbone="InternVL3-8B",
            selected_demos=[],
        )
        self.assertEqual(trace.final_answer, "B")
        self.assertEqual(trace.synthesis_answer_source, "expert_consensus")
        self.assertEqual(trace.synthesis_empty_retries, 3)
        self.assertEqual(len(trace.synthesis_finish_reasons), 3)


if __name__ == "__main__":
    unittest.main()
