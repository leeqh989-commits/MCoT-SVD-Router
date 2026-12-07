"""
test_m12_cantor_adapter.py

测试 M12 (CantorAdapter):
- run_cantor 返回 final_answer 和标准 4 阶段 cantor_trace
- 适配器委托共享 CantorEngine (trace 含阶段1 富化字段 image_summary/principle_analysis)
- 检索到的 demo 会作为 few-shot 注入决策/合成 prompt
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.data_structures import Question
from tests.test_helpers import create_mock_demo_repository

try:
    from src.online.m12_cantor_adapter import M12CantorAdapter, run_cantor
    M12_AVAILABLE = True
except ImportError:
    M12_AVAILABLE = False


class FakeVLMClient:
    """模拟 VLM 客户端: 决策阶段返回 JSON, 其余阶段返回固定答案。"""

    def __init__(self):
        self.calls = []

    def call_with_image(self, model_name, system_prompt, user_prompt, image_path, max_tokens=None):
        self.calls.append(
            {
                "model_name": model_name,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "image_path": image_path,
            }
        )
        if "JSON" in system_prompt:
            answer = (
                '{"decision": "Rationale: use text and chart experts", '
                '"sub-tasks": ['
                '"TextIntel Extractor: read labels", '
                '"ChartSense Expert: read trend"]}'
            )
        else:
            answer = "A"
        return {
            "answer": answer,
            "tokens_used": 10,
            "cost": 0.001,
            "latency": 0.01,
        }

    def call_with_multimodal_parts(self, model_name, system_prompt, parts, max_tokens=None):
        texts = [p.get("text", "") for p in parts if p.get("type") == "text"]
        images = [p.get("path", "") for p in parts if p.get("type") == "image"]
        result = self.call_with_image(
            model_name=model_name,
            system_prompt=system_prompt,
            user_prompt="\n".join(texts),
            image_path=images[-1] if images else None,
            max_tokens=max_tokens,
        )
        self.calls[-1]["parts"] = parts
        return result

    def decision_call(self):
        return next(c for c in self.calls if "JSON" in c["system_prompt"])

    def final_call(self):
        return self.calls[-1]


@unittest.skipIf(not M12_AVAILABLE, "M12 CantorAdapter 模块不可用")
class TestCantorAdapter(unittest.TestCase):
    """测试 Cantor 适配器"""

    def setUp(self):
        """创建测试数据"""
        self.question = Question(
            qid="test_cantor_q",
            image_path=None,
            question_text="请分析图中的科学现象并选择正确答案。",
            choices=["A. 选项一", "B. 选项二", "C. 选项三", "D. 选项四"],
            answer="A",
            question_type="multi_choice",
            task_type="科学推理",
            difficulty=0.6,
        )
        self.demo_repo = create_mock_demo_repository(n=10)
        self.selected_demos = self.demo_repo.demos[:3]
        self.selected_backbone = "Qwen2.5-VL-7B"

    def _adapter(self):
        return M12CantorAdapter(vlm_client=FakeVLMClient())

    def test_run_returns_final_answer_and_trace(self):
        """测试 run 返回 final_answer 和 cantor_trace"""
        adapter = self._adapter()
        final_answer, trace = adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
        )
        self.assertIsInstance(final_answer, str)
        self.assertEqual(final_answer, "A")
        self.assertIsInstance(trace, dict)

    def test_trace_has_canonical_4_stage_fields(self):
        """测试 trace 为标准 4 阶段字段 (含阶段1 富化字段)"""
        adapter = self._adapter()
        _, trace = adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
        )
        for field in [
            "decision_rationale",
            "sub_tasks",
            "expert_answers",
            "supplementary_information",
            "final_answer",
        ]:
            self.assertIn(field, trace)
        # 共享引擎的 CantorTrace 含阶段1 富化字段 (空字符串为默认值)
        self.assertIn("image_summary", trace)
        self.assertIn("principle_analysis", trace)
        # 旧版顶层字段不应出现在标准 trace 中
        self.assertNotIn("module_selection", trace)
        self.assertNotIn("assigned_expert_tasks", trace)

    def test_trace_metadata(self):
        """测试 trace 包含元数据字段"""
        adapter = self._adapter()
        _, trace = adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
        )
        self.assertEqual(trace["qid"], self.question.qid)
        self.assertEqual(trace["backbone"], self.selected_backbone)
        self.assertEqual(trace["num_demos"], len(self.selected_demos))
        self.assertIn("total_tokens", trace)
        self.assertIn("total_cost", trace)
        self.assertIn("total_latency", trace)

    def test_decision_prompt_injects_demo_trace(self):
        """测试决策阶段注入 demo 的决策轨迹"""
        adapter = self._adapter()
        adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
        )
        decision_call = adapter.engine.vlm_client.decision_call()
        self.assertIn("[模拟] Demo 0 决策理由", decision_call["user_prompt"])
        self.assertIn("[模拟] Demo 0 子任务", decision_call["user_prompt"])

    def test_decision_prompt_uses_three_demo_slots(self):
        adapter = self._adapter()
        _, trace = adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
        )
        self.assertEqual(trace["decision_demo_count"], 3)
        self.assertEqual(trace["expert_demo_hits"], 0)
        self.assertEqual(trace["synthesis_demo_count"], 0)

    def test_decision_payload_has_no_answer_leakage(self):
        demo = self.selected_demos[0]
        demo.question.answer = "SECRET_GOLD_123"
        demo.trace.expert_answers = {"专家A": "SECRET_EXPERT_456"}
        demo.trace.supplementary_information = "SECRET_REASONING_789"
        demo.trace.final_answer = "SECRET_FINAL_ABC"
        adapter = self._adapter()
        adapter.run(self.question, self.selected_backbone, self.selected_demos)
        payload = adapter.engine.vlm_client.decision_call()["user_prompt"]
        for secret in ["SECRET_GOLD_123", "SECRET_EXPERT_456", "SECRET_REASONING_789", "SECRET_FINAL_ABC"]:
            self.assertNotIn(secret, payload)

    def test_multimodal_pairing_preserves_demo_order(self):
        adapter = self._adapter()
        adapter.run(self.question, self.selected_backbone, self.selected_demos)
        parts = adapter.engine.vlm_client.decision_call()["parts"]
        text = "\n".join(p.get("text", "") for p in parts if p.get("type") == "text")
        positions = [text.index(d.question.qid) for d in self.selected_demos]
        self.assertEqual(positions, sorted(positions))

    def test_final_synthesis_does_not_inject_demo(self):
        """v2 main version injects demos only into Decision Generation."""
        adapter = self._adapter()
        adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
        )
        final_call = adapter.engine.vlm_client.final_call()
        self.assertNotIn("Demo 0 决策理由", final_call["user_prompt"])

    def test_expert_answers_is_dict(self):
        """测试 expert_answers 是字典"""
        adapter = self._adapter()
        _, trace = adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
        )
        self.assertIsInstance(trace["expert_answers"], dict)
        self.assertGreater(len(trace["expert_answers"]), 0)

    def test_zero_demos(self):
        """测试 0 个 demo 的情况"""
        adapter = self._adapter()
        _, trace = adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=[],
        )
        self.assertEqual(trace["num_demos"], 0)

    def test_expert_prior(self):
        """测试带 expert_prior 的 run"""
        adapter = self._adapter()
        expert_prior = {"expert_type": "VisionIQ Analyst", "confidence": 0.85}
        _, trace = adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
            expert_prior=expert_prior,
        )
        self.assertEqual(trace["expert_prior"], expert_prior)
        decision_call = adapter.engine.vlm_client.decision_call()
        self.assertIn("VisionIQ Analyst", decision_call["user_prompt"])

    def test_convenience_function_run_cantor(self):
        """测试便捷函数 run_cantor"""
        final_answer, trace = run_cantor(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
            vlm_client=FakeVLMClient(),
        )
        self.assertEqual(final_answer, "A")
        self.assertIn("decision_rationale", trace)
        self.assertIn("final_answer", trace)

    def test_stage_call_count(self):
        """测试 1 次决策 + N 个专家 + 1 次合成"""
        adapter = self._adapter()
        adapter.run(
            question=self.question,
            selected_backbone=self.selected_backbone,
            selected_demos=self.selected_demos,
        )
        fake = adapter.engine.vlm_client
        self.assertEqual(len(fake.calls), 4)  # 1 decision + 2 experts + 1 final


if __name__ == "__main__":
    unittest.main()
