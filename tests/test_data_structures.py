"""
test_data_structures.py

测试核心数据结构:
- CantorTrace / Demonstration 序列化往返
- 旧版 6 字段 Demo JSON 迁移为标准 CantorTrace
"""
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.data_structures import Question, Demonstration, CantorTrace


def make_question(qid: str = "mock_q_0") -> Question:
    return Question(
        qid=qid,
        image_path=None,
        question_text="Which bar is taller?",
        choices=["A", "B", "C", "D"],
        answer="B",
        question_type="multi_choice",
        task_type="图表分析",
    )


class TestDemonstrationSerialization(unittest.TestCase):
    """测试 Demo 序列化往返。"""

    def test_trace_round_trip(self):
        q = make_question()
        trace = CantorTrace(
            qid=q.qid,
            backbone="InternVL3-8B",
            num_demos=2,
            decision_rationale="Rationale: compare two bars.",
            sub_tasks=[("ChartSense Expert", "Extract bar heights.")],
            expert_answers={"ChartSense Expert": "A=3, B=5"},
            supplementary_information="Rationale: ...",
            final_answer="B",
            total_tokens=100,
            total_cost=0.002,
            total_latency=1.5,
        )
        demo = Demonstration(
            drid="demo_0",
            question=q,
            trace=trace,
            quality_score=1.0,
            correctness=True,
        )

        restored = Demonstration.from_dict(demo.to_dict())
        self.assertIsNotNone(restored.trace)
        self.assertEqual(restored.trace.decision_rationale, trace.decision_rationale)
        self.assertEqual(restored.trace.sub_tasks, trace.sub_tasks)
        self.assertEqual(restored.trace.expert_answers, trace.expert_answers)
        self.assertEqual(restored.trace.final_answer, "B")
        self.assertEqual(restored.trace.total_tokens, 100)

    def test_legacy_six_field_json_migration(self):
        q = make_question(qid="demo_old_0")
        legacy = {
            "drid": "demo_old_0",
            "question": q.to_dict(),
            "image_summary": "A chart with two bars.",
            "principle_analysis": "Compare the bar heights.",
            "module_selection": "ChartSense Expert is required.",
            "assigned_expert_tasks": (
                "ChartSense Expert: Extract bar values.\n"
                "TextIntel Extractor: Read axis labels."
            ),
            "expert_answers": {"ChartSense Expert": "A=3, B=5"},
            "final_answer": "B",
            "quality_score": 0.5,
            "correctness": True,
        }

        demo = Demonstration.from_dict(legacy)
        self.assertIsNotNone(demo.trace)
        self.assertEqual(demo.trace.final_answer, "B")
        self.assertEqual(demo.trace.expert_answers["ChartSense Expert"], "A=3, B=5")
        self.assertEqual(demo.trace.sub_tasks[0][0], "ChartSense Expert")
        self.assertEqual(demo.trace.sub_tasks[0][1], "Extract bar values.")
        # 旧字段迁移: image_summary/principle_analysis/module_selection 映射到标准字段
        self.assertEqual(demo.trace.image_summary, "A chart with two bars.")
        self.assertEqual(demo.trace.principle_analysis, "Compare the bar heights.")
        self.assertEqual(demo.trace.decision_rationale, "ChartSense Expert is required.")
        self.assertEqual(demo.quality_score, 0.5)
        self.assertTrue(demo.correctness)


if __name__ == "__main__":
    unittest.main()
