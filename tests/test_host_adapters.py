"""Contract tests for the three prompt-based Host adapters."""
from pathlib import Path

import pytest

from src.common.data_structures import CantorTrace, Demonstration, Question
from src.online.host_adapters import PromptHostAdapter, eligible_demo


class FakeClient:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def call_with_multimodal_parts(self, model_name, system_prompt, parts, max_tokens=None):
        self.calls.append((model_name, system_prompt, parts, max_tokens))
        return {"answer": self.answers.pop(0), "tokens_used": 10,
                "cost": 0.2, "latency": 0.1}


class BudgetAwareFakeClient(FakeClient):
    def __init__(self, answers, model_info):
        super().__init__(answers)
        self._model_info = model_info


@pytest.fixture
def sample():
    image = Path(__file__).resolve().parents[1] / "figure.png"
    assert image.is_file()
    q = Question("test_q", str(image), "What is shown?", ["cat", "dog"],
                 "SECRET_TEST_GT", "multi_choice")
    dq = Question("construction_q", str(image), "Which animal?", ["cat", "dog"],
                  "A", "multi_choice", metadata={"solution": "The image depicts a cat."})
    demo = Demonstration("demo_1", dq,
                         trace=CantorTrace(qid=dq.qid, principle_analysis="cat"),
                         correctness=True)
    return q, demo


def test_direct_qa_does_not_send_test_answer(sample):
    question, demo = sample
    client = FakeClient(["B"])
    adapter = PromptHostAdapter("DirectQA", client)
    answer, trace = adapter.run(question, "M", [demo])
    assert answer == "B"
    assert trace["injected_demo_ids"] == ["demo_1"]
    payload = " ".join(part.get("text", "") for part in client.calls[0][2])
    assert "SECRET_TEST_GT" not in payload
    # De-labelled demo: no copyable letter and no option list for the example.
    assert "Final Answer: A" not in payload
    assert "Reference answer for this example only: cat" in payload
    assert payload.count("A. cat") == 1  # only the new question's choices
    assert trace["demo_render_mode"] == "answer_text"
    assert trace["total_tokens"] == 10


def test_direct_qa_legacy_render_keeps_choices_and_answer(sample):
    question, demo = sample
    client = FakeClient(["B"])
    adapter = PromptHostAdapter(
        "DirectQA", client, demo_render_mode="legacy")
    adapter.run(question, "M", [demo])
    payload = " ".join(part.get("text", "") for part in client.calls[0][2])
    assert "Final Answer: A" in payload
    assert payload.count("A. cat") == 2  # demo + new question


def test_cot_requires_verified_rationale_and_image(sample):
    question, demo = sample
    client = FakeClient(["First inspect the image.\nFinal Answer: B"])
    adapter = PromptHostAdapter("ordinary_CoT", client)
    answer, trace = adapter.run(question, "M", [demo])
    assert answer == "B" and trace["parse_status"] == "ok"
    assert "Reasoning: The image depicts a cat." in str(client.calls[0][2])
    demo.correctness = False
    assert not eligible_demo(demo, "ordinary_CoT")
    with pytest.raises(ValueError):
        adapter.run(question, "M", [demo])


def test_self_consistency_fixed_paths_and_vote(sample):
    question, _ = sample
    client = FakeClient(["Final Answer: A", "Final Answer: B", "Final Answer: B"])
    answer, trace = PromptHostAdapter("CoT_SC", client, sc_paths=3).run(
        question, "M", []
    )
    assert answer == "B"
    assert len(client.calls) == trace["stage_calls"]["host"] == 3
    assert trace["vote_agreement"] == pytest.approx(2 / 3)
    assert trace["total_cost"] == pytest.approx(0.6)


def test_model_specific_request_budget_is_not_overridden(sample):
    question, _ = sample
    client = BudgetAwareFakeClient(
        ["B"], {"InternVL": {"request_max_tokens": 8192}}
    )
    adapter = PromptHostAdapter("DirectQA", client, max_tokens=2048)
    _, trace = adapter.run(question, "InternVL", [])
    assert client.calls[0][3] == 8192
    assert trace["host_max_tokens"] == 8192


def test_provider_cap_still_limits_model_budget(sample):
    question, _ = sample
    client = BudgetAwareFakeClient(
        ["B"], {"Capped": {"request_max_tokens": 8192, "max_tokens": 2048}}
    )
    adapter = PromptHostAdapter("DirectQA", client, max_tokens=1024)
    _, trace = adapter.run(question, "Capped", [])
    assert client.calls[0][3] == 2048
    assert trace["host_max_tokens"] == 2048


def test_empty_responses_trigger_emergency_answer_only_call(sample):
    question, demo = sample
    # 3 次正常尝试 (1 + ANSWER_RERUN_MAX) 全空, 第 4 次应急调用成功。
    client = FakeClient(["", "", "", "B"])
    adapter = PromptHostAdapter("DirectQA", client)
    answer, trace = adapter.run(question, "M", [demo])
    assert answer == "B"
    assert trace["emergency_attempt"] is True
    assert trace["answer_source"] == "emergency"
    assert trace["empty_response_count"] == 3
    assert trace["stage_calls"]["host"] == 4
    # 应急调用不带 demo, 避免示例干扰只输出答案的请求。
    emergency_parts = client.calls[-1][2]
    assert not any("Example" in str(p.get("text", "")) for p in emergency_parts)


def test_all_empty_responses_still_emit_non_empty_prediction(sample):
    question, demo = sample
    client = FakeClient(["", "", "", ""])
    adapter = PromptHostAdapter("DirectQA", client)
    answer, trace = adapter.run(question, "M", [demo])
    assert answer == "unable to determine"
    assert trace["answer_source"] == "unavailable"
    assert trace["parse_status"] == "failure"
    assert trace["empty_response_count"] == 4

