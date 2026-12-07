"""Four-host execution contract for the frozen main experiment.

Prompt hosts use construction-only demonstration records. DirectQA examples contain
question and gold answer; CoT examples additionally require a verified rationale.
The current test answer is never included in an online request.
"""
from __future__ import annotations

from src.utils import provider_stop
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.data_structures import Demonstration, Question
from src.config import (
    VLM_CLIENT_CONFIG, ANSWER_RERUN_MAX, DEMO_RENDER_MODE, DEMO_RENDER_MODES,
)
from src.online.answer_extractor import resolve_answer, regex_final_answer
from src.utils.vlm_client import VLMClient, normalize_answer_for_agreement

HOST_IDS = ("DirectQA", "ordinary_CoT", "CoT_SC")

# Last-resort non-empty prediction when every extraction tier fails.
# It is scored as wrong, but it keeps infra/extraction failures from being
# silently recorded as an empty prediction.
UNAVAILABLE_ANSWER = "unable to determine"


def _question_block(question: Question) -> str:
    lines = [f"Question: {question.question_text}"]
    if question.choices:
        lines.append("Choices:")
        for index, choice in enumerate(question.choices):
            label = chr(65 + index)
            content = re.sub(r"^[A-Z][.、:]\s*", "", str(choice).strip())
            lines.append(f"{label}. {content}")
    return "\n".join(lines)


def _demo_answer_text(demo: Demonstration) -> str:
    """Return the demo's selected option content (no letter) when possible."""
    answer = str(demo.question.answer or "").strip()
    if demo.question.question_type == "multi_choice" and demo.question.choices:
        letter = normalize_answer_for_agreement(
            answer, question_type="multi_choice", choices=demo.question.choices,
        )
        if len(letter) == 1 and letter.isalpha():
            index = ord(letter) - ord("A")
            if 0 <= index < len(demo.question.choices):
                return re.sub(
                    r"^[A-Z][.、:]\s*", "", str(demo.question.choices[index]).strip()
                )
        # Never fall back to a bare option letter: that is the exact token the
        # de-labelled mode exists to remove.
        if re.fullmatch(r"\s*[A-Ha-h]\s*", answer):
            return "the option selected in this example"
    return answer


def _rationale(demo: Demonstration) -> str:
    solution = demo.question.metadata.get("solution")
    if isinstance(solution, str) and solution.strip():
        return solution.strip()
    trace = demo.trace
    if trace is not None and demo.correctness:
        parts = [trace.principle_analysis, trace.decision_rationale,
                 trace.supplementary_information]
        return "\n".join(p.strip() for p in parts if p and p.strip())
    return ""


def eligible_demo(demo: Demonstration, host_id: str) -> bool:
    """Whether the record has the host-specific view and a real image."""
    if not demo.question.image_path or not Path(demo.question.image_path).is_file():
        return False
    if not demo.question.answer:
        return False
    if host_id == "DirectQA":
        return True
    return demo.correctness and bool(_rationale(demo))


def _final_answer(raw: str, question: Question,
                  terminal_answer_parse: bool = False) -> Tuple[str, bool]:
    """Tier-1 regex extraction (retained as a thin shim).

    The full fallback chain now lives in ``src.online.answer_extractor``; this
    shim stays because analysis scripts import ``_final_answer`` directly.
    """
    return regex_final_answer(raw, question, terminal_answer_parse)


class PromptHostAdapter:
    """M12-compatible DirectQA, ordinary CoT, or CoT+SC adapter."""

    def __init__(self, host_id: str, vlm_client: Optional[VLMClient] = None,
                 sc_paths: int = 3, sc_temperature: float = 0.7,
                 max_tokens: int = 2048,
                 demo_answer_guard: bool = False,
                 terminal_answer_parse: bool = False,
                 demo_render_mode: str = DEMO_RENDER_MODE):
        if host_id not in HOST_IDS:
            raise ValueError(f"Unknown prompt host: {host_id}")
        if demo_render_mode not in DEMO_RENDER_MODES:
            raise ValueError(
                f"demo_render_mode must be one of {DEMO_RENDER_MODES}, "
                f"got {demo_render_mode!r}"
            )
        if sc_paths < 1:
            raise ValueError("sc_paths must be positive")
        self.host_id = host_id
        self.sc_paths = sc_paths if host_id == "CoT_SC" else 1
        self.temperature = sc_temperature if host_id == "CoT_SC" else 0.0
        self.max_tokens = max_tokens
        self.demo_answer_guard = bool(demo_answer_guard)
        self.terminal_answer_parse = bool(terminal_answer_parse)
        self.demo_render_mode = demo_render_mode
        self.vlm_client = vlm_client or VLMClient(config={
            **VLM_CLIENT_CONFIG, "temperature": self.temperature,
        })

    def _system_prompt(self) -> str:
        if self.host_id == "DirectQA":
            return ("Answer the visual question directly. For multiple choice, "
                    "return only the option letter. For free form, return only the answer.")
        return ("Solve the visual question step by step. End with exactly one "
                "line 'Final Answer: <option letter or value>'.")

    def _parts(self, question: Question,
               demos: List[Demonstration]) -> List[Dict[str, str]]:
        parts: List[Dict[str, str]] = []
        for demo in demos:
            if not eligible_demo(demo, self.host_id):
                raise ValueError(f"Demo {demo.drid} lacks valid {self.host_id} view/image")
            parts.append({"type": "text", "text": f"Example {demo.drid}:\n"})
            parts.append({"type": "image", "path": str(demo.question.image_path)})
            if self.host_id == "DirectQA" and self.demo_render_mode == "answer_text":
                # No option labels/list and no "Final Answer:" line: the example
                # demonstrates the answer meaning, but offers nothing letter- or
                # option-shaped that can be copied onto an unrelated question.
                example = f"Question: {demo.question.question_text}"
                example += ("\nReference answer for this example only: "
                            f"{_demo_answer_text(demo)}")
            else:
                example = _question_block(demo.question)
                if self.host_id != "DirectQA":
                    example += f"\nReasoning: {_rationale(demo)}"
                if (self.demo_answer_guard
                        and demo.question.question_type == "multi_choice"
                        and demo.question.choices):
                    local_answer = normalize_answer_for_agreement(
                        demo.question.answer, question_type="multi_choice",
                        choices=demo.question.choices,
                    )
                    index = (ord(local_answer) - ord("A")
                             if len(local_answer) == 1 and local_answer.isalpha() else -1)
                    if 0 <= index < len(demo.question.choices):
                        # Preserve the example's semantic solution while avoiding
                        # a sequence of letter labels that can be copied to an
                        # unrelated new question with different option ordering.
                        example += ("\nAnswer meaning for this example only: "
                                    f"{demo.question.choices[index]}\n")
                    else:
                        example += f"\nFinal Answer: {demo.question.answer}\n"
                else:
                    example += f"\nFinal Answer: {demo.question.answer}\n"
            parts.append({"type": "text", "text": example})
        parts.append({"type": "text", "text": "Now solve the new question:\n" +
                      _question_block(question)})
        if question.image_path:
            if not Path(question.image_path).is_file():
                raise FileNotFoundError(question.image_path)
            parts.append({"type": "image", "path": str(question.image_path)})
        if demos and self.demo_answer_guard:
            parts.append({
                "type": "text",
                "text": (
                    "The examples above illustrate how to solve other questions. "
                    "Their answer letters and numeric values belong only to those examples. "
                    "Use the NEW question's image, wording, and choices to determine its answer. "
                    "Do not copy an example's final answer without independently checking it "
                    "against the new image and every relevant choice."
                ),
            })
        return parts

    def run(self, question: Question, selected_backbone: str,
            selected_demos: List[Demonstration],
            expert_prior: Optional[Dict] = None) -> Tuple[str, Dict[str, Any]]:
        demos = list(selected_demos or [])
        parts = self._parts(question, demos)
        system_prompt = self._system_prompt()
        if demos and self.demo_answer_guard:
            system_prompt += (
                " Example answers are local to their own questions; solve the "
                "current image independently and map the result to its choices."
            )
        # The frozen Host parameter is a baseline budget for ordinary models.
        # Some registered backbones require a larger completion budget to reach
        # their final answer (InternVL is configured at 8192).  Passing the
        # frozen 2048 value explicitly used to override that model-level
        # request budget and caused DirectQA+J to terminate inside reasoning.
        # Resolve the effective budget here, where the Host call knows the
        # selected backbone, while still respecting a provider cap.
        model_info = getattr(self.vlm_client, "_model_info", {}).get(
            selected_backbone, {}
        )
        requested_budget = max(
            int(self.max_tokens),
            int(model_info.get("request_max_tokens", self.max_tokens)),
        )
        model_cap = model_info.get("max_tokens")
        effective_budget = (
            min(requested_budget, int(model_cap))
            if model_cap is not None else requested_budget
        )
        responses: List[Dict[str, Any]] = []
        started = time.perf_counter()
        tokens = 0
        cost = 0.0
        attempts = 0
        answer_source = "unresolved"
        answer_quote = ""
        empty_response_count = 0
        host_errors = 0
        all_raw_answers: List[str] = []
        emergency_attempt = False
        emergency_finish_reason = None
        # First attempt, then up to ANSWER_RERUN_MAX reruns while the answer is
        # unresolved (regex + DeepSeek extraction could not recover it).
        while True:
            attempts += 1
            responses = []
            for _ in range(self.sc_paths):
                result = self.vlm_client.call_with_multimodal_parts(
                    model_name=selected_backbone, system_prompt=system_prompt,
                    parts=parts, max_tokens=effective_budget,
                )
                responses.append(result)
            for result in responses:
                raw = result.get("answer", "")
                all_raw_answers.append(raw)
                if not str(raw or "").strip():
                    empty_response_count += 1
            parsed = [resolve_answer(r.get("answer", ""), question,
                                     self.vlm_client, self.terminal_answer_parse)
                      for r in responses]
            vote_keys = [
                normalize_answer_for_agreement(value, question.question_type,
                                               question.choices) if ok else ""
                for value, ok, _src, _q in parsed
            ]
            valid_votes = [v for v in vote_keys if v]
            if self.host_id == "CoT_SC" and valid_votes:
                counts = Counter(valid_votes)
                winning = max(counts, key=lambda v: (counts[v], -vote_keys.index(v)))
                winner_idx = vote_keys.index(winning)
            else:
                winner_idx = 0
            prediction, parse_ok, answer_source, answer_quote = parsed[winner_idx]
            if self.host_id == "CoT_SC" and not valid_votes:
                prediction, parse_ok, answer_source, answer_quote = (
                    "", False, "unresolved", "")
            tokens += sum(int(r.get("tokens_used", 0)) for r in responses)
            cost += sum(float(r.get("cost", 0.0)) for r in responses)
            if parse_ok or attempts > ANSWER_RERUN_MAX:
                break
        if parse_ok and attempts > 1:
            answer_source = "rerun"   # only resolved after re-running the host

        # Emergency tier: the normal prompt was unresolved after all reruns.
        # Re-ask without demos and with an answer-only instruction, then fall
        # back to deterministic extraction.  This is a recovery path for empty
        # or truncated completions, not a change to the host's information.
        if not parse_ok:
            emergency_attempt = True
            emergency_parts = self._parts(question, [])
            emergency_system = (
                "Answer the question immediately. Output ONLY the final answer: "
                "for multiple choice a single option letter, for free form only "
                "the value. Do not show reasoning or explanations."
            )
            try:
                result = self.vlm_client.call_with_multimodal_parts(
                    model_name=selected_backbone,
                    system_prompt=emergency_system,
                    parts=emergency_parts,
                    max_tokens=effective_budget,
                )
                emergency_finish_reason = result.get("finish_reason")
                raw = result.get("answer", "")
                all_raw_answers.append(raw)
                if not str(raw or "").strip():
                    empty_response_count += 1
                tokens += int(result.get("tokens_used", 0))
                cost += float(result.get("cost", 0.0))
                responses.append(result)
                prediction, parse_ok, answer_source, answer_quote = resolve_answer(
                    raw, question, self.vlm_client, self.terminal_answer_parse)
                if parse_ok:
                    answer_source = "emergency"
            except Exception as exc:
                provider_stop.raise_if_stopped(exc)
                host_errors += 1

            if not parse_ok:
                # Deterministic last extraction pass over every raw response.
                for raw in all_raw_answers:
                    value, ok = regex_final_answer(
                        raw, question, terminal_answer_parse=True)
                    if ok:
                        prediction, parse_ok = value, True
                        answer_source, answer_quote = "heuristic", ""
                        break

            if not parse_ok:
                prediction = UNAVAILABLE_ANSWER
                answer_source = "unavailable"
                parse_ok = False

        elapsed = time.perf_counter() - started
        trace = {
            "qid": question.qid, "host": self.host_id,
            "backbone": selected_backbone,
            "selected_demo_ids": [d.drid for d in demos],
            "injected_demo_ids": [d.drid for d in demos],
            "requested_demo_count": len(demos),
            "decision_demo_count": len(demos),
            "expert_demo_hits": 0, "synthesis_demo_count": 0,
            "demo_image_injected": bool(demos),
            "demo_view_source": ("qa_answer" if self.host_id == "DirectQA"
                                 else "solution_or_verified_cantor_trace"),
            "demo_answer_guard": bool(demos and self.demo_answer_guard),
            "demo_render_mode": (self.demo_render_mode
                                 if self.host_id == "DirectQA" else None),
            "terminal_answer_parse": self.terminal_answer_parse,
            "sc_paths": self.sc_paths, "sc_temperature": self.temperature,
            "path_raw_answers": [r.get("answer", "") for r in responses],
            "all_raw_answers": all_raw_answers,
            "finish_reasons": [r.get("finish_reason") for r in responses],
            "emergency_attempt": emergency_attempt,
            "emergency_finish_reason": emergency_finish_reason,
            "empty_response_count": empty_response_count,
            "truncated": any(r.get("finish_reason") == "length" for r in responses),
            "vote_keys": vote_keys,
            "vote_agreement": (max(Counter(valid_votes).values()) / len(valid_votes)
                               if valid_votes else 0.0),
            "answer_source": answer_source,
            "answer_quote": answer_quote,
            "rerun_attempts": attempts - 1,
            "parse_status": "ok" if parse_ok else "failure",
            "stage_calls": {"host": attempts * self.sc_paths + int(emergency_attempt)},
            "stage_tokens": {"host": tokens},
            "stage_cost": {"host": cost},
            "stage_latency": {"host": sum(float(r.get("latency", 0.0)) for r in responses)},
            "stage_errors": {"host": host_errors},
            "host_max_tokens": effective_budget,
            "retry_count": attempts - 1,
            "total_tokens": tokens, "total_cost": cost,
            "total_latency": elapsed, "final_answer": prediction,
        }
        return prediction, trace

