"""Extract-only final-answer resolver (host *and* probe side).

A host's raw output sometimes holds no ``Final Answer:`` line even though the
model did answer (InternVL typically writes long prose).  Leaving the answer
empty there silently turns "answered but unformatted" into "wrong", which
inflates the empty-answer rate.

Fallback chain for a raw string:

  1. regex  — the existing ``Final Answer:`` / ``答案`` extraction (unchanged);
  2. deepseek — a DeepSeek *extractor* that is forbidden to solve the question.
     It must return the answer together with the verbatim quote it read it from;
     the quote is checked against the raw text, so a self-solved (hallucinated)
     answer is rejected;
  3. unresolved — reported to the caller, which may re-run the host.

The extractor never uses its own knowledge: if the raw text states no answer it
must reply ``UNKNOWN`` and the resolver returns empty.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, Optional, Tuple

from src.common.data_structures import Question
from src.utils.vlm_client import normalize_answer_for_agreement

try:  # config is optional at import time (unit tests / standalone use)
    from src.config import (ANSWER_EXTRACTOR_MODEL, ANSWER_EXTRACTOR_ENABLED,
                            ANSWER_EXTRACTOR_MAX_CHARS)
except Exception:  # pragma: no cover
    ANSWER_EXTRACTOR_MODEL = "DeepSeek-Flash"
    ANSWER_EXTRACTOR_ENABLED = True
    ANSWER_EXTRACTOR_MAX_CHARS = 8000

_EXTRACTOR_SYSTEM = (
    "You are a strict answer EXTRACTOR, not a solver. You are shown a question "
    "and a block of text that another model produced. Your ONLY job is to find "
    "the answer that THE TEXT ITSELF states.\n"
    "HARD RULES:\n"
    "1) Do NOT solve the question yourself.\n"
    "2) Do NOT use any outside knowledge; use only the given text.\n"
    "3) If the text does not state an answer, reply exactly: UNKNOWN\n"
    "4) Otherwise reply with a single JSON object and nothing else:\n"
    '{"answer": "<answer as stated in the text; for multiple choice a single '
    'option letter>", "quote": "<verbatim substring of the text you read it from>"}\n'
    "The quote MUST be copied character-for-character from the given text."
)

_CACHE: Dict[str, Tuple[str, str]] = {}


def regex_final_answer(
    raw: str,
    question: Question,
    terminal_answer_parse: bool = False,
) -> Tuple[str, bool]:
    """Tier 1 — the original ``_final_answer`` logic, byte-for-byte equivalent."""
    text = (raw or "").strip()
    if not text:
        return "", False
    matches = re.findall(r"(?im)^\s*final\s+answer\s*[:：]\s*(.+?)\s*$", text)
    candidate = matches[-1].strip() if matches else text
    if question.question_type == "multi_choice":
        if terminal_answer_parse and not matches:
            last_line = text.splitlines()[-1].strip()
            terminal = re.fullmatch(r"\s*\(?([A-Z])\)?[.。]?\s*", last_line)
            if terminal and ord(terminal.group(1)) - ord("A") < len(question.choices or []):
                candidate = terminal.group(1)
        normalized = normalize_answer_for_agreement(
            candidate, question_type=question.question_type, choices=question.choices
        )
        return normalized, bool(normalized)
    return candidate, bool(candidate)


def _extractor_user(question: Question, raw: str) -> str:
    lines = [f"Question:\n{question.question_text}"]
    if question.choices:
        lines.append("Choices:")
        for i, c in enumerate(question.choices):
            lines.append(f"{chr(65 + i)}. {c}")
    lines.append("\nText produced by the other model (extract the answer it states):\n<<<")
    lines.append(raw[:ANSWER_EXTRACTOR_MAX_CHARS])
    lines.append(">>>")
    return "\n".join(lines)


def _parse_extractor_json(text: str) -> Optional[dict]:
    text = (text or "").strip()
    if not text:
        return None
    if text.upper().startswith("UNKNOWN"):
        return None
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def llm_extract_answer(
    raw: str,
    question: Question,
    vlm_client,
) -> Tuple[str, str]:
    """Tier 2 — DeepSeek extract-only. Returns (normalized_answer, quote).

    Returns ("", "") when the extractor refuses (UNKNOWN), when it fails, or
    when the quoted span is not a verbatim substring of ``raw`` (self-solved).
    """
    raw = raw or ""
    if not raw.strip() or vlm_client is None:
        return "", ""
    key = question.qid + "|" + hashlib.sha1(raw.encode("utf-8")).hexdigest()
    if key in _CACHE:
        return _CACHE[key]
    try:
        resp = vlm_client.call_with_multimodal_parts(
            model_name=ANSWER_EXTRACTOR_MODEL,
            system_prompt=_EXTRACTOR_SYSTEM,
            parts=[{"type": "text", "text": _extractor_user(question, raw)}],
            max_tokens=256,
        )
    except Exception:
        _CACHE[key] = ("", "")
        return "", ""
    obj = _parse_extractor_json(resp.get("answer", ""))
    if not obj:
        _CACHE[key] = ("", "")
        return "", ""
    answer = str(obj.get("answer", "")).strip()
    quote = str(obj.get("quote", "")).strip()
    if not answer or answer.upper() == "UNKNOWN":
        _CACHE[key] = ("", "")
        return "", ""
    # anti-hallucination: the quote must appear verbatim in the raw output
    if not quote or quote not in raw:
        _CACHE[key] = ("", "")
        return "", ""
    normalized = normalize_answer_for_agreement(
        answer, question_type=question.question_type, choices=question.choices
    )
    result = (normalized, quote) if normalized else ("", "")
    _CACHE[key] = result
    return result


def resolve_answer(
    raw: str,
    question: Question,
    vlm_client=None,
    terminal_answer_parse: bool = False,
) -> Tuple[str, bool, str, str]:
    """Tiered resolver. Returns (answer, ok, source, quote).

    ``source`` is one of ``regex`` / ``deepseek`` / ``unresolved``.  The caller
    is responsible for the final tier (re-running the host) when ``unresolved``.
    """
    ans, ok = regex_final_answer(raw, question, terminal_answer_parse)
    if ok:
        return ans, True, "regex", ""
    if ANSWER_EXTRACTOR_ENABLED:
        ans, quote = llm_extract_answer(raw, question, vlm_client)
        if ans:
            return ans, True, "deepseek", quote
    return "", False, "unresolved", ""
