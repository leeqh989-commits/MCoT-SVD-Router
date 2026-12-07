"""Regression tests for the M7 demo-quality judge."""
from src.common.data_structures import Question
from src.offline.m7_demo_repository import _answer_matches


def _mc(answer):
    return Question(
        "q", None, "Which one?", ["cat", "dog", "fish", "bird"], answer,
        "multi_choice",
    )


def _free(answer="12"):
    return Question("q", None, "How many?", [], answer, "free_form")


def test_final_answer_line_is_not_mistaken_for_letter_a():
    # Old regex took the "a" in "Answer"; gold A + predicted D was judged right.
    assert not _answer_matches(_mc("A"), "Final Answer: D")


def test_correct_final_answer_letter_is_accepted():
    assert _answer_matches(_mc("D"), "Final Answer: D")
    assert _answer_matches(_mc("A"), "Final Answer: A")


def test_gold_option_content_is_mapped_to_letter():
    assert _answer_matches(_mc("cat"), "Final Answer: A")
    assert not _answer_matches(_mc("cat"), "Final Answer: B")


def test_explicit_answer_phrase_is_accepted():
    assert _answer_matches(_mc("B"), "After checking, the answer is B.")


def test_free_form_substring_is_rejected():
    assert not _answer_matches(_free("12"), "2")
    assert not _answer_matches(_free("12"), "The value is 2.")


def test_free_form_number_in_prose_is_accepted():
    assert _answer_matches(_free("12"), "The value is 12.")
    assert _answer_matches(_free("12"), "Final Answer: 12")
    assert _answer_matches(_free("12"), "\\boxed{12}")
