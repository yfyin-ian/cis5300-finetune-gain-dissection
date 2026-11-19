import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

spec = importlib.util.spec_from_file_location("generate_answers", ROOT / "code" / "generate_answers.py")
generate_answers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generate_answers)

parse = generate_answers.parse_answer


def test_answer_line_at_the_end():
    assert parse("The nerve is the facial nerve.\n\nAnswer: B") == (1, "answer_line")


def test_last_answer_line_wins():
    assert parse("Answer: A seems wrong.\nAnswer: C") == (2, "answer_line")


def test_answer_word_is_case_insensitive_and_letter_may_sit_in_parentheses():
    assert parse("ANSWER: (D)") == (3, "answer_line")
    assert parse("final answer:  c") == (None, None)  # the letter must be a capital A-D


def test_answer_line_needs_a_word_boundary_after_the_letter():
    assert parse("Answer: Because the drug blocks it") == (None, None)
    assert parse("**Answer: B**") == (1, "answer_line")
    assert parse("Answer: B.") == (1, "answer_line")


def test_thinking_is_dropped_before_parsing():
    text = "<think>\nMaybe Answer: A? No.\n</think>\n\nIt is the second one.\nAnswer: B"
    assert parse(text) == (1, "answer_line")
    assert parse("<think>\nAnswer: A\n</think>\n\nI am not sure.") == (None, None)


def test_unfinished_thinking_is_parsed_as_it_is():
    assert parse("<think>\nLet me see. Answer: C would fit, but") == (2, "answer_line")


def test_falls_back_to_answer_is():
    assert parse("So the correct answer is (A), the radial nerve.") == (0, "answer_is")
    assert parse("The answer is B and not the answer is C") == (2, "answer_is")


def test_answer_line_beats_answer_is():
    assert parse("The answer is A.\nAnswer: D") == (3, "answer_line")


def test_falls_back_to_a_reply_that_is_only_a_letter():
    assert parse("C") == (2, "bare_letter")
    assert parse("  (B).\n") == (1, "bare_letter")
    assert parse("<think>\n\n</think>\n\nA") == (0, "bare_letter")


def test_unparseable_reply_gives_none():
    assert parse("") == (None, None)
    assert parse("I think it is option B") == (None, None)
    assert parse("A and B") == (None, None)


def test_sample_items_is_reproducible_and_in_sampled_order():
    items = [{"id": str(i)} for i in range(100)]
    first = generate_answers.sample_items(items, 10)
    assert first == generate_answers.sample_items(items, 10)
    assert [item["id"] for item in first] == [
        str(i) for i in __import__("random").Random(5300).sample(range(100), 10)
    ]


def test_cut_at_eos_stops_at_the_first_end_token():
    assert generate_answers.cut_at_eos([5, 6, 9, 7, 9], {9}) == ([5, 6], True)
    assert generate_answers.cut_at_eos([5, 6], {9}) == ([5, 6], False)
