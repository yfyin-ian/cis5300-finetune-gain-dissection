import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("prompts", ROOT / "code" / "prompts.py")
prompts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompts)

ITEM = {
    "id": "x",
    "question": "Supination and Pronation occurs at-",
    "options": ["Wrist joint", "  Radio-ulnar joints ", "Elbowjoint", "Midcarpaljont"],
    "answer": 1,
}


def test_mc_user_message_lists_all_four_options_with_letters():
    lines = prompts.mc_user_message(ITEM).splitlines()
    assert lines[0] == prompts.MC_INSTRUCTION
    assert "Question: Supination and Pronation occurs at-" in lines
    assert lines[-4:] == [
        "A. Wrist joint",
        "B.   Radio-ulnar joints ",
        "C. Elbowjoint",
        "D. Midcarpaljont",
    ]


def test_mc_target_is_the_gold_letter():
    assert prompts.mc_target(ITEM) == "B"


class RecordingTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.messages, self.kwargs = messages, kwargs
        return "PROMPT"


def test_mc_prompt_uses_one_user_turn_with_thinking_off():
    tokenizer = RecordingTokenizer()
    assert prompts.mc_prompt(tokenizer, ITEM) == "PROMPT"
    assert tokenizer.messages == [{"role": "user", "content": prompts.mc_user_message(ITEM)}]
    assert tokenizer.kwargs["add_generation_prompt"] is True
    assert tokenizer.kwargs["enable_thinking"] is False
    assert tokenizer.kwargs["tokenize"] is False


def test_cloze_prompt_shows_no_options_and_ends_with_answer():
    prompt = prompts.cloze_prompt(ITEM)
    assert prompt == "Question: Supination and Pronation occurs at-\nAnswer:"
    assert all(option.strip() not in prompt for option in ITEM["options"])


def test_cloze_continuations_start_with_one_space_and_are_stripped():
    continuations = prompts.cloze_continuations(ITEM)
    assert continuations == [" Wrist joint", " Radio-ulnar joints", " Elbowjoint", " Midcarpaljont"]


def qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen3-1.7B tokenizer is not in the local Hugging Face cache")


def test_mc_prompt_with_qwen_template_ends_with_empty_think_block_and_letters_are_single_tokens():
    tokenizer = qwen_tokenizer()
    prompt = prompts.mc_prompt(tokenizer, ITEM)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    for letter in prompts.LETTERS:
        joint = tokenizer.encode(prompt + letter, add_special_tokens=False)
        assert joint[: len(prompt_ids)] == prompt_ids
        assert len(joint) == len(prompt_ids) + 1


def test_mc_generation_message_shows_the_same_question_and_options_with_its_own_instruction():
    generation = prompts.mc_generation_message(ITEM).splitlines()
    scoring = prompts.mc_user_message(ITEM).splitlines()
    assert generation[0] == prompts.MC_GENERATION_INSTRUCTION
    assert "Answer: X" in generation[0]
    assert generation[1:] == scoring[1:]


def test_verify_user_message_shows_one_stripped_option_and_no_letters():
    lines = prompts.verify_user_message(ITEM, ITEM["options"][1]).splitlines()
    assert lines == [
        prompts.VERIFY_INSTRUCTION,
        "",
        "Question: Supination and Pronation occurs at-",
        "Proposed answer: Radio-ulnar joints",
    ]
    assert prompts.VERIFY_INSTRUCTION == (
        "Decide whether the proposed answer to the question is correct. Reply with only Yes or No."
    )


def test_verify_prompt_uses_one_user_turn_with_thinking_off():
    tokenizer = RecordingTokenizer()
    assert prompts.verify_prompt(tokenizer, ITEM, "Wrist joint") == "PROMPT"
    assert tokenizer.messages == [{"role": "user", "content": prompts.verify_user_message(ITEM, "Wrist joint")}]
    assert tokenizer.kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}


def test_verify_prompt_with_qwen_template_ends_with_empty_think_block_and_yes_no_are_single_tokens():
    tokenizer = qwen_tokenizer()
    prompt = prompts.verify_prompt(tokenizer, ITEM, ITEM["options"][0])
    assert prompt.endswith("Proposed answer: Wrist joint<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    for word, token_id in (("Yes", 9454), ("No", 2753)):
        assert tokenizer.encode(prompt + word, add_special_tokens=False) == prompt_ids + [token_id]
