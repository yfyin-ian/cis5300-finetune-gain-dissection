"""Checks that fine-tuning examples match the evaluation prompt exactly.

CPU only; loads the Qwen3-1.7B tokenizer from the Hugging Face cache, no weights.
"""

import importlib.util
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("finetune", ROOT / "code" / "finetune.py")
finetune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finetune)
prompts = finetune.prompts

ITEM = {
    "id": "medmcqa-test",
    "source": "medmcqa",
    "question": "Supination and Pronation occurs at-",
    "options": ["Wrist joint", "Radio-ulnar joints", "Elbowjoint", "Midcarpaljont"],
    "answer": 1,
    "subject": "Anatomy",
}


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(finetune.MODEL)
    except OSError:
        pytest.skip("Qwen3-1.7B tokenizer not in the Hugging Face cache")


def test_input_is_eval_prompt_then_letter_and_im_end(tokenizer):
    example = finetune.build_example(tokenizer, ITEM, max_length=1024)
    prompt = prompts.mc_prompt(tokenizer, ITEM)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    letter_id = tokenizer.convert_tokens_to_ids("B")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert example["input_ids"] == prompt_ids + [letter_id, im_end_id]
    assert example["labels"] == [-100] * len(prompt_ids) + [letter_id, im_end_id]
    assert not example["truncated"]
    # The chat template is applied once: one system-free user turn, one assistant turn.
    text = tokenizer.decode(example["input_ids"])
    assert text.count("<|im_start|>") == 2
    assert text.endswith("</think>\n\nB<|im_end|>")


def test_letters_are_single_tokens_32_to_35(tokenizer):
    ids = [finetune.completion_ids(tokenizer, dict(ITEM, answer=a))[0] for a in range(4)]
    assert ids == [32, 33, 34, 35]


def test_long_question_is_truncated_from_the_left(tokenizer):
    long_item = dict(ITEM, question="filler " * 400 + "Supination and Pronation occurs at-")
    example = finetune.build_example(tokenizer, long_item, max_length=128)
    assert example["truncated"]
    assert len(example["input_ids"]) <= 128
    text = tokenizer.decode(example["input_ids"])
    assert prompts.MC_INSTRUCTION in text
    assert "Supination and Pronation occurs at-" in text
    assert "D. Midcarpaljont" in text
    assert example["labels"][-2:] == example["input_ids"][-2:]
    assert all(label == -100 for label in example["labels"][:-2])


def test_collator_left_pads_and_puts_completion_last(tokenizer):
    short = finetune.build_example(tokenizer, ITEM, max_length=1024)
    longer = finetune.build_example(tokenizer, dict(ITEM, question=ITEM["question"] * 3, answer=3), max_length=1024)
    batch = finetune.collate_left_padded([short, longer], tokenizer.pad_token_id)
    pad = len(longer["input_ids"]) - len(short["input_ids"])
    assert pad > 0
    assert batch["input_ids"][0, :pad].tolist() == [tokenizer.pad_token_id] * pad
    assert batch["attention_mask"][0].tolist() == [0] * pad + [1] * len(short["input_ids"])
    assert batch["labels"][0, :pad].tolist() == [-100] * pad
    assert batch["position_ids"][0, pad:].tolist() == list(range(len(short["input_ids"])))
    # Only the last two positions of each row carry labels.
    assert (batch["labels"][:, :-2] == -100).all()
    assert batch["labels"][:, -2:].tolist() == [[33, 151645], [35, 151645]]
