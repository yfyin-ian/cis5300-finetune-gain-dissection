"""Prompt formats shared by fine-tuning and evaluation.

Fine-tuning and evaluation must build the multiple-choice prompt the same way,
so both import it from here.

Multiple-choice format: the question and four lettered options go in a user
turn of Qwen3's chat template with thinking mode off. The model's answer is the
letter (A-D) with the highest next-token log-probability right after the
assistant turn opens.

Cloze format (as in OLMES, Gu et al., 2025): plain text, no chat template and
no options shown. The prompt is "Question: ...\\nAnswer:" and the model's answer
is the option whose text has the highest log-probability as a continuation.
"""

from __future__ import annotations

LETTERS = "ABCD"

MC_INSTRUCTION = (
    "Answer the following multiple-choice question. "
    "Reply with only the letter of the correct option."
)


def mc_user_message(item: dict) -> str:
    """User turn for the multiple-choice format."""
    lines = [MC_INSTRUCTION, "", f"Question: {item['question']}"]
    lines += [f"{letter}. {option}" for letter, option in zip(LETTERS, item["options"])]
    return "\n".join(lines)


def mc_prompt(tokenizer, item: dict) -> str:
    """Full multiple-choice prompt text, ending where the answer letter goes."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": mc_user_message(item)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def mc_target(item: dict) -> str:
    """The gold answer letter, the fine-tuning target."""
    return LETTERS[item["answer"]]


def cloze_prompt(item: dict) -> str:
    """Plain-text cloze prompt; the option text is scored as its continuation."""
    return f"Question: {item['question']}\nAnswer:"


def cloze_continuations(item: dict) -> list[str]:
    """The four option texts as continuations of the cloze prompt."""
    return [" " + option.strip() for option in item["options"]]


MC_GENERATION_INSTRUCTION = (
    "Answer the following multiple-choice question. "
    "End your reply with a line of the form 'Answer: X', "
    "where X is the letter of the correct option."
)


def mc_generation_message(item: dict) -> str:
    """User turn for generating an answer and parsing the letter.

    Same question and lettered options as mc_user_message; only the instruction
    differs, asking for a reply that ends in "Answer: X".
    """
    lines = [MC_GENERATION_INSTRUCTION, "", f"Question: {item['question']}"]
    lines += [f"{letter}. {option}" for letter, option in zip(LETTERS, item["options"])]
    return "\n".join(lines)
