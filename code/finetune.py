"""Full-parameter supervised fine-tuning of Qwen3-1.7B on MedMCQA.

Every training example is the multiple-choice prompt that evaluation uses,
followed by the gold letter and <|im_end|>:

  input ids = tokenize(prompts.mc_prompt(tokenizer, item)) + [letter, <|im_end|>]
  labels    = -100 on every prompt token, then [letter, <|im_end|>]

so the loss covers only the two completion tokens. The prompt already ends with
"<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n" (thinking mode off), and no
BOS/EOS is added by the tokenizer.

Batches are left-padded, so in every row the two completion tokens are the
last two positions. The model then only has to compute logits for the last
three positions (logits_to_keep=3) instead of the whole sequence; with a
151,936-token vocabulary this saves memory and about a fifth of the compute.
Left padding does not change the result: position ids are counted from the
first real token, and padded positions are masked out of attention.

Training keeps fp32 master weights and runs the forward/backward in bf16
autocast. The Hugging Face Trainer clips the gradient norm at 1.0 (its
max_grad_norm default) in every run.

Two optimizers (--optimizer):
  adamw (default): AdamW (adamw_torch), cosine schedule with --warmup-ratio
      warmup; the 2026-11-18 run used this with weight decay 0.
  sgd: plain torch.optim.SGD, no momentum, constant learning rate, no warmup,
      as in Panigrahi et al. (2023).
With --weight-decay > 0, the Trainer leaves biases and every norm weight
(input_layernorm, post_attention_layernorm, q_norm, k_norm, the final norm)
out of the decay group; decay_groups() lists both groups.

--trainable blocks freezes everything outside the transformer blocks
(model.layers.*): in Qwen3 that is the tied input embedding / LM head matrix
and the final norm (model.norm), the tensors Panigrahi et al. freeze. The final model is saved twice: bf16 safetensors plus the tokenizer
in --out (the checkpoint to load and evaluate), and the fp32 master weights in
--out/fp32 (exact weight updates for grafting; small updates partly round away
in bf16).

--objective picks the training target; "completion" (the default) is the
one described above. The other three:
  letters: same input ids, label on the letter only; the loss is the
      cross-entropy over the four logits of A-D at the answer position
      (letter_loss), mean over the rows of the effective batch. The log also
      shows, untrained, the full-vocabulary loss on the letter and on
      <|im_end|>.
  answer-text: the cloze prompt (prompts.cloze_prompt, no chat template, no
      options) followed by the gold option's text, tokenized as
      evaluate_model.cloze_tokens does; labels on the answer tokens only, no
      terminator. Full-vocabulary cross-entropy, mean over the labeled tokens
      of the effective batch.
  letter-explanation: prompt, letter, "\\n" + MedMCQA's explanation,
      <|im_end|>, with labels on everything after the prompt. The row loss is
      0.5 x the loss on the letter + 0.5 x the mean loss over the tokens after
      it; the batch loss is the mean over rows. Items without an explanation
      get the completion example (and loss). Explanations longer than
      --max-explanation-tokens are cut there and get no <|im_end|>. They are
      read from the cached source dataset (openlifescienceai/medmcqa, column
      "exp"), whitespace collapsed, and joined to our items by id.
For answer-text and letter-explanation the labeled positions differ per row,
so logits_to_keep covers the most labeled tokens of any row plus one.

--save-steps 10,20,40 also saves snapshots during training: after each listed
optimizer step, a bf16 copy of the current weights plus the tokenizer goes to
--out/steps/step-<n>/, loadable like the final model. The copy is built tensor
by tensor on the CPU, so the fp32 master weights being trained are untouched.

Usage:
  CUDA_VISIBLE_DEVICES=1 uv run --no-sync python code/finetune.py \\
      --train data/splits/medmcqa_train.jsonl \\
      --eval data/splits/medmcqa_dev.jsonl \\
      --out checkpoints/2026-11-18-qwen3-1.7b-medmcqa \\
      --log-dir runs/2026-11-18-finetune
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
IGNORE = -100  # label value the loss skips


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    items = []
    with open(path) as handle:
        for line in handle:
            items.append(json.loads(line))
            if limit is not None and len(items) >= limit:
                break
    return items


def completion_ids(tokenizer, item: dict) -> list[int]:
    """[gold letter, <|im_end|>] as token ids. Each letter A-D is one token."""
    letter = tokenizer.encode(prompts.mc_target(item), add_special_tokens=False)
    assert len(letter) == 1, f"letter {prompts.mc_target(item)!r} is not one token"
    return letter + [tokenizer.convert_tokens_to_ids("<|im_end|>")]


def prompt_ids(tokenizer, item: dict) -> list[int]:
    """Token ids of the evaluation prompt, exactly as evaluation tokenizes it."""
    return tokenizer.encode(prompts.mc_prompt(tokenizer, item), add_special_tokens=False)


def fit_prompt(tokenizer, item: dict, encode, n_target: int, max_length: int) -> tuple[dict, list[int], bool]:
    """Shorten the question until encode(item) + n_target tokens fit in max_length.

    Tokens are dropped from the start of the question (never from the
    instruction, the options or the target). Returns (the possibly shortened
    item, its prompt ids, whether it was truncated).
    """
    ids = encode(item)
    if len(ids) + n_target <= max_length:
        return item, ids, False
    question = tokenizer.encode(item["question"], add_special_tokens=False)
    drop = len(ids) + n_target - max_length
    # Re-tokenizing the shortened question can shift a token or two, so
    # drop a little more until the whole prompt fits.
    while True:
        short = dict(item, question=tokenizer.decode(question[drop:]))
        ids = encode(short)
        if len(ids) + n_target <= max_length:
            return short, ids, True
        drop += 1
        if drop >= len(question):
            raise ValueError(f"{item['id']}: options alone exceed max_length={max_length}")


def build_example(tokenizer, item: dict, max_length: int, objective: str = "completion") -> dict:
    """One multiple-choice training example: input ids, labels and whether it was truncated.

    Input: prompt, gold letter, <|im_end|>. Labels: the letter and <|im_end|>
    (objective "completion") or the letter alone (objective "letters").
    If prompt + completion is longer than max_length, tokens are dropped from
    the start of the question until it fits.
    """
    target = completion_ids(tokenizer, item)
    _, ids, truncated = fit_prompt(tokenizer, item, lambda it: prompt_ids(tokenizer, it), len(target), max_length)
    labels = target if objective == "completion" else [target[0], IGNORE]
    return {
        "input_ids": ids + target,
        "labels": [IGNORE] * len(ids) + labels,
        "truncated": truncated,
    }


def build_answer_text_example(tokenizer, item: dict, max_length: int) -> dict:
    """Cloze prompt + the gold option's text, tokenized exactly as evaluation's cloze scoring does.

    Labels sit on the continuation tokens only; there is no terminator token.
    """
    import evaluate_model

    continuation = prompts.cloze_continuations(item)[item["answer"]]
    split = lambda it: evaluate_model.cloze_tokens(tokenizer, prompts.cloze_prompt(it), continuation)  # noqa: E731
    _, cont, _ = split(item)
    short, _, truncated = fit_prompt(tokenizer, item, lambda it: split(it)[0], len(cont), max_length)
    ids, cont, fell_back = split(short)
    assert len(ids) + len(cont) <= max_length, item["id"]
    return {
        "input_ids": ids + cont,
        "labels": [IGNORE] * len(ids) + cont,
        "truncated": truncated,
        "cloze_fallback": fell_back,
    }


def build_letter_explanation_example(tokenizer, item: dict, max_length: int, explanation: str | None,
                                     max_explanation_tokens: int) -> dict:
    """Prompt, gold letter, "\\n" + explanation, <|im_end|>; labels on everything after the prompt.

    Without an explanation this is the completion example. An explanation
    longer than max_explanation_tokens is cut there and the example gets no
    <|im_end|>, so the model is not taught to stop mid-sentence.
    """
    if not explanation:
        example = build_example(tokenizer, item, max_length)
        return dict(example, explanation_tokens=None, cut=False)
    letter, im_end = completion_ids(tokenizer, item)
    text = tokenizer.encode("\n" + explanation, add_special_tokens=False)
    cut = len(text) > max_explanation_tokens
    target = [letter] + (text[:max_explanation_tokens] if cut else text + [im_end])
    _, ids, truncated = fit_prompt(tokenizer, item, lambda it: prompt_ids(tokenizer, it), len(target), max_length)
    return {
        "input_ids": ids + target,
        "labels": [IGNORE] * len(ids) + target,
        "truncated": truncated,
        "explanation_tokens": len(text),
        "cut": cut,
    }


def clean_explanation(text) -> str | None:
    """Collapse runs of whitespace to one space and strip; empty or missing gives None."""
    if text is None:
        return None
    text = " ".join(str(text).split())
    return text or None


def load_explanations() -> dict[str, str]:
    """MedMCQA explanations ("exp") by our item id, from the cached source dataset.

    Our ids are "medmcqa-<source row id>" over the pooled train and validation
    splits (code/prepare_data.py: medmcqa_items). Rows without an explanation
    are left out.
    """
    from datasets import load_dataset

    raw = load_dataset("openlifescienceai/medmcqa")
    explanations = {}
    for split in ("train", "validation"):
        for row_id, exp in zip(raw[split]["id"], raw[split]["exp"]):
            text = clean_explanation(exp)
            if text is not None:
                explanations[f"medmcqa-{row_id}"] = text
    return explanations


def percentiles(values: list[int]) -> dict:
    values = sorted(values)
    n = len(values)
    return {"mean": round(sum(values) / n, 1), "median": values[n // 2],
            "p90": values[min(n - 1, int(0.9 * n))], "p99": values[min(n - 1, int(0.99 * n))], "max": values[-1]}


def build_examples(tokenizer, items: list[dict], max_length: int, objective: str = "completion",
                   explanations: dict[str, str] | None = None,
                   max_explanation_tokens: int = 256) -> tuple[list[dict], dict]:
    """Build examples for a list of items and return length statistics."""
    if objective in ("completion", "letters"):
        examples = [build_example(tokenizer, item, max_length, objective) for item in items]
    elif objective == "answer-text":
        examples = [build_answer_text_example(tokenizer, item, max_length) for item in items]
    elif objective == "letter-explanation":
        examples = [build_letter_explanation_example(tokenizer, item, max_length, (explanations or {}).get(item["id"]),
                                                     max_explanation_tokens) for item in items]
    else:
        raise ValueError(f"unknown objective {objective!r}")
    lengths = sorted(len(e["input_ids"]) for e in examples)
    n = len(lengths)
    stats = {
        "items": n,
        "truncated": sum(e["truncated"] for e in examples),
        "mean_length": round(sum(lengths) / n, 1),
        "median_length": lengths[n // 2],
        "p99_length": lengths[min(n - 1, int(0.99 * n))],
        "max_length": lengths[-1],
    }
    if objective == "answer-text":
        stats["cloze_fallbacks"] = sum(e["cloze_fallback"] for e in examples)
        stats["answer_tokens"] = percentiles([sum(label != IGNORE for label in e["labels"]) for e in examples])
    if objective == "letter-explanation":
        with_exp = [e["explanation_tokens"] for e in examples if e["explanation_tokens"] is not None]
        stats["with_explanation"] = len(with_exp)
        stats["explanation_tokens"] = percentiles(with_exp) if with_exp else None
        stats["cut"] = sum(e["cut"] for e in examples)
        stats["max_explanation_tokens"] = max_explanation_tokens
    return examples, stats


def collate_left_padded(examples: list[dict], pad_id: int) -> dict:
    """Left-pad a batch so the completion tokens are the last positions of every row."""
    import torch

    width = max(len(e["input_ids"]) for e in examples)
    input_ids, labels, mask = [], [], []
    for e in examples:
        pad = width - len(e["input_ids"])
        input_ids.append([pad_id] * pad + e["input_ids"])
        labels.append([IGNORE] * pad + e["labels"])
        mask.append([0] * pad + [1] * len(e["input_ids"]))
    attention_mask = torch.tensor(mask)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": attention_mask,
        # Positions count from the first real token, as in an unpadded forward.
        "position_ids": (attention_mask.cumsum(-1) - 1).clamp(min=0),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

BLOCK_PREFIX = "model.layers."  # Qwen3 transformer blocks


def freeze_outside_blocks(model) -> list[str]:
    """Set requires_grad=False on every parameter outside the transformer blocks.

    Returns the frozen names (named_parameters() lists the tied embedding / LM
    head once, as model.embed_tokens.weight).
    """
    frozen = []
    for name, p in model.named_parameters():
        if not name.startswith(BLOCK_PREFIX):
            p.requires_grad_(False)
            frozen.append(name)
    return frozen


def decay_groups(model) -> dict[str, list[str]]:
    """Trainable parameter names with and without weight decay, as the HF Trainer groups them."""
    from transformers import Trainer

    decay = set(Trainer.get_decay_parameter_names(None, model))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    return {"decay": [n for n in trainable if n in decay], "no_decay": [n for n in trainable if n not in decay]}


LETTER_IDS = [32, 33, 34, 35]  # token ids of "A".."D" in the Qwen3 tokenizer
IM_END_ID = 151645  # <|im_end|> in the Qwen3 tokenizer


def completion_loss(model, batch: dict, num_items_in_batch=None):
    """Cross-entropy over the two completion tokens of every row.

    Rows are left-padded, so the logits at positions -3 and -2 predict the
    letter and <|im_end|> at positions -2 and -1.

    During training the HF Trainer passes num_items_in_batch, the number of
    label tokens in the whole accumulated batch (2 per sequence); the summed
    loss divided by it is the mean over the effective batch, and the Trainer
    then does not divide by the accumulation steps again. Without it (eval),
    this returns the mean over the micro-batch.

    Returns (loss, model outputs, per-token losses [rows, 2], letter correct [rows]).
    "Letter correct" is the evaluation metric: the gold letter has the highest
    logit among A-D.
    """
    import torch.nn.functional as F

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        position_ids=batch["position_ids"],
        logits_to_keep=3,
        use_cache=False,
    )
    logits = outputs.logits[:, :2, :].float()
    targets = batch["labels"][:, -2:]
    per_token = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
    per_token = per_token.view(targets.shape)
    if num_items_in_batch is None:
        loss = per_token.mean()
    else:
        loss = per_token.sum() / num_items_in_batch
    letter_correct = logits[:, 0, LETTER_IDS].argmax(-1) == targets[:, 0] - LETTER_IDS[0]
    return loss, outputs, per_token.detach(), letter_correct


def letter_loss(model, batch: dict, num_items: int | None = None):
    """Cross-entropy over the four logits of A-D at the answer position, nothing on <|im_end|>.

    The analogue of the label-word loss of Panigrahi et al.'s GPT-2 runs. Rows
    are left-padded as in completion_loss, so the logits at position -3
    predict the letter. Returns (loss, outputs, per-row losses [rows, 1],
    letter correct [rows]); the loss is the sum over rows divided by num_items
    (default: the number of rows).
    """
    import torch.nn.functional as F

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        position_ids=batch["position_ids"],
        logits_to_keep=3,
        use_cache=False,
    )
    letters = outputs.logits[:, 0, LETTER_IDS].float()
    target = batch["labels"][:, -2] - LETTER_IDS[0]
    per_row = F.cross_entropy(letters, target, reduction="none")
    loss = per_row.sum() / (num_items if num_items is not None else len(per_row))
    return loss, outputs, per_row.detach().unsqueeze(1), letters.argmax(-1) == target


def labeled_logits(model, batch: dict):
    """Logits at the positions that predict a labeled token, and those tokens.

    Rows are left-padded and every row's labels are its last tokens, so with
    k the most labeled tokens in any row, the last k + 1 positions hold every
    logit needed (logits_to_keep=k + 1), as in evaluate_model.score_cloze.
    The model is called through its forward so the Trainer's bf16 autocast
    applies. Returns (logits [n, vocab] in float32, targets [n], row index
    [n], first [n]: True where the target is its row's first labeled token,
    model outputs).
    """
    labels = batch["labels"]
    k = int((labels != IGNORE).sum(-1).max())
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        position_ids=batch["position_ids"],
        logits_to_keep=k + 1,
        use_cache=False,
    )
    shifted = labels[:, -k:]
    mask = shifted != IGNORE
    logits = outputs.logits[:, :-1][mask].float()
    rows = mask.nonzero()[:, 0]
    first = (mask.cumsum(-1) == 1)[mask]
    return logits, shifted[mask], rows, first, outputs


def answer_text_loss(model, batch: dict, num_items=None):
    """Full-vocabulary cross-entropy over the labeled tokens, summed and divided by num_items.

    During training num_items is the number of labeled tokens in the
    accumulated batch, so the loss is the mean over its tokens; without it
    (eval) the mean over the micro-batch's tokens. Returns (loss, outputs,
    per-token losses [n]).
    """
    import torch.nn.functional as F

    logits, targets, _, _, outputs = labeled_logits(model, batch)
    per_token = F.cross_entropy(logits, targets, reduction="none")
    loss = per_token.sum() / (num_items if num_items is not None else len(per_token))
    return loss, outputs, per_token.detach()


def letter_explanation_loss(model, batch: dict, num_items=None):
    """Per row: 0.5 x cross-entropy on the letter + 0.5 x mean cross-entropy over the tokens after it.

    The batch loss is the sum over rows divided by num_items (the rows of the
    accumulated batch during training; the micro-batch's rows by default). A
    row whose only token after the letter is <|im_end|> gets the completion
    loss. Returns (loss, outputs, stats) where stats holds detached per-row
    letter losses and letter correct, and per-token losses of the tokens after
    the letter with whether each is <|im_end|>.
    """
    import torch
    import torch.nn.functional as F

    logits, targets, rows, first, outputs = labeled_logits(model, batch)
    per_token = F.cross_entropy(logits, targets, reduction="none")
    n_rows = batch["input_ids"].shape[0]
    rest = ~first
    rest_sum = torch.zeros(n_rows, device=per_token.device).index_add(0, rows[rest], per_token[rest])
    rest_count = torch.zeros(n_rows, device=per_token.device).index_add(
        0, rows[rest], torch.ones_like(per_token[rest]))
    letter = per_token[first]  # one per row, in row order
    per_row = 0.5 * letter + 0.5 * rest_sum / rest_count
    loss = per_row.sum() / (num_items if num_items is not None else n_rows)
    letter_logits = logits[first][:, LETTER_IDS]
    stats = {
        "letter": letter.detach(),
        "correct": letter_logits.argmax(-1) == targets[first] - LETTER_IDS[0],
        "rest": per_token[rest].detach(),
        "rest_is_im_end": targets[rest] == IM_END_ID,
    }
    return loss, outputs, stats


OBJECTIVES = ["completion", "letters", "answer-text", "letter-explanation"]


def objective_loss(objective: str, model, batch: dict, num_items=None):
    """(loss, outputs, log sums) for an objective other than completion.

    Log sums map a log field name to (sum, count) tensors over the micro-batch.
    """
    import torch
    import torch.nn.functional as F

    def pair(values, count=None):
        values = values.float()
        return values.sum(), torch.tensor(float(len(values) if count is None else count), device=values.device)

    if objective == "letters":
        loss, outputs, per_row, correct = letter_loss(model, batch, num_items)
        with torch.no_grad():
            # Full-vocabulary loss on the letter and on <|im_end|>, monitored but not trained.
            logits = outputs.logits[:, :2, :].float()
            full = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch["input_ids"][:, -2:].reshape(-1),
                                   reduction="none").view(-1, 2)
        sums = {"letter_loss": pair(per_row[:, 0]), "letter_acc": pair(correct),
                "letter_full_vocab_loss": pair(full[:, 0]), "im_end_loss": pair(full[:, 1])}
    elif objective == "answer-text":
        loss, outputs, per_token = answer_text_loss(model, batch, num_items)
        sums = {"token_loss": pair(per_token)}
    elif objective == "letter-explanation":
        loss, outputs, stats = letter_explanation_loss(model, batch, num_items)
        is_end = stats["rest_is_im_end"]
        sums = {"letter_loss": pair(stats["letter"]), "letter_acc": pair(stats["correct"]),
                "explanation_loss": pair(stats["rest"][~is_end]), "im_end_loss": pair(stats["rest"][is_end])}
    else:
        raise ValueError(f"unknown objective {objective!r}")
    return loss, outputs, sums


def make_trainer_class(objective: str = "completion"):
    if objective != "completion":
        return make_objective_trainer_class(objective)
    return make_completion_trainer_class()


def log_progress(trainer, logs: dict) -> None:
    """Add elapsed time, throughput, ETA and peak GPU memory to a train log line."""
    import torch

    if trainer._t0 is not None and trainer.state.global_step > 0:
        elapsed = time.time() - trainer._t0
        sequences = trainer.state.global_step * trainer.args.train_batch_size * trainer.args.gradient_accumulation_steps
        logs["elapsed_min"] = round(elapsed / 60, 2)
        logs["seq_per_s"] = round(sequences / elapsed, 1)
        logs["eta_min"] = round((trainer.state.max_steps - trainer.state.global_step) * elapsed / trainer.state.global_step / 60, 1)
        logs["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)


def make_objective_trainer_class(objective: str):
    """HF Trainer for the letters, answer-text and letter-explanation objectives.

    num_items_in_batch is set explicitly: the number of rows in the
    accumulated batch for letters and letter-explanation (a mean over rows),
    the number of labeled tokens for answer-text (a mean over tokens). Every
    train and eval log line reports the objective's log sums since the last
    line as means.
    """
    import torch
    from transformers import Trainer

    if objective not in OBJECTIVES[1:]:
        raise ValueError(f"unknown objective {objective!r}")

    class ObjectiveTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._sums = {True: {}, False: {}}  # keyed by model.training
            self._t0 = None

        def _get_num_items_in_batch(self, batch_samples, device):
            # The Trainer calls this for every accumulated training batch
            # (get_batch_samples) and for every eval batch (prediction_step).
            if not batch_samples:
                return None
            if objective == "answer-text":
                count = sum(int((b["labels"] != IGNORE).sum()) for b in batch_samples)
            else:
                count = sum(b["input_ids"].shape[0] for b in batch_samples)
            return torch.tensor(count, device=device)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if self._t0 is None and model.training:
                self._t0 = time.time()
            loss, outputs, sums = objective_loss(objective, model, inputs, num_items_in_batch)
            running = self._sums[model.training]
            for name, (total, count) in sums.items():
                if name in running:
                    running[name] = (running[name][0] + total, running[name][1] + count)
                else:
                    running[name] = (total, count)
            return (loss, outputs) if return_outputs else loss

        def _pop_sums(self, training: bool, prefix: str) -> dict:
            sums, self._sums[training] = self._sums[training], {}
            return {f"{prefix}{name}": round(total.item() / count.item(), 4)
                    for name, (total, count) in sums.items() if count.item() > 0}

        def log(self, logs, start_time=None):
            if "loss" in logs:
                logs.update(self._pop_sums(True, ""))
                log_progress(self, logs)
            if "eval_loss" in logs:
                logs.update(self._pop_sums(False, "eval_"))
            super().log(logs, start_time)

    return ObjectiveTrainer


def make_completion_trainer_class():
    import torch
    from transformers import Trainer

    class CompletionTrainer(Trainer):
        """HF Trainer with a completion-only loss and extra log fields.

        Every train log line also reports, over the steps since the last line,
        the loss on the letter alone, the loss on <|im_end|> alone and the
        letter accuracy; eval lines report the same for the eval set. Train
        lines also carry elapsed time, throughput, ETA and peak GPU memory.
        """

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._sums = {True: None, False: None}  # keyed by model.training
            self._t0 = None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if self._t0 is None and model.training:
                self._t0 = time.time()
            loss, outputs, per_token, correct = completion_loss(model, inputs, num_items_in_batch)
            # Running sums: letter loss, <|im_end|> loss, letter correct, rows.
            row = torch.stack([per_token[:, 0].sum(), per_token[:, 1].sum(), correct.sum().float(),
                               torch.tensor(float(len(correct)), device=correct.device)])
            key = model.training
            self._sums[key] = row if self._sums[key] is None else self._sums[key] + row
            return (loss, outputs) if return_outputs else loss

        def _pop_sums(self, training: bool, prefix: str) -> dict:
            sums, self._sums[training] = self._sums[training], None
            if sums is None:
                return {}
            letter, im_end, correct, rows = sums.tolist()
            return {f"{prefix}letter_loss": round(letter / rows, 4),
                    f"{prefix}im_end_loss": round(im_end / rows, 4),
                    f"{prefix}letter_acc": round(correct / rows, 4)}

        def log(self, logs, start_time=None):
            if "loss" in logs:
                logs.update(self._pop_sums(True, ""))
                log_progress(self, logs)
            if "eval_loss" in logs:
                logs.update(self._pop_sums(False, "eval_"))
            super().log(logs, start_time)

    return CompletionTrainer


def parse_steps(text: str | None) -> list[int]:
    """Parse "10,20,40" into sorted unique positive step numbers; None or "" gives []."""
    if not text:
        return []
    steps = sorted({int(part) for part in text.split(",") if part.strip()})
    if steps and steps[0] < 1:
        raise ValueError(f"--save-steps must be positive, got {text!r}")
    return steps


def save_bf16_snapshot(model, tokenizer, path: Path) -> None:
    """Save a bf16 copy of the model's current weights plus the tokenizer to path.

    Each tensor is copied to the CPU and cast there, so the live (fp32) model
    and its optimizer state are not modified. A tensor shared by two names (the
    tied embedding / LM head) is saved once, as save_pretrained does.
    """
    import torch

    state, seen = {}, set()
    for name, tensor in model.state_dict().items():
        if tensor.data_ptr() in seen:
            continue
        seen.add(tensor.data_ptr())
        state[name] = tensor.detach().to("cpu", torch.bfloat16, copy=True)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path, state_dict=state, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(path)


def make_snapshot_callback(steps: list[int], out: Path, tokenizer):
    """A TrainerCallback that saves a bf16 snapshot to out/steps/step-<n>/ after each listed step."""
    from transformers import TrainerCallback

    wanted = set(steps)

    class SnapshotCallback(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step in wanted and state.is_world_process_zero:
                path = out / "steps" / f"step-{state.global_step}"
                save_bf16_snapshot(model, tokenizer, path)
                print(f"saved snapshot to {path}", flush=True)
            return control

    return SnapshotCallback()


def training_arguments(args, log_dir: Path, steps_per_epoch: int, **overrides):
    """The TrainingArguments for a run; overrides replace single fields (tests run on CPU)."""
    from transformers import TrainingArguments

    if args.optimizer == "adamw":
        schedule = {
            "optim": "adamw_torch",
            "lr_scheduler_type": "cosine",
            "warmup_steps": math.ceil(args.warmup_ratio * (args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs)),
        }
    else:
        schedule = {"optim": "sgd", "lr_scheduler_type": "constant", "warmup_steps": 0}
    fields = dict(
        output_dir=str(log_dir / "trainer"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.micro_batch * 2,
        gradient_accumulation_steps=args.batch_size // args.micro_batch,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        bf16=True,
        gradient_checkpointing=args.gradient_checkpointing,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        prediction_loss_only=True,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy="no",  # only the final model is saved, below
        report_to="none",
        disable_tqdm=True,
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    fields.update(schedule)
    fields.update(overrides)
    return TrainingArguments(**fields)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--train", required=True, help="training JSONL")
    p.add_argument("--eval", required=True, help="dev JSONL; the first --eval-items items are used for eval loss")
    p.add_argument("--out", required=True, help="directory for the final model (bf16) and tokenizer")
    p.add_argument("--log-dir", default=None, help="directory for trainer_state.json and run config (default: --out)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw",
                   help="adamw: AdamW with cosine schedule and warmup; sgd: plain SGD, constant lr, no warmup")
    p.add_argument("--trainable", choices=["all", "blocks"], default="all",
                   help="blocks: freeze the tied embedding / LM head and the final norm")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=64, help="effective batch size in sequences")
    p.add_argument("--micro-batch", type=int, default=16, help="sequences per forward pass; batch-size must be a multiple")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--seed", type=int, default=5300)
    p.add_argument("--eval-items", type=int, default=1000)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps (smoke tests)")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--no-fp32-copy", action="store_true", help="skip saving fp32 master weights to --out/fp32")
    p.add_argument("--limit", type=int, default=None, help="use only the first N training items (smoke tests)")
    p.add_argument("--objective", choices=OBJECTIVES, default="completion",
                   help="training target; see the module docstring")
    p.add_argument("--max-explanation-tokens", type=int, default=256,
                   help="letter-explanation: cut longer explanations here, with no <|im_end|>")
    p.add_argument("--save-steps", default=None,
                   help="comma-separated optimizer steps after which a bf16 snapshot goes to --out/steps/step-<n>/")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    assert args.batch_size % args.micro_batch == 0, "--batch-size must be a multiple of --micro-batch"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    out = Path(args.out)
    log_dir = Path(args.log_dir or args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    t0 = time.time()
    explanations = load_explanations() if args.objective == "letter-explanation" else None
    build = dict(objective=args.objective, explanations=explanations, max_explanation_tokens=args.max_explanation_tokens)
    train_examples, train_stats = build_examples(tokenizer, read_jsonl(args.train, args.limit), args.max_length, **build)
    eval_examples, eval_stats = build_examples(tokenizer, read_jsonl(args.eval, args.eval_items), args.max_length, **build)
    print(f"built examples in {time.time() - t0:.0f}s", flush=True)
    print("train lengths:", json.dumps(train_stats), flush=True)
    print("eval lengths:", json.dumps(eval_stats), flush=True)

    # fp32 master weights; bf16 autocast comes from TrainingArguments(bf16=True).
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False

    frozen = freeze_outside_blocks(model) if args.trainable == "blocks" else []
    steps_per_epoch = math.ceil(len(train_examples) / args.batch_size)
    training_args = training_arguments(args, log_dir, steps_per_epoch)

    pad_id = tokenizer.pad_token_id
    strip = lambda e: {"input_ids": e["input_ids"], "labels": e["labels"]}  # noqa: E731
    trainer = make_trainer_class(args.objective)(
        model=model,
        args=training_args,
        train_dataset=[strip(e) for e in train_examples],
        eval_dataset=[strip(e) for e in eval_examples],
        data_collator=lambda batch: collate_left_padded(batch, pad_id),
    )
    snapshot_steps = parse_steps(args.save_steps)
    if snapshot_steps:
        trainer.add_callback(make_snapshot_callback(snapshot_steps, out, tokenizer))

    groups = decay_groups(model)
    (log_dir / "run_config.json").write_text(json.dumps(
        {"args": vars(args), "train_lengths": train_stats, "eval_lengths": eval_stats,
         "optimizer_steps": trainer.args.max_steps if args.max_steps > 0 else steps_per_epoch,
         "warmup_steps": training_args.warmup_steps, "optim": training_args.optim,
         "lr_scheduler_type": training_args.lr_scheduler_type, "max_grad_norm": training_args.max_grad_norm,
         "frozen": frozen, "decay_groups": {k: len(v) for k, v in groups.items()},
         "no_decay_examples": groups["no_decay"][:8],
         "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}, indent=2))

    # Eval the untouched model first (logged at step 0). The Trainer also runs
    # an eval at the last step, so the final eval loss is in the log history
    # even when the step count is not a multiple of --eval-steps.
    trainer.evaluate()
    trainer.train()
    trainer.state.save_to_json(str(log_dir / "trainer_state.json"))

    # Save the final model: fp32 master weights first (for exact weight
    # updates), then bf16 safetensors plus the tokenizer.
    model = trainer.model
    if not args.no_fp32_copy:
        model.save_pretrained(out / "fp32", safe_serialization=True)
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    print(f"saved model to {out}", flush=True)


if __name__ == "__main__":
    main()
