"""Score a causal language model on an evaluation split in the MC, cloze or verify format.

Writes one JSON line per item, in the split's order:

    {"id": ..., "pred": 0-3, "scores": [4 floats]}               # --format mc
    {"id": ..., "pred": 0-3, "scores": [...], "raw_scores": [...]}  # --format cloze
    {"id": ..., "pred": 0-3, "scores": [4 floats]}               # --format verify

and then prints the accuracy with code/score.py's functions. A small
"<out>.meta.json" next to the predictions records the model, split, format,
item count and wall-clock time.

Multiple-choice format: one forward pass on prompts.mc_prompt(tok, item). The
scores are the log-probabilities of the tokens "A", "B", "C", "D" at the last
position, from a log-softmax over the full vocabulary. pred is the argmax.

Cloze format (OLMES): for each option, the sum of the log-probabilities of the
continuation tokens of prompts.cloze_prompt(item) + continuation, given the
prompt. "raw_scores" holds these sums; "scores" divides each by the
continuation's length in characters (including its leading space), and pred is
the argmax of "scores".

Verify format: four forward passes per item, one on
prompts.verify_prompt(tok, item, option) for each option. An option's score is
log p("Yes") - log p("No") at the first answer token (log-softmax over the full
vocabulary); pred is the argmax over the four options. The meta adds the
probability mass on Yes + No (mean and median over options) and the share of
gold and of non-gold options whose score is above 0, i.e. that the model calls
correct.

Cloze tokenization: we tokenize the prompt alone and the prompt plus the
continuation as one string. When the prompt's tokens are a prefix of the joint
tokens (the normal case: the prompt ends in "Answer:" and the continuation
starts with a space, which Qwen's pre-tokenizer always splits on), the
continuation tokens are the remaining joint tokens. Otherwise we fall back to
the prompt tokens followed by the continuation tokenized on its own, and count
how often that happened.

Batching: items are sorted by length (longest first, so an out-of-memory error
shows up in the first batch) and left-padded; position ids skip the padding.
Only the last few positions' logits are computed (logits_to_keep).

Usage:
    CUDA_VISIBLE_DEVICES=0 python code/evaluate_model.py --model Qwen/Qwen3-1.7B \\
        --split data/splits/medqa_dev.jsonl --format mc --out runs/x/medqa_dev.mc.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts  # noqa: E402
import score  # noqa: E402

DEFAULT_BATCH_SIZE = {"mc": 64, "cloze": 32, "verify": 32}
# Upper bound on padded tokens in one forward pass (sequences x longest length).
DEFAULT_MAX_TOKENS = 64 * 1024
# Cloze rows per float32 log-softmax chunk.
LOGSOFTMAX_ROWS = 16


def load_model(model_name_or_path: str, device: str = "cuda"):
    """Load the model (bf16, sdpa, eval mode) and its tokenizer.

    Kept separate so a later step (e.g. grafting part of a fine-tuning update
    onto the base weights) can modify the model before it is scored.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def make_batches(lengths: list[int], batch_size: int, max_tokens: int) -> list[list[int]]:
    """Group indices into batches of similar length, longest first.

    A batch holds at most batch_size entries and at most max_tokens padded
    tokens (entries x longest length); a single over-long entry still gets its
    own batch.
    """
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches, current = [], []
    for i in order:
        longest = lengths[current[0]] if current else lengths[i]
        if current and (len(current) >= batch_size or (len(current) + 1) * longest > max_tokens):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def left_pad(seqs: list[list[int]], pad_id: int, device: str):
    """Left-pad token id lists; return input_ids, attention_mask, position_ids."""
    width = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, seq in enumerate(seqs):
        input_ids[row, width - len(seq):] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, width - len(seq):] = 1
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    return input_ids.to(device), attention_mask.to(device), position_ids.to(device)


def pad_id_of(tokenizer) -> int:
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def letter_token_ids(tokenizer) -> list[int]:
    """Token ids of "A".."D"; each letter must be a single token."""
    ids = []
    for letter in prompts.LETTERS:
        tokens = tokenizer.encode(letter, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"letter {letter!r} is {len(tokens)} tokens, expected 1")
        ids.append(tokens[0])
    return ids


def yes_no_token_ids(tokenizer) -> tuple[int, int]:
    """Token ids of "Yes" and "No"; each must be a single token."""
    ids = []
    for word in ("Yes", "No"):
        tokens = tokenizer.encode(word, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"{word!r} is {len(tokens)} tokens, expected 1")
        ids.append(tokens[0])
    return ids[0], ids[1]


@torch.inference_mode()
def score_mc(model, tokenizer, items, batch_size, max_tokens=DEFAULT_MAX_TOKENS, device="cuda"):
    """Log-probabilities of A-D after the MC prompt: a list of 4-float lists per item."""
    letters = torch.tensor(letter_token_ids(tokenizer), device=device)
    seqs = [
        tokenizer.encode(prompts.mc_prompt(tokenizer, item), add_special_tokens=False)
        for item in items
    ]
    scores: list[list[float] | None] = [None] * len(items)
    for batch in make_batches([len(s) for s in seqs], batch_size, max_tokens):
        input_ids, attention_mask, position_ids = left_pad([seqs[i] for i in batch], pad_id_of(tokenizer), device)
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            logits_to_keep=1,
        ).logits[:, -1, :]
        logprobs = torch.log_softmax(logits.float(), dim=-1)[:, letters].cpu().tolist()
        for i, row in zip(batch, logprobs):
            scores[i] = row
    return scores


def cloze_tokens(tokenizer, prompt: str, continuation: str) -> tuple[list[int], list[int], bool]:
    """Split prompt + continuation into (prompt tokens, continuation tokens).

    Returns a flag that is True when the joint tokenization did not start with
    the prompt's own tokens and the fallback (separate tokenization) was used.
    """
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    joint_ids = tokenizer.encode(prompt + continuation, add_special_tokens=False)
    n = len(prompt_ids)
    if joint_ids[:n] == prompt_ids and len(joint_ids) > n:
        return prompt_ids, joint_ids[n:], False
    return prompt_ids, tokenizer.encode(continuation, add_special_tokens=False), True


@torch.inference_mode()
def score_cloze(model, tokenizer, items, batch_size, max_tokens=DEFAULT_MAX_TOKENS, device="cuda"):
    """Per item: (raw sums of continuation log-probs, per-character scores), and the fallback count."""
    seqs, cont_lens, char_lens = [], [], []
    fallbacks = 0
    for item in items:
        prompt = prompts.cloze_prompt(item)
        for continuation in prompts.cloze_continuations(item):
            prompt_ids, cont_ids, fell_back = cloze_tokens(tokenizer, prompt, continuation)
            fallbacks += fell_back
            seqs.append(prompt_ids + cont_ids)
            cont_lens.append(len(cont_ids))
            char_lens.append(len(continuation))

    raw = [0.0] * len(seqs)
    # Batch by sequence; batch_size counts items, and each item has 4 sequences.
    for batch in make_batches([len(s) for s in seqs], 4 * batch_size, max_tokens):
        input_ids, attention_mask, position_ids = left_pad([seqs[i] for i in batch], pad_id_of(tokenizer), device)
        lens = torch.tensor([cont_lens[i] for i in batch], device=device)
        # With left padding every continuation sits at the end of its row. The
        # last k = max_len + 1 positions' logits predict the last max_len tokens.
        k = int(lens.max()) + 1
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            logits_to_keep=k,
        ).logits
        targets = input_ids[:, -(k - 1):]
        # The float32 log-softmax over the vocabulary is the largest tensor here,
        # so compute it a few rows at a time.
        token_logprobs = torch.cat([
            torch.log_softmax(logits[rows, :-1].float(), dim=-1)
            .gather(-1, targets[rows].unsqueeze(-1))
            .squeeze(-1)
            for rows in torch.arange(len(batch), device=device).split(LOGSOFTMAX_ROWS)
        ])
        # Keep only each row's own continuation tokens (its last cont_len targets).
        positions = torch.arange(k - 1, device=device)
        mask = positions.unsqueeze(0) >= (k - 1 - lens).unsqueeze(1)
        sums = (token_logprobs * mask).sum(dim=-1).cpu().tolist()
        for i, value in zip(batch, sums):
            raw[i] = value

    raw_scores = [raw[4 * j: 4 * j + 4] for j in range(len(items))]
    norm_scores = [
        [raw[4 * j + o] / char_lens[4 * j + o] for o in range(4)] for j in range(len(items))
    ]
    return raw_scores, norm_scores, fallbacks


@torch.inference_mode()
def score_verify(model, tokenizer, items, batch_size, max_tokens=DEFAULT_MAX_TOKENS, device="cuda"):
    """Per item: four log p(Yes) - log p(No) scores and four Yes + No probability masses."""
    yes_no = torch.tensor(yes_no_token_ids(tokenizer), device=device)
    seqs = [
        tokenizer.encode(prompts.verify_prompt(tokenizer, item, option), add_special_tokens=False)
        for item in items
        for option in item["options"]
    ]
    diffs, masses = [0.0] * len(seqs), [0.0] * len(seqs)
    # batch_size counts items, and each item has 4 sequences.
    for batch in make_batches([len(s) for s in seqs], 4 * batch_size, max_tokens):
        input_ids, attention_mask, position_ids = left_pad([seqs[i] for i in batch], pad_id_of(tokenizer), device)
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            logits_to_keep=1,
        ).logits[:, -1, :]
        logprobs = torch.log_softmax(logits.float(), dim=-1)[:, yes_no]
        diff = (logprobs[:, 0] - logprobs[:, 1]).cpu().tolist()
        mass = logprobs.exp().sum(-1).cpu().tolist()
        for i, d, m in zip(batch, diff, mass):
            diffs[i], masses[i] = d, m
    scores = [diffs[4 * j: 4 * j + 4] for j in range(len(items))]
    item_masses = [masses[4 * j: 4 * j + 4] for j in range(len(items))]
    return scores, item_masses


def argmax(values: list[float]) -> int | None:
    """Index of the largest value; None if any value is NaN."""
    if any(math.isnan(v) for v in values):
        return None
    return max(range(len(values)), key=lambda i: values[i])


def predict(model, tokenizer, items, fmt, batch_size, max_tokens=DEFAULT_MAX_TOKENS, device="cuda"):
    """Score items in one format; return the prediction rows and format-specific stats."""
    extra = {}
    if fmt == "mc":
        scores = score_mc(model, tokenizer, items, batch_size, max_tokens, device)
        rows = [{"id": item["id"], "pred": argmax(s), "scores": s} for item, s in zip(items, scores)]
        # How much probability the model puts on the four letters at all. The
        # argmax over A-D is taken either way, but a small mass means the model
        # wanted to start its reply with something other than a letter.
        masses = sorted(sum(math.exp(v) for v in s) for s in scores)
        extra["letter_mass_mean"] = sum(masses) / len(masses)
        extra["letter_mass_median"] = masses[len(masses) // 2]
    elif fmt == "verify":
        scores, item_masses = score_verify(model, tokenizer, items, batch_size, max_tokens, device)
        rows = [{"id": item["id"], "pred": argmax(s), "scores": s} for item, s in zip(items, scores)]
        extra.update(verify_stats(items, scores, item_masses))
    else:
        raw_scores, scores, fallbacks = score_cloze(model, tokenizer, items, batch_size, max_tokens, device)
        rows = [
            {"id": item["id"], "pred": argmax(s), "scores": s, "raw_scores": r}
            for item, s, r in zip(items, scores, raw_scores)
        ]
        extra["tokenization_fallbacks"] = fallbacks
    return rows, extra


def verify_stats(items, scores, item_masses) -> dict:
    """Yes + No mass over all options, and how often gold / non-gold options score above 0."""
    masses = sorted(m for row in item_masses for m in row)
    gold_yes, other_yes, n_other = 0, 0, 0
    for item, row in zip(items, scores):
        for option, value in enumerate(row):
            if option == item["answer"]:
                gold_yes += value > 0
            else:
                other_yes += value > 0
                n_other += 1
    return {
        "yes_no_mass_mean": sum(masses) / len(masses),
        "yes_no_mass_median": masses[len(masses) // 2],
        "share_yes_gold": gold_yes / len(items),
        "share_yes_non_gold": other_yes / n_other,
    }


def write_predictions(out, items, rows, info: dict, extra: dict) -> dict:
    """Write the prediction JSONL and its .meta.json, print a summary, return the meta.

    info holds model, split, format, n, batch_size, load_seconds and
    total_seconds; extra is appended to the meta after the accuracy fields.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    gold = {item["id"]: int(item["answer"]) for item in items}
    preds = score.load_pred(out, gold)
    correct = score.correct_vector(gold, preds)
    low, high = score.bootstrap_ci(correct)
    pred_counts = Counter("ABCD"[p] if p >= 0 else "none" for p in preds.tolist())
    meta = {
        **info,
        "accuracy": score.accuracy(correct),
        "ci95": [low, high],
        "pred_distribution": dict(sorted(pred_counts.items())),
        **extra,
    }
    out.with_name(out.name.removesuffix(".jsonl") + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    fmt = info["format"]
    print(f"{fmt} {info['split']} n={len(items)}: accuracy {100 * meta['accuracy']:.2f}% "
          f"(95% CI {100 * low:.2f}-{100 * high:.2f}), {info['total_seconds']:.0f}s total, "
          f"{info['load_seconds']:.0f}s loading")
    print(f"predicted letters: {meta['pred_distribution']}")
    if fmt == "mc":
        print(f"probability mass on A-D: mean {extra['letter_mass_mean']:.3f}, median {extra['letter_mass_median']:.3f}")
    elif fmt == "verify":
        print(f"probability mass on Yes+No: mean {extra['yes_no_mass_mean']:.3f}, median {extra['yes_no_mass_median']:.3f}; "
              f"score > 0 for {100 * extra['share_yes_gold']:.1f}% of gold and "
              f"{100 * extra['share_yes_non_gold']:.1f}% of non-gold options")
    else:
        print(f"cloze tokenization fallbacks: {extra['tokenization_fallbacks']}")
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model id or local path")
    parser.add_argument("--split", required=True, help="evaluation split JSONL")
    parser.add_argument("--format", required=True, choices=["mc", "cloze", "verify"])
    parser.add_argument("--out", required=True, help="output prediction JSONL")
    parser.add_argument("--limit", type=int, help="score only the first N items")
    parser.add_argument("--batch-size", type=int, help="items per forward pass (default: 64 mc, 32 cloze, 32 verify)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="padded tokens per forward pass")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    items = read_jsonl(args.split)
    if args.limit:
        items = items[: args.limit]
    batch_size = args.batch_size or DEFAULT_BATCH_SIZE[args.format]

    start = time.time()
    model, tokenizer = load_model(args.model, args.device)
    load_seconds = time.time() - start

    rows, extra = predict(model, tokenizer, items, args.format, batch_size, args.max_tokens, args.device)
    total_seconds = time.time() - start

    info = {
        "model": args.model,
        "split": args.split,
        "format": args.format,
        "n": len(items),
        "batch_size": batch_size,
        "load_seconds": round(load_seconds, 1),
        "total_seconds": round(total_seconds, 1),
    }
    write_predictions(args.out, items, rows, info, extra)


if __name__ == "__main__":
    main()
