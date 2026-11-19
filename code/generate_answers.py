"""Generate a free-text answer to each multiple-choice item and parse the letter.

A reference for code/evaluate_model.py, which reads the log-probabilities of
A-D instead of generating. The prompt is prompts.mc_generation_message in one
user turn of Qwen3's chat template, with thinking mode on or off.

Sampling follows Qwen's recommended settings, one sample per item:

    thinking on:  temperature 0.6, top_p 0.95, top_k 20, max_new_tokens 4096
    thinking off: temperature 0.7, top_p 0.8,  top_k 20, max_new_tokens 512

Parsing (parse_answer): drop everything up to and including the last
"</think>"; take the last "Answer: X" (X in A-D, "answer" in any case, X may
sit in parentheses); failing that, the last "answer is X"; failing that, a
reply that is only a letter. Otherwise pred is null, which score.py counts as
wrong.

Output: one JSON line per item, in the split's order (or the sample's order):

    {"id", "pred", "parse", "raw_output", "n_new_tokens", "truncated"}

"parse" names the rule that matched (or null). "truncated" is true when the
output reached max_new_tokens without an end-of-turn token. "<out>.meta.json"
records timing, parse failures, truncations and generated lengths.

Engines:
- generate: HF generate on left-padded batches sorted by prompt length
  (longest first). A batch runs until its longest output ends.
- loop (default): the same sampling in a hand-written decode loop that drops
  finished rows from the batch and its KV cache, and decodes with an attention
  function that does not copy the KV heads (gqa_decode_attention). On one A100
  this is several times faster than generate for thinking-on outputs.

--sample N draws N items with random.Random(5300).sample over the split's
items in file order and writes their ids to "<out>.sample_ids.txt".

Usage:
    CUDA_VISIBLE_DEVICES=0 python code/generate_answers.py --model Qwen/Qwen3-1.7B \\
        --split data/splits/medqa_dev.jsonl --thinking off --out runs/x/medqa_dev.gen-off.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts  # noqa: E402

SAMPLE_SEED = 5300
TORCH_SEED = 5300

SAMPLING = {
    "on": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 4096},
    "off": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 512},
}

THINK_END = "</think>"
ANSWER_LINE = re.compile(r"(?i:answer):\s*\(?([A-D])\b")
ANSWER_IS = re.compile(r"(?i:answer is)\s*\(?([A-D])\b")
BARE_LETTER = re.compile(r"\(?([A-D])\)?\.?")


def parse_answer(text: str) -> tuple[int | None, str | None]:
    """Return (answer index 0-3 or None, name of the rule that matched or None)."""
    if THINK_END in text:
        text = text.rsplit(THINK_END, 1)[1]
    for name, pattern in (("answer_line", ANSWER_LINE), ("answer_is", ANSWER_IS)):
        matches = pattern.findall(text)
        if matches:
            return prompts.LETTERS.index(matches[-1]), name
    match = BARE_LETTER.fullmatch(text.strip())
    if match:
        return prompts.LETTERS.index(match.group(1)), "bare_letter"
    return None, None


def sample_items(items: list[dict], n: int, seed: int = SAMPLE_SEED) -> list[dict]:
    """n items drawn with random.Random(seed).sample, in the sampled order."""
    return random.Random(seed).sample(items, n)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def generation_prompt(tokenizer, item: dict, thinking: bool) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompts.mc_generation_message(item)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def cut_at_eos(ids: list[int], eos_ids: set[int]) -> tuple[list[int], bool]:
    """Generated ids up to (not including) the first end token; whether one was found."""
    for position, token in enumerate(ids):
        if token in eos_ids:
            return ids[:position], True
    return ids, False


def run_generate(model, tokenizer, seqs, gen_config, batch_size, eos_ids, log):
    import torch

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    outputs: list[list[int] | None] = [None] * len(seqs)
    for batch_no, start in enumerate(range(0, len(order), batch_size)):
        batch = order[start: start + batch_size]
        width = max(len(seqs[i]) for i in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, i in enumerate(batch):
            input_ids[row, width - len(seqs[i]):] = torch.tensor(seqs[i])
            attention_mask[row, width - len(seqs[i]):] = 1
        torch.manual_seed(TORCH_SEED + batch_no)
        t0 = time.time()
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids.to(model.device),
                attention_mask=attention_mask.to(model.device),
                generation_config=gen_config,
            )
        new = generated[:, width:].cpu().tolist()
        for row, i in enumerate(batch):
            outputs[i] = new[row]
        steps = generated.shape[1] - width
        log(f"batch {batch_no + 1}: {len(batch)} items, {steps} steps, {time.time() - t0:.0f}s")
    return outputs


def gqa_decode_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """Attention that skips copying the KV heads when decoding one token.

    The stock SDPA path repeats every key/value head num_key_value_groups times
    whenever there is a padding mask, which copies the whole KV cache twice per
    layer per step. For a single query token we instead group the query heads
    under their KV head and use plain matmuls. Prefill goes to the stock SDPA.
    """
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    batch, n_heads, q_len, head_dim = query.shape
    if q_len != 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    n_kv, kv_len = key.shape[1], key.shape[2]
    groups = n_heads // n_kv
    # Scores in float32 straight out of the bf16 matmul, as SDPA's kernels keep them.
    grouped = query.reshape(batch * n_kv, groups, head_dim)
    scores = torch.bmm(grouped, key.reshape(batch * n_kv, kv_len, head_dim).transpose(1, 2), out_dtype=torch.float32)
    scores = scores.view(batch, n_kv, groups, kv_len) * scaling
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attention_mask[..., -kv_len:], float("-inf"))
        else:
            scores = scores + attention_mask[..., -kv_len:].float()
    probs = torch.softmax(scores, dim=-1).to(value.dtype)
    out = torch.matmul(probs, value)  # [batch, n_kv, groups, head_dim]
    return out.reshape(batch, 1, n_heads, head_dim), None


def use_gqa_decode_attention(model) -> None:
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register("gqa_decode", gqa_decode_attention)
    AttentionMaskInterface.register("gqa_decode", sdpa_mask)
    model.set_attn_implementation("gqa_decode")


def run_loop(model, tokenizer, seqs, settings, batch_size, eos_ids, log, compact_every=16):
    """Sample batches of left-padded prompts with a hand-written decode loop.

    Same sampling as HF generate (temperature, then top-k, then top-p, then a
    multinomial draw). Every compact_every steps, rows that have finished are
    dropped from the batch and the KV cache, so a batch's cost shrinks as its
    outputs end; it still runs until its longest output ends.
    """
    import torch
    from transformers import DynamicCache
    from transformers.generation.logits_process import (
        LogitsProcessorList,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    warpers = LogitsProcessorList([
        TemperatureLogitsWarper(settings["temperature"]),
        TopKLogitsWarper(settings["top_k"]),
        TopPLogitsWarper(settings["top_p"]),
    ])
    max_new = settings["max_new_tokens"]
    device = model.device
    eos = torch.tensor(sorted(eos_ids), device=device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    outputs: list[list[int] | None] = [None] * len(seqs)

    for batch_no, start in enumerate(range(0, len(order), batch_size)):
        batch = order[start: start + batch_size]
        t0 = time.time()
        torch.manual_seed(TORCH_SEED + batch_no)
        width = max(len(seqs[i]) for i in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, i in enumerate(batch):
            input_ids[row, width - len(seqs[i]):] = torch.tensor(seqs[i])
            attention_mask[row, width - len(seqs[i]):] = 1
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)

        cache = DynamicCache(config=model.config)
        with torch.inference_mode():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits[:, -1, :]
            next_pos = position_ids[:, -1] + 1
            rows = torch.tensor(batch, device=device)  # item index of each live row
            tokens = torch.empty((len(batch), 0), dtype=torch.long, device=device)
            done = torch.zeros(len(batch), dtype=torch.bool, device=device)
            for step in range(max_new):
                scores = warpers(None, logits.float())
                token = torch.multinomial(torch.softmax(scores, dim=-1), 1).squeeze(1)
                tokens = torch.cat([tokens, token.unsqueeze(1)], dim=1)
                done |= torch.isin(token, eos)
                last = step == max_new - 1
                if last or (step + 1) % compact_every == 0:
                    finished = done.nonzero().squeeze(1).tolist()
                    for row in finished:
                        outputs[int(rows[row])] = tokens[row].tolist()
                    if last or len(finished) == len(rows):
                        for row in range(len(rows)):
                            if not done[row]:
                                outputs[int(rows[row])] = tokens[row].tolist()
                        break
                    if finished:
                        keep = (~done).nonzero().squeeze(1)
                        cache.batch_select_indices(keep)
                        rows, tokens, token = rows[keep], tokens[keep], token[keep]
                        attention_mask, next_pos, done = attention_mask[keep], next_pos[keep], done[keep]
                attention_mask = torch.cat([attention_mask, attention_mask.new_ones((len(rows), 1))], dim=1)
                logits = model(
                    input_ids=token.unsqueeze(1),
                    attention_mask=attention_mask,
                    position_ids=next_pos.unsqueeze(1),
                    past_key_values=cache,
                    use_cache=True,
                ).logits[:, -1, :]
                next_pos = next_pos + 1
        del cache
        log(f"batch {batch_no + 1}/{-(-len(order) // batch_size)}: {len(batch)} items, "
            f"{step + 1} steps, {time.time() - t0:.0f}s")
    return outputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model id or local path")
    parser.add_argument("--split", required=True, help="evaluation split JSONL")
    parser.add_argument("--thinking", required=True, choices=["on", "off"])
    parser.add_argument("--out", required=True, help="output prediction JSONL")
    parser.add_argument("--sample", type=int, help=f"score N items drawn with random.Random({SAMPLE_SEED}).sample")
    parser.add_argument("--limit", type=int, help="score only the first N items (after sampling); for timing")
    parser.add_argument("--max-new-tokens", type=int, help="default: 4096 thinking on, 512 thinking off")
    parser.add_argument("--batch-size", type=int, default=128, help="items per batch")
    parser.add_argument("--engine", choices=["generate", "loop"], default="loop")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.name.removesuffix(".jsonl")

    def log(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    items = read_jsonl(args.split)
    if args.sample:
        items = sample_items(items, args.sample)
        out.with_name(stem + ".sample_ids.txt").write_text("".join(item["id"] + "\n" for item in items))
    if args.limit:
        items = items[: args.limit]

    settings = dict(SAMPLING[args.thinking])
    if args.max_new_tokens:
        settings["max_new_tokens"] = args.max_new_tokens
    thinking = args.thinking == "on"

    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(args.device)
    model.eval()
    load_seconds = time.time() - start

    eos_ids = {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id}
    if tokenizer.pad_token_id is not None:
        eos_ids.add(tokenizer.pad_token_id)
    gen_config = GenerationConfig(
        do_sample=True,
        temperature=settings["temperature"],
        top_p=settings["top_p"],
        top_k=settings["top_k"],
        max_new_tokens=settings["max_new_tokens"],
        eos_token_id=sorted(eos_ids),
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    )

    seqs = [
        tokenizer.encode(generation_prompt(tokenizer, item, thinking), add_special_tokens=False)
        for item in items
    ]
    log(f"{len(items)} items, thinking {args.thinking}, engine {args.engine}, {settings}")
    gen_start = time.time()
    if args.engine == "generate":
        outputs = run_generate(model, tokenizer, seqs, gen_config, args.batch_size, eos_ids, log)
    else:
        use_gqa_decode_attention(model)
        outputs = run_loop(model, tokenizer, seqs, settings, args.batch_size, eos_ids, log)
    gen_seconds = time.time() - gen_start

    rows = []
    for item, ids in zip(items, outputs):
        kept, ended = cut_at_eos(ids, eos_ids)
        text = tokenizer.decode(kept, skip_special_tokens=False)
        pred, rule = parse_answer(text)
        rows.append({
            "id": item["id"],
            "pred": pred,
            "parse": rule,
            "raw_output": text,
            "n_new_tokens": len(kept) + int(ended),
            "truncated": not ended and len(ids) >= settings["max_new_tokens"],
        })
    total_seconds = time.time() - start

    with out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    lengths = [row["n_new_tokens"] for row in rows]
    correct = sum(row["pred"] == item["answer"] for row, item in zip(rows, items))
    meta = {
        "model": args.model,
        "split": args.split,
        "sample": args.sample,
        "thinking": args.thinking,
        "engine": args.engine,
        "sampling": settings,
        "torch_seed": TORCH_SEED,
        "n": len(rows),
        "load_seconds": round(load_seconds, 1),
        "generate_seconds": round(gen_seconds, 1),
        "total_seconds": round(total_seconds, 1),
        "items_per_second": round(len(rows) / gen_seconds, 3),
        "generated_tokens_per_second": round(sum(lengths) / gen_seconds, 1),
        "accuracy": correct / len(rows),
        "parse_failures": sum(row["pred"] is None for row in rows),
        "parse_rules": dict(Counter(str(row["parse"]) for row in rows)),
        "truncated": sum(row["truncated"] for row in rows),
        "truncated_with_pred": sum(row["truncated"] and row["pred"] is not None for row in rows),
        "new_tokens_mean": round(statistics.mean(lengths), 1),
        "new_tokens_median": statistics.median(lengths),
        "new_tokens_max": max(lengths),
    }
    out.with_name(stem + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"accuracy {100 * meta['accuracy']:.2f}% on {len(rows)} items; parse failures {meta['parse_failures']}, "
        f"truncated {meta['truncated']}; mean length {meta['new_tokens_mean']}; "
        f"generation {gen_seconds:.0f}s ({meta['items_per_second']} items/s)")


if __name__ == "__main__":
    main()
