"""Magnitude-ranked grafting and a budget sweep.

A graft adds part of the fine-tuning update back onto the base model:

    theta_graft = theta_base + m * (theta_ft - theta_base)

where the binary mask m keeps the k parameters with the largest
|theta_ft - theta_base| over the whole model, k = round(fraction * total).
Nothing is retrained.

This mask is the one Panigrahi et al. (2023) start from before learning
theirs; here it is used as is, ranked over the whole model as in their code.

Parameters are taken from model.named_parameters(), which lists a shared
tensor once. Qwen3-1.7B ties its input embedding and LM head, so that
151,936 x 2,048 matrix is ranked and counted once (as model.embed_tokens).

Exact threshold: |delta| is fp32 and non-negative, so its IEEE-754 bit pattern,
read as an int32, sorts the same way as the value. A bisection over that
integer range, counting how many entries are >= the midpoint, finds the k-th
largest value exactly in about 31 passes, without sorting 1.7B numbers.

Ties: every entry strictly above the threshold is grafted. If that leaves room,
entries equal to the threshold are taken in a fixed order (parameters in
named_parameters() order, then row-major within each tensor) until exactly k
entries are grafted.

The delta is computed in fp32 from the fine-tuned fp32 master weights and the
base weights upcast to fp32 (fine-tuning started from exactly those values).
Each graft is built in fp32 and cast to the base model's dtype (bf16), so base,
fine-tuned and grafted models are all scored at the same precision. When the
fine-tuned model is passed to apply_graft, a grafted entry takes the
fine-tuned value itself rather than base + delta: the two are equal in exact
arithmetic, but base + (ft - base) can be off by one fp32 ulp, and at full
budget that left 621 bf16 entries different from the saved checkpoint. A
grafted entry whose update is smaller than half a bf16 step rounds back to the
base value; graft-B.breakdown.json counts these.

Eligible parameters (--eligible): "all" (default) ranks every parameter as
above; "blocks" ranks, counts and budgets only the transformer blocks
(model.layers.*), leaving the tied embedding / LM head and the final norm at
their base values, as Panigrahi et al. (2023) do for a model fine-tuned with
those tensors frozen. A budget is then a fraction of the eligible parameters
(1,409,408,000 in Qwen3-1.7B).

Sweep usage (the delta and its ranking are computed once per process):

    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python code/graft.py \\
        --base Qwen/Qwen3-1.7B --ft checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32 \\
        --budgets 1e-5 1e-4 1e-3 1e-2 1e-1 \\
        --splits data/splits/medmcqa_dev.jsonl data/splits/medqa_dev.jsonl \\
        --formats mc cloze --out-dir runs/2026-11-18-graft-magnitude

For each budget B, split S and format F it writes S.F.graft-B.jsonl and
S.F.graft-B.meta.json (as evaluate_model.py does), plus graft-B.breakdown.json:
the threshold, the grafted count, and where the grafted entries sit, per layer
index, per module type and per tensor, how many grafted entries round back to
the base value in bf16, and which rows of the tied embedding / LM head matrix
receive grafted entries. B is spelled as given on the command line.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_model  # noqa: E402

FLOAT32_INF_BITS = 0x7F800000


@dataclass
class Threshold:
    """Where the top-k cut falls, and how ties at the cut are resolved."""

    fraction: float
    total: int  # parameters ranked (shared tensors once)
    k: int  # parameters grafted
    value: float  # the k-th largest |delta| (inf when k == 0)
    bits: int  # value's fp32 bit pattern as an int
    n_above: int  # entries with |delta| > value, all grafted
    n_tied: int  # entries with |delta| == value
    n_tied_taken: int  # of those, how many are grafted (k - n_above)


def weight_delta(base_model, ft_model) -> dict[str, torch.Tensor]:
    """theta_ft - theta_base in fp32, one entry per distinct parameter tensor.

    named_parameters() skips repeated tensors, so tied weights appear once
    (under the first name that owns them).
    """
    base = dict(base_model.named_parameters())
    ft = dict(ft_model.named_parameters())
    if base.keys() != ft.keys():
        only_base = sorted(base.keys() - ft.keys())
        only_ft = sorted(ft.keys() - base.keys())
        raise ValueError(f"parameter names differ: only in base {only_base[:5]}, only in ft {only_ft[:5]}")
    deltas = {}
    with torch.no_grad():
        for name, p in base.items():
            q = ft[name]
            if p.shape != q.shape:
                raise ValueError(f"{name}: base shape {tuple(p.shape)} != ft shape {tuple(q.shape)}")
            deltas[name] = q.detach().to(device=p.device, dtype=torch.float32) - p.detach().float()
    return deltas


BLOCK_PREFIX = "model.layers."  # Qwen3 transformer blocks


def eligible_deltas(deltas: dict[str, torch.Tensor], eligible: str = "all") -> dict[str, torch.Tensor]:
    """The deltas the mask may touch: all of them, or only the transformer blocks'."""
    if eligible == "all":
        return deltas
    if eligible == "blocks":
        return {name: d for name, d in deltas.items() if name.startswith(BLOCK_PREFIX)}
    raise ValueError(f"eligible must be 'all' or 'blocks', got {eligible!r}")


def _abs_bits(delta: torch.Tensor) -> torch.Tensor:
    """|delta| as int32 bit patterns; their order matches the order of |delta|."""
    if delta.dtype != torch.float32:
        raise TypeError(f"deltas must be float32, got {delta.dtype}")
    return delta.contiguous().view(torch.int32) & 0x7FFFFFFF


def _count_at_least(deltas: dict[str, torch.Tensor], bits: int) -> int:
    return sum(int((_abs_bits(d) >= bits).sum()) for d in deltas.values())


def _bits_to_float(bits: int) -> float:
    return float(torch.tensor([bits], dtype=torch.int32).view(torch.float32)[0])


def kth_largest_bits(deltas: dict[str, torch.Tensor], k: int) -> int:
    """fp32 bit pattern of the exact k-th largest |delta| over all tensors (1 <= k <= total)."""
    # Largest t with count(|delta| >= t) >= k. count(>= 0) = total >= k, so lo
    # starts valid; NaN patterns lie above +inf and are never selected unless
    # nothing else is left.
    lo, hi = 0, FLOAT32_INF_BITS
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _count_at_least(deltas, mid) >= k:
            lo = mid
        else:
            hi = mid - 1
    return lo


def magnitude_threshold(deltas: dict[str, torch.Tensor], fraction: float) -> Threshold:
    """The exact global k-th largest |delta|, k = round(fraction * total).

    round() is Python's (half to even); k is clamped to [0, total].
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    total = sum(d.numel() for d in deltas.values())
    k = min(max(int(round(fraction * total)), 0), total)
    if k == 0:
        return Threshold(fraction, total, 0, float("inf"), FLOAT32_INF_BITS, 0, 0, 0)

    lo = kth_largest_bits(deltas, k)
    n_at_least = _count_at_least(deltas, lo)
    n_above = _count_at_least(deltas, lo + 1)
    return Threshold(
        fraction=fraction,
        total=total,
        k=k,
        value=_bits_to_float(lo),
        bits=lo,
        n_above=n_above,
        n_tied=n_at_least - n_above,
        n_tied_taken=k - n_above,
    )


def graft_masks(deltas: dict[str, torch.Tensor], threshold: Threshold):
    """Yield (name, bool mask) per tensor; the masks hold exactly threshold.k True entries."""
    remaining = threshold.n_tied_taken
    for name, delta in deltas.items():
        if threshold.k == 0:
            yield name, torch.zeros_like(delta, dtype=torch.bool)
            continue
        bits = _abs_bits(delta)
        mask = bits > threshold.bits
        if remaining > 0:
            tied = bits == threshold.bits
            n = int(tied.sum())
            if n <= remaining:
                mask |= tied
                remaining -= n
            elif n > 0:
                flat = tied.flatten()
                take = flat & (flat.cumsum(0) <= remaining)
                mask |= take.view_as(tied)
                remaining = 0
        yield name, mask
    if remaining != 0:
        raise RuntimeError(f"{remaining} tied entries left over; deltas changed since the threshold was computed")


def apply_graft(base_model, deltas: dict[str, torch.Tensor], threshold: Threshold, inplace: bool = False,
                ft_model=None):
    """Return base_model with the masked update added (a deep copy unless inplace).

    Built in fp32, then cast to the base model's dtype. With ft_model, grafted
    entries take the fine-tuned value directly (exactly base + delta, without
    the fp32 rounding of that sum).
    """
    model = base_model if inplace else copy.deepcopy(base_model)
    params = dict(model.named_parameters())
    ft = dict(ft_model.named_parameters()) if ft_model is not None else None
    with torch.no_grad():
        for name, mask in graft_masks(deltas, threshold):
            p = params[name]
            b = p.float()
            if ft is not None:
                target = ft[name].detach().to(device=p.device, dtype=torch.float32)
            else:
                target = b + deltas[name]
            p.copy_(torch.where(mask, target, b).to(p.dtype))
    return model


_LAYER = re.compile(r"\.layers\.(\d+)\.")


def module_type(name: str) -> str:
    """Short module type of a parameter name, e.g. q_proj, input_layernorm, embed_tokens."""
    parts = name.split(".")
    leaf = parts[-2] if parts[-1] in ("weight", "bias") and len(parts) > 1 else parts[-1]
    if leaf == "norm" and not _LAYER.search(name):
        return "final_norm"
    return leaf


def layer_index(name: str) -> str:
    match = _LAYER.search(name)
    return match.group(1) if match else "none"


def graft_breakdown(
    deltas: dict[str, torch.Tensor],
    threshold: Threshold,
    base_model=None,
    grafted_model=None,
    watch_rows: dict[int, str] | None = None,
    top_rows: int = 20,
    masks=None,
) -> dict:
    """Where the grafted entries sit: per tensor, per layer index, per module type.

    With base_model and grafted_model, also counts grafted entries whose value
    in the grafted model equals the base value (the update rounded away in the
    cast to bf16). For the embedding tensor (tied with the LM head in Qwen3),
    lists the rows with the most grafted entries and the counts in watch_rows.

    masks, if given, is an iterable of (name, bool mask) to describe instead of
    the magnitude masks of threshold (pass threshold=None then), e.g. a learned
    mask.
    """
    base = dict(base_model.named_parameters()) if base_model is not None else None
    grafted_params = dict(grafted_model.named_parameters()) if grafted_model is not None else None
    per_tensor = {}
    by_layer = defaultdict(lambda: {"grafted": 0, "size": 0})
    by_type = defaultdict(lambda: {"grafted": 0, "size": 0})
    embedding = None
    for name, mask in (graft_masks(deltas, threshold) if masks is None else masks):
        count, size = int(mask.sum()), mask.numel()
        entry = {"grafted": count, "size": size}
        if base is not None and grafted_params is not None:
            entry["rounded_back"] = int((mask & (grafted_params[name] == base[name])).sum())
        per_tensor[name] = entry
        for key, table in ((layer_index(name), by_layer), (module_type(name), by_type)):
            table[key]["grafted"] += count
            table[key]["size"] += size
        if module_type(name) == "embed_tokens" and mask.dim() == 2:
            per_row = mask.sum(dim=1)
            n_top = min(top_rows, int((per_row > 0).sum()))
            values, rows = per_row.topk(n_top) if n_top else (per_row[:0], per_row[:0])
            embedding = {
                "tensor": name,
                "grafted": count,
                "rows_touched": int((per_row > 0).sum()),
                "top_rows": [{"row": int(r), "grafted": int(v)} for r, v in zip(rows.tolist(), values.tolist())],
                "watch_rows": {
                    str(row): {"label": label, "grafted": int(per_row[row])}
                    for row, label in (watch_rows or {}).items()
                    if row < per_row.numel()
                },
            }
    result = {"grafted": sum(v["grafted"] for v in per_tensor.values())}
    if base is not None and grafted_params is not None:
        result["rounded_back"] = sum(v["rounded_back"] for v in per_tensor.values())
    layer_keys = sorted(by_layer, key=lambda k: (k == "none", int(k) if k.isdigit() else 0))
    result.update({
        "by_layer": {k: by_layer[k] for k in layer_keys},
        "by_module_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1]["grafted"])),
        "embedding_rows": embedding,
        "per_tensor": per_tensor,
    })
    return result


def load_ft(path: str, device: str):
    """Load the fine-tuned weights as stored (fp32 master weights or bf16)."""
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    return model.to(device).eval()


def tied_note(model) -> str | None:
    """Name the tied input/output embedding, if the model ties them."""
    out = model.get_output_embeddings()
    inp = model.get_input_embeddings()
    if out is not None and out.weight is inp.weight:
        return "lm_head.weight shares its tensor with the input embedding; it is ranked and counted once"
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B", help="base model id or path")
    parser.add_argument("--ft", required=True, help="fine-tuned weights (path)")
    parser.add_argument("--budgets", nargs="+", required=True, help="fractions of the eligible parameters to graft")
    parser.add_argument("--eligible", choices=["all", "blocks"], default="all",
                        help="parameters the mask may touch: all, or the transformer blocks only")
    parser.add_argument("--splits", nargs="+", required=True, help="evaluation split JSONL files")
    parser.add_argument("--formats", nargs="+", default=["mc", "cloze"], choices=["mc", "cloze"])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, help="score only the first N items of each split (smoke tests)")
    parser.add_argument("--batch-size", type=int, help="items per forward pass (default: 64 mc, 32 cloze)")
    parser.add_argument("--max-tokens", type=int, default=evaluate_model.DEFAULT_MAX_TOKENS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    fractions = {b: float(b) for b in args.budgets}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {Path(s).name.removesuffix(".jsonl"): evaluate_model.read_jsonl(s)[: args.limit] for s in args.splits}
    split_paths = {Path(s).name.removesuffix(".jsonl"): s for s in args.splits}

    start = time.time()
    base_model, tokenizer = evaluate_model.load_model(args.base, args.device)
    ft_model = load_ft(args.ft, args.device)
    load_seconds = time.time() - start
    note = tied_note(base_model)

    t0 = time.time()
    all_deltas = weight_delta(base_model, ft_model)
    deltas = eligible_deltas(all_deltas, args.eligible)
    delta_seconds = time.time() - t0
    # Rows of the tied embedding / LM head worth watching: the answer letters
    # and <|im_end|>, the two completion tokens fine-tuning trained on.
    watch_rows = {tid: tokenizer.convert_ids_to_tokens(tid) for tid in evaluate_model.letter_token_ids(tokenizer)}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int):
        watch_rows[im_end] = "<|im_end|>"
    total = sum(d.numel() for d in deltas.values())
    left_out = {name: d for name, d in all_deltas.items() if name not in deltas}
    for name, d in left_out.items():
        print(f"not eligible: {name} ({d.numel():,} entries, max |delta| {float(d.abs().max()):.3e})", flush=True)
    print(f"loaded base and ft in {load_seconds:.0f}s; delta over {total:,} eligible parameters "
          f"in {len(deltas)} tensors in {delta_seconds:.1f}s", flush=True)
    if note:
        print(note, flush=True)

    for budget, fraction in fractions.items():
        t0 = time.time()
        threshold = magnitude_threshold(deltas, fraction)
        threshold_seconds = time.time() - t0
        t0 = time.time()
        model = apply_graft(base_model, deltas, threshold, ft_model=ft_model)
        graft_seconds = time.time() - t0
        breakdown = graft_breakdown(deltas, threshold, base_model, model, watch_rows)
        if breakdown["embedding_rows"]:
            for row in breakdown["embedding_rows"]["top_rows"]:
                row["token"] = tokenizer.convert_ids_to_tokens(row["row"])
        if breakdown["grafted"] != threshold.k:
            raise RuntimeError(f"grafted {breakdown['grafted']} entries, expected k={threshold.k}")
        print(f"budget {budget}: k={threshold.k:,} of {total:,}, |delta| threshold {threshold.value:.3e} "
              f"({threshold.n_tied_taken:,} of {threshold.n_tied:,} tied entries taken), "
              f"{breakdown['rounded_back']:,} grafted entries round back to base in bf16, "
              f"threshold {threshold_seconds:.1f}s, graft {graft_seconds:.1f}s", flush=True)

        eval_seconds = {}
        for split, items in splits.items():
            for fmt in args.formats:
                batch_size = args.batch_size or evaluate_model.DEFAULT_BATCH_SIZE[fmt]
                t0 = time.time()
                rows, extra = evaluate_model.predict(
                    model, tokenizer, items, fmt, batch_size, args.max_tokens, args.device
                )
                seconds = time.time() - t0
                eval_seconds[f"{split}.{fmt}"] = round(seconds, 1)
                info = {
                    "model": f"graft of {args.ft} onto {args.base}, budget {budget}",
                    "split": split_paths[split],
                    "format": fmt,
                    "n": len(items),
                    "batch_size": batch_size,
                    # Building this budget's model; loading both models and the delta are in the breakdown.
                    "load_seconds": round(threshold_seconds + graft_seconds, 1),
                    "total_seconds": round(threshold_seconds + graft_seconds + seconds, 1),
                }
                graft_info = {"graft": {"base": args.base, "ft": args.ft, "budget": budget, "k": threshold.k,
                                        "threshold": threshold.value, "eligible": args.eligible,
                                        "eligible_total": total}}
                evaluate_model.write_predictions(
                    out_dir / f"{split}.{fmt}.graft-{budget}.jsonl", items, rows, info, {**extra, **graft_info}
                )

        report = {
            "base": args.base,
            "ft": args.ft,
            "budget": budget,
            "eligible": args.eligible,
            "not_eligible": {name: d.numel() for name, d in left_out.items()},
            "tied_embedding": note,
            "threshold": asdict(threshold),
            "seconds": {
                "load_both_models": round(load_seconds, 1),
                "delta": round(delta_seconds, 1),
                "threshold": round(threshold_seconds, 1),
                "graft": round(graft_seconds, 1),
                "eval": eval_seconds,
            },
            **breakdown,
        }
        (out_dir / f"graft-{budget}.breakdown.json").write_text(json.dumps(report, indent=2) + "\n")
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
