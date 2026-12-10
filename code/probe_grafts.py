"""Cache knowledge-probe features for magnitude grafts.

probe_knowledge.py extract takes a model id or path, but a graft exists only in
memory. This script builds each graft with graft.py's functions, exactly as
graft.py main does, and writes its features where probe_knowledge.py looks for
them, under the tag graft-<budget> (budget spelled as given on the command
line). probe_knowledge.py cv and transfer then run unchanged with that tag.

Memory: the base model (bf16), the fine-tuned fp32 weights and the fp32 update
stay on the CPU. The update visits the device once, to find every budget's
threshold (exact integer counts, so the device does not change the result), and
leaves before any extraction. Each graft is built on the CPU, as graft.py builds
it (grafted entries take the fine-tuned fp32 value, the rest the base value,
then cast to bf16), and moved to the device only for extraction. The device
therefore holds one bf16 graft and the extraction batch at a time.

Usage, for the Nov 18 fine-tune and the budgets of runs/2026-11-18-graft-magnitude:

    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python code/probe_grafts.py \\
        --ft checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32 \\
        --budgets 1e-5 1e-4 1e-3 1e-2 1e-1 --splits data/splits/medmcqa_dev.jsonl
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python code/probe_knowledge.py cv \\
        --tag graft-1e-2 --split data/splits/medmcqa_dev.jsonl --variant plain
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_model  # noqa: E402
import graft  # noqa: E402
import probe_knowledge  # noqa: E402


def graft_tag(budget: str) -> str:
    """Feature cache tag of a graft, with the budget as spelled on the command line."""
    return f"graft-{budget}"


def thresholds_on(deltas: dict[str, torch.Tensor], fractions: dict[str, float], device: str) -> dict:
    """Every budget's magnitude threshold, computed with the update moved to device once."""
    on_device = {name: d.to(device) for name, d in deltas.items()}
    result = {budget: graft.magnitude_threshold(on_device, fraction) for budget, fraction in fractions.items()}
    del on_device
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def extract_graft(model, tokenizer, items, split: str, variant: str, tag: str, info: dict,
                  batch_size: int, max_tokens: int, device: str) -> tuple[Path, list[int], float]:
    """Write one graft's features and the .json probe_knowledge.load_features reads; return (npy, shape, seconds)."""
    npy, meta = probe_knowledge.feature_paths(tag, split, variant)
    npy.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    shape = probe_knowledge.extract(model, tokenizer, items, variant, npy, batch_size, max_tokens, device)
    seconds = time.time() - start
    meta.write_text(json.dumps({
        "model": info["model"], "split": split, "variant": variant, "shape": list(shape),
        "load_seconds": info["load_seconds"], "total_seconds": round(info["load_seconds"] + seconds, 1),
        "graft": info["graft"],
        "ids": [item["id"] for item in items], "answers": [int(item["answer"]) for item in items],
    }) + "\n")
    return npy, list(shape), seconds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B", help="base model id or path")
    parser.add_argument("--ft", required=True, help="fine-tuned weights (path)")
    parser.add_argument("--budgets", nargs="+", required=True, help="fractions of the eligible parameters to graft")
    parser.add_argument("--eligible", choices=["all", "blocks"], default="all",
                        help="parameters the mask may touch: all, or the transformer blocks only")
    parser.add_argument("--splits", nargs="+", required=True, help="split JSONL files")
    parser.add_argument("--variant", choices=["plain", "chat"], default="plain")
    parser.add_argument("--limit", type=int, help="only the first N items of each split (smoke tests)")
    parser.add_argument("--batch-size", type=int, default=256, help="sequences per forward pass")
    parser.add_argument("--max-tokens", type=int, default=64 * 1024, help="padded tokens per forward pass")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--feature-dir", default=str(probe_knowledge.FEATURE_DIR),
                        help="feature cache root (cv and transfer read the default)")
    args = parser.parse_args(argv)

    probe_knowledge.FEATURE_DIR = Path(args.feature_dir)
    fractions = {b: float(b) for b in args.budgets}
    splits = {s: evaluate_model.read_jsonl(s)[: args.limit] for s in args.splits}

    start = time.time()
    base_model, tokenizer = evaluate_model.load_model(args.base, "cpu")
    ft_model = graft.load_ft(args.ft, "cpu")
    load_seconds = time.time() - start
    t0 = time.time()
    deltas = graft.eligible_deltas(graft.weight_delta(base_model, ft_model), args.eligible)
    total = sum(d.numel() for d in deltas.values())
    thresholds = thresholds_on(deltas, fractions, args.device)
    print(f"loaded base and ft in {load_seconds:.0f}s; update over {total:,} eligible parameters and "
          f"{len(thresholds)} thresholds in {time.time() - t0:.0f}s", flush=True)

    for budget, threshold in thresholds.items():
        t0 = time.time()
        model = graft.apply_graft(base_model, deltas, threshold, ft_model=ft_model).to(args.device)
        build_seconds = time.time() - t0
        tag = graft_tag(budget)
        info = {
            "model": f"graft of {args.ft} onto {args.base}, budget {budget}",
            "load_seconds": round(build_seconds, 1),
            "graft": {"base": args.base, "ft": args.ft, "budget": budget, "k": threshold.k,
                      "threshold": threshold.value, "eligible": args.eligible, "eligible_total": total},
        }
        for split, items in splits.items():
            npy, shape, seconds = extract_graft(model, tokenizer, items, split, args.variant, tag, info,
                                                args.batch_size, args.max_tokens, args.device)
            print(f"{tag} {Path(split).stem} {args.variant}: features {shape} -> {npy} "
                  f"({npy.stat().st_size / 2**30:.2f} GiB), {seconds:.0f}s extract, {build_seconds:.0f}s build",
                  flush=True)
        del model
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
