"""Build a graft whose kept update is multiplied by a factor, and save it as a checkpoint.

    theta = theta_base + c * m * delta

delta = theta_ft - theta_base in fp32 (graft.weight_delta: fine-tuned fp32
master weights minus the base weights upcast; the tied embedding / LM head is
one tensor and counts once). The mask m keeps exactly k = round(f * N)
entries and is one of:

  magnitude  the global top k entries by |delta|, from
             graft.magnitude_threshold and graft.graft_masks, with graft.py's
             tie rule;
  random     graft_parts.RandomSubset for --seed: the entries that
             graft_parts.py's random-<f> and random-<f>-rescaled use, drawn
             on the base model's device in named_parameters() order.

The graft is built in fp32 and cast to the base dtype (bf16), then saved with
save_pretrained so that graft.load_ft and graft_parts.py --checkpoint
NAME=PATH --parts checkpoint-NAME can load and score it.

The factor c is a number or "sum":

    c_sum = sum |delta| over all entries / sum |delta| over the kept entries,

which gives the kept update the same total absolute size as the whole update.
For a uniformly random subset, the 1/f of random-<f>-rescaled (DARE, Yu et
al. 2024) does the same in expectation.

At c = 1 a kept entry takes the fine-tuned value itself, as
graft.apply_graft(..., ft_model=ft) does, so a magnitude graft equals that
graft entry for entry. When c equals 1/f, the update is divided by f, as
graft_parts.py does, so a random graft equals random-<f>-rescaled entry for
entry. Otherwise a kept entry takes base + c * delta.

The JSON written next to the checkpoint (--stats, default <out>/rescale.json):
the mask type, the seed (random masks), k, N, the |delta| threshold
(magnitude masks), c, the share of sum |delta| kept, the share of ||delta||^2
kept, ||delta||, ||c * m * delta|| and its ratio to ||delta|| (sums in
float64).

    uv run --no-sync python code/rescale_graft.py \\
        --mask magnitude --fraction 1e-2 --factor sum --out checkpoints/<date>-<name>
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_model  # noqa: E402
import graft  # noqa: E402
import graft_parts  # noqa: E402

FT = graft_parts.FT
MASKS = ("magnitude", "random")


def parse_factor(text: str) -> float | str:
    """A positive number, or "sum"."""
    if text == "sum":
        return text
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"factor must be a positive number or 'sum', got {text!r}")
    return value


def mask_source(deltas: dict[str, torch.Tensor], base_model, fraction: float, mask: str, seed: int):
    """(k, extra stats, a function yielding (name, bool mask) per tensor in deltas' order)."""
    if mask == "magnitude":
        threshold = graft.magnitude_threshold(deltas, fraction)
        return threshold.k, {"threshold": asdict(threshold)}, lambda: graft.graft_masks(deltas, threshold)
    if mask == "random":
        params = dict(base_model.named_parameters())
        if list(params) != list(deltas):
            raise ValueError("deltas must list the base model's parameters in named_parameters() order")
        device = next(iter(params.values())).device
        subset = graft_parts.RandomSubset({n: p.shape for n, p in params.items()}, fraction, seed, device)
        return subset.k, {"seed": seed}, lambda: ((n, subset.mask(n, d.device)) for n, d in deltas.items())
    raise ValueError(f"mask must be one of {MASKS}, got {mask!r}")


def update_sizes(deltas: dict[str, torch.Tensor], masks) -> dict[str, float]:
    """sum |delta| and ||delta||^2, over all entries and over the kept ones, accumulated in float64."""
    abs_all = abs_kept = sq_all = sq_kept = 0.0
    for name, mask in masks:
        d = deltas[name]
        kept = d[mask]
        abs_all += float(torch.sum(d.abs(), dtype=torch.float64))
        sq_all += float(torch.sum(d.square(), dtype=torch.float64))
        abs_kept += float(torch.sum(kept.abs(), dtype=torch.float64))
        sq_kept += float(torch.sum(kept.square(), dtype=torch.float64))
        del kept
    return {"abs_all": abs_all, "abs_kept": abs_kept, "sq_all": sq_all, "sq_kept": sq_kept}


def rescaled_graft(base_model, ft_model, fraction: float, factor: float | str,
                   deltas: dict[str, torch.Tensor] | None = None, mask: str = "magnitude",
                   seed: int = graft_parts.SEED):
    """Return (model, stats): a copy of base_model plus c * mask * delta, built in fp32 and cast to the base dtype."""
    if deltas is None:
        deltas = graft.weight_delta(base_model, ft_model)
    k, extra, masks = mask_source(deltas, base_model, fraction, mask, seed)
    sizes = update_sizes(deltas, masks())
    if factor == "sum":
        if sizes["abs_kept"] == 0:
            raise ValueError("no update is kept; factor 'sum' is undefined")
        c = sizes["abs_all"] / sizes["abs_kept"]
    else:
        c = float(factor)
    divide = fraction > 0 and c == 1 / fraction

    model = copy.deepcopy(base_model)
    params = dict(model.named_parameters())
    ft = dict(ft_model.named_parameters())
    with torch.no_grad():
        for name, m in masks():
            p = params[name]
            b = p.float()
            if c == 1:
                target = ft[name].detach().to(device=p.device, dtype=torch.float32)
            elif divide:
                target = b + deltas[name] / fraction
            else:
                target = b + c * deltas[name]
            p.copy_(torch.where(m, target, b).to(p.dtype))
            del b, target

    delta_norm = math.sqrt(sizes["sq_all"])
    grafted_norm = c * math.sqrt(sizes["sq_kept"])
    stats = {
        "mask": mask,
        "fraction": fraction,
        "factor": factor,
        "k": k,
        "total": sum(d.numel() for d in deltas.values()),
        **extra,
        "c": c,
        "share_abs_kept": sizes["abs_kept"] / sizes["abs_all"] if sizes["abs_all"] else 0.0,
        "share_sq_kept": sizes["sq_kept"] / sizes["sq_all"] if sizes["sq_all"] else 0.0,
        "sum_abs_delta": sizes["abs_all"],
        "sum_abs_kept": sizes["abs_kept"],
        "delta_norm": delta_norm,
        "grafted_update_norm": grafted_norm,
        "grafted_update_norm_ratio": grafted_norm / delta_norm if delta_norm else 0.0,
    }
    return model, stats


def save_checkpoint(model, out: str | Path, stats: dict, stats_path: str | Path | None = None) -> Path:
    """save_pretrained the model to out and write the stats JSON (default <out>/rescale.json)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    stats_path = Path(stats_path) if stats_path else out / "rescale.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    return stats_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--ft", default=FT)
    parser.add_argument("--mask", choices=MASKS, default="magnitude")
    parser.add_argument("--seed", type=int, default=graft_parts.SEED, help="random mask seed")
    parser.add_argument("--fraction", type=float, required=True, help="share f of all N entries to keep")
    parser.add_argument("--factor", type=parse_factor, required=True, help='a positive number, or "sum"')
    parser.add_argument("--out", required=True, help="checkpoint directory to write")
    parser.add_argument("--stats", help="stats JSON path (default <out>/rescale.json)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    t0 = time.time()
    base_model, _ = evaluate_model.load_model(args.base, args.device)
    ft_model = graft.load_ft(args.ft, args.device)
    print(f"loaded base and ft in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    model, stats = rescaled_graft(base_model, ft_model, args.fraction, args.factor, mask=args.mask, seed=args.seed)
    stats.update({"base": args.base, "ft": args.ft})
    path = save_checkpoint(model, args.out, stats, args.stats)
    print(f"{args.mask} f={args.fraction} c={stats['c']:.4g}: k={stats['k']:,}, kept {stats['share_abs_kept']:.4f} "
          f"of sum|delta| and {stats['share_sq_kept']:.4f} of ||delta||^2, norm ratio "
          f"{stats['grafted_update_norm_ratio']:.4f}; built and saved in {time.time() - t0:.0f}s to {path}", flush=True)


if __name__ == "__main__":
    main()
