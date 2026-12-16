"""Build a magnitude graft whose kept update is multiplied by a factor, and save it as a checkpoint.

    theta = theta_base + c * m * delta

delta = theta_ft - theta_base in fp32 (graft.weight_delta: fine-tuned fp32
master weights minus the base weights upcast; the tied embedding / LM head is
one tensor and counts once). m keeps exactly the global top k = round(f * N)
entries by |delta|, from graft.magnitude_threshold and graft.graft_masks, with
graft.py's tie rule. The graft is built in fp32 and cast to the base dtype
(bf16), then saved with save_pretrained so that graft.load_ft and
graft_parts.py --checkpoint NAME=PATH --parts checkpoint-NAME can load and
score it.

The factor c is a number or "sum":

    c_sum = sum |delta| over all entries / sum |delta| over the kept entries,

which gives the kept update the same total absolute size as the whole update.
It is the magnitude counterpart of the 1/f that random-<f>-rescaled in
graft_parts.py uses (DARE, Yu et al. 2024): for a uniformly random subset,
1/f makes the expected sum of |c * m * delta| equal sum |delta|.

At c = 1 a kept entry takes the fine-tuned value itself, as
graft.apply_graft(..., ft_model=ft) does, so the result equals that graft
entry for entry; otherwise it takes base + c * delta.

The JSON written next to the checkpoint (--stats, default <out>/rescale.json):
k, N, the |delta| threshold, c, the share of sum |delta| kept, the share of
||delta||^2 kept, ||delta||, ||c * m * delta|| and its ratio to ||delta||
(sums in float64).

    uv run --no-sync python code/rescale_magnitude_graft.py \\
        --fraction 1e-2 --factor sum --out checkpoints/<date>-<name>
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

FT = "checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32"


def parse_factor(text: str) -> float | str:
    """A positive number, or "sum"."""
    if text == "sum":
        return text
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"factor must be a positive number or 'sum', got {text!r}")
    return value


def update_sizes(deltas: dict[str, torch.Tensor], threshold: graft.Threshold) -> dict[str, float]:
    """sum |delta| and ||delta||^2, over all entries and over the kept ones, accumulated in float64."""
    abs_all = abs_kept = sq_all = sq_kept = 0.0
    for name, mask in graft.graft_masks(deltas, threshold):
        d = deltas[name]
        kept = d[mask]
        abs_all += float(torch.sum(d.abs(), dtype=torch.float64))
        sq_all += float(torch.sum(d.square(), dtype=torch.float64))
        abs_kept += float(torch.sum(kept.abs(), dtype=torch.float64))
        sq_kept += float(torch.sum(kept.square(), dtype=torch.float64))
        del kept
    return {"abs_all": abs_all, "abs_kept": abs_kept, "sq_all": sq_all, "sq_kept": sq_kept}


def rescaled_graft(base_model, ft_model, fraction: float, factor: float | str,
                   deltas: dict[str, torch.Tensor] | None = None):
    """Return (model, stats): a copy of base_model plus c * mask * delta, built in fp32 and cast to the base dtype."""
    if deltas is None:
        deltas = graft.weight_delta(base_model, ft_model)
    threshold = graft.magnitude_threshold(deltas, fraction)
    sizes = update_sizes(deltas, threshold)
    if factor == "sum":
        if sizes["abs_kept"] == 0:
            raise ValueError("no update is kept; factor 'sum' is undefined")
        c = sizes["abs_all"] / sizes["abs_kept"]
    else:
        c = float(factor)

    model = copy.deepcopy(base_model)
    params = dict(model.named_parameters())
    ft = dict(ft_model.named_parameters())
    with torch.no_grad():
        for name, mask in graft.graft_masks(deltas, threshold):
            p = params[name]
            b = p.float()
            if c == 1:
                target = ft[name].detach().to(device=p.device, dtype=torch.float32)
            else:
                target = b + c * deltas[name]
            p.copy_(torch.where(mask, target, b).to(p.dtype))
            del b, target

    delta_norm = math.sqrt(sizes["sq_all"])
    grafted_norm = c * math.sqrt(sizes["sq_kept"])
    stats = {
        "fraction": fraction,
        "factor": factor,
        "k": threshold.k,
        "total": threshold.total,
        "threshold": asdict(threshold),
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
    model, stats = rescaled_graft(base_model, ft_model, args.fraction, args.factor)
    stats.update({"base": args.base, "ft": args.ft})
    path = save_checkpoint(model, args.out, stats, args.stats)
    print(f"f={args.fraction} c={stats['c']:.4g}: k={stats['k']:,}, kept {stats['share_abs_kept']:.4f} of sum|delta| "
          f"and {stats['share_sq_kept']:.4f} of ||delta||^2, norm ratio {stats['grafted_update_norm_ratio']:.4f}; "
          f"built and saved in {time.time() - t0:.0f}s to {args.out} ({path})", flush=True)


if __name__ == "__main__":
    main()
