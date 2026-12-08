"""Compare two fine-tuning updates of the same base model, without retraining.

Given the base model and two fine-tuned fp32 checkpoints A and B (here the
MedMCQA fine-tune and the format-only control), with updates

    delta_A = theta_A - theta_base,   delta_B = theta_B - theta_base,

it reports:

1. Geometry: cosine similarity of delta_A and delta_B, their L2 norms and their
   norms relative to the base weights (||delta|| / ||theta_base||), overall,
   per module type (q/k/v/o/gate/up/down proj, embed_tokens, each norm type
   and all norms together) and per layer. Sums are accumulated in float64.
2. Top-k overlap: for each budget s, the magnitude top-k entry sets of A and B
   (k = round(s * N), ranked over all N parameters exactly as code/graft.py
   does; the tied embedding / LM head matrix counts once), their intersection,
   Jaccard overlap, how often the shared entries move in the same direction,
   and the overlap expected by chance for two random k-subsets of N entries:
   E[intersection] = k_A * k_B / N, chance Jaccard = E[I] / (k_A + k_B - E[I]).
3. Cross-grafts: graft A's update only at the entries of B's top-k mask (the
   grafted entries take A's fine-tuned fp32 value, the rest keep the base
   value; built in fp32 and cast to bf16 as code/graft.py does), and the
   reverse, then score the grafted model on the given splits. Predictions are
   written in the evaluation format, so code/score.py can compute recovery.
   --self-grafts also grafts A and/or B at their own masks for comparison.

Output, in --out-dir:
  update-comparison.json                      geometry and overlap
  <split>.<fmt>.graft-<X>-update-at-<Y>-mask-<budget>.jsonl (+ .meta.json)
  graft-<X>-update-at-<Y>-mask-<budget>.breakdown.json
where X and Y are --name-a / --name-b and budgets are spelled as given.

Memory: the base model (bf16) and both updates (fp32, 6.9 GB each for
Qwen3-1.7B) sit on --device; the two fine-tuned models stay in fp32 on the
CPU and only lend one tensor at a time to the graft. On a GPU this peaks
around 25-30 GB (base 3.4 + updates 13.8 + one grafted copy 3.4 + per-tensor
temporaries + scoring activations).

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/compare_updates.py \\
        --base Qwen/Qwen3-1.7B \\
        --ft-a checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32 --name-a medmcqa \\
        --ft-b checkpoints/2026-12-08-format-only-aux/fp32 --name-b format \\
        --splits data/splits/medmcqa_dev.jsonl data/splits/medqa_dev.jsonl data/splits/mmlu_nonmed_dev.jsonl \\
        --out-dir runs/2026-12-08-format-only-control/update-comparison
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_model  # noqa: E402
import graft  # noqa: E402

OVERLAP_BUDGETS = ["1e-5", "1e-4", "1e-3", "1e-2", "1e-1"]
CROSS_BUDGETS = ["1e-2", "1e-1"]
CHUNK = 1 << 24  # entries per float64 chunk when summing products


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def _sums(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> tuple[float, float, float, float]:
    """(a.b, a.a, b.b, w.w) in float64, a chunk at a time to bound memory."""
    a, b, w = a.reshape(-1), b.reshape(-1), w.reshape(-1)
    dot = sq_a = sq_b = sq_w = 0.0
    for start in range(0, a.numel(), CHUNK):
        x = a[start:start + CHUNK].double()
        y = b[start:start + CHUNK].double()
        z = w[start:start + CHUNK].double()
        dot += float(x @ y)
        sq_a += float(x @ x)
        sq_b += float(y @ y)
        sq_w += float(z @ z)
    return dot, sq_a, sq_b, sq_w


def group_names(name: str) -> list[tuple[str, str]]:
    """The (table, key) groups a parameter belongs to: overall, module type, all norms, layer."""
    kind = graft.module_type(name)
    groups = [("overall", "all"), ("by_module_type", kind), ("by_layer", graft.layer_index(name))]
    if kind.endswith("norm"):
        groups.append(("by_module_type", "all_norms"))
    return groups


def _summarize(s: dict) -> dict:
    norm_a, norm_b, norm_base = math.sqrt(s["sq_a"]), math.sqrt(s["sq_b"]), math.sqrt(s["sq_base"])
    return {
        "numel": s["numel"],
        "cosine": s["dot"] / (norm_a * norm_b) if norm_a > 0 and norm_b > 0 else float("nan"),
        "norm_a": norm_a,
        "norm_b": norm_b,
        "rel_norm_a": norm_a / norm_base if norm_base > 0 else float("nan"),
        "rel_norm_b": norm_b / norm_base if norm_base > 0 else float("nan"),
        "norm_b_over_a": norm_b / norm_a if norm_a > 0 else float("nan"),
    }


def update_geometry(base_params: dict[str, torch.Tensor], deltas_a: dict[str, torch.Tensor],
                    deltas_b: dict[str, torch.Tensor]) -> dict:
    """Cosine and norms of the two updates, overall, per module type and per layer.

    base_params maps the same names as the deltas to the base weights (any
    dtype); relative norms divide by their L2 norm over the same group.
    """
    tables: dict[str, dict] = defaultdict(lambda: defaultdict(lambda: dict.fromkeys(
        ("dot", "sq_a", "sq_b", "sq_base", "numel"), 0)))
    with torch.no_grad():
        for name, a in deltas_a.items():
            dot, sq_a, sq_b, sq_w = _sums(a, deltas_b[name], base_params[name])
            for table, key in group_names(name):
                s = tables[table][key]
                s["dot"] += dot
                s["sq_a"] += sq_a
                s["sq_b"] += sq_b
                s["sq_base"] += sq_w
                s["numel"] += a.numel()
    layers = sorted(tables["by_layer"], key=lambda k: (k == "none", int(k) if k.isdigit() else 0))
    return {
        "overall": _summarize(tables["overall"]["all"]),
        "by_module_type": {k: _summarize(v) for k, v in tables["by_module_type"].items()},
        "by_layer": {k: _summarize(tables["by_layer"][k]) for k in layers},
    }


# ---------------------------------------------------------------------------
# Top-k overlap
# ---------------------------------------------------------------------------


def chance_overlap(k_a: int, k_b: int, total: int) -> dict:
    """Expected intersection and Jaccard of two independent uniform random subsets of sizes k_a, k_b."""
    expected = k_a * k_b / total if total else 0.0
    union = k_a + k_b - expected
    return {"intersection": expected, "jaccard": expected / union if union > 0 else 0.0}


def topk_overlap(deltas_a: dict[str, torch.Tensor], deltas_b: dict[str, torch.Tensor],
                 threshold_a: graft.Threshold, threshold_b: graft.Threshold) -> dict:
    """Intersection, Jaccard and sign agreement of the two magnitude top-k masks.

    Also counts, per module type, how many entries each mask holds and how many
    they share.
    """
    if list(deltas_a) != list(deltas_b):
        raise ValueError("the two updates list different parameters")
    total = threshold_a.total
    intersection = same_sign = 0
    by_type = defaultdict(lambda: {"a": 0, "b": 0, "both": 0})
    with torch.no_grad():
        masks_b = graft.graft_masks(deltas_b, threshold_b)
        for (name, mask_a), (name_b, mask_b) in zip(graft.graft_masks(deltas_a, threshold_a), masks_b):
            assert name == name_b
            both = mask_a & mask_b
            n = int(both.sum())
            intersection += n
            if n:
                same_sign += int((deltas_a[name][both].sign() == deltas_b[name][both].sign()).sum())
            row = by_type[graft.module_type(name)]
            row["a"] += int(mask_a.sum())
            row["b"] += int(mask_b.sum())
            row["both"] += n
    k_a, k_b = threshold_a.k, threshold_b.k
    union = k_a + k_b - intersection
    chance = chance_overlap(k_a, k_b, total)
    return {
        "total": total,
        "k_a": k_a,
        "k_b": k_b,
        "threshold_a": threshold_a.value,
        "threshold_b": threshold_b.value,
        "intersection": intersection,
        "jaccard": intersection / union if union else 0.0,
        "share_of_a": intersection / k_a if k_a else 0.0,
        "share_of_b": intersection / k_b if k_b else 0.0,
        "same_sign_share": same_sign / intersection if intersection else float("nan"),
        "chance_intersection": chance["intersection"],
        "chance_jaccard": chance["jaccard"],
        "chance_share": k_b / total if total else 0.0,
        "intersection_over_chance": intersection / chance["intersection"] if chance["intersection"] else float("nan"),
        "by_module_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1]["a"])),
    }


# ---------------------------------------------------------------------------
# Cross-grafts
# ---------------------------------------------------------------------------


def graft_with_masks(base_model, masks, ft_model):
    """A deep copy of base_model where masked entries take ft_model's value.

    The same construction as graft.apply_graft(..., ft_model=ft_model), but
    with masks from any source: graft.apply_graft only grafts the masks of its
    own update's threshold, so this local helper allows grafting one update at
    another update's mask. Built in fp32, cast to the base model's dtype. Masks
    and fine-tuned tensors are moved to each parameter's device one at a time.
    """
    model = copy.deepcopy(base_model)
    params = dict(model.named_parameters())
    ft = dict(ft_model.named_parameters())
    with torch.no_grad():
        for name, mask in masks:
            p = params[name]
            target = ft[name].detach().to(device=p.device, dtype=torch.float32)
            p.copy_(torch.where(mask.to(p.device), target, p.float()).to(p.dtype))
    return model


def captured_energy(deltas: dict[str, torch.Tensor], masks) -> float:
    """||delta * mask||^2 / ||delta||^2: the share of an update's squared norm inside a mask."""
    inside = total = 0.0
    with torch.no_grad():
        for name, mask in masks:
            d = deltas[name].double()
            inside += float((d * mask).pow(2).sum())
            total += float(d.pow(2).sum())
    return inside / total if total else float("nan")


def graft_label(update: str, mask: str, budget: str) -> str:
    return f"graft-{update}-update-at-{mask}-mask-{budget}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="Qwen/Qwen3-1.7B", help="base model id or path")
    p.add_argument("--ft-a", required=True, help="fine-tuned fp32 weights A (path)")
    p.add_argument("--ft-b", required=True, help="fine-tuned fp32 weights B (path)")
    p.add_argument("--name-a", default="a", help="short name of A in file names, e.g. medmcqa")
    p.add_argument("--name-b", default="b", help="short name of B in file names, e.g. format")
    p.add_argument("--overlap-budgets", nargs="+", default=OVERLAP_BUDGETS, help="budgets for the top-k overlap")
    p.add_argument("--cross-budgets", nargs="*", default=CROSS_BUDGETS, help="budgets for the cross-grafts")
    p.add_argument("--self-grafts", choices=["none", "a", "b", "both"], default="none",
                   help="also graft A and/or B at their own masks at the cross budgets")
    p.add_argument("--splits", nargs="*", default=[], help="evaluation split JSONL files for the grafts")
    p.add_argument("--formats", nargs="+", default=["mc", "cloze"], choices=["mc", "cloze"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--limit", type=int, help="score only the first N items of each split (smoke tests)")
    p.add_argument("--batch-size", type=int, help="items per forward pass (default: 64 mc, 32 cloze)")
    p.add_argument("--max-tokens", type=int, default=evaluate_model.DEFAULT_MAX_TOKENS)
    p.add_argument("--device", default="cuda", help="device for the base model, the updates and scoring")
    args = p.parse_args(argv)
    if args.name_a == args.name_b:
        p.error("--name-a and --name-b must differ")
    return args


def print_summary(geometry: dict, overlaps: dict, name_a: str, name_b: str) -> None:
    o = geometry["overall"]
    print(f"\ncosine({name_a}, {name_b}) = {o['cosine']:.4f}; "
          f"||{name_a}|| = {o['norm_a']:.4f} ({o['rel_norm_a']:.2e} of base), "
          f"||{name_b}|| = {o['norm_b']:.4f} ({o['rel_norm_b']:.2e} of base)")
    print(f"{'module type':<26}{'cosine':>8}{'rel ' + name_a:>16}{'rel ' + name_b:>16}")
    for kind, s in geometry["by_module_type"].items():
        print(f"{kind:<26}{s['cosine']:>8.4f}{s['rel_norm_a']:>16.2e}{s['rel_norm_b']:>16.2e}")
    print(f"\n{'budget':<8}{'k':>14}{'shared':>14}{'jaccard':>10}{'chance':>10}{'same sign':>11}")
    for budget, r in overlaps.items():
        print(f"{budget:<8}{r['k_a']:>14,}{r['intersection']:>14,}{r['jaccard']:>10.4f}"
              f"{r['chance_jaccard']:>10.2e}{r['same_sign_share']:>11.3f}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {"a": args.name_a, "b": args.name_b}
    paths = {"a": args.ft_a, "b": args.ft_b}

    start = time.time()
    base_model, tokenizer = evaluate_model.load_model(args.base, args.device)
    ft = {key: graft.load_ft(path, "cpu") for key, path in paths.items()}
    load_seconds = time.time() - start

    t0 = time.time()
    deltas = {key: graft.weight_delta(base_model, model) for key, model in ft.items()}
    base_params = {name: p.detach() for name, p in base_model.named_parameters()}
    total = sum(d.numel() for d in deltas["a"].values())
    print(f"loaded base and both fine-tuned models in {load_seconds:.0f}s; updates over {total:,} parameters "
          f"in {len(deltas['a'])} tensors in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    geometry = update_geometry(base_params, deltas["a"], deltas["b"])
    geometry_seconds = time.time() - t0
    print(f"geometry in {geometry_seconds:.1f}s: cosine {geometry['overall']['cosine']:.4f}", flush=True)

    thresholds: dict[tuple[str, str], graft.Threshold] = {}

    def threshold(key: str, budget: str) -> graft.Threshold:
        if (key, budget) not in thresholds:
            thresholds[key, budget] = graft.magnitude_threshold(deltas[key], float(budget))
        return thresholds[key, budget]

    t0 = time.time()
    overlaps = {}
    for b in args.overlap_budgets:
        overlaps[b] = topk_overlap(deltas["a"], deltas["b"], threshold("a", b), threshold("b", b))
        print(f"overlap at {b}: jaccard {overlaps[b]['jaccard']:.4f} ({time.time() - t0:.0f}s so far)", flush=True)
    overlap_seconds = time.time() - t0

    report = {
        "base": args.base,
        "a": {"name": args.name_a, "path": args.ft_a},
        "b": {"name": args.name_b, "path": args.ft_b},
        "total_parameters": total,
        "tied_embedding": graft.tied_note(base_model),
        "geometry": geometry,
        "topk_overlap": overlaps,
        "seconds": {"load": round(load_seconds, 1), "geometry": round(geometry_seconds, 1),
                    "overlap": round(overlap_seconds, 1)},
    }
    (out_dir / "update-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print_summary(geometry, overlaps, args.name_a, args.name_b)

    splits = {Path(s).name.removesuffix(".jsonl"): evaluate_model.read_jsonl(s)[: args.limit] for s in args.splits}
    split_paths = {Path(s).name.removesuffix(".jsonl"): s for s in args.splits}
    pairs = [("a", "b"), ("b", "a")]
    if args.self_grafts in ("a", "both"):
        pairs.append(("a", "a"))
    if args.self_grafts in ("b", "both"):
        pairs.append(("b", "b"))

    for budget in args.cross_budgets:
        for update, mask_of in pairs:
            label = graft_label(names[update], names[mask_of], budget)
            th = threshold(mask_of, budget)
            t0 = time.time()
            model = graft_with_masks(base_model, graft.graft_masks(deltas[mask_of], th), ft[update])
            graft_seconds = time.time() - t0
            energy = captured_energy(deltas[update], graft.graft_masks(deltas[mask_of], th))
            breakdown = graft.graft_breakdown(deltas[mask_of], None, base_model, model,
                                              masks=graft.graft_masks(deltas[mask_of], th))
            breakdown.pop("per_tensor")
            print(f"{label}: k={th.k:,}, {energy:.3f} of ||{names[update]}||^2 inside the mask, "
                  f"{breakdown['rounded_back']:,} grafted entries round back to base in bf16, "
                  f"built in {graft_seconds:.1f}s", flush=True)

            eval_seconds = {}
            for split, items in splits.items():
                for fmt in args.formats:
                    batch_size = args.batch_size or evaluate_model.DEFAULT_BATCH_SIZE[fmt]
                    t0 = time.time()
                    rows, extra = evaluate_model.predict(model, tokenizer, items, fmt, batch_size,
                                                         args.max_tokens, args.device)
                    seconds = time.time() - t0
                    eval_seconds[f"{split}.{fmt}"] = round(seconds, 1)
                    info = {
                        "model": f"{names[update]} update grafted at the {names[mask_of]} top-k mask, "
                                 f"budget {budget}, onto {args.base}",
                        "split": split_paths[split],
                        "format": fmt,
                        "n": len(items),
                        "batch_size": batch_size,
                        "load_seconds": round(graft_seconds, 1),
                        "total_seconds": round(graft_seconds + seconds, 1),
                    }
                    graft_info = {"graft": {"base": args.base, "update": paths[update], "mask_from": paths[mask_of],
                                            "budget": budget, "k": th.k, "mask_threshold": th.value}}
                    evaluate_model.write_predictions(out_dir / f"{split}.{fmt}.{label}.jsonl", items, rows,
                                                     info, {**extra, **graft_info})
            (out_dir / f"{label}.breakdown.json").write_text(json.dumps({
                "update": {"name": names[update], "path": paths[update]},
                "mask_from": {"name": names[mask_of], "path": paths[mask_of]},
                "budget": budget,
                "threshold": asdict(th),
                "captured_energy": energy,
                "seconds": {"graft": round(graft_seconds, 1), "eval": eval_seconds},
                **breakdown,
            }, indent=2) + "\n")
            del model
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
