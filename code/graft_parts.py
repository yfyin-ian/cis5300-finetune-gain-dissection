"""Graft parts of the fine-tuning update other than its largest entries, and score each.

The update is delta = theta_ft - theta_base in fp32 (fine-tuned fp32 master
weights minus the base weights upcast), one tensor per distinct parameter as
graft.weight_delta gives it: the tied embedding / LM head counts once, so
N = 1,720,574,976 for Qwen3-1.7B. Each part builds

    theta = theta_base + part(delta)

in fp32 and casts it to the base model's dtype (bf16), the precision every
model is scored in. Part labels (they name the output directories):

  random-<f>             a uniformly random subset of round(f * N) entries; the
                         chosen entries take the fine-tuned value itself, as
                         graft.apply_graft does with ft_model
  random-<f>-rescaled    the same subset, its update multiplied by 1/f
                         (base + delta * mask / f, as in DARE, Yu et al. 2024)
  blocks                 all of delta inside the transformer blocks (model.layers.*);
                         tied embedding / LM head and final norm stay at base
  embedding              the reverse: tied embedding / LM head and final norm
                         take delta, the blocks stay at base
  layers-<a>-<b>         all of delta in blocks a..b (0-indexed, inclusive),
                         everything else at base
  rank-<r>               every 2-D block matrix takes the best rank-r
                         approximation of its delta (top r singular triplets,
                         SVD in fp32 on the device); 1-D block tensors (norm
                         weights) take their full delta; embedding and final
                         norm at base
  rank-rest-<r>          the same, but each matrix keeps delta minus its best
                         rank-r approximation
  minus-<name>           all of delta minus (theta_ckpt - theta_base), i.e.
                         theta = theta_ft - (theta_ckpt - theta_base), over all
                         parameters; <name> is given a path with --checkpoint
                         name=path, else it is a directory under --snapshot-dir
                         (e.g. minus-step-10)
  minus-<beta>x-<name>   all of delta minus beta * (theta_ckpt - theta_base),
                         i.e. theta = theta_ft - beta * (theta_ckpt -
                         theta_base); minus-1x-<name> equals minus-<name>
  checkpoint-<name>      the checkpoint itself (its part is theta_ckpt -
                         theta_base); with minus-<name> it scores both halves
                         of a two-way split of delta
  projection-on-<name>   per parameter tensor T, the projection of delta[T] on
                         d[T] = theta_ckpt[T] - theta_base[T]:
                         (<delta[T], d[T]> / <d[T], d[T]>) * d[T], inner
                         products in float64; a tensor whose d[T] is zero
                         keeps its base value
  without-projection-on-<name>
                         per tensor, delta[T] minus that projection (a tensor
                         whose d[T] is zero keeps its full delta); with
                         projection-on-<name> it splits delta in two parts
                         that are orthogonal tensor by tensor
  scale-<alpha>          theta_base + alpha * delta over all parameters
                         (scale-1 is the fine-tuned model, scale-0 the base)
  layers-<a>-<b>-attention / layers-<a>-<b>-mlp
                         only the self_attn.* (including q_norm, k_norm) or
                         only the mlp.* tensors of blocks a..b take delta; the
                         blocks' layer norms keep base values
  layers-<a>-<b>-rank-<r>
                         the 2-D matrices of blocks a..b take the best rank-r
                         approximation of their delta, the 1-D tensors of those
                         blocks their full delta, everything else base
  layers-<a>-<b>+layers-<c>-<d>[+...]
                         the union of disjoint layer ranges
  layers-<a>-<b>-minus-<beta>x-layers-<c>-<d>
                         theta_base + delta[a..b] - beta * delta[c..d], for
                         disjoint ranges

Wherever a part takes the full delta of a tensor, the tensor takes the
fine-tuned value itself, so blocks + embedding together give the saved bf16
fine-tuned checkpoint in every entry.

The random subset is exactly k = round(f * N) positions in the flat index
range of all N entries (parameters in named_parameters() order, row-major
inside each tensor), drawn on the device with a torch generator seeded --seed
(5300): uniform integers are drawn and deduplicated until at least k distinct
ones are in hand, and a random permutation keeps k of them. The subset is
uniform among all k-subsets and the same on every run on the same device type;
random-<f> and random-<f>-rescaled use the same subset.

Singular value decompositions are computed once per process, the first time a
rank part needs them, and keep the top --max-rank (256) triplets per matrix.

Stored numbers of a part (how many numbers describe it): the entry count for
random subsets, blocks, embedding and layer ranges (also attention / mlp
only, unions, and both ranges of a minus-beta part); r * (rows + cols) summed
over the block matrices plus the 1-D block entries for rank-r (over the range
for layers-a-b-rank-r); the entry count of the tensors the part covers for
rank-rest-r (the blocks) and minus-*, checkpoint-*, projection-on-*,
without-projection-on-* and scale-* (all N).

Scoring, for each part (dev splits; --test below):
  - multiple choice on --splits and on each --extra-mc SPLIT BASE_PRED FT_PRED
    (a split outside the three default dev splits, with the base and
    fine-tuned models' predictions on it) with evaluate_model.predict and
    write_predictions: <label>/<split>.mc.jsonl and .mc.meta.json (accuracy,
    letter_mass_mean);
  - knowledge probe on --probe-split: features under the tag part-<label>,
    written as probe_grafts.extract_graft writes them, then the nested
    cross-validation of probe_knowledge.py cv (its cmd_cv, after the model
    leaves the device): <label>/<split>.probe-plain.jsonl and .meta.json. The
    feature cache directory is deleted afterwards;
  - score.py recovery against the base and fine-tuned reference predictions:
    <label>/<split>.mc.score.json and <label>/<split>.probe-plain.score.json.
  --probe-split none skips the probe.
  <label>/part.json is written last; a part whose part.json and requested
  outputs all exist is skipped, and a finished part asked for a split it lacks
  is scored on that split only. Every process merges its splits and reference
  files into references.json in the run directory; after each part
  summary.json and summary.md there are rewritten from every finished part
  over every split in references.json ("-" where a part lacks a split).

--write-sample SRC N OUT writes random.Random(--seed).sample of N items of
SRC, sorted by id (runs/2026-12-13-graft-parts/aux_mc_sample_10000.jsonl is
--write-sample data/splits/aux_mc_train.jsonl 10000 ...).

--limit N scores only the first N items of each split and writes to
<out-dir>-limit-N, with the gold and reference files cut to the same items.

--test scores parts on the test splits, and refuses to start unless
--selection (runs/2026-12-13-graft-parts/selection.json) exists, lists every
part asked for, and is older than every file already under the test run
directory (runs/2026-12-13-graft-parts-test/ by default). It scores multiple
choice on medmcqa_test, medqa_test and mmlu_nonmed_test against
runs/2026-11-18-{base-model,finetuned}, and the probe on medmcqa_test by
transfer as probe_knowledge.py transfer does it: features of the part on
medmcqa_dev and medmcqa_test, a probe fitted on all of dev with the layer and
lambda chosen on dev's inner 20%, predicting test
(<label>/medmcqa_test.probe-plain.from-medmcqa_dev.jsonl, against
runs/2026-12-09-knowledge-probe/{base,finetuned}/ files of the same name).

--describe-snapshots step-10 step-20 ... writes snapshot-differences.json:
how many entries of each bf16 snapshot differ from the bf16 base model, per
module type and per layer, and the embedding rows touched. No scoring.

Usage (two workers can share the run directory with disjoint --parts):

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/graft_parts.py \\
        --parts blocks embedding rank-16 random-1e-2 layers-0-3 minus-step-10
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_model  # noqa: E402
import graft  # noqa: E402
import probe_grafts  # noqa: E402
import probe_knowledge  # noqa: E402
import score  # noqa: E402

FT = "checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32"
SNAPSHOT_DIR = "checkpoints/2026-12-09-qwen3-1.7b-medmcqa-snapshots/steps"
OUT_DIR = "runs/2026-12-13-graft-parts"
SPLITS = ["data/splits/medmcqa_dev.jsonl", "data/splits/medqa_dev.jsonl", "data/splits/mmlu_nonmed_dev.jsonl"]
PROBE_SPLIT = "data/splits/medmcqa_dev.jsonl"
MC_REF = {"base": "runs/2026-11-18-base-model", "finetuned": "runs/2026-11-18-finetuned"}
PROBE_REF = {"base": "runs/2026-12-09-knowledge-probe/base", "finetuned": "runs/2026-12-09-knowledge-probe/finetuned"}
VARIANT = "plain"
SEED = 5300
MAX_RANK = 256
KIND_ORDER = ["reference", "random", "scale", "blocks", "embedding", "rank", "rank-rest", "layers", "layers-union",
              "layers-module", "layers-rank", "layers-minus", "minus", "checkpoint", "without-projection",
              "projection"]
CHECKPOINT_KINDS = ("minus", "checkpoint", "projection", "without-projection")
REGISTRY = "references.json"
TEST_OUT_DIR = "runs/2026-12-13-graft-parts-test"
TEST_SPLITS = ["data/splits/medmcqa_test.jsonl", "data/splits/medqa_test.jsonl", "data/splits/mmlu_nonmed_test.jsonl"]
TEST_PROBE_SPLIT = "data/splits/medmcqa_test.jsonl"
SELECTION = "runs/2026-12-13-graft-parts/selection.json"


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    label: str
    kind: str  # one of KIND_ORDER except "reference"
    fraction: float | None = None
    rescaled: bool = False
    first: int | None = None
    last: int | None = None
    rank: int | None = None
    checkpoint: str | None = None
    scale: float | None = None  # scale-<alpha>: alpha; layers-minus and minus-<beta>x: beta
    ranges: tuple[tuple[int, int], ...] | None = None  # layer unions
    module: str | None = None  # layers-module: "self_attn" or "mlp"
    minus_first: int | None = None
    minus_last: int | None = None


_NUMBER = r"[0-9.eE+-]+?"
_RANGE = r"layers-(?P<a>\d+)-(?P<b>\d+)"
_PATTERNS = [
    (re.compile(rf"random-(?P<f>{_NUMBER})(?P<rescaled>-rescaled)?"), "random"),
    (re.compile(rf"scale-(?P<alpha>{_NUMBER})"), "scale"),
    (re.compile(r"blocks"), "blocks"),
    (re.compile(r"embedding"), "embedding"),
    (re.compile(_RANGE), "layers"),
    (re.compile(r"layers-\d+-\d+(?:\+layers-\d+-\d+)+"), "layers-union"),
    (re.compile(rf"{_RANGE}-(?P<module>attention|mlp)"), "layers-module"),
    (re.compile(rf"{_RANGE}-rank-(?P<r>\d+)"), "layers-rank"),
    (re.compile(rf"{_RANGE}-minus-(?P<beta>{_NUMBER})x-layers-(?P<c>\d+)-(?P<d>\d+)"), "layers-minus"),
    (re.compile(r"rank-rest-(?P<r>\d+)"), "rank-rest"),
    (re.compile(r"rank-(?P<r>\d+)"), "rank"),
    (re.compile(r"checkpoint-(?P<name>.+)"), "checkpoint"),
    (re.compile(r"without-projection-on-(?P<name>.+)"), "without-projection"),
    (re.compile(r"projection-on-(?P<name>.+)"), "projection"),
    # beta starts with a digit or a dot, so checkpoint names such as step-10 stay plain minus-<name>
    (re.compile(r"minus-(?P<beta>[0-9.][0-9.eE+-]*?)x-(?P<name>.+)"), "minus"),
    (re.compile(r"minus-(?P<name>.+)"), "minus"),
]
MODULES = {"attention": "self_attn", "mlp": "mlp"}


def _layer_range(label: str, a: str, b: str) -> tuple[int, int]:
    first, last = int(a), int(b)
    if first > last:
        raise ValueError(f"{label}: first layer after last")
    return first, last


def _disjoint(label: str, ranges) -> None:
    ordered = sorted(ranges)
    for (_, last), (first, _) in zip(ordered, ordered[1:]):
        if first <= last:
            raise ValueError(f"{label}: layer ranges overlap")


def checkpoint_path(name: str, snapshot_dir: str = SNAPSHOT_DIR, checkpoints: dict[str, str] | None = None) -> str:
    """A checkpoint's path: from the --checkpoint name=path mapping, else <snapshot_dir>/<name>."""
    if checkpoints and name in checkpoints:
        return checkpoints[name]
    return str(Path(snapshot_dir) / name)


def parse_part(label: str, snapshot_dir: str = SNAPSHOT_DIR, checkpoints: dict[str, str] | None = None) -> Part:
    for pattern, kind in _PATTERNS:
        match = pattern.fullmatch(label)
        if not match:
            continue
        if kind == "random":
            fraction = float(match["f"])
            if not 0 <= fraction <= 1:
                raise ValueError(f"{label}: fraction must be in [0, 1]")
            if match["rescaled"] and fraction == 0:
                raise ValueError(f"{label}: cannot rescale by 1/0")
            return Part(label, kind, fraction=fraction, rescaled=bool(match["rescaled"]))
        if kind == "scale":
            return Part(label, kind, scale=float(match["alpha"]))
        if kind == "layers":
            first, last = _layer_range(label, match["a"], match["b"])
            return Part(label, kind, first=first, last=last)
        if kind == "layers-union":
            ranges = tuple(_layer_range(label, *piece.removeprefix("layers-").split("-"))
                           for piece in label.split("+"))
            _disjoint(label, ranges)
            return Part(label, kind, ranges=ranges)
        if kind == "layers-module":
            first, last = _layer_range(label, match["a"], match["b"])
            return Part(label, kind, first=first, last=last, module=MODULES[match["module"]])
        if kind == "layers-rank":
            first, last = _layer_range(label, match["a"], match["b"])
            return Part(label, kind, first=first, last=last, rank=int(match["r"]))
        if kind == "layers-minus":
            first, last = _layer_range(label, match["a"], match["b"])
            minus_first, minus_last = _layer_range(label, match["c"], match["d"])
            _disjoint(label, [(first, last), (minus_first, minus_last)])
            return Part(label, kind, first=first, last=last, scale=float(match["beta"]),
                        minus_first=minus_first, minus_last=minus_last)
        if kind in ("rank", "rank-rest"):
            return Part(label, kind, rank=int(match["r"]))
        if kind in CHECKPOINT_KINDS:
            path = checkpoint_path(match["name"], snapshot_dir, checkpoints)
            beta = match.groupdict().get("beta")
            return Part(label, kind, checkpoint=path, scale=None if beta is None else float(beta))
        return Part(label, kind)
    raise ValueError(f"unknown part label {label!r}")


def is_block(name: str) -> bool:
    return name.startswith(graft.BLOCK_PREFIX)


def in_layers(name: str, first: int, last: int) -> bool:
    layer = graft.layer_index(name)
    return is_block(name) and layer != "none" and first <= int(layer) <= last


def in_module(name: str, module: str) -> bool:
    """Whether a block parameter belongs to the block's self_attn.* or mlp.* submodule."""
    return f".{module}." in name


def covered(part: Part, name: str) -> bool:
    """Whether a part of a layer kind changes the parameter at all."""
    if part.kind in ("layers", "layers-rank"):
        return in_layers(name, part.first, part.last)
    if part.kind == "layers-union":
        return any(in_layers(name, a, b) for a, b in part.ranges)
    if part.kind == "layers-module":
        return in_layers(name, part.first, part.last) and in_module(name, part.module)
    if part.kind == "layers-minus":
        return in_layers(name, part.first, part.last) or in_layers(name, part.minus_first, part.minus_last)
    raise ValueError(part.kind)


def random_k(total: int, fraction: float) -> int:
    """Entries in a random part: round(fraction * N), Python's round, clamped to [0, N]."""
    return min(max(int(round(fraction * total)), 0), total)


def random_indices(total: int, k: int, seed: int, device) -> torch.Tensor:
    """A uniformly random k-subset of range(total), sorted (int64), reproducible from seed on one device.

    Uniform integers are drawn and deduplicated until at least k distinct ones
    are in hand; a random permutation then keeps k of them. Every step treats
    all positions alike, so the subset is uniform among all k-subsets.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    chosen = torch.empty(0, dtype=torch.int64, device=device)
    while chosen.numel() < k:
        need = k - chosen.numel()
        draw = torch.randint(0, total, (need + need // 8 + 1024,), generator=generator, device=device)
        chosen = torch.unique(torch.cat([chosen, draw]))
        del draw
    keep = torch.randperm(chosen.numel(), generator=generator, device=device)[:k]
    return chosen[keep].sort().values


class RandomSubset:
    """The chosen entries of a random part, as per-tensor boolean masks (parameters in named_parameters() order)."""

    def __init__(self, shapes: dict[str, torch.Size], fraction: float, seed: int, device):
        sizes = [math.prod(s) for s in shapes.values()]
        self.total = sum(sizes)
        self.k = random_k(self.total, fraction)
        self.shapes = shapes
        self.indices = random_indices(self.total, self.k, seed, device)
        offsets = np.cumsum([0] + sizes)
        self.offsets = dict(zip(shapes, offsets[:-1].tolist()))

    def mask(self, name: str, device) -> torch.Tensor:
        shape = self.shapes[name]
        start, size = self.offsets[name], math.prod(shape)
        lo, hi = torch.searchsorted(self.indices, torch.tensor([start, start + size], device=self.indices.device))
        mask = torch.zeros(size, dtype=torch.bool, device=device)
        mask[(self.indices[lo:hi] - start).to(device)] = True
        return mask.view(shape)


class SVDCache:
    """Top singular triplets of each block matrix's delta, computed once per process."""

    def __init__(self, max_rank: int = MAX_RANK):
        self.max_rank = max_rank
        self.cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.seconds = 0.0

    def get(self, name: str, delta: torch.Tensor):
        if name not in self.cache:
            t0 = time.time()
            u, s, vh = torch.linalg.svd(delta, full_matrices=False)
            keep = min(self.max_rank, s.numel())
            self.cache[name] = (u[:, :keep].contiguous(), s[:keep].contiguous(), vh[:keep].contiguous())
            del u, s, vh
            self.seconds += time.time() - t0
        return self.cache[name]

    def low_rank(self, name: str, delta: torch.Tensor, r: int) -> torch.Tensor:
        u, s, vh = self.get(name, delta)
        if r > s.numel() and s.numel() < min(delta.shape):
            raise ValueError(f"rank {r} exceeds the {s.numel()} triplets kept for {name}")
        r = min(r, s.numel())
        return (u[:, :r] * s[:r]) @ vh[:r]


def projection_onto(delta: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """The projection of delta on direction, (<delta, d> / <d, d>) * d, with the inner products in float64.

    Zero when direction is zero. Returned in delta's dtype. The inner products
    run over chunks of 2**24 entries, so the float64 copies stay small.
    """
    x, d = delta.reshape(-1), direction.reshape(-1)
    xd = dd = 0.0
    for start in range(0, d.numel(), 2**24):
        dc = d[start:start + 2**24].double()
        xd += float(torch.dot(x[start:start + 2**24].double(), dc))
        dd += float(torch.dot(dc, dc))
    if dd == 0:
        return torch.zeros_like(delta)
    return (direction * (xd / dd)).to(delta.dtype)


def part_values(part: Part, base_model, ft_model, svd: SVDCache | None = None, ckpt_model=None,
                seed: int = SEED):
    """Yield (name, new fp32 value) for every parameter the part changes; others keep the base value.

    Values are built on the base parameter's device. Where a part takes the
    full delta of a tensor, the value is the fine-tuned tensor itself.
    """
    base = dict(base_model.named_parameters())
    ft = dict(ft_model.named_parameters())
    if base.keys() != ft.keys():
        raise ValueError("base and fine-tuned parameter names differ")
    ckpt = dict(ckpt_model.named_parameters()) if ckpt_model is not None else None
    if part.kind in CHECKPOINT_KINDS and ckpt is None:
        raise ValueError(f"{part.label} needs ckpt_model")
    subset = None
    if part.kind == "random":
        device = next(iter(base.values())).device
        subset = RandomSubset({n: p.shape for n, p in base.items()}, part.fraction, seed, device)

    for name, p in base.items():
        device = p.device
        b = p.detach().float()
        f = ft[name].detach().to(device=device, dtype=torch.float32)
        if part.kind == "random":
            mask = subset.mask(name, device)
            if part.rescaled:
                yield name, b + torch.where(mask, (f - b) / part.fraction, torch.zeros_like(b))
            else:
                yield name, torch.where(mask, f, b)
        elif part.kind == "blocks":
            if is_block(name):
                yield name, f
        elif part.kind == "embedding":
            if not is_block(name):
                yield name, f
        elif part.kind == "scale":
            if part.scale == 1:
                yield name, f
            elif part.scale != 0:
                yield name, b + part.scale * (f - b)
        elif part.kind in ("layers", "layers-union", "layers-module"):
            if covered(part, name):
                yield name, f
        elif part.kind == "layers-rank":
            if not covered(part, name):
                continue
            if p.dim() != 2:
                yield name, f
                continue
            yield name, b + svd.low_rank(name, f - b, part.rank)
        elif part.kind == "layers-minus":
            if in_layers(name, part.first, part.last):
                yield name, f
            elif in_layers(name, part.minus_first, part.minus_last) and part.scale != 0:
                yield name, b - part.scale * (f - b)
        elif part.kind == "checkpoint":
            yield name, ckpt[name].detach().to(device=device, dtype=torch.float32)
        elif part.kind in ("rank", "rank-rest"):
            if not is_block(name):
                continue
            if p.dim() != 2:
                yield name, f
                continue
            delta = f - b
            approx = svd.low_rank(name, delta, part.rank)
            yield name, b + (approx if part.kind == "rank" else delta - approx)
        elif part.kind == "minus":
            c = ckpt[name].detach().to(device=device, dtype=torch.float32)
            if part.scale is None or part.scale == 1:
                yield name, f - (c - b)
            elif part.scale != 0:
                yield name, f - part.scale * (c - b)
            else:
                yield name, f
        elif part.kind in ("projection", "without-projection"):
            c = ckpt[name].detach().to(device=device, dtype=torch.float32)
            delta = f - b
            along = projection_onto(delta, c - b)
            if not along.any():  # the checkpoint left this tensor alone: the whole update is the rest
                if part.kind == "without-projection":
                    yield name, f
            elif part.kind == "projection":
                yield name, b + along
            else:
                yield name, b + (delta - along)
        else:
            raise ValueError(part.kind)


def build_part(part: Part, base_model, ft_model, svd: SVDCache | None = None, ckpt_model=None, seed: int = SEED):
    """A copy of base_model with the part's update added (built in fp32, cast to the base dtype)."""
    model = copy.deepcopy(base_model)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in part_values(part, base_model, ft_model, svd, ckpt_model, seed):
            params[name].copy_(value.to(params[name].dtype))
    return model


def stored_numbers(part: Part, base_model) -> int:
    params = dict(base_model.named_parameters())
    if part.kind == "random":
        return random_k(sum(p.numel() for p in params.values()), part.fraction)
    if part.kind == "blocks":
        return sum(p.numel() for n, p in params.items() if is_block(n))
    if part.kind == "embedding":
        return sum(p.numel() for n, p in params.items() if not is_block(n))
    if part.kind in ("layers", "layers-union", "layers-module", "layers-minus"):
        return sum(p.numel() for n, p in params.items() if covered(part, n))
    if part.kind == "rank":
        return sum((part.rank * sum(p.shape) if p.dim() == 2 else p.numel())
                   for n, p in params.items() if is_block(n))
    if part.kind == "layers-rank":
        return sum((part.rank * sum(p.shape) if p.dim() == 2 else p.numel())
                   for n, p in params.items() if covered(part, n))
    if part.kind == "rank-rest":
        return sum(p.numel() for n, p in params.items() if is_block(n))
    if part.kind in CHECKPOINT_KINDS + ("scale",):
        return sum(p.numel() for p in params.values())
    raise ValueError(part.kind)


# ---------------------------------------------------------------------------
# Snapshot description
# ---------------------------------------------------------------------------


def describe_difference(base_model, other_model) -> dict:
    """Entries of other_model that differ from base_model, per module type, per layer, embedding rows touched."""
    other = dict(other_model.named_parameters())
    by_type = defaultdict(lambda: {"changed": 0, "size": 0})
    by_layer = defaultdict(lambda: {"changed": 0, "size": 0})
    total_changed, total, embedding = 0, 0, None
    with torch.no_grad():
        for name, p in base_model.named_parameters():
            q = other[name].to(device=p.device, dtype=p.dtype)
            changed = q != p
            count = int(changed.sum())
            total_changed += count
            total += p.numel()
            for key, table in ((graft.module_type(name), by_type), (graft.layer_index(name), by_layer)):
                table[key]["changed"] += count
                table[key]["size"] += p.numel()
            if graft.module_type(name) == "embed_tokens":
                embedding = {"tensor": name, "rows": p.shape[0], "rows_touched": int(changed.any(dim=1).sum()),
                             "changed": count}
    layers = sorted(by_layer, key=lambda k: (k == "none", int(k) if k.isdigit() else 0))
    return {"changed": total_changed, "size": total, "share": total_changed / total,
            "by_module_type": dict(by_type), "by_layer": {k: by_layer[k] for k in layers}, "embedding": embedding}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def split_name(path: str) -> str:
    return Path(path).stem


def mc_paths(part_dir: Path, split: str) -> tuple[Path, Path]:
    pred = part_dir / f"{split_name(split)}.mc.jsonl"
    return pred, pred.with_name(pred.name.removesuffix(".jsonl") + ".score.json")


def probe_name(split: str, train: str | None = None) -> str:
    """A probe prediction file's name: cross-validated on split, or transferred from train."""
    return f"{split_name(split)}.probe-{VARIANT}" + (f".from-{split_name(train)}" if train else "") + ".jsonl"


def probe_paths(part_dir: Path, split: str, train: str | None = None) -> tuple[Path, Path]:
    pred = part_dir / probe_name(split, train)
    return pred, pred.with_name(pred.name.removesuffix(".jsonl") + ".score.json")


def write_score(gold: str, pred: Path, base: str, ft: str, out: Path) -> dict:
    """What score.py --gold --pred --base --ft --json prints, written to out."""
    result = score.score(gold, pred, base, ft)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def mc_done(part_dir: Path, split: str) -> bool:
    pred, sc = mc_paths(part_dir, split)
    return pred.exists() and pred.with_name(pred.name.removesuffix(".jsonl") + ".meta.json").exists() and sc.exists()


def probe_done(part_dir: Path, split: str, train: str | None = None) -> bool:
    pred, sc = probe_paths(part_dir, split, train)
    return pred.exists() and pred.with_name(pred.name.removesuffix(".jsonl") + ".meta.json").exists() and sc.exists()


def subset_jsonl(src: str | Path, dst: Path, ids: list[str]) -> Path:
    """Copy the lines of src whose id is in ids, in ids' order (for --limit runs)."""
    rows = {row["id"]: row for row in evaluate_model.read_jsonl(src)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(rows[i]) + "\n" for i in ids))
    return dst


class Scorer:
    """Holds the base and fine-tuned models on the device and scores parts into one run directory."""

    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.out = Path(args.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.checkpoints = dict(args.checkpoint or {})
        extra = {split: {"base": base, "finetuned": ft} for split, base, ft in (args.extra_mc or [])}
        self.mc_splits = list(args.splits) + [s for s in extra if s not in args.splits]
        self.probe_split = None if args.probe_split == "none" else args.probe_split
        self.probe_train = getattr(args, "probe_train", None)  # test mode: the probe is fitted on this split
        needed = set(self.mc_splits) | ({self.probe_split} if self.probe_split else set())
        if self.probe_split and self.probe_train:
            needed.add(self.probe_train)
        self.items = {s: evaluate_model.read_jsonl(s)[: args.limit] for s in sorted(needed)}
        self.gold, self.mc_ref, self.probe_ref = {}, {}, {}
        self._reference_files(extra)
        self.registry = update_registry(self.out, self.mc_splits, self.probe_split, self.gold, self.mc_ref,
                                        self.probe_ref, self.probe_train)
        t0 = time.time()
        self.base_model, self.tokenizer = evaluate_model.load_model(args.base, self.device)
        self.ft_model = graft.load_ft(args.ft, self.device)
        self.load_seconds = time.time() - t0
        self.total = sum(p.numel() for p in self.base_model.parameters())
        self.svd = SVDCache(args.max_rank)
        self.commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        print(f"loaded base and ft in {self.load_seconds:.0f}s; N = {self.total:,}", flush=True)

    def _reference_files(self, extra: dict[str, dict[str, str]]):
        """Gold and reference prediction paths; with --limit, copies cut to the scored items.

        The three default dev splits take their references from MC_REF and
        PROBE_REF; an --extra-mc split takes the two prediction files given with it.
        """
        for split, items in self.items.items():
            name = split_name(split)
            mc = extra.get(split) or {k: f"{v}/{name}.mc.jsonl" for k, v in MC_REF.items()}
            probe = {k: f"{v}/{probe_name(split, self.probe_train)}" for k, v in PROBE_REF.items()}
            gold = split
            if self.args.limit:
                ids = [item["id"] for item in items]
                ref = self.out / "references"
                gold = str(subset_jsonl(split, ref / f"{name}.jsonl", ids))
                if split in self.mc_splits:
                    mc = {k: str(subset_jsonl(v, ref / k / Path(v).name, ids)) for k, v in mc.items()}
                if split == self.probe_split:
                    probe = {k: str(subset_jsonl(v, ref / k / Path(v).name, ids)) for k, v in probe.items()}
            self.gold[split] = gold
            if split in self.mc_splits:
                self.mc_ref[split] = mc
            if split == self.probe_split:
                self.probe_ref[split] = probe

    def tag(self, label: str) -> str:
        return f"part-{label}" + (f"-limit-{self.args.limit}" if self.args.limit else "")

    def run(self, label: str) -> None:
        part = parse_part(label, self.args.snapshot_dir, self.checkpoints)
        part_dir = self.out / label
        need_mc = [s for s in self.mc_splits if not mc_done(part_dir, s)]
        need_probe = bool(self.probe_split) and not probe_done(part_dir, self.probe_split, self.probe_train)
        record_path = part_dir / "part.json"
        if record_path.exists() and not need_mc and not need_probe:
            print(f"{label}: done, skipped", flush=True)
            return
        part_dir.mkdir(parents=True, exist_ok=True)
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        seconds = {}

        stored = stored_numbers(part, self.base_model)
        info_part = {"label": label, "kind": part.kind, "base": self.args.base, "ft": self.args.ft,
                     "stored_numbers": stored, "total": self.total}
        if part.checkpoint:
            info_part["checkpoint"] = part.checkpoint
        if part.kind == "random":
            info_part["seed"] = self.args.seed

        if need_mc or need_probe:
            t0 = time.time()
            ckpt = graft.load_ft(part.checkpoint, self.device) if part.kind in CHECKPOINT_KINDS else None
            svd_before = self.svd.seconds
            model = build_part(part, self.base_model, self.ft_model, self.svd, ckpt, self.args.seed)
            del ckpt
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()  # return what the random draw or the SVDs held before scoring
            seconds["build"] = round(time.time() - t0, 1)
            seconds["svd"] = round(self.svd.seconds - svd_before, 1)
            print(f"{label}: built in {seconds['build']:.0f}s (svd {seconds['svd']:.0f}s), "
                  f"stored numbers {stored:,} ({stored / self.total:.4g} of N)", flush=True)
            model_name = f"part {label} of {self.args.ft} onto {self.args.base}"
            for split in need_mc:
                items = self.items[split]
                t0 = time.time()
                rows, extra = evaluate_model.predict(model, self.tokenizer, items, "mc", self.args.batch_size,
                                                     evaluate_model.DEFAULT_MAX_TOKENS, self.device)
                mc_seconds = time.time() - t0
                seconds[f"mc.{split_name(split)}"] = round(mc_seconds, 1)
                info = {"model": model_name, "split": split, "format": "mc", "n": len(items),
                        "batch_size": self.args.batch_size, "load_seconds": seconds["build"],
                        "total_seconds": round(seconds["build"] + mc_seconds, 1)}
                pred, sc = mc_paths(part_dir, split)
                evaluate_model.write_predictions(pred, items, rows, info, {**extra, "part": info_part})
                write_score(self.gold[split], pred, self.mc_ref[split]["base"], self.mc_ref[split]["finetuned"], sc)
            if need_probe:
                tag = self.tag(label)
                info = {"model": model_name, "load_seconds": seconds["build"], "graft": info_part}
                # Test mode extracts the training split too; its features fit the probe that predicts the test split.
                for split in ([self.probe_train] if self.probe_train else []) + [self.probe_split]:
                    npy, shape, ex_seconds = probe_grafts.extract_graft(
                        model, self.tokenizer, self.items[split], split, VARIANT, tag, info,
                        self.args.probe_batch_size, self.args.probe_max_tokens, self.device)
                    key = "extract" if split == self.probe_split and not self.probe_train else f"extract.{split_name(split)}"
                    seconds[key] = round(ex_seconds, 1)
                    print(f"{label}: features {shape} on {split_name(split)} in {ex_seconds:.0f}s", flush=True)
            if self.device.startswith("cuda"):
                seconds["peak_allocated_gib_before_cv"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            del model
            gc.collect()
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()

        if need_probe:
            split = self.probe_split
            tag = self.tag(label)
            t0 = time.time()
            common = dict(tag=tag, split=split, variant=VARIANT, no_question=False, device=self.device,
                          lambdas=sorted(probe_knowledge.LAMBDAS), out_dir=str(part_dir))
            if self.probe_train:
                probe_knowledge.cmd_transfer(argparse.Namespace(train_split=self.probe_train, **common))
                seconds["transfer"] = round(time.time() - t0, 1)
            else:
                probe_knowledge.cmd_cv(argparse.Namespace(**common))
                seconds["cv"] = round(time.time() - t0, 1)
            # cmd_cv and cmd_transfer write <out_dir>/<tag>/; move their two files up into the part directory.
            written = part_dir / tag
            pred, sc = probe_paths(part_dir, split, self.probe_train)
            for src in (written / pred.name, written / pred.name.replace(".jsonl", ".meta.json")):
                os.replace(src, part_dir / src.name)
            written.rmdir()
            write_score(self.gold[split], pred, self.probe_ref[split]["base"], self.probe_ref[split]["finetuned"], sc)
            feature_dir = probe_knowledge.FEATURE_DIR / tag
            if feature_dir.name.startswith("part-") and feature_dir.exists():
                shutil.rmtree(feature_dir)
            gc.collect()
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()

        if self.device.startswith("cuda"):
            seconds["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            seconds["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        if record_path.exists():
            # A finished part scored on a split added later: keep its record, note the later run.
            record = json.loads(record_path.read_text())
            record.setdefault("later_runs", []).append({"commit": self.commit, "seconds": seconds})
        else:
            record = {**info_part, "share": stored / self.total, "commit": self.commit, "limit": self.args.limit,
                      "seconds": seconds, "load_both_models_seconds": round(self.load_seconds, 1)}
        _atomic_write(record_path, json.dumps(record, indent=2) + "\n")
        print(f"{label}: finished {json.dumps(seconds)}", flush=True)
        write_summary(self.out, self.total)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _meta(pred: Path | str) -> dict:
    pred = Path(pred)
    return json.loads(pred.with_name(pred.name.removesuffix(".jsonl") + ".meta.json").read_text())


def _sort_key(row: dict):
    part = row["label"]
    numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?(?:e-?\d+)?", part)]
    return (KIND_ORDER.index(row["kind"]), -numbers[0] if row["kind"] == "random" else 0, numbers, part)


def _probe_choice(meta: dict) -> dict:
    """What a probe's meta says about its layers: the per-layer curve (cv) or the chosen layer and lambda (transfer)."""
    if meta.get("mode") == "transfer":
        return {"layer": meta["layer"], "lambda": meta["lambda"]}
    return {"per_layer_accuracy": meta["per_layer_accuracy"]}


def update_registry(out: Path, mc_splits: list[str], probe_split: str | None, gold: dict, mc_ref: dict,
                    probe_ref: dict, probe_train: str | None = None) -> dict:
    """Merge this process's splits and reference files into <out>/references.json and return it.

    The summary shows every split in the registry, so processes scoring
    different splits into one run directory share one summary.
    """
    path = out / REGISTRY
    registry = json.loads(path.read_text()) if path.exists() else {"mc": {}, "probe": {}}
    for split in mc_splits:
        registry["mc"][split] = {"gold": gold[split], **mc_ref[split]}
    if probe_split:
        registry["probe"][probe_split] = {"gold": gold[probe_split], **probe_ref[probe_split]}
        if probe_train:
            registry["probe"][probe_split]["train"] = probe_train
    _atomic_write(path, json.dumps(registry, indent=2) + "\n")
    return registry


def summary_rows(out: Path, registry: dict, total: int) -> list[dict]:
    """One row per finished part plus the base and fine-tuned references, scored on the same items.

    A split or the probe that a part was not scored on is None in its row.
    """
    mc_splits, probe_splits = registry["mc"], registry["probe"]
    rows = []
    for ref, stored in (("base", 0), ("finetuned", total)):
        row = {"label": ref, "kind": "reference", "stored_numbers": stored, "share": stored / total, "mc": {},
               "probe": None}
        for split, files in mc_splits.items():
            pred = files[ref]
            masses = [sum(math.exp(v) for v in r["scores"]) for r in evaluate_model.read_jsonl(pred)]
            row["mc"][split_name(split)] = {"accuracy": score.score(files["gold"], pred)["accuracy"],
                                            "recovery": float(ref == "finetuned"), "recovery_ci95": None,
                                            "letter_mass_mean": sum(masses) / len(masses)}
        for split, files in probe_splits.items():
            # The per-layer curve, or the transferred probe's layer, comes from the reference run's own meta
            # (all items, also under --limit).
            meta = _meta(f"{PROBE_REF[ref]}/{probe_name(split, files.get('train'))}")
            row["probe"] = {"accuracy": score.score(files["gold"], files[ref])["accuracy"],
                            "recovery": float(ref == "finetuned"), "recovery_ci95": None, **_probe_choice(meta)}
        rows.append(row)
    for record_path in sorted(out.glob("*/part.json")):
        record = json.loads(record_path.read_text())
        part_dir = record_path.parent
        row = {"label": record["label"], "kind": record["kind"], "stored_numbers": record["stored_numbers"],
               "share": record["share"], "mc": {}, "probe": None}
        for split in mc_splits:
            pred, sc = mc_paths(part_dir, split)
            if not mc_done(part_dir, split):
                row["mc"][split_name(split)] = None
                continue
            result, meta = json.loads(sc.read_text()), _meta(pred)
            row["mc"][split_name(split)] = {"accuracy": result["accuracy"], "recovery": result["recovery"]["value"],
                                            "recovery_ci95": result["recovery"]["ci95"],
                                            "letter_mass_mean": meta["letter_mass_mean"]}
        for split, files in probe_splits.items():
            if not probe_done(part_dir, split, files.get("train")):
                continue
            pred, sc = probe_paths(part_dir, split, files.get("train"))
            result, meta = json.loads(sc.read_text()), _meta(pred)
            row["probe"] = {"accuracy": result["accuracy"], "recovery": result["recovery"]["value"],
                            "recovery_ci95": result["recovery"]["ci95"], **_probe_choice(meta)}
        rows.append(row)
    return sorted(rows, key=_sort_key)


def summary_markdown(rows: list[dict], names: list[str]) -> str:
    def pct(entry, key="accuracy"):
        return "-" if entry is None else f"{100 * entry[key]:.2f}"

    def rec(entry):
        if entry is None:
            return "-"
        if entry["recovery_ci95"] is None:
            return f"{entry['recovery']:.3f}"
        low, high = entry["recovery_ci95"]
        return f"{entry['recovery']:.3f} [{low:.3f}, {high:.3f}]"

    def mass(entry):
        return "-" if entry is None else f"{entry['letter_mass_mean']:.3f}"

    header = ["part", "stored numbers", "share of N"]
    header += [f"{n} MC acc" for n in names] + [f"{n} MC recovery" for n in names]
    header += [f"{n} mass A-D" for n in names] + ["probe acc", "probe recovery"]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for row in rows:
        cells = [row["label"], f"{row['stored_numbers']:,}", f"{row['share']:.4g}"]
        cells += [pct(row["mc"][n]) for n in names]
        cells += [rec(row["mc"][n]) for n in names]
        cells += [mass(row["mc"][n]) for n in names]
        cells += [pct(row["probe"]), rec(row["probe"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_summary(out: Path, total: int) -> None:
    registry = json.loads((out / REGISTRY).read_text())
    # The default dev splits first, in their usual order, then any extra split.
    order = sorted(registry["mc"], key=lambda s: (SPLITS.index(s) if s in SPLITS else len(SPLITS)))
    registry["mc"] = {s: registry["mc"][s] for s in order}
    rows = summary_rows(out, registry, total)
    _atomic_write(out / "summary.json", json.dumps(rows, indent=2) + "\n")
    _atomic_write(out / "summary.md", summary_markdown(rows, [split_name(s) for s in order]))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def describe_snapshots(args) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_model, _ = evaluate_model.load_model(args.base, args.device)
    result = {"base": args.base, "snapshot_dir": args.snapshot_dir, "snapshots": {}}
    for name in args.describe_snapshots:
        path = str(Path(args.snapshot_dir) / name)
        snapshot, _ = evaluate_model.load_model(path, args.device)
        result["snapshots"][name] = {"path": path, **describe_difference(base_model, snapshot)}
        print(f"{name}: {result['snapshots'][name]['changed']:,} entries differ from base", flush=True)
        del snapshot
    (out / "snapshot-differences.json").write_text(json.dumps(result, indent=2) + "\n")


def sample_items(src: str | Path, n: int, seed: int = SEED) -> list[dict]:
    """A seeded random sample of n items of a JSONL split (random.Random(seed).sample), sorted by id."""
    import random

    rows = evaluate_model.read_jsonl(src)
    return sorted(random.Random(seed).sample(rows, n), key=lambda row: row["id"])


def check_selection(labels: list[str], selection: str | Path, out_dir: str | Path) -> dict:
    """Refuse test scoring unless selection.json exists, lists every label, and predates every test output.

    Returns the selection. A test output older than selection.json would mean a
    test split was scored before the choice was written down.
    """
    selection = Path(selection)
    if not selection.exists():
        raise SystemExit(f"test mode refused: {selection} does not exist; write the selection before scoring test")
    chosen = json.loads(selection.read_text())
    listed = chosen.get("parts")
    if not isinstance(listed, list):
        raise SystemExit(f"test mode refused: {selection} has no list under \"parts\"")
    missing = [label for label in labels if label not in listed]
    if missing:
        raise SystemExit(f"test mode refused: {', '.join(missing)} not listed in {selection}")
    written = selection.stat().st_mtime
    out_dir = Path(out_dir)
    if out_dir.exists():
        older = [p for p in out_dir.rglob("*") if p.is_file() and p.stat().st_mtime < written]
        if older:
            raise SystemExit(f"test mode refused: {older[0]} is older than {selection}")
    return chosen


def name_path(text: str) -> tuple[str, str]:
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"expected name=path, got {text!r}")
    return name, path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", help="part labels to score, in order")
    parser.add_argument("--describe-snapshots", nargs="+", help="snapshot names to compare with base (no scoring)")
    parser.add_argument("--test", action="store_true",
                        help="score the test splits; only parts listed in --selection (see above)")
    parser.add_argument("--selection", default=SELECTION, help="selection.json that test mode requires")
    parser.add_argument("--write-sample", nargs=3, metavar=("SRC", "N", "OUT"),
                        help="write a seeded (--seed) random sample of N items of SRC, sorted by id, to OUT")
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--ft", default=FT)
    parser.add_argument("--snapshot-dir", default=SNAPSHOT_DIR)
    parser.add_argument("--checkpoint", type=name_path, action="append", metavar="NAME=PATH",
                        help="path of the model that minus-NAME and checkpoint-NAME use (default <snapshot-dir>/NAME)")
    parser.add_argument("--splits", nargs="*", default=SPLITS, help="multiple-choice dev splits (none: --extra-mc only)")
    parser.add_argument("--extra-mc", nargs=3, action="append", metavar=("SPLIT", "BASE_PRED", "FT_PRED"),
                        help="one more multiple-choice split, with the base and fine-tuned models' predictions on it")
    parser.add_argument("--probe-split", default=PROBE_SPLIT, help='"none" skips the knowledge probe')
    parser.add_argument("--out-dir", help=f"run directory (default {OUT_DIR}; with --test {TEST_OUT_DIR})")
    parser.add_argument("--limit", type=int, help="score only the first N items (writes to <out-dir>-limit-N)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-rank", type=int, default=MAX_RANK, help="singular triplets kept per matrix")
    parser.add_argument("--batch-size", type=int, default=evaluate_model.DEFAULT_BATCH_SIZE["mc"])
    parser.add_argument("--probe-batch-size", type=int, default=256)
    parser.add_argument("--probe-max-tokens", type=int, default=64 * 1024)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.test:
        if args.extra_mc or args.splits != SPLITS or args.probe_split != PROBE_SPLIT:
            parser.error("--test scores its fixed test splits; drop --splits, --extra-mc and --probe-split")
        if not args.parts or args.describe_snapshots or args.write_sample:
            parser.error("--test needs --parts and nothing else to do")
        args.splits, args.probe_split, args.probe_train = TEST_SPLITS, TEST_PROBE_SPLIT, PROBE_SPLIT
        args.out_dir = args.out_dir or TEST_OUT_DIR
        out = f"{args.out_dir.rstrip('/')}-limit-{args.limit}" if args.limit else args.out_dir
        check_selection(args.parts, args.selection, out)
    else:
        args.out_dir = args.out_dir or OUT_DIR
        scored = args.splits + [e[0] for e in args.extra_mc or []] + [args.probe_split]
        if any("_test" in Path(s).name for s in scored):
            parser.error("graft_parts.py scores dev splits only, unless --test")
    if args.write_sample:
        src, n, out = args.write_sample
        rows = sample_items(src, int(n), args.seed)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"wrote {len(rows)} items of {src} to {out}", flush=True)
    if args.limit:
        args.out_dir = f"{args.out_dir.rstrip('/')}-limit-{args.limit}"
    if args.describe_snapshots:
        describe_snapshots(args)
    if args.parts:
        for label in args.parts:
            parse_part(label, args.snapshot_dir, dict(args.checkpoint or {}))  # fail early on a bad label
        scorer = Scorer(args)
        for label in args.parts:
            scorer.run(label)


if __name__ == "__main__":
    main()
