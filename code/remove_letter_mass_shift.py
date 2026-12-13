"""Remove the letter-mass shift from the fine-tuning update.

Goal: split delta = theta_ft - theta_base into delta_keep + c so that
theta_base + delta_keep gives the letters A-D the same probability as the base
model does, item by item, with c as small as the method below makes it.

For a multiple-choice prompt x (the prompt the fine-tune trained on, thinking
off, answer position = the next token), the letter mass is
m_theta(x) = sum over t in A-D of p_theta(t | x), and its log-odds is

    l_theta(x) = log m - log(1 - m)
               = logsumexp(letter logits) - logsumexp(non-letter logits),

computed from float32 logits. The objective on a fixed batch B of training
prompts is

    L(theta) = mean over x in B of (l_theta(x) - l_base(x))^2.

No gold label enters L or the choice of iterate; gold labels are read only to
report dev accuracy.

Descent: start at theta_ft (fp32 master weights) and take Polyak steps
theta <- theta - (L / ||grad L||^2) * grad L. If a step raises L on B, it is
halved and retried (up to --max-halvings times; then the run stops at the
current iterate). The run stops when L on B falls by no more than --min-drop
(2%) of its value in a step, when L or the gradient is 0, or after --steps (30)
steps. The kept iterate is the one with the lowest L on a second fixed batch
of training prompts (step 0, theta_ft itself, included).

Gradients are taken in fp32 weights under bf16 autocast, in micro-batches, as
learn_graft_mask.py does. l_base is computed the same way, with the base
weights loaded into the same fp32 model, so starting from theta_base gives
L = 0 exactly.

Batches: 2 * --batch-size (2 x 1,024) distinct medmcqa_train items drawn with
random.Random(--seed).sample; the first half is B, the second the selection
batch. Prompts are built and truncated as finetune.py builds them (the prompt
part of finetune.build_example, max length 1,024 with the two target tokens).

Per step the log records L on both batches, mean and median letter mass on
both, ||theta - theta_ft||, the step size and halvings, and on the first
--dev-items (1,000) items of medmcqa_dev (evaluation prompts, untruncated) the
mean and median letter mass and MC accuracy.

Outputs:
  <--out-model>/              the kept iterate in fp32 with the tokenizer,
                              loadable with from_pretrained (git-ignored)
  <--out-dir>/steps.jsonl     one line per step, written as the run goes
  <--out-dir>/result.json     settings, step log, kept step, and a description
                              of c = theta_ft - theta_kept: ||c|| / ||delta||,
                              cosine(c, delta), the share of ||c||^2 per layer
                              and per module type, and the stable rank
                              ||c||_F^2 / ||c||_2^2 of the --top-matrices
                              matrices with the largest ||c||^2

GPU memory: the fp32 model and its gradient (6.9 GB each), bf16 autocast copies
of the weights and the activations of a micro-batch; theta_ft, the previous
iterate and the kept iterate stay on the CPU.

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/remove_letter_mass_shift.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_model  # noqa: E402
import finetune  # noqa: E402
import graft  # noqa: E402

FT = "checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32"
TOKENIZER = "checkpoints/2026-11-18-qwen3-1.7b-medmcqa"
OUT_MODEL = "checkpoints/2026-12-13-nov18-without-letter-mass-shift"
OUT_DIR = "runs/2026-12-13-graft-parts/remove-letter-mass-shift"
TRAIN = "data/splits/medmcqa_train.jsonl"
DEV = "data/splits/medmcqa_dev.jsonl"
SEED = 5300


# ---------------------------------------------------------------------------
# Letter log-odds and the objective
# ---------------------------------------------------------------------------


def letter_log_odds(logits: torch.Tensor, letter_ids: torch.Tensor) -> torch.Tensor:
    """logsumexp(letter logits) - logsumexp(other logits), per row, in float32."""
    logits = logits.float()
    is_letter = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    is_letter[letter_ids] = True
    letters = torch.logsumexp(logits[:, is_letter], dim=-1)
    others = torch.logsumexp(logits.masked_fill(is_letter, -math.inf), dim=-1)
    return letters - others


def _autocast(device, enabled: bool):
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16) if enabled else nullcontext()


def _answer_logits(model, seqs: list[list[int]], pad_id: int, device) -> torch.Tensor:
    input_ids, attention_mask, position_ids = evaluate_model.left_pad(seqs, pad_id, device)
    return model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                 logits_to_keep=1, use_cache=False).logits[:, -1, :]


def log_odds(model, seqs, pad_id, letter_ids, micro_batch, device, autocast=True) -> torch.Tensor:
    """l_theta(x) for every sequence (no gradient), on the CPU."""
    out = []
    with torch.no_grad(), _autocast(device, autocast):
        for start in range(0, len(seqs), micro_batch):
            logits = _answer_logits(model, seqs[start: start + micro_batch], pad_id, device)
            out.append(letter_log_odds(logits, letter_ids).cpu())
    return torch.cat(out)


def objective(model, seqs, targets, pad_id, letter_ids, micro_batch, device, autocast=True, gradient=False):
    """L = mean (l_theta - target)^2 and the per-item l_theta; with gradient, dL accumulates in p.grad."""
    if gradient:
        model.zero_grad(set_to_none=True)
    n = len(seqs)
    values = []
    total = 0.0
    for start in range(0, n, micro_batch):
        chunk = seqs[start: start + micro_batch]
        target = targets[start: start + micro_batch].to(device)
        with (nullcontext() if gradient else torch.no_grad()), _autocast(device, autocast):
            logits = _answer_logits(model, chunk, pad_id, device)
            ell = letter_log_odds(logits, letter_ids)
        loss = ((ell - target) ** 2).sum() / n
        if gradient:
            loss.backward()
        total += float(loss.detach())
        values.append(ell.detach().cpu())
    return total, torch.cat(values)


def masses(ell: torch.Tensor) -> dict:
    m = torch.sigmoid(ell.double()).tolist()
    return {"mean": sum(m) / len(m), "median": statistics.median(m)}


# ---------------------------------------------------------------------------
# Polyak descent
# ---------------------------------------------------------------------------


def _params(model) -> dict[str, torch.nn.Parameter]:
    return dict(model.named_parameters())


def cpu_copy(model) -> dict[str, torch.Tensor]:
    return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()}


@torch.no_grad()
def load_values(model, values: dict[str, torch.Tensor]) -> None:
    for n, p in model.named_parameters():
        p.copy_(values[n].to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def distance(model, reference: dict[str, torch.Tensor]) -> float:
    total = 0.0
    for n, p in model.named_parameters():
        total += float(((p.detach().float() - reference[n].to(p.device, torch.float32)) ** 2).sum())
    return math.sqrt(total)


@torch.no_grad()
def grad_norm_sq(model) -> float:
    return sum(float((p.grad.float() ** 2).sum()) for p in model.parameters() if p.grad is not None)


def polyak_descent(model, batch, select, pad_id, letter_ids, *, steps=30, min_drop=0.02, max_halvings=10,
                   micro_batch=8, device="cuda", autocast=True, reference=None, report=None, log=print,
                   on_step=None):
    """Polyak steps on L over batch = (seqs, targets); keep the iterate with the lowest L on select.

    reference: parameters to measure ||theta - reference|| against (default:
    the starting iterate). report(model) -> dict adds fields (e.g. dev scores)
    to each step's row. Returns (kept parameters on the CPU, kept step, rows).
    The model is left at the last iterate.
    """
    seqs, targets = batch
    sel_seqs, sel_targets = select
    for p in model.parameters():
        p.requires_grad_(True)
    if reference is None:
        reference = cpu_copy(model)
    args = dict(pad_id=pad_id, letter_ids=letter_ids, micro_batch=micro_batch, device=device, autocast=autocast)

    def row_for(step, loss, ell, extra):
        t0 = time.time()
        sel_loss, sel_ell = objective(model, sel_seqs, sel_targets, **args)
        row = {"step": step, "L": loss, "L_select": sel_loss, "mass": masses(ell), "mass_select": masses(sel_ell),
               "distance_from_start": distance(model, reference), **extra}
        if report is not None:
            row.update(report(model))
        row["eval_seconds"] = round(time.time() - t0, 1)
        return row

    t0 = time.time()
    loss, ell = objective(model, seqs, targets, gradient=True, **args)
    g2 = grad_norm_sq(model)
    row = row_for(0, loss, ell, {"grad_norm": math.sqrt(g2), "step_size": None, "halvings": 0,
                                 "seconds": round(time.time() - t0, 1)})
    rows = [row]
    log(row)
    if on_step:
        on_step(row)
    best_loss, best_step, best = row["L_select"], 0, cpu_copy(model)

    for step in range(1, steps + 1):
        if loss == 0 or g2 == 0:
            log({"stop": "L or its gradient is 0", "step": step - 1})
            break
        t0 = time.time()
        eta = loss / g2
        previous = cpu_copy(model)
        grads = {n: p.grad for n, p in model.named_parameters()}
        accepted = False
        for halvings in range(max_halvings + 1):
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.copy_(previous[n].to(p.device) - eta * grads[n])
            trial, _ = objective(model, seqs, targets, **args)
            if trial < loss:
                accepted = True
                break
            eta /= 2
        del grads
        if not accepted:
            load_values(model, previous)
            log({"stop": f"L did not fall after {max_halvings} halvings", "step": step - 1})
            break
        del previous
        new_loss, ell = objective(model, seqs, targets, gradient=True, **args)
        g2 = grad_norm_sq(model)
        row = row_for(step, new_loss, ell, {"grad_norm": math.sqrt(g2), "step_size": eta, "halvings": halvings,
                                            "seconds": round(time.time() - t0, 1)})
        rows.append(row)
        log(row)
        if on_step:
            on_step(row)
        if row["L_select"] < best_loss:
            best_loss, best_step, best = row["L_select"], step, cpu_copy(model)
        drop = (loss - new_loss) / loss
        loss = new_loss
        if drop <= min_drop:
            log({"stop": f"L fell by {100 * drop:.2f}% (<= {100 * min_drop:g}%)", "step": step})
            break
    model.zero_grad(set_to_none=True)
    return best, best_step, rows


# ---------------------------------------------------------------------------
# Description of c
# ---------------------------------------------------------------------------


@torch.no_grad()
def describe_removed(base: dict[str, torch.Tensor], ft: dict[str, torch.Tensor], kept: dict[str, torch.Tensor],
                     top_matrices: int = 8, device="cpu") -> dict:
    """c = ft - kept against delta = ft - base: norms, cosine, shares of ||c||^2, stable ranks."""
    c_sq = delta_sq = dot = 0.0
    by_layer, by_type = defaultdict(float), defaultdict(float)
    per_tensor = {}
    for name in ft:
        f = ft[name].to(device, torch.float32)
        c = f - kept[name].to(device, torch.float32)
        d = f - base[name].to(device, torch.float32)
        sq = float((c.double() ** 2).sum())
        c_sq += sq
        delta_sq += float((d.double() ** 2).sum())
        dot += float((c.double() * d.double()).sum())
        by_layer[graft.layer_index(name)] += sq
        by_type[graft.module_type(name)] += sq
        per_tensor[name] = {"c_sq": sq, "shape": list(c.shape)}
    share = lambda table: {k: v / c_sq if c_sq else 0.0 for k, v in table.items()}  # noqa: E731
    layers = sorted(by_layer, key=lambda k: (k == "none", int(k) if k.isdigit() else 0))
    matrices = sorted((n for n in per_tensor if len(per_tensor[n]["shape"]) == 2),
                      key=lambda n: -per_tensor[n]["c_sq"])[:top_matrices]
    top = []
    for name in matrices:
        c = ft[name].to(device, torch.float32) - kept[name].to(device, torch.float32)
        spectral = float(torch.linalg.matrix_norm(c, ord=2))
        top.append({"tensor": name, "share_of_c_sq": per_tensor[name]["c_sq"] / c_sq if c_sq else 0.0,
                    "frobenius": math.sqrt(per_tensor[name]["c_sq"]), "spectral": spectral,
                    "stable_rank": per_tensor[name]["c_sq"] / spectral ** 2 if spectral else 0.0,
                    "shape": per_tensor[name]["shape"]})
    return {"c_norm": math.sqrt(c_sq), "delta_norm": math.sqrt(delta_sq),
            "c_over_delta": math.sqrt(c_sq / delta_sq) if delta_sq else None,
            "cosine_c_delta": dot / math.sqrt(c_sq * delta_sq) if c_sq and delta_sq else None,
            "share_by_layer": {k: share(by_layer)[k] for k in layers},
            "share_by_module_type": dict(sorted(share(by_type).items(), key=lambda kv: -kv[1])),
            "largest_matrices": top}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def train_prompts(tokenizer, items: list[dict], max_length: int) -> list[list[int]]:
    """Prompt ids as finetune.build_example builds and truncates them, without the target tokens."""
    encode = lambda item: finetune.prompt_ids(tokenizer, item)  # noqa: E731
    return [finetune.fit_prompt(tokenizer, item, encode, 2, max_length)[1] for item in items]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--ft", default=FT, help="fine-tuned fp32 weights")
    parser.add_argument("--tokenizer", default=TOKENIZER)
    parser.add_argument("--train", default=TRAIN)
    parser.add_argument("--dev", default=DEV)
    parser.add_argument("--dev-items", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1024, help="items in B and in the selection batch")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--min-drop", type=float, default=0.02)
    parser.add_argument("--max-halvings", type=int, default=10)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--top-matrices", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-model", default=OUT_MODEL)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if "_test" in Path(args.dev).name or "_test" in Path(args.train).name:
        parser.error("dev and train splits only")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    pad_id = evaluate_model.pad_id_of(tokenizer)
    letter_ids = torch.tensor(evaluate_model.letter_token_ids(tokenizer), device=device)

    train_items = finetune.read_jsonl(args.train)
    drawn = random.Random(args.seed).sample(range(len(train_items)), 2 * args.batch_size)
    batch_items = [train_items[i] for i in drawn[: args.batch_size]]
    select_items = [train_items[i] for i in drawn[args.batch_size:]]
    batch_seqs = train_prompts(tokenizer, batch_items, args.max_length)
    select_seqs = train_prompts(tokenizer, select_items, args.max_length)
    dev_items = finetune.read_jsonl(args.dev, args.dev_items)
    dev_seqs = [finetune.prompt_ids(tokenizer, item) for item in dev_items]
    dev_gold = torch.tensor([int(item["answer"]) for item in dev_items])
    del train_items

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    model.to(device).eval()
    base = cpu_copy(model)
    common = dict(pad_id=pad_id, letter_ids=letter_ids, micro_batch=args.micro_batch, device=device)
    # Targets: the base model's log-odds, computed the way every iterate's are.
    batch_targets = log_odds(model, batch_seqs, **common)
    select_targets = log_odds(model, select_seqs, **common)
    base_dev = log_odds(model, dev_seqs, **common)
    ft = cpu_copy(graft.load_ft(args.ft, "cpu"))
    load_values(model, ft)
    print(f"loaded and computed base targets in {time.time() - start:.0f}s", flush=True)

    def dev_report(m) -> dict:
        scores = []
        with torch.no_grad(), _autocast(device, True):
            for s in range(0, len(dev_seqs), args.micro_batch * 4):
                logits = _answer_logits(m, dev_seqs[s: s + args.micro_batch * 4], pad_id, device)
                scores.append(torch.cat([letter_log_odds(logits, letter_ids).unsqueeze(1),
                                         logits.float()[:, letter_ids]], dim=1).cpu())
        scores = torch.cat(scores)
        accuracy = float((scores[:, 1:].argmax(1) == dev_gold).float().mean())
        dev_mass = masses(scores[:, 0])
        return {"dev_mass": dev_mass, "dev_accuracy": accuracy,
                "dev_L": float(((scores[:, 0] - base_dev) ** 2).mean())}

    base_row = {"base_dev_mass": masses(base_dev)}
    print(json.dumps(base_row), flush=True)
    steps_path = out_dir / "steps.jsonl"
    steps_file = steps_path.open("w")

    def on_step(row):
        steps_file.write(json.dumps(row) + "\n")
        steps_file.flush()

    kept, kept_step, rows = polyak_descent(
        model, (batch_seqs, batch_targets), (select_seqs, select_targets), pad_id, letter_ids,
        steps=args.steps, min_drop=args.min_drop, max_halvings=args.max_halvings, micro_batch=args.micro_batch,
        device=device, reference=ft, report=dev_report, log=lambda r: print(json.dumps(r), flush=True),
        on_step=on_step)
    steps_file.close()

    load_values(model, kept)
    model.save_pretrained(args.out_model, safe_serialization=True)
    tokenizer.save_pretrained(args.out_model)
    print(f"kept step {kept_step}; saved to {args.out_model}", flush=True)
    del model
    torch.cuda.empty_cache() if device.startswith("cuda") else None
    description = describe_removed(base, ft, kept, args.top_matrices, device)
    result = {"settings": {k: v for k, v in vars(args).items()}, "base_dev": base_row["base_dev_mass"],
              "kept_step": kept_step, "steps": rows, "c": description,
              "seconds": round(time.time() - start, 1)}
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in description.items() if k != "share_by_layer"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
