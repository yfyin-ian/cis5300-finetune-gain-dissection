"""Learn a graft mask on the task loss, as Panigrahi et al. (2023) do.

The grafted model is theta_pre + gamma * delta, delta = theta_ft - theta_pre,
over the eligible parameters (the transformer blocks by default); every other
parameter keeps its base value. The mask starts from gamma_base, the eligible
entries whose |delta| is strictly above the k-th largest, k = int(s * N), N the
number of eligible entries, one threshold over all eligible tensors (their
src/graft_trainer.py: create_basepatch). It is parametrized by a real score S
per entry, S ~ Uniform[0, 1) at the start:

    gamma = gamma_base + (1 - 2 gamma_base) * sigmoid(S - 10)

so at the start sigmoid(S - 10) lies in [4.5e-5, 1.24e-4) and gamma is within
1.24e-4 of gamma_base.
One step (their train_graft):

  1. load the soft-mask graft theta_pre + gamma * delta into the fp32 model;
  2. on --examples-per-step training examples drawn at random, take the
     gradient g of the mean task loss with respect to the parameters;
  3. S <- S - lr * (1 - 2 gamma_base) * (g * delta) * sigmoid'(S - 10),
     which is gradient descent on S (no optimizer object, lr 1e7);
  4. round gamma (torch.round, so an entry flips once its S passes 10), graft
     the rounded mask into a bf16 model and score it on a fresh draw of
     --examples-per-step training items and on the first --dev-items items of
     the dev split (letter argmax, as code/evaluate_model.py scores).

The rounded mask with the best train + dev accuracy is kept (strict
improvement; gamma_base itself, logged as step 0, is not a candidate). Its size
is whatever the steps made it, not the budget.

The task loss (--task-loss) is by default the fine-tuning loss of
code/finetune.py: cross-entropy on the gold letter and <|im_end|> after the
multiple-choice prompt. "letters" is cross-entropy over the four logits of the
A-D tokens at the answer position only, the analogue of the label-word loss of
their GPT-2 runs. fp32 weights with bf16 autocast; S and the update are fp32.
Every step's log line carries the dev accuracy of gamma_base alone (step 0).

GPU memory on Qwen3-1.7B (1,409,408,000 eligible entries): the fp32 working
model (6.9 GB), the bf16 base model, which also serves as theta_pre, and a bf16
copy for scoring (3.4 GB each), and for the eligible entries the fine-tuned
values, S and the parameter gradient in fp32 (5.6 GB each) and gamma_base as
bool (1.4 GB): about 32 GB before activations. Activations cost about 3.8 MB
per token under bf16 autocast, plus 2.8 GB of cached bf16 weights, so the
gradient runs in micro-batches of 8 sequences (--micro-batch).

Output in --out-dir, for --tag T:
  learn-T.steps.jsonl       one line per step (loss, mask size, entries added
                            to and dropped from gamma_base, accuracies, time)
  learn-T.mask.pt           the kept mask: per tensor, int32 flat indices of
                            the grafted entries (not in git)
  learn-T.breakdown.json    where the grafted entries sit (graft.graft_breakdown)
  <split>.<format>.learned-T.jsonl / .meta.json   predictions of the grafted
                            model in the evaluation format, for code/score.py

With --mask, a saved mask is loaded and only the scoring runs.

Usage:
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python code/learn_graft_mask.py \\
        --ft checkpoints/2026-12-08-qwen3-1.7b-medmcqa-sgd-frozen-embedding/fp32 \\
        --base-fraction 1e-5 --tag top-1e-5 \\
        --splits data/splits/medmcqa_dev.jsonl data/splits/medqa_dev.jsonl data/splits/mmlu_nonmed_dev.jsonl \\
        --out-dir runs/2026-12-08-learned-mask
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_model  # noqa: E402
import finetune  # noqa: E402
import graft  # noqa: E402

SIGMOID_BIAS = 10.0


def soft_mask(gamma_base: torch.Tensor, scores: torch.Tensor, bias: float = SIGMOID_BIAS) -> torch.Tensor:
    """gamma = gamma_base + (1 - 2 gamma_base) * sigmoid(S - bias), in S's dtype."""
    gb = gamma_base.to(scores.dtype)
    return gb + (1.0 - 2.0 * gb) * torch.sigmoid(scores - bias)


def rounded_mask(gamma_base: torch.Tensor, scores: torch.Tensor, bias: float = SIGMOID_BIAS) -> torch.Tensor:
    """round(gamma) as bool, with torch.round as in the reference code."""
    return torch.round(soft_mask(gamma_base, scores, bias)).bool()


def base_mask(deltas: dict[str, torch.Tensor], fraction: float) -> tuple[dict[str, torch.Tensor], dict]:
    """gamma_base: |delta| strictly above the k-th largest, k = int(fraction * N)."""
    total = sum(d.numel() for d in deltas.values())
    k = int(fraction * total)
    if k < 1:
        raise ValueError(f"fraction {fraction} of {total} entries selects nothing")
    bits = graft.kth_largest_bits(deltas, k)
    masks = {name: graft._abs_bits(d) > bits for name, d in deltas.items()}
    info = {"fraction": fraction, "eligible_total": total, "k": k,
            "kth_largest": graft._bits_to_float(bits), "size": sum(int(m.sum()) for m in masks.values())}
    return masks, info


def letter_loss(model, batch: dict, num_items: int | None = None):
    """Cross-entropy over the four logits of A-D at the answer position, nothing on <|im_end|>.

    The analogue of the label-word loss of Panigrahi et al.'s GPT-2 runs. Rows
    are left-padded as in finetune.completion_loss, so the logits at position
    -3 predict the letter. Returns (loss, outputs, per-row losses [rows, 1],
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
    letters = outputs.logits[:, 0, finetune.LETTER_IDS].float()
    target = batch["labels"][:, -2] - finetune.LETTER_IDS[0]
    per_row = F.cross_entropy(letters, target, reduction="none")
    loss = per_row.sum() / (num_items if num_items is not None else len(per_row))
    return loss, outputs, per_row.detach().unsqueeze(1), letters.argmax(-1) == target


class MaskLearner:
    """Holds theta_pre, theta_ft, gamma_base and S for the eligible tensors of a model."""

    def __init__(self, model, ft_params: dict[str, torch.Tensor], fraction: float,
                 bias: float = SIGMOID_BIAS, generator: torch.Generator | None = None,
                 pre_params: dict[str, torch.Tensor] | None = None):
        """pre_params: theta_pre per eligible tensor, in any dtype that holds it exactly
        (e.g. the bf16 base model's own tensors, to save a fp32 copy); default: a
        copy of the model's current parameters."""
        self.model = model
        self.params = {name: p for name, p in model.named_parameters() if name in ft_params}
        if self.params.keys() != ft_params.keys():
            raise ValueError("ft_params names are not all parameters of the model")
        for name, p in model.named_parameters():
            p.requires_grad_(name in self.params)
        self.names = list(self.params)
        self.bias = bias
        with torch.no_grad():
            if pre_params is None:
                self.pre = {n: self.params[n].detach().clone() for n in self.names}
            else:
                self.pre = {n: pre_params[n].detach() for n in self.names}
                for n in self.names:
                    if not torch.equal(self.pre[n].float(), self.params[n].detach().float()):
                        raise ValueError(f"{n}: pre_params differ from the model's starting weights")
            self.ft = {n: ft_params[n].detach().to(self.params[n].device, torch.float32) for n in self.names}
            deltas = {n: self.delta(n) for n in self.names}
            self.gamma_base, self.base_info = base_mask(deltas, fraction)
            del deltas
            self.scores = {
                n: torch.rand(self.pre[n].shape, generator=generator, dtype=torch.float32).to(self.pre[n].device)
                if generator is not None and generator.device.type == "cpu"
                else torch.rand(self.pre[n].shape, generator=generator, dtype=torch.float32, device=self.pre[n].device)
                for n in self.names
            }

    def pre_f(self, name: str) -> torch.Tensor:
        return self.pre[name].float()

    def delta(self, name: str) -> torch.Tensor:
        return self.ft[name] - self.pre_f(name)

    @torch.no_grad()
    def load_soft_graft(self) -> None:
        """Set the model's eligible parameters to theta_pre + gamma * delta."""
        for n in self.names:
            gamma = soft_mask(self.gamma_base[n], self.scores[n], self.bias)
            self.params[n].copy_(self.pre_f(n) + gamma * self.delta(n))

    def task_gradient(self, examples: list[dict], pad_id: int, micro_batch: int, device,
                      autocast: bool = True, task_loss: str = "completion") -> dict:
        """Accumulate in p.grad the gradient of the mean task loss over examples.

        task_loss "completion": the fine-tuning loss, mean over the letter and
        <|im_end|> tokens; "letters": letter_loss, mean over the examples.
        """
        self.model.zero_grad(set_to_none=True)
        n_tokens = (2 if task_loss == "completion" else 1) * len(examples)
        loss_fn = finetune.completion_loss if task_loss == "completion" else letter_loss
        loss_sum, correct = 0.0, 0
        ctx = torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16) if autocast else nullcontext()
        for start in range(0, len(examples), micro_batch):
            batch = finetune.collate_left_padded(examples[start: start + micro_batch], pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            with ctx:
                loss, _, per_token, letter_correct = loss_fn(self.model, batch, n_tokens)
            loss.backward()
            loss_sum += float(per_token.sum())
            correct += int(letter_correct.sum())
        return {"loss": loss_sum / n_tokens, "soft_letter_acc": correct / len(examples)}

    @torch.no_grad()
    def update_scores(self, lr: float) -> None:
        """S <- S - lr * (1 - 2 gamma_base) * (g * delta) * sigmoid'(S - bias)."""
        for n in self.names:
            g = self.params[n].grad
            sig = torch.sigmoid(self.scores[n] - self.bias)
            sign = 1.0 - 2.0 * self.gamma_base[n].float()
            self.scores[n].sub_(lr * sign * g * self.delta(n) * sig * (1.0 - sig))
            self.params[n].grad = None

    @torch.no_grad()
    def restore_base(self) -> None:
        for n in self.names:
            self.params[n].copy_(self.pre_f(n))

    def step(self, examples: list[dict], pad_id: int, micro_batch: int, lr: float, device,
             autocast: bool = True, task_loss: str = "completion") -> dict:
        """One mask step on examples; the model is left at theta_pre."""
        self.load_soft_graft()
        stats = self.task_gradient(examples, pad_id, micro_batch, device, autocast, task_loss)
        self.update_scores(lr)
        self.restore_base()
        return stats

    @torch.no_grad()
    def rounded(self) -> dict[str, torch.Tensor]:
        return {n: rounded_mask(self.gamma_base[n], self.scores[n], self.bias) for n in self.names}

    @torch.no_grad()
    def mask_stats(self, masks: dict[str, torch.Tensor]) -> dict:
        size = added = dropped = 0
        s_max = -float("inf")
        for n in self.names:
            m, gb = masks[n], self.gamma_base[n]
            size += int(m.sum())
            added += int((m & ~gb).sum())
            dropped += int((gb & ~m).sum())
            s_max = max(s_max, float(self.scores[n].max()))
        return {"mask_size": size, "added": added, "dropped": dropped, "s_max": s_max}

    @torch.no_grad()
    def write_graft(self, target_model, masks: dict[str, torch.Tensor]) -> None:
        """Set target_model's eligible parameters to the rounded graft, built in fp32 and cast.

        Grafted entries take the fine-tuned value itself; the rest take the base
        value. Parameters outside the eligible set are not touched.
        """
        params = dict(target_model.named_parameters())
        for n in self.names:
            p = params[n]
            p.copy_(torch.where(masks[n], self.ft[n], self.pre[n].float()).to(p.dtype))


def save_mask(path: Path, masks: dict[str, torch.Tensor], info: dict) -> None:
    """Per tensor, int32 flat indices of the True entries, plus shapes and info."""
    torch.save({
        "info": info,
        "shapes": {n: list(m.shape) for n, m in masks.items()},
        "indices": {n: m.flatten().nonzero().squeeze(1).to(torch.int32).cpu() for n, m in masks.items()},
    }, path)


def load_mask(path: Path, device) -> tuple[dict[str, torch.Tensor], dict]:
    saved = torch.load(path, map_location="cpu")
    masks = {}
    for n, shape in saved["shapes"].items():
        m = torch.zeros(int(torch.tensor(shape).prod()), dtype=torch.bool)
        m[saved["indices"][n].long()] = True
        masks[n] = m.view(*shape).to(device)
    return masks, saved["info"]


def letter_accuracy(model, tokenizer, items, batch_size, device) -> float:
    scores = evaluate_model.score_mc(model, tokenizer, items, batch_size, device=device)
    correct = sum(evaluate_model.argmax(s) == int(item["answer"]) for s, item in zip(scores, items))
    return correct / len(items)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--ft", required=True, help="fine-tuned fp32 weights")
    parser.add_argument("--eligible", choices=["all", "blocks"], default="blocks")
    parser.add_argument("--base-fraction", type=float, default=1e-5, help="gamma_base = top fraction of eligible |delta|")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e7)
    parser.add_argument("--examples-per-step", type=int, default=1024)
    parser.add_argument("--task-loss", choices=["completion", "letters"], default="completion",
                        help="completion: the fine-tuning loss (letter and <|im_end|>); "
                             "letters: cross-entropy over the A-D logits at the answer position")
    parser.add_argument("--micro-batch", type=int, default=8, help="sequences per forward pass of the gradient")
    parser.add_argument("--sigmoid-bias", type=float, default=SIGMOID_BIAS)
    parser.add_argument("--train", default="data/splits/medmcqa_train.jsonl")
    parser.add_argument("--dev", default="data/splits/medmcqa_dev.jsonl")
    parser.add_argument("--dev-items", type=int, default=1000)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=5300)
    parser.add_argument("--tag", required=True, help="names the output files, e.g. top-1e-5")
    parser.add_argument("--splits", nargs="*", default=[], help="splits to score the kept graft on")
    parser.add_argument("--formats", nargs="+", default=["mc", "cloze"], choices=["mc", "cloze"])
    parser.add_argument("--mask", help="load this saved mask and only score it")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    start = time.time()

    base_model, tokenizer = evaluate_model.load_model(args.base, device)  # bf16, the reference for breakdowns
    work = None
    if args.mask:
        masks, info = load_mask(Path(args.mask), device)
        ft_model = graft.load_ft(args.ft, device)
        ft_params = {n: p.detach() for n, p in ft_model.named_parameters() if n in masks}
        base_fp32 = {n: p.detach().float() for n, p in base_model.named_parameters() if n in masks}
        learner = argparse.Namespace(names=list(masks), ft=ft_params, pre=base_fp32)
        learner.write_graft = lambda target, m: MaskLearner.write_graft(learner, target, m)
        steps_info = None
    else:
        from transformers import AutoModelForCausalLM

        work = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32, attn_implementation="sdpa")
        work.config.use_cache = False
        work.to(device).eval()
        ft_model = graft.load_ft(args.ft, "cpu")
        all_names = {n: torch.empty(0) for n, _ in work.named_parameters()}
        eligible = graft.eligible_deltas(all_names, args.eligible)
        ft_params = {n: p.detach() for n, p in ft_model.named_parameters() if n in eligible}
        generator = torch.Generator(device=device).manual_seed(args.seed)
        base_params = dict(base_model.named_parameters())
        learner = MaskLearner(work, ft_params, args.base_fraction, args.sigmoid_bias, generator,
                              pre_params={n: base_params[n] for n in ft_params})
        del ft_model, ft_params
        print(f"loaded in {time.time() - start:.0f}s; gamma_base {json.dumps(learner.base_info)}", flush=True)

        train_items = finetune.read_jsonl(args.train)
        examples, _ = finetune.build_examples(tokenizer, train_items, args.max_length)
        dev_items = finetune.read_jsonl(args.dev, args.dev_items)
        eval_model = copy.deepcopy(base_model)
        pick = torch.Generator().manual_seed(args.seed)
        n = args.examples_per_step

        def score_rounded(masks):
            learner.write_graft(eval_model, masks)
            train_draw = [train_items[i] for i in torch.randperm(len(train_items), generator=pick)[:n].tolist()]
            tr = letter_accuracy(eval_model, tokenizer, train_draw, 64, device)
            dev = letter_accuracy(eval_model, tokenizer, dev_items, 64, device)
            return tr, dev

        log_path = out_dir / f"learn-{args.tag}.steps.jsonl"
        log = log_path.open("w")
        masks = learner.rounded()
        tr, dev = score_rounded(masks)
        base_dev = dev
        row = {"step": 0, **learner.mask_stats(masks), "train_acc": tr, "dev_acc": dev, "gamma_base_dev_acc": dev,
               "note": "gamma_base, not a candidate", "task_loss": args.task_loss,
               "seconds": round(time.time() - start, 1)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
        del masks

        best, best_step, best_score = None, None, 0.0
        for step in range(1, args.steps + 1):
            t0 = time.time()
            draw = torch.randperm(len(examples), generator=pick)[:n].tolist()
            stats = learner.step([examples[i] for i in draw], tokenizer.pad_token_id, args.micro_batch, args.lr, device,
                                 task_loss=args.task_loss)
            masks = learner.rounded()
            tr, dev = score_rounded(masks)
            if tr + dev > best_score:
                best_score, best_step = tr + dev, step
                best = {k: v.cpu() for k, v in masks.items()}
            row = {"step": step, **stats, **learner.mask_stats(masks), "train_acc": tr, "dev_acc": dev,
                   "gamma_base_dev_acc": base_dev,
                   "best_step": best_step, "seconds": round(time.time() - t0, 1),
                   "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if device.startswith("cuda") else None}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            del masks
        log.close()

        masks = {k: v.to(device) for k, v in best.items()}
        info = {"base": args.base, "ft": args.ft, "eligible": args.eligible, "gamma_base": learner.base_info,
                "steps": args.steps, "lr": args.lr, "examples_per_step": n, "seed": args.seed,
                "task_loss": args.task_loss, "gamma_base_dev_acc": base_dev,
                "best_step": best_step, "best_train_plus_dev": best_score,
                "size": sum(int(m.sum()) for m in masks.values()),
                "learn_seconds": round(time.time() - start, 1)}
        save_mask(out_dir / f"learn-{args.tag}.mask.pt", masks, info)
        del eval_model, best
        # Free the learner's large tensors before scoring.
        learner.scores = learner.gamma_base = None
        work = learner.model = learner.params = None
        torch.cuda.empty_cache()
        steps_info = info

    grafted = copy.deepcopy(base_model)
    learner.write_graft(grafted, masks)
    size = sum(int(m.sum()) for m in masks.values())
    eligible_total = sum(m.numel() for m in masks.values())
    total = sum(p.numel() for p in base_model.parameters())
    watch_rows = {tid: tokenizer.convert_ids_to_tokens(tid) for tid in evaluate_model.letter_token_ids(tokenizer)}
    breakdown = graft.graft_breakdown(None, None, base_model, grafted, watch_rows, masks=masks.items())
    report = {"tag": args.tag, "mask_size": size, "eligible_total": eligible_total, "all_parameters": total,
              "fraction_of_eligible": size / eligible_total, "fraction_of_all": size / total,
              "learning": steps_info if steps_info is not None else info, **breakdown}
    (out_dir / f"learn-{args.tag}.breakdown.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"mask {args.tag}: {size:,} entries, {size / eligible_total:.3e} of eligible, {size / total:.3e} of all",
          flush=True)

    for split_path in args.splits:
        items = evaluate_model.read_jsonl(split_path)
        split = Path(split_path).name.removesuffix(".jsonl")
        for fmt in args.formats:
            batch_size = evaluate_model.DEFAULT_BATCH_SIZE[fmt]
            t0 = time.time()
            rows, extra = evaluate_model.predict(grafted, tokenizer, items, fmt, batch_size, device=device)
            seconds = time.time() - t0
            meta_info = {"model": f"learned graft {args.tag} of {args.ft} onto {args.base}", "split": split_path,
                         "format": fmt, "n": len(items), "batch_size": batch_size, "load_seconds": 0.0,
                         "total_seconds": round(seconds, 1)}
            evaluate_model.write_predictions(out_dir / f"{split}.{fmt}.learned-{args.tag}.jsonl", items, rows,
                                             meta_info, {**extra, "graft": {"tag": args.tag, "size": size}})


if __name__ == "__main__":
    main()
