"""Measure medical knowledge with a linear probe on the model's hidden states.

The model reads the question and ONE candidate answer (no option list, no
letters). We keep the hidden state at the last token, at every layer, and fit a
linear probe that picks the correct answer among the item's four candidates.
The probe is fitted the same way for every model, so the difference in probe
accuracy between two models is a difference in what their hidden states encode
about the answer, with no output format involved on the model's side.

Three subcommands:

extract: run a model over a split and cache the features
    /tmp/knowledge-probe-features/<tag>/<split>.<variant>.npy
        float16 [n_items, 4, n_layers, hidden]: the hidden state at the last
        token of each (question, option) text, for every transformer layer
        output (hidden_states[1:]; in Hugging Face Qwen3 the last entry has the
        final RMSNorm applied)
    /tmp/knowledge-probe-features/<tag>/<split>.<variant>.json
        ids, gold answers, model, timing
  Input variants:
    plain: the cloze text, prompts.cloze_prompt(item) + option, tokenized as
        evaluate_model.cloze_tokens does; the last token is the option's last.
    chat:  a chat with the question as the user turn and the option as the
        assistant turn (thinking off), ending at the <|im_end|> that closes it.
  --no-question replaces the question with "" (an options-only control); the
  variant name then gets a "-no-question" suffix.

cv: nested 5-fold cross-validation on one split. Fold = sha256(id) % 5. For
  each outer fold, 20% of the other four folds (by a second, salted hash) is an
  inner validation set; every (layer, lambda) is fitted on the rest, the best
  pair on inner accuracy is refitted on all four folds and predicts the outer
  fold. Writes
    runs/2026-12-09-knowledge-probe/<tag>/<split>.probe-<variant>.jsonl
        {"id", "pred", "scores"} in the split's order (score.py reads it)
    ...probe-<variant>.meta.json
        accuracy, 95% CI, the (layer, lambda) chosen per fold, and a per-layer
        curve: out-of-fold accuracy at each fixed layer, lambda chosen on the
        inner split.

transfer: fit on all of split A (layer and lambda chosen on an inner 20% of A)
  and predict split B. Writes <B>.probe-<variant>.from-<A>.jsonl and .meta.json.

The probe: features X [n, 4, d] of one layer. Each item's mean over its four
options is subtracted (a 4-way softmax ignores anything the four share), then
each dimension is standardized with the training items' mean and std. One
weight vector w scores option j as x_j . w; the loss is the mean cross-entropy
of the 4-way softmax against the gold option plus lambda * ||w||^2. It is
convex, and Newton's method with a backtracking line search fits it in float32
to convergence (d = 2048, so the Hessian is small).

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/probe_knowledge.py extract \\
        --model Qwen/Qwen3-1.7B --tag base --split data/splits/medmcqa_dev.jsonl --variant chat
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/probe_knowledge.py cv \\
        --tag base --split data/splits/medmcqa_dev.jsonl --variant chat
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/probe_knowledge.py transfer \\
        --tag base --train-split data/splits/medmcqa_dev.jsonl --split data/splits/medmcqa_test.jsonl --variant chat
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts  # noqa: E402
import score  # noqa: E402

FEATURE_DIR = Path("/tmp/knowledge-probe-features")
RUN_DIR = Path("runs/2026-12-09-knowledge-probe")
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
N_FOLDS = 5
INNER_SALT = "inner:"  # second hash for the inner validation split
STD_FLOOR = 1e-6


# ---------------------------------------------------------------------------
# Input texts and feature extraction
# ---------------------------------------------------------------------------


def variant_name(variant: str, no_question: bool) -> str:
    return f"{variant}-no-question" if no_question else variant


def option_token_ids(tokenizer, item: dict, variant: str) -> list[list[int]]:
    """Token ids of the four (question, option) texts of one item."""
    import evaluate_model

    seqs = []
    if variant == "plain":
        prompt = prompts.cloze_prompt(item)
        for continuation in prompts.cloze_continuations(item):
            prompt_ids, cont_ids, _ = evaluate_model.cloze_tokens(tokenizer, prompt, continuation)
            seqs.append(prompt_ids + cont_ids)
    elif variant == "chat":
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        for option in item["options"]:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": item["question"]}, {"role": "assistant", "content": option.strip()}],
                tokenize=False,
                enable_thinking=False,
            )
            assert text.endswith("<|im_end|>\n"), repr(text[-40:])
            ids = tokenizer.encode(text.removesuffix("\n"), add_special_tokens=False)
            assert ids[-1] == im_end, f"{item['id']}: last token {ids[-1]} is not <|im_end|>"
            seqs.append(ids)
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return seqs


def feature_paths(tag: str, split: str | Path, variant: str) -> tuple[Path, Path]:
    stem = FEATURE_DIR / tag / f"{Path(split).stem}.{variant}"
    return stem.with_name(stem.name + ".npy"), stem.with_name(stem.name + ".json")


@torch.inference_mode()
def extract(model, tokenizer, items, variant, out_path, batch_size=256, max_tokens=64 * 1024, device="cuda"):
    """Write last-token hidden states [n, 4, n_layers, hidden] (float16) to out_path; return its shape."""
    import evaluate_model

    seqs = [ids for item in items for ids in option_token_ids(tokenizer, item, variant)]
    n_layers, hidden = model.config.num_hidden_layers, model.config.hidden_size
    features = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                         shape=(len(items), 4, n_layers, hidden))
    flat = features.reshape(len(items) * 4, n_layers, hidden)
    pad_id = evaluate_model.pad_id_of(tokenizer)
    for batch in evaluate_model.make_batches([len(s) for s in seqs], batch_size, max_tokens):
        input_ids, attention_mask, position_ids = evaluate_model.left_pad([seqs[i] for i in batch], pad_id, device)
        hidden_states = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                              output_hidden_states=True, logits_to_keep=1).hidden_states[1:]
        last = torch.stack([h[:, -1, :] for h in hidden_states], dim=1).float()  # [batch, layers, hidden]
        assert last.abs().max() < 65504, "hidden state exceeds the float16 range"
        flat[np.array(batch)] = last.half().cpu().numpy()
    features.flush()
    return features.shape


def load_features(tag: str, split: str | Path, variant: str):
    """Return (features memmap [n, 4, L, d], ids, answers) as written by extract."""
    npy, meta = feature_paths(tag, split, variant)
    info = json.loads(meta.read_text())
    return np.load(npy, mmap_mode="r"), info["ids"], np.array(info["answers"], dtype=np.int64)


# ---------------------------------------------------------------------------
# The probe
# ---------------------------------------------------------------------------


def hash_bucket(item_id: str, n: int = N_FOLDS, salt: str = "") -> int:
    """Deterministic bucket of an item id: int(sha256(salt + id)) % n."""
    return int(hashlib.sha256((salt + item_id).encode()).hexdigest(), 16) % n


def folds_of(ids: list[str]) -> np.ndarray:
    return np.array([hash_bucket(i) for i in ids])


def inner_mask(ids: list[str]) -> np.ndarray:
    """True for the ~20% of items held out as the inner validation set."""
    return np.array([hash_bucket(i, salt=INNER_SALT) == 0 for i in ids])


def center(x: torch.Tensor) -> torch.Tensor:
    """Subtract each item's mean over its four options. x: [n, 4, d]."""
    return x - x.mean(dim=1, keepdim=True)


def standardizer(train: torch.Tensor):
    """Mean and std per dimension of centered training features [n, 4, d]."""
    flat = train.reshape(-1, train.shape[-1])
    return flat.mean(0), flat.std(0).clamp_min(STD_FLOOR)


def prepare(train: torch.Tensor, *others: torch.Tensor) -> list[torch.Tensor]:
    """Center every set, then standardize all of them with the training set's statistics."""
    train = center(train.float())
    mean, std = standardizer(train)
    return [(x - mean) / std for x in [train] + [center(o.float()) for o in others]]


def probe_loss(w: torch.Tensor, x: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(x @ w, y) + lam * (w @ w)


def fit_probe(x: torch.Tensor, y: torch.Tensor, lam: float, w0: torch.Tensor | None = None,
              max_iter: int = 100, tol: float = 1e-10) -> torch.Tensor:
    """Fit w on prepared features x [n, 4, d] and gold indices y [n] by damped Newton.

    Gradient: mean_i sum_k (p_ik - 1[k = y_i]) x_ik + 2 lambda w.
    Hessian:  mean_i (sum_k p_ik x_ik x_ik^T - m_i m_i^T) + 2 lambda I, m_i = sum_k p_ik x_ik.
    Stops when the Newton decrement g . H^-1 g / 2 is below tol.
    """
    n, k, d = x.shape
    w = torch.zeros(d, dtype=x.dtype, device=x.device) if w0 is None else w0.clone()
    onehot = torch.nn.functional.one_hot(y, k).to(x.dtype)
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    for _ in range(max_iter):
        p = torch.softmax(x @ w, dim=-1)
        grad = torch.einsum("nk,nkd->d", p - onehot, x) / n + 2 * lam * w
        z = (x * p.sqrt().unsqueeze(-1)).reshape(n * k, d)
        m = torch.einsum("nk,nkd->nd", p, x)
        hess = (z.T @ z - m.T @ m) / n + 2 * lam * eye
        step = torch.linalg.solve(hess, grad)
        decrement = float(grad @ step) / 2
        if decrement < tol:
            break
        t = 1.0
        # Backtrack while the loss change is large enough for float32 to resolve;
        # closer to the optimum the full Newton step converges quadratically.
        if decrement > 1e-5:
            loss = float(probe_loss(w, x, y, lam))
            while float(probe_loss(w - t * step, x, y, lam)) > loss - 0.5 * t * decrement and t > 1e-4:
                t /= 2
        w = w - t * step
    return w


def accuracy_of(w: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> float:
    return float(((x @ w).argmax(-1) == y).float().mean())


def layer_tensor(features, layer: int, rows: np.ndarray, device: str) -> torch.Tensor:
    """Features of one layer for the given rows, as float32 on device. features: array or tensor [n, 4, L, d]."""
    if isinstance(features, torch.Tensor):
        return features[torch.as_tensor(rows, device=features.device), :, layer, :].to(device, torch.float32)
    return torch.from_numpy(np.ascontiguousarray(features[rows, :, layer, :])).to(device, torch.float32)


def select_and_fit(features, answers, train_rows, inner_val, lambdas, device):
    """Grid search on train_rows: fit on the non-inner rows, score inner_val rows.

    Returns inner accuracy [n_layers, n_lambdas] (inner_val is a boolean mask
    over train_rows).
    """
    n_layers = features.shape[2]
    fit_rows, val_rows = train_rows[~inner_val], train_rows[inner_val]
    y_fit = torch.as_tensor(answers[fit_rows], device=device)
    y_val = torch.as_tensor(answers[val_rows], device=device)
    table = np.zeros((n_layers, len(lambdas)))
    order = np.argsort(lambdas)[::-1]  # largest lambda first, warm-starting the next
    for layer in range(n_layers):
        x_fit, x_val = prepare(layer_tensor(features, layer, fit_rows, device),
                               layer_tensor(features, layer, val_rows, device))
        w = None
        for j in order:
            w = fit_probe(x_fit, y_fit, lambdas[j], w0=w)
            table[layer, j] = accuracy_of(w, x_val, y_val)
    return table


def fit_and_score(features_train, answers_train, train_rows, features_test, test_rows, layer, lam, device):
    """Fit one (layer, lambda) on train_rows and return probe scores [len(test_rows), 4]."""
    x_train, x_test = prepare(layer_tensor(features_train, layer, train_rows, device),
                              layer_tensor(features_test, layer, test_rows, device))
    w = fit_probe(x_train, torch.as_tensor(answers_train[train_rows], device=device), lam)
    return (x_test @ w).cpu().numpy()


def best_lambda(row: np.ndarray) -> int:
    """Index of the best inner accuracy in one layer's row; ties go to the larger lambda (lambdas ascend)."""
    return len(row) - 1 - int(np.argmax(row[::-1]))


def best_pair(table: np.ndarray) -> tuple[int, int]:
    """(layer, lambda index) with the highest inner accuracy; ties go to the earlier layer, then larger lambda."""
    layer = int(np.argmax(table.max(axis=1)))
    return layer, best_lambda(table[layer])


def cross_validate(features, ids, answers, lambdas=LAMBDAS, device="cuda", log=print) -> dict:
    """Nested 5-fold CV (lambdas in ascending order). Returns out-of-fold scores, the per-layer curve and the per-fold choices."""
    n, _, n_layers, _ = features.shape
    folds, inner = folds_of(ids), inner_mask(ids)
    headline = np.zeros((n, 4), dtype=np.float32)
    per_layer = np.zeros((n_layers, n, 4), dtype=np.float32)
    chosen, inner_tables = [], []
    for fold in range(N_FOLDS):
        t0 = time.time()
        train_rows, test_rows = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        table = select_and_fit(features, answers, train_rows, inner[train_rows], lambdas, device)
        layer_star, j_star = best_pair(table)
        for layer in range(n_layers):
            j = best_lambda(table[layer])
            per_layer[layer, test_rows] = fit_and_score(features, answers, train_rows, features, test_rows,
                                                        layer, lambdas[j], device)
        headline[test_rows] = per_layer[layer_star, test_rows]
        chosen.append({"fold": fold, "layer": layer_star + 1, "lambda": lambdas[j_star],
                       "inner_accuracy": float(table[layer_star, j_star]),
                       "n_train": int(len(train_rows)), "n_inner_val": int(inner[train_rows].sum()),
                       "n_test": int(len(test_rows)), "seconds": round(time.time() - t0, 1)})
        inner_tables.append(table.tolist())
        log(f"fold {fold}: layer {layer_star + 1}, lambda {lambdas[j_star]}, "
            f"inner acc {table[layer_star, j_star]:.4f}, {time.time() - t0:.0f}s")
    return {"scores": headline, "per_layer_scores": per_layer, "chosen": chosen, "inner_tables": inner_tables}


def transfer(features_a, answers_a, ids_a, features_b, lambdas=LAMBDAS, device="cuda") -> dict:
    """Choose (layer, lambda) on an inner 20% of A, refit on all of A, score B."""
    rows_a = np.arange(len(ids_a))
    table = select_and_fit(features_a, answers_a, rows_a, inner_mask(ids_a), lambdas, device)
    layer, j = best_pair(table)
    scores = fit_and_score(features_a, answers_a, rows_a, features_b, np.arange(features_b.shape[0]),
                           layer, lambdas[j], device)
    return {"scores": scores, "layer": layer + 1, "lambda": lambdas[j],
            "inner_accuracy": float(table[layer, j]), "inner_table": table.tolist()}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_scores(out: Path, ids: list[str], scores: np.ndarray) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for item_id, row in zip(ids, scores.tolist()):
            handle.write(json.dumps({"id": item_id, "pred": int(np.argmax(row)), "scores": row}) + "\n")


def summarize(ids: list[str], answers, out: Path) -> dict:
    """Accuracy and 95% CI of a prediction file against the cached gold answers, with score.py's functions."""
    gold = {item_id: int(a) for item_id, a in zip(ids, answers)}
    correct = score.correct_vector(gold, score.load_pred(out, gold))
    return {"accuracy": score.accuracy(correct), "ci95": list(score.bootstrap_ci(correct))}


def per_layer_accuracy(per_layer_scores: np.ndarray, answers: np.ndarray) -> list[float]:
    return [float((s.argmax(-1) == answers).mean()) for s in per_layer_scores]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cmd_extract(args) -> None:
    import evaluate_model

    items = evaluate_model.read_jsonl(args.split)
    if args.limit:
        items = items[: args.limit]
    if args.no_question:
        items = [dict(item, question="") for item in items]
    variant = variant_name(args.variant, args.no_question)
    npy, meta = feature_paths(args.tag, args.split, variant)
    npy.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    model, tokenizer = evaluate_model.load_model(args.model, args.device)
    load_seconds = time.time() - start
    shape = extract(model, tokenizer, items, args.variant, npy, args.batch_size, args.max_tokens, args.device)
    seconds = time.time() - start
    meta.write_text(json.dumps({
        "model": args.model, "split": args.split, "variant": variant, "shape": list(shape),
        "load_seconds": round(load_seconds, 1), "total_seconds": round(seconds, 1),
        "ids": [item["id"] for item in items], "answers": [int(item["answer"]) for item in items],
    }) + "\n")
    print(f"{args.tag} {Path(args.split).stem} {variant}: features {list(shape)} -> {npy} "
          f"({npy.stat().st_size / 2**30:.2f} GiB), {seconds:.0f}s total, {load_seconds:.0f}s loading")


def to_device(features, device: str):
    """Move the whole float16 feature array to the GPU once, if it is not the CPU."""
    return torch.from_numpy(np.array(features)).to(device) if device != "cpu" else features


def cmd_cv(args) -> None:
    variant = variant_name(args.variant, args.no_question)
    start = time.time()
    features, ids, answers = load_features(args.tag, args.split, variant)
    features = to_device(features, args.device)
    load_seconds = time.time() - start
    result = cross_validate(features, ids, answers, args.lambdas, args.device)
    out = Path(args.out_dir) / args.tag / f"{Path(args.split).stem}.probe-{variant}.jsonl"
    write_scores(out, ids, result["scores"])
    curve = per_layer_accuracy(result["per_layer_scores"], answers)
    meta = {
        "tag": args.tag, "split": args.split, "variant": variant, "mode": "cv", "n": len(ids),
        **summarize(ids, answers, out),
        "lambdas": args.lambdas, "chosen": result["chosen"],
        "per_layer_accuracy": {str(layer + 1): acc for layer, acc in enumerate(curve)},
        "inner_accuracy_by_fold": result["inner_tables"],
        "load_seconds": round(load_seconds, 1), "total_seconds": round(time.time() - start, 1),
    }
    out.with_name(out.name.removesuffix(".jsonl") + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{args.tag} {variant}: accuracy {100 * meta['accuracy']:.2f}% "
          f"(95% CI {100 * meta['ci95'][0]:.2f}-{100 * meta['ci95'][1]:.2f}), {meta['total_seconds']:.0f}s")
    print("per-layer accuracy:", " ".join(f"{layer + 1}:{100 * a:.1f}" for layer, a in enumerate(curve)))


def cmd_transfer(args) -> None:
    variant = variant_name(args.variant, args.no_question)
    start = time.time()
    features_a, ids_a, answers_a = load_features(args.tag, args.train_split, variant)
    features_b, ids_b, answers_b = load_features(args.tag, args.split, variant)
    result = transfer(to_device(features_a, args.device), answers_a, ids_a,
                      to_device(features_b, args.device), args.lambdas, args.device)
    out = Path(args.out_dir) / args.tag / f"{Path(args.split).stem}.probe-{variant}.from-{Path(args.train_split).stem}.jsonl"
    write_scores(out, ids_b, result["scores"])
    meta = {
        "tag": args.tag, "split": args.split, "train_split": args.train_split, "variant": variant,
        "mode": "transfer", "n": len(ids_b), **summarize(ids_b, answers_b, out), "lambdas": args.lambdas,
        "layer": result["layer"], "lambda": result["lambda"], "inner_accuracy": result["inner_accuracy"],
        "inner_accuracy_table": result["inner_table"], "total_seconds": round(time.time() - start, 1),
    }
    out.with_name(out.name.removesuffix(".jsonl") + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{args.tag} {variant} {Path(args.train_split).stem} -> {Path(args.split).stem}: "
          f"accuracy {100 * meta['accuracy']:.2f}% at layer {result['layer']}, lambda {result['lambda']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, tag_help="feature cache name, e.g. base or finetuned"):
        p.add_argument("--tag", required=True, help=tag_help)
        p.add_argument("--split", required=True, help="split JSONL")
        p.add_argument("--variant", required=True, choices=["plain", "chat"])
        p.add_argument("--no-question", action="store_true", help="replace the question with an empty string")
        p.add_argument("--device", default="cuda")

    p = sub.add_parser("extract", help="cache last-token hidden states")
    common(p)
    p.add_argument("--model", required=True, help="Hugging Face model id or local path")
    p.add_argument("--limit", type=int, help="only the first N items")
    p.add_argument("--batch-size", type=int, default=256, help="sequences per forward pass")
    p.add_argument("--max-tokens", type=int, default=64 * 1024, help="padded tokens per forward pass")
    p.set_defaults(func=cmd_extract)

    for name, func, helptext in [("cv", cmd_cv, "nested 5-fold CV on one split"),
                                 ("transfer", cmd_transfer, "fit on --train-split, predict --split")]:
        p = sub.add_parser(name, help=helptext)
        common(p)
        if name == "transfer":
            p.add_argument("--train-split", required=True, help="split the probe is fitted on")
        p.add_argument("--lambdas", type=float, nargs="+", default=LAMBDAS)
        p.add_argument("--out-dir", default=str(RUN_DIR))
        p.set_defaults(func=func)

    args = parser.parse_args(argv)
    if hasattr(args, "lambdas"):
        args.lambdas = sorted(args.lambdas)
    args.func(args)


if __name__ == "__main__":
    main()
