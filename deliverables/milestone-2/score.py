"""Score predictions against gold answers.

Prints the accuracy of a prediction file with a 95% percentile-bootstrap
confidence interval. Given a second system (--base), it also prints the
accuracy difference with a paired-bootstrap CI; given a third (--ft), it prints
gain recovery, the share of the base-to-fine-tuned gain that the scored system
reaches:

    recovery = (acc_pred - acc_base) / (acc_ft - acc_base)

Paired bootstrap: each resample draws item indices once and applies the same
indices to every system, so the CI reflects that all systems answered the same
items.

Gold file: data/splits/*.jsonl, one item per line with "id" and "answer" (0-3).
Prediction file: JSONL with "id" and "pred" (0-3, or null for no answer, which
counts as wrong). Extra fields are ignored. Every gold id needs exactly one
prediction and no prediction may name an unknown id.

Usage:
    python code/score.py --gold data/splits/medqa_dev.jsonl --pred pred.jsonl
    python code/score.py --gold G --pred P --base B [--ft F] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

N_RESAMPLES = 10_000
SEED = 5300
ALPHA = 0.05


class ScoreError(ValueError):
    """Raised when a gold or prediction file is malformed or does not match."""


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path) as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ScoreError(f"{path}:{line_no}: not valid JSON ({error})") from None
    return rows


def load_gold(path: str | Path) -> dict[str, int]:
    """Map item id to gold answer index, in file order."""
    gold: dict[str, int] = {}
    for row in read_jsonl(path):
        if row["id"] in gold:
            raise ScoreError(f"{path}: duplicate gold id {row['id']!r}")
        gold[row["id"]] = int(row["answer"])
    return gold


def load_pred(path: str | Path, gold: dict[str, int]) -> np.ndarray:
    """Return the predictions aligned to the gold order; -1 stands for no answer.

    Raises ScoreError if an id is missing, duplicated or unknown, or a
    prediction is not 0-3 or null.
    """
    preds: dict[str, int] = {}
    for row in read_jsonl(path):
        if "id" not in row or "pred" not in row:
            raise ScoreError(f"{path}: every line needs 'id' and 'pred'; got keys {sorted(row)}")
        item_id, pred = row["id"], row["pred"]
        if item_id in preds:
            raise ScoreError(f"{path}: duplicate prediction for id {item_id!r}")
        if item_id not in gold:
            raise ScoreError(f"{path}: id {item_id!r} is not in the gold file")
        if pred is None:
            pred = -1
        elif isinstance(pred, bool) or not isinstance(pred, int) or not 0 <= pred <= 3:
            raise ScoreError(f"{path}: pred for {item_id!r} must be 0-3 or null, got {pred!r}")
        preds[item_id] = pred
    missing = [item_id for item_id in gold if item_id not in preds]
    if missing:
        raise ScoreError(
            f"{path}: {len(missing)} gold ids have no prediction, e.g. {missing[:3]}"
        )
    return np.array([preds[item_id] for item_id in gold], dtype=np.int64)


def correct_vector(gold: dict[str, int], pred: np.ndarray) -> np.ndarray:
    """1.0 where the prediction matches the gold answer, else 0.0."""
    answers = np.fromiter(gold.values(), dtype=np.int64, count=len(gold))
    return (pred == answers).astype(np.float64)


def accuracy(correct: np.ndarray) -> float:
    return float(np.mean(correct))


def resample_indices(n: int, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> np.ndarray:
    """An (n_resamples, n) array of item indices drawn with replacement."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_resamples, n))


def percentile_ci(stats: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    low, high = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def bootstrap_ci(
    correct: np.ndarray, n_resamples: int = N_RESAMPLES, seed: int = SEED
) -> tuple[float, float]:
    """95% percentile-bootstrap CI of the accuracy."""
    idx = resample_indices(len(correct), n_resamples, seed)
    return percentile_ci(correct[idx].mean(axis=1))


def paired_diff_ci(
    correct: np.ndarray,
    base_correct: np.ndarray,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float]:
    """95% paired-bootstrap CI of accuracy(correct) - accuracy(base_correct)."""
    idx = resample_indices(len(correct), n_resamples, seed)
    return percentile_ci(correct[idx].mean(axis=1) - base_correct[idx].mean(axis=1))


def recovery(acc_pred: float, acc_base: float, acc_ft: float) -> float:
    """Gain recovery; nan when the fine-tuned and base accuracies are equal."""
    gain = acc_ft - acc_base
    return float("nan") if gain == 0 else (acc_pred - acc_base) / gain


def recovery_ci(
    correct: np.ndarray,
    base_correct: np.ndarray,
    ft_correct: np.ndarray,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float, int]:
    """95% paired-bootstrap CI of gain recovery.

    Returns (low, high, skipped), where skipped counts resamples whose
    denominator acc_ft - acc_base was 0 and were left out.
    """
    idx = resample_indices(len(correct), n_resamples, seed)
    acc_pred = correct[idx].mean(axis=1)
    acc_base = base_correct[idx].mean(axis=1)
    acc_ft = ft_correct[idx].mean(axis=1)
    # Accuracies are multiples of 1/n, so compare the integer counts to test for a zero gain.
    n = len(correct)
    gain_count = np.rint((acc_ft - acc_base) * n)
    keep = gain_count != 0
    skipped = int((~keep).sum())
    if not keep.any():
        return float("nan"), float("nan"), skipped
    low, high = percentile_ci((acc_pred[keep] - acc_base[keep]) / (acc_ft[keep] - acc_base[keep]))
    return low, high, skipped


def score(
    gold_path: str | Path,
    pred_path: str | Path,
    base_path: str | Path | None = None,
    ft_path: str | Path | None = None,
) -> dict:
    """Compute every number the CLI prints, as one dict."""
    if ft_path is not None and base_path is None:
        raise ScoreError("--ft needs --base")
    gold = load_gold(gold_path)
    pred = load_pred(pred_path, gold)
    correct = correct_vector(gold, pred)
    low, high = bootstrap_ci(correct)
    result = {
        "gold": str(gold_path),
        "pred": str(pred_path),
        "n": len(correct),
        "accuracy": accuracy(correct),
        "ci95": [low, high],
        "no_answer": int((pred == -1).sum()),
    }
    if base_path is None:
        return result

    base_correct = correct_vector(gold, load_pred(base_path, gold))
    low, high = paired_diff_ci(correct, base_correct)
    result["base"] = {
        "pred": str(base_path),
        "accuracy": accuracy(base_correct),
        "ci95": list(bootstrap_ci(base_correct)),
    }
    result["diff_vs_base"] = {
        "value": result["accuracy"] - result["base"]["accuracy"],
        "ci95": [low, high],
    }
    if ft_path is None:
        return result

    ft_correct = correct_vector(gold, load_pred(ft_path, gold))
    low, high, skipped = recovery_ci(correct, base_correct, ft_correct)
    result["ft"] = {
        "pred": str(ft_path),
        "accuracy": accuracy(ft_correct),
        "ci95": list(bootstrap_ci(ft_correct)),
    }
    result["recovery"] = {
        "value": recovery(result["accuracy"], result["base"]["accuracy"], result["ft"]["accuracy"]),
        "ci95": [low, high],
        "skipped_resamples": skipped,
        "n_resamples": N_RESAMPLES,
    }
    return result


def format_text(result: dict) -> str:
    def pct(x: float) -> str:
        return f"{100 * x:.2f}"

    def ci(pair: list[float]) -> str:
        return f"[{pct(pair[0])}, {pct(pair[1])}]"

    lines = [
        f"n          {result['n']}",
        f"accuracy   {pct(result['accuracy'])}%  95% CI {ci(result['ci95'])}",
    ]
    if result["no_answer"]:
        lines.append(f"no answer  {result['no_answer']}")
    if "base" in result:
        base, diff = result["base"], result["diff_vs_base"]
        lines.append(f"base       {pct(base['accuracy'])}%  95% CI {ci(base['ci95'])}")
        lines.append(f"pred-base  {pct(diff['value'])} points  paired 95% CI {ci(diff['ci95'])}")
    if "ft" in result:
        ft, rec = result["ft"], result["recovery"]
        lines.append(f"ft         {pct(ft['accuracy'])}%  95% CI {ci(ft['ci95'])}")
        lines.append(
            f"recovery   {rec['value']:.3f}  paired 95% CI [{rec['ci95'][0]:.3f}, {rec['ci95'][1]:.3f}]"
            f"  ({rec['skipped_resamples']} of {rec['n_resamples']} resamples skipped: zero gain)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", required=True, help="gold split, e.g. data/splits/medqa_dev.jsonl")
    parser.add_argument("--pred", required=True, help="prediction JSONL to score")
    parser.add_argument("--base", help="base-model predictions: adds pred - base with a paired CI")
    parser.add_argument("--ft", help="fine-tuned predictions (needs --base): adds gain recovery")
    parser.add_argument("--json", action="store_true", help="print one JSON object instead of text")
    args = parser.parse_args(argv)
    try:
        result = score(args.gold, args.pred, args.base, args.ft)
    except (ScoreError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2) if args.json else format_text(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
