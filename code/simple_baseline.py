"""Simple baselines that never look at the question: majority class and random.

These are the floor every model has to beat.

- majority: find the answer index (0-3, i.e. A-D) that is correct most often in
  the training split and predict it for every evaluation item. On MedMCQA the
  answer is A about 29% of the time, so this scores about 29% there.
- random: predict an index drawn uniformly from 0-3 for each item, with a fixed
  seed so the output is the same on every run. Expected accuracy is 25%.

The output is a prediction file that code/score.py can score: one JSON object
per line with the item "id" and the predicted index "pred".

Usage:
    python code/simple_baseline.py --train data/splits/medmcqa_train.jsonl \\
        --split data/splits/medqa_dev.jsonl --method majority --out pred.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

N_OPTIONS = 4


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def majority_answer(train_items: list[dict]) -> int:
    """The answer index that is correct most often in the training items.

    Ties go to the lowest index, so the result never depends on file order.
    """
    counts = Counter(item["answer"] for item in train_items)
    # Sort by count (descending), then by index (ascending) to break ties.
    return min(counts, key=lambda answer: (-counts[answer], answer))


def predict_majority(eval_items: list[dict], answer: int) -> list[int]:
    """Predict the same answer index for every item."""
    return [answer] * len(eval_items)


def predict_random(eval_items: list[dict], seed: int) -> list[int]:
    """Predict a uniformly random index 0-3 for each item, reproducibly."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, N_OPTIONS, size=len(eval_items)).tolist()


def write_predictions(path: str | Path, eval_items: list[dict], preds: list[int]) -> None:
    """Write one {"id", "pred"} line per item, in the evaluation file's order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for item, pred in zip(eval_items, preds):
            handle.write(json.dumps({"id": item["id"], "pred": int(pred)}) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="training split; used only by --method majority")
    parser.add_argument("--split", required=True, help="evaluation split to predict")
    parser.add_argument("--method", required=True, choices=["majority", "random"])
    parser.add_argument("--out", required=True, help="output prediction JSONL")
    parser.add_argument("--seed", type=int, default=5300, help="random seed for --method random")
    args = parser.parse_args(argv)

    eval_items = read_jsonl(args.split)
    if args.method == "majority":
        answer = majority_answer(read_jsonl(args.train))
        preds = predict_majority(eval_items, answer)
        print(f"majority answer in {args.train}: {'ABCD'[answer]}")
    else:
        preds = predict_random(eval_items, args.seed)
    write_predictions(args.out, eval_items, preds)
    print(f"wrote {len(preds)} predictions to {args.out}")


if __name__ == "__main__":
    main()
