"""Score the base, fine-tuned and best grafted models on the official MedMCQA dev questions in our splits.

Our dev and test splits pool MedMCQA's official train and validation questions. Published results use the
official validation set (4,183 questions), so this picks out the ones that landed in our dev and test splits.
Run from the repo root:

    uv run --no-sync python deliverables/final/score_official_dev_items.py
"""

import json
import random

from datasets import load_dataset

SYSTEMS = {
    "base": ("runs/2026-11-18-base-model", "runs/2026-11-18-base-model"),
    "fine-tuned": ("runs/2026-11-18-finetuned", "runs/2026-11-18-finetuned"),
    "largest 1%, x8": ("runs/2026-12-16-rescaled-grafts/dev/checkpoint-magnitude-1e-2-x8",
                       "runs/2026-12-16-rescaled-grafts/test/checkpoint-magnitude-1e-2-x8"),
}


def read(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


official = {"medmcqa-" + r["id"] for r in load_dataset("openlifescienceai/medmcqa")["validation"]}
for name, directories in SYSTEMS.items():
    inside, outside = [], []
    for split, directory in zip(("dev", "test"), directories):
        gold, pred = read(f"data/splits/medmcqa_{split}.jsonl"), read(f"{directory}/medmcqa_{split}.mc.jsonl")
        for i in gold:
            (inside if i in official else outside).append(gold[i]["answer"] == pred[i]["pred"])
    rng = random.Random(5300)
    means = sorted(sum(rng.choices(inside, k=len(inside))) / len(inside) for _ in range(10_000))
    print(f"{name}: {len(inside)} official dev questions {100 * sum(inside) / len(inside):.1f} "
          f"[{100 * means[250]:.1f}, {100 * means[9749]:.1f}], {len(outside)} others {100 * sum(outside) / len(outside):.1f}")
