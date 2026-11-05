"""Build the train/dev/test splits used by every experiment in this project.

Sources (all from the Hugging Face Hub):
  - MedMCQA (openlifescienceai/medmcqa): fine-tuning data and in-domain eval.
    The official test split has no answer key, so we pool the labeled train and
    validation splits, remove duplicates, and re-split 80/10/10.
  - MedQA-USMLE 4-option (GBaker/MedQA-USMLE-4-options): in-domain eval only.
  - MMLU (cais/mmlu), non-medical subjects: out-of-domain eval only.

Every item is written in one schema, one JSON object per line:
  {"id", "source", "question", "options": [4 strings], "answer": 0-3, "subject"}

Usage:
  uv run python code/prepare_data.py --out data/splits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

LETTERS = "ABCD"

# MMLU subjects that overlap with medicine or biology. They are excluded so the
# out-of-domain set measures answer format, not medical knowledge.
MEDICAL_MMLU_SUBJECTS = {
    "anatomy",
    "clinical_knowledge",
    "college_biology",
    "college_medicine",
    "high_school_biology",
    "human_aging",
    "medical_genetics",
    "nutrition",
    "professional_medicine",
    "virology",
}

MEDQA_DEV_SIZE = 1000
SEED = 5300


def normalize(text: str) -> str:
    """Lowercase, drop punctuation and collapse whitespace for duplicate matching."""
    text = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def split_bucket(stem_key: str) -> str:
    """Assign a question stem to train/dev/test from a hash, so it is stable across runs."""
    bucket = int(hashlib.sha256(stem_key.encode()).hexdigest(), 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "dev"
    return "test"


def medmcqa_items() -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Pool labeled MedMCQA, drop duplicates and conflicting labels, split by question stem."""
    raw = load_dataset("openlifescienceai/medmcqa")
    groups: dict[tuple[str, tuple[str, ...]], list[dict]] = defaultdict(list)
    counts = Counter()
    for split in ("train", "validation"):
        for row in raw[split]:
            counts["raw"] += 1
            options = [row["opa"], row["opb"], row["opc"], row["opd"]]
            if not row["question"].strip() or any(not str(o).strip() for o in options):
                counts["dropped_empty"] += 1
                continue
            item = {
                "id": f"medmcqa-{row['id']}",
                "source": "medmcqa",
                "question": row["question"].strip(),
                "options": [str(o).strip() for o in options],
                "answer": int(row["cop"]),
                "subject": row["subject_name"],
            }
            key = (normalize(item["question"]), tuple(sorted(normalize(o) for o in item["options"])))
            groups[key].append(item)

    splits: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for (stem, _), members in groups.items():
        answers = {normalize(m["options"][m["answer"]]) for m in members}
        if len(answers) > 1:
            counts["dropped_conflicting_label"] += len(members)
            continue
        counts["dropped_duplicate"] += len(members) - 1
        splits[split_bucket(stem)].append(members[0])
    for name in splits:
        splits[name].sort(key=lambda item: item["id"])
    return splits, dict(counts)


def medqa_items() -> dict[str, list[dict]]:
    """MedQA 4-option: official test as test, a fixed sample of official train as dev."""
    raw = load_dataset("GBaker/MedQA-USMLE-4-options")

    def convert(row: dict, split: str, index: int) -> dict:
        return {
            "id": f"medqa-{split}-{index}",
            "source": "medqa",
            "question": row["question"].strip(),
            "options": [row["options"][letter].strip() for letter in LETTERS],
            "answer": LETTERS.index(row["answer_idx"]),
            "subject": row["meta_info"],
        }

    train = [convert(row, "train", i) for i, row in enumerate(raw["train"])]
    dev = random.Random(SEED).sample(train, MEDQA_DEV_SIZE)
    dev.sort(key=lambda item: int(item["id"].rsplit("-", 1)[1]))
    test = [convert(row, "test", i) for i, row in enumerate(raw["test"])]
    return {"dev": dev, "test": test}


def mmlu_items() -> dict[str, list[dict]]:
    """Non-medical MMLU: official validation as dev, official test as test."""
    raw = load_dataset("cais/mmlu", "all")
    result = {}
    for ours, theirs in (("dev", "validation"), ("test", "test")):
        result[ours] = [
            {
                "id": f"mmlu-{theirs}-{i}",
                "source": "mmlu",
                "question": row["question"].strip(),
                "options": [str(c).strip() for c in row["choices"]],
                "answer": int(row["answer"]),
                "subject": row["subject"],
            }
            for i, row in enumerate(raw[theirs])
            if row["subject"] not in MEDICAL_MMLU_SUBJECTS
        ]
    return result


def drop_overlap(items: list[dict], train_stems: set[str]) -> tuple[list[dict], int]:
    """Remove eval items whose question stem also appears in the fine-tuning data."""
    kept = [item for item in items if normalize(item["question"]) not in train_stems]
    return kept, len(items) - len(kept)


def write_jsonl(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/splits"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    medmcqa, medmcqa_counts = medmcqa_items()
    train_stems = {normalize(item["question"]) for item in medmcqa["train"]}

    outputs = {f"medmcqa_{name}": items for name, items in medmcqa.items()}
    overlap = {}
    for prefix, sets in (("medqa", medqa_items()), ("mmlu_nonmed", mmlu_items())):
        for name, items in sets.items():
            kept, removed = drop_overlap(items, train_stems)
            outputs[f"{prefix}_{name}"] = kept
            overlap[f"{prefix}_{name}"] = removed

    stats = {
        "medmcqa_cleaning": medmcqa_counts,
        "removed_for_overlap_with_medmcqa_train": overlap,
        "sizes": {name: len(items) for name, items in outputs.items()},
        "answer_distribution": {
            name: dict(sorted(Counter(LETTERS[i["answer"]] for i in items).items()))
            for name, items in outputs.items()
        },
    }
    for name, items in outputs.items():
        write_jsonl(args.out / f"{name}.jsonl", items)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
