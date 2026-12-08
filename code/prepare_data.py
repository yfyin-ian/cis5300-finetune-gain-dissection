"""Build the train/dev/test splits used by every experiment in this project.

Sources (all from the Hugging Face Hub):
  - MedMCQA (openlifescienceai/medmcqa): fine-tuning data and in-domain eval.
    The official test split has no answer key, so we pool the labeled train and
    validation splits, remove duplicates, and re-split 80/10/10.
  - MedQA-USMLE 4-option (GBaker/MedQA-USMLE-4-options): in-domain eval only.
  - MMLU (cais/mmlu), non-medical subjects: out-of-domain eval only.
  - MMLU auxiliary_train (cais/mmlu, config all): non-medical multiple-choice
    questions (mostly RACE reading passages, plus ARC/OBQA-style science), the
    training set of a format-only control fine-tune. Never used for evaluation.

Every item is written in one schema, one JSON object per line:
  {"id", "source", "question", "options": [4 strings], "answer": 0-3, "subject"}

Usage:
  uv run python code/prepare_data.py --out data/splits
  uv run python code/prepare_data.py --out data/splits --only aux_mc_train

Every split is built in memory on every run (aux_mc_train needs the other
seven to remove overlaps); --only limits which split files are written.
stats.json is always written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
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

# Same as code/finetune.py's --max-length default: aux_mc_train keeps only items
# whose whole training example fits, so fine-tuning truncates nothing.
AUX_MAX_LENGTH = 1024

# Obvious medical words, to count (not filter) medical-looking items in the
# non-medical control set. Matched as whole words in the normalized question
# and options.
MEDICAL_KEYWORDS = (
    "disease", "diseases", "patient", "patients", "symptom", "symptoms", "diagnosis", "diagnoses",
    "drug", "drugs", "medicine", "medicines", "medical", "clinical", "infection", "infections",
    "cancer", "cancers", "surgery", "surgeries", "therapy", "therapies", "doctor", "doctors",
    "hospital", "hospitals",
)

SPLIT_NAMES = (
    "medmcqa_train", "medmcqa_dev", "medmcqa_test", "medqa_dev", "medqa_test",
    "mmlu_nonmed_dev", "mmlu_nonmed_test", "aux_mc_train",
)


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


def dedupe(items: list[dict], counts: Counter) -> list[dict]:
    """Drop exact duplicates and items whose duplicates disagree on the answer.

    Duplicates share the normalized question and the normalized set of options.
    The first item of each group is kept, in order of first appearance; a group
    whose members name different correct option texts is dropped whole. Adds
    dropped_duplicate and dropped_conflicting_label to counts.
    """
    groups: dict[tuple[str, tuple[str, ...]], list[dict]] = defaultdict(list)
    for item in items:
        key = (normalize(item["question"]), tuple(sorted(normalize(o) for o in item["options"])))
        groups[key].append(item)
    kept = []
    for members in groups.values():
        answers = {normalize(m["options"][m["answer"]]) for m in members}
        if len(answers) > 1:
            counts["dropped_conflicting_label"] += len(members)
            continue
        counts["dropped_duplicate"] += len(members) - 1
        kept.append(members[0])
    return kept


def medmcqa_items() -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Pool labeled MedMCQA, drop duplicates and conflicting labels, split by question stem."""
    raw = load_dataset("openlifescienceai/medmcqa")
    items = []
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
            items.append(item)

    splits: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for item in dedupe(items, counts):
        splits[split_bucket(normalize(item["question"]))].append(item)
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


def training_example_length(tokenizer, item: dict) -> int:
    """Tokens in the item's fine-tuning example (prompt + letter + <|im_end|>) before any truncation.

    Uses code/finetune.py's own prompt_ids and completion_ids, so the count is
    the one finetune.build_example compares with --max-length.
    """
    import finetune

    return len(finetune.prompt_ids(tokenizer, item)) + len(finetune.completion_ids(tokenizer, item))


def length_stats(lengths: list[int]) -> dict:
    """Length summary in the same form as finetune.build_examples, plus a histogram and the total."""
    lengths = sorted(lengths)
    n = len(lengths)
    bins = (128, 256, 512, 1024)
    histogram, low = {}, 0
    for high in bins:
        histogram[f"{low + 1}-{high}"] = sum(low < x <= high for x in lengths)
        low = high
    histogram[f">{bins[-1]}"] = sum(x > bins[-1] for x in lengths)
    return {
        "items": n,
        "total_tokens": sum(lengths),
        "mean_length": round(sum(lengths) / n, 1),
        "median_length": lengths[n // 2],
        "p99_length": lengths[min(n - 1, int(0.99 * n))],
        "max_length": lengths[-1],
        "histogram": histogram,
    }


_MEDICAL_WORD = re.compile(r"\b(" + "|".join(MEDICAL_KEYWORDS) + r")\b")


def medical_keywords(item: dict) -> set[str]:
    """The MEDICAL_KEYWORDS that occur as whole words in the normalized question or options."""
    text = normalize(" ".join([item["question"], *item["options"]]))
    return set(_MEDICAL_WORD.findall(text))


def filter_aux(items: list[dict], other_stems: set[str], length_of, max_length: int, counts: Counter) -> list[dict]:
    """Apply the aux_mc_train drop steps in order and record each count.

    1. exact duplicates and conflicting labels (dedupe),
    2. items whose normalized question stem appears in another split,
    3. items whose training example is longer than max_length tokens.
    length_of(item) gives the example length in tokens.
    """
    items = dedupe(items, counts)
    kept = [item for item in items if normalize(item["question"]) not in other_stems]
    counts["dropped_overlap_with_other_splits"] = len(items) - len(kept)
    items, kept = kept, []
    for item in items:
        if length_of(item) <= max_length:
            kept.append(item)
    counts["dropped_too_long"] = len(items) - len(kept)
    counts["kept"] = len(kept)
    return kept


def aux_mc_items(other_stems: set[str], max_length: int = AUX_MAX_LENGTH) -> tuple[list[dict], dict]:
    """MMLU auxiliary_train as a non-medical multiple-choice training set.

    Returns the items and a stats dict: drop counts per step, length statistics
    of the kept training examples, and medical keyword counts.
    """
    from transformers import AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import finetune

    raw = load_dataset("cais/mmlu", "all")["auxiliary_train"]
    counts = Counter(raw=0, dropped_empty=0)
    items = []
    for i, row in enumerate(raw):
        counts["raw"] += 1
        options = [str(c).strip() for c in row["choices"]]
        if not row["question"].strip() or len(options) != 4 or any(not o for o in options):
            counts["dropped_empty"] += 1
            continue
        items.append({
            "id": f"mmlu-aux-{i}",
            "source": "mmlu_aux",
            "question": row["question"].strip(),
            "options": options,
            "answer": int(row["answer"]),
            "subject": row["subject"],
        })

    tokenizer = AutoTokenizer.from_pretrained(finetune.MODEL)
    lengths: dict[str, int] = {}

    def length_of(item: dict) -> int:
        lengths[item["id"]] = training_example_length(tokenizer, item)
        return lengths[item["id"]]

    kept = filter_aux(items, other_stems, length_of, max_length, counts)

    per_keyword = Counter()
    matching = 0
    for item in kept:
        found = medical_keywords(item)
        matching += bool(found)
        per_keyword.update(found)
    stats = {
        "cleaning": dict(counts),
        "training_example_lengths": length_stats([lengths[item["id"]] for item in kept]),
        "medical_keywords": {
            "items_matching_any": matching,
            "per_keyword": dict(sorted(per_keyword.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
    }
    return kept, stats


def write_jsonl(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/splits"))
    parser.add_argument("--only", nargs="+", choices=SPLIT_NAMES, metavar="SPLIT",
                        help=f"write only these split files (any of {', '.join(SPLIT_NAMES)}); stats.json is always written")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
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

    other_stems = {normalize(item["question"]) for items in outputs.values() for item in items}
    outputs["aux_mc_train"], aux_stats = aux_mc_items(other_stems)

    stats = {
        "medmcqa_cleaning": medmcqa_counts,
        "removed_for_overlap_with_medmcqa_train": overlap,
        "sizes": {name: len(items) for name, items in outputs.items()},
        "answer_distribution": {
            name: dict(sorted(Counter(LETTERS[i["answer"]] for i in items).items()))
            for name, items in outputs.items()
        },
        "aux_mc_train": aux_stats,
    }
    for name, items in outputs.items():
        if args.only is None or name in args.only:
            write_jsonl(args.out / f"{name}.jsonl", items)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
