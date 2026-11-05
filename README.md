# Dissecting the fine-tuning gain on medical QA

CIS 5300 (Fall 2026) term project. Fine-tuning a language model on medical multiple-choice questions raises its score, but the gain mixes two things: learning the answer format and learning medical knowledge. We fine-tune Qwen2.5-1.5B on MedMCQA and graft subsets of the weight update back onto the base model to measure each part.

Each evaluation item is scored in two formats:

|  | Multiple-choice format (model outputs a letter) | Cloze format (log-probability of each option's text) |
| --- | --- | --- |
| In-domain: MedMCQA, MedQA | Format + knowledge | Knowledge |
| Out-of-domain: non-medical MMLU | Format | Neither (control) |

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Build the data splits

```bash
uv run python code/prepare_data.py --out data/splits
```

This downloads MedMCQA, MedQA (4-option) and MMLU from the Hugging Face Hub and writes seven JSONL files plus `stats.json` to `data/splits/`. The output is identical on every run. `data/data.md` describes the files; `data/sample/` holds the first 20 lines of each.

## Tests

```bash
uv run pytest
```

## Layout

| Path | Contents |
| --- | --- |
| `code/` | Scripts |
| `data/` | Data description and samples; generated splits go to `data/splits/` (not in git) |
| `docs/` | Decisions and per-feature descriptions |
| `research/` | One directory per research question |
| `papers/` | Notes on related papers |
| `deliverables/` | What was submitted for each course milestone |
