# Data splits

## 现在

`code/prepare_data.py` downloads MedMCQA, MedQA (4-option) and MMLU from the Hugging Face Hub and writes eight JSONL files to `data/splits/`, all in one schema (`id`, `source`, `question`, `options`, `answer` as 0-3, `subject`), plus `stats.json` with cleaning counts, split sizes and answer distributions. Seven are the MedMCQA, MedQA and MMLU splits below; the eighth, `aux_mc_train`, is the training set of the format-only control fine-tune.

- MedMCQA: pools the labeled train and validation splits, drops exact duplicates (same normalized question and option set), drops groups whose duplicates disagree on the answer, then assigns each question stem to train/dev/test from a SHA-256 hash (80/10/10). The same stem never appears in two splits.
- MedQA: dev is 1,000 items sampled from the official train split with seed 5300; test is the official test split.
- MMLU: dev and test are the official validation and test splits, minus ten medical and biology subjects.
- Evaluation items whose normalized question stem appears in `medmcqa_train` are removed.
- `aux_mc_train`: MMLU's `auxiliary_train` split (99,842 non-medical items, ids `mmlu-aux-<row>`, source `mmlu_aux`, empty subject). In order, it drops exact duplicates and conflicting labels (the MedMCQA rule), items whose normalized question stem appears in any of the other seven splits, and items whose fine-tuning example (`finetune.prompt_ids` plus `finetune.completion_ids` with the Qwen3-1.7B tokenizer) is longer than 1,024 tokens. 98,317 items remain. `stats.json` records each drop count, the token length statistics and how many items contain obvious medical words (counted, not filtered).

Every split is built in memory on every run, because `aux_mc_train` needs the other seven; `--only <split> ...` limits which split files are written. `stats.json` is always written.

The output is identical on every run. Sizes and the full description are in `data/data.md`.

## 规则

- Hyperparameters, prompts and grafting budgets are chosen on dev splits only.
- The excluded MMLU subjects are the `MEDICAL_MMLU_SUBJECTS` list in the script; `docs/decisions.md` names them.

## 不能坏

- No question stem appears in more than one MedMCQA split.
- Rerunning the script reproduces the same files.
- Adding `aux_mc_train` left the seven earlier split files byte-identical (checked with `cmp` against a full run into a scratch directory on 2026-12-08).
- No `aux_mc_train` item shares a question stem with another split, and none is truncated by `code/finetune.py` at `--max-length 1024`.

## 牵连

- Fine-tuning: `aux_mc_train` lengths are measured with `finetune.prompt_ids` and `finetune.completion_ids`; a change to the training prompt changes which items fit in 1,024 tokens.

## 代码

- code/prepare_data.py: medmcqa_items, medqa_items, mmlu_items, aux_mc_items, dedupe, filter_aux, training_example_length, length_stats, medical_keywords, drop_overlap, split_bucket, normalize, main

## 测试

- tests/test_prepare_data.py
