# Data splits

## 现在

`code/prepare_data.py` downloads MedMCQA, MedQA (4-option) and MMLU from the Hugging Face Hub and writes seven JSONL files to `data/splits/`, all in one schema (`id`, `source`, `question`, `options`, `answer` as 0-3, `subject`), plus `stats.json` with cleaning counts, split sizes and answer distributions.

- MedMCQA: pools the labeled train and validation splits, drops exact duplicates (same normalized question and option set), drops groups whose duplicates disagree on the answer, then assigns each question stem to train/dev/test from a SHA-256 hash (80/10/10). The same stem never appears in two splits.
- MedQA: dev is 1,000 items sampled from the official train split with seed 5300; test is the official test split.
- MMLU: dev and test are the official validation and test splits, minus ten medical and biology subjects.
- Evaluation items whose normalized question stem appears in `medmcqa_train` are removed.

The output is identical on every run. Sizes and the full description are in `data/data.md`.

## 规则

- Hyperparameters, prompts and grafting budgets are chosen on dev splits only.
- The excluded MMLU subjects are the `MEDICAL_MMLU_SUBJECTS` list in the script; `docs/decisions.md` names them.

## 不能坏

- No question stem appears in more than one MedMCQA split.
- Rerunning the script reproduces the same files.

## 代码

- code/prepare_data.py: medmcqa_items, medqa_items, mmlu_items, drop_overlap, split_bucket, normalize

## 测试

- tests/test_prepare_data.py
