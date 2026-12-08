# Data

All items are four-option multiple-choice questions with one correct answer. MedMCQA is the fine-tuning dataset and is split 80/10/10 into train, dev and test. MedQA and non-medical MMLU are evaluation-only: their dev splits are used to rank weights and choose settings, and their test splits for final numbers. MMLU's auxiliary training set is the training data of a format-only control fine-tune and is never used for evaluation.

## Sources

| Dataset | Where we got it | What it is | Role |
| --- | --- | --- | --- |
| MedMCQA (Pal et al., 2022) | [openlifescienceai/medmcqa](https://huggingface.co/datasets/openlifescienceai/medmcqa) on Hugging Face | Indian medical entrance exam questions (AIIMS, NEET PG), 21 subjects | Fine-tuning; in-domain evaluation |
| MedQA (Jin et al., 2021) | [GBaker/MedQA-USMLE-4-options](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) on Hugging Face | US medical licensing exam (USMLE) questions, 4-option version | In-domain evaluation |
| MMLU (Hendrycks et al., 2021) | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), config `all`, on Hugging Face | 57-subject exam questions; we keep the 47 non-medical subjects | Out-of-domain evaluation |
| MMLU auxiliary train (Hendrycks et al., 2021) | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), config `all`, split `auxiliary_train` | 99,842 multiple-choice questions the MMLU authors released as auxiliary training data, mostly RACE reading comprehension passages plus short ARC/OBQA-style science questions | Format-only control training set, not used for evaluation |

## Splits

| File | Items | From |
| --- | ---: | --- |
| `medmcqa_train.jsonl` | 134,580 | MedMCQA train + validation, re-split by question stem |
| `medmcqa_dev.jsonl` | 16,947 | same |
| `medmcqa_test.jsonl` | 16,852 | same |
| `medqa_dev.jsonl` | 1,000 | MedQA official train, random sample (seed 5300) |
| `medqa_test.jsonl` | 1,273 | MedQA official test |
| `mmlu_nonmed_dev.jsonl` | 1,301 | MMLU official validation, non-medical subjects |
| `mmlu_nonmed_test.jsonl` | 11,930 | MMLU official test, non-medical subjects |
| `aux_mc_train.jsonl` | 98,317 | MMLU `auxiliary_train`, cleaned as below |

MedMCQA's official test split has no public answers, so we pool the 187,005 labeled items from its train and validation splits and split them ourselves (79.9/10.1/10.0):

1. Drop 17,773 exact duplicates (same question and same set of options after lowercasing and removing punctuation).
2. Drop 853 items whose duplicates disagree on the correct answer.
3. Assign each question stem to train, dev or test from a SHA-256 hash of its normalized text. Items that share a stem but have different options always land in the same split, so no question appears in more than one split.

We then remove evaluation items whose question stem also appears in `medmcqa_train`: 1 from MMLU dev and 18 from MMLU test. No MedQA item overlaps.

`aux_mc_train` is MMLU's `auxiliary_train` split (99,842 items, all with four options, none empty) after three drops, in this order:

1. 1,315 exact duplicates and 6 items whose duplicates disagree on the answer, by the same rule as MedMCQA.
2. 9 items whose question stem appears in any of the seven files above.
3. 195 items whose training example is longer than 1,024 tokens. The example is the multiple-choice prompt plus the answer letter and `<|im_end|>`, tokenized with the Qwen3-1.7B tokenizer exactly as `code/finetune.py` builds it, so fine-tuning on this file truncates nothing at its default `--max-length` of 1,024.

The kept examples are much longer than MedMCQA's (mean 82 tokens): mean 389, median 413, 99th percentile 797, maximum 1,024, 38.3M tokens in total. 17,299 are at most 256 tokens long, 65,185 are 257-512 and 15,833 are 513-1,024; 86,375 questions are longer than 600 characters, mostly reading passages. The set is not filtered for medical content: 9,511 items (9.7%) contain disease, patient, symptom, diagnosis, drug, medicine, clinical, infection, cancer, surgery or therapy (or their plurals) as a whole word in the question or options, and 15,122 (15.4%) when doctor, hospital and medical are added. Of those 15,122, 14,730 have questions longer than 600 characters, mostly reading passages that mention a doctor, a hospital or an illness. `stats.json` has the count for each word.

The excluded MMLU subjects are anatomy, clinical knowledge, college biology, college medicine, high school biology, human aging, medical genetics, nutrition, professional medicine and virology.

## Answer distribution

| File | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| `medmcqa_train` | 29.3% | 26.1% | 23.1% | 21.5% |
| `medmcqa_test` | 29.2% | 26.0% | 23.7% | 21.0% |
| `medqa_test` | 27.7% | 24.3% | 27.2% | 20.8% |
| `mmlu_nonmed_test` | 23.0% | 24.5% | 26.0% | 26.6% |
| `aux_mc_train` | 22.2% | 25.8% | 26.9% | 25.1% |

MedMCQA is skewed towards A, so always answering A scores about 29% on its test split. This is the majority-class baseline for Milestone 2.

## Format

One JSON object per line, UTF-8:

```json
{"id": "medmcqa-…", "source": "medmcqa", "question": "Supination and Pronation occurs at-", "options": ["Wrist joint", "Radio-ulnar joints", "Elbowjoint", "Midcarpaljont"], "answer": 1, "subject": "Anatomy"}
```

| Field | Meaning |
| --- | --- |
| `id` | Source name plus the source's own ID or row index (`mmlu-aux-<row>` for the auxiliary set) |
| `source` | `medmcqa`, `medqa`, `mmlu` or `mmlu_aux` |
| `question` | Question text |
| `options` | Four option strings, in the order A, B, C, D |
| `answer` | Index of the correct option, 0-3 |
| `subject` | MedMCQA subject, MedQA exam step (`step1`, `step2&3`), or MMLU subject; empty for `mmlu_aux`, as in the source |

Typos such as "Elbowjoint" are in the source data and are kept.

## How the data is used

Each item is scored in two formats. In the multiple-choice format the prompt lists the options with letters and the model must output the right letter. In the cloze format the prompt shows only the question, and we compare the model's log-probability of each option's text.

| Evaluation set | Multiple-choice score measures | Cloze score measures |
| --- | --- | --- |
| `medmcqa_test`, `medqa_test` | Format + knowledge (total gain) | Knowledge |
| `mmlu_nonmed_test` | Format | Neither (control) |

## Getting the data

The seven original splits are submitted as `data-splits.tar.gz` (20 MB compressed, 63 MB unpacked); unpacking it gives a `splits/` directory with those seven JSONL files and `stats.json`. `aux_mc_train.jsonl` (168 MB) came later and is not in that archive. All eight files can be rebuilt from the sources linked above with the project code (https://github.com/yfyin-ian/cis5300-finetune-gain-dissection); every run produces identical files:

```bash
uv sync
uv run python code/prepare_data.py --out data/splits
```

To write only `aux_mc_train.jsonl` (and `stats.json`) without touching the other seven files, add `--only aux_mc_train`.

`data/sample/` in the repository holds the first 20 lines of each file.
