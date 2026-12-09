# Knowledge probe

Question: how much medical knowledge does the MedMCQA fine-tune add, measured without the multiple-choice answer format? Cloze cannot answer this: on `medmcqa_dev` it sits near chance on both models (33.5 base, 34.1 fine-tuned).

Setup: the model reads a question and one candidate answer, with no option list and no letters. A linear probe on the hidden state at the last token picks the gold answer among the four candidates. Each model gets its own probe, fitted with the same procedure, and its accuracy is the model's knowledge score. A yes/no verification prompt per option is the behavioural cross-check.

Conclusion: the fine-tune raises the probe score on MedMCQA by 13.6 points on test (40.60 to 54.21, paired 95% CI [12.78, 14.47]; 13.1 on dev), next to a multiple-choice gain of 19.9. About 4 of those points are not medical knowledge: on non-medical MMLU test the probe gains 3.8 ([3.03, 4.60]). On MedQA test it gains 4.7 ([1.81, 7.78]), about the same as on non-medical MMLU. The remaining 10 or so points appear only on MedMCQA's own questions, so what the fine-tune learned beyond a general gain is that exam's material, and it does not carry over to USMLE questions.

Four checks support reading the probe score as knowledge. Without the question the probe gains 0.7 points on test, so the gain depends on reading the question. A probe fitted on only 1,301 MedMCQA items still gains 12.7-14.4, so the smaller gains on MMLU and MedQA do not come from their small dev splits. The probe separates base models of three sizes (0.6B 34.4, 1.7B 42.0, 4B 52.8) more widely than cloze does (29.2, 33.5, 38.9). Along the fine-tune, the first 20 steps move the probability mass on the letters A-D from 0.84 to 1.00 while the probe stays at 42.0-42.2; the probe then rises together with multiple-choice accuracy until the last step.

## Setup

**Models.** Qwen3-1.7B with thinking off (`base`), the Nov 18 MedMCQA fine-tune (`finetuned`, `checkpoints/2026-11-18-qwen3-1.7b-medmcqa/`), nine snapshots from a rerun of that fine-tune (`checkpoints/2026-12-09-qwen3-1.7b-medmcqa-snapshots/steps/`; the rerun's losses and final weights are identical to the Nov 18 run's, so the snapshots lie on its trajectory), and the base models Qwen3-0.6B and Qwen3-4B.

**Probe input.** Two texts were compared on the base model before any fine-tuned model was scored: `plain`, the cloze text `Question: ...\nAnswer: <option>`, ending at the option's last token; and `chat`, the question as a user turn and the option as an assistant turn, ending at the `<|im_end|>` that closes it. `plain` scored higher on the base model (41.97 against 40.44 in nested CV on `medmcqa_dev`) and is the probe input in everything below. The options-only control replaces the question with an empty string.

**Probe.** For each layer, the hidden states of an item's four options are centered on their mean, standardized with the training items' statistics, and scored with one weight vector; the loss is the four-way cross-entropy plus an L2 penalty, with lambda in {1e-3, 1e-2, 1e-1, 1, 10}. On a dev split, nested 5-fold cross-validation by item chooses the layer and lambda on an inner 20% of the training folds and gives every item one out-of-fold prediction. A test split is scored once, by a probe fitted on a dev split ("transfer"); nothing is cross-validated or chosen on a test split. Details are in `docs/requirements/knowledge-probe.md`.

**Verify.** One chat prompt per option, "Decide whether the proposed answer to the question is correct. Reply with only Yes or No.", the question and that option; the score is log p(Yes) − log p(No) and the prediction is the best of the four.

All CIs are 95% percentile bootstraps from `code/score.py` (10,000 resamples, seed 5300); differences are paired.

## Results

### MedMCQA dev, base and fine-tuned

| Measure | Base | Fine-tuned | Fine-tuned − base |
| --- | --- | --- | --- |
| Multiple choice | 46.72 [45.96, 47.48] | 66.08 [65.35, 66.80] | 19.37 [18.48, 20.23] |
| Cloze | 33.49 [32.78, 34.20] | 34.08 [33.37, 34.79] | 0.60 [−0.00, 1.21] |
| Probe, `plain` (the probe input) | 41.97 [41.22, 42.71] | 55.07 [54.31, 55.83] | 13.09 [12.26, 13.95] |
| Probe, `chat` | 40.44 [39.70, 41.16] | 54.04 [53.28, 54.79] | 13.60 [12.72, 14.46] |
| Probe, options only | 31.69 [30.99, 32.40] | 33.02 [32.31, 33.72] | 1.33 [0.58, 2.08] |
| Verify | 37.10 [36.37, 37.84] | 55.21 [54.44, 55.95] | 18.10 [17.21, 18.98] |

The fine-tuned model answers the verify prompt with a letter, mostly A or B: its probability mass on Yes + No is 0.004 on average (median 0.001), against 1.000 for the base model. Its verify score is the Yes/No ratio inside that sliver, so the verify gain is not free of the answer format. Gold options score above 0 for 28.5% (base) and 56.1% (fine-tuned) of items; non-gold options for 16.4% and 29.1%.

The layer and lambda chosen in the five folds are (18, 1), (19, 0.1), (18, 0.1), (18, 0.1), (19, 0.1) for the base model and (18, 0.1), (20, 1), (17, 1), (18, 0.1), (21, 1) for the fine-tuned one. Per layer, the two models are within 1 point of each other up to layer 8 and separate from layer 9 on; the fine-tuned curve peaks at 55.5 (layers 19-20), the base curve at 42.3 (layer 18):

![Per-layer probe accuracy](per_layer.png)

### Along the fine-tune

MedMCQA dev; step 0 is the base model and step 2,103 the final model. Mass is the mean probability on A-D in the MC prompt. Layers are the five folds' choices.

| Step | MC, MedMCQA dev | MC, MMLU non-medical dev | Mass on A-D | Probe, MedMCQA dev | Layers chosen |
| --- | --- | --- | --- | --- | --- |
| 0 | 46.72 [45.96, 47.48] | 54.73 [52.04, 57.42] | 0.837 | 41.97 [41.22, 42.71] | 18, 19, 18, 18, 19 |
| 10 | 47.06 [46.31, 47.82] | 54.57 [51.88, 57.26] | 0.993 | 42.03 [41.29, 42.78] | 18, 19, 18, 18, 19 |
| 20 | 43.87 [43.13, 44.62] | 50.58 [47.81, 53.27] | 0.999 | 42.20 [41.46, 42.95] | 17, 19, 18, 18, 19 |
| 40 | 48.74 [47.99, 49.50] | 55.03 [52.27, 57.72] | 1.000 | 42.85 [42.10, 43.59] | 18, 19, 18, 18, 18 |
| 80 | 51.47 [50.71, 52.22] | 57.65 [54.96, 60.34] | 0.998 | 44.30 [43.56, 45.05] | 16, 18, 18, 18, 19 |
| 160 | 53.20 [52.46, 53.93] | 56.50 [53.80, 59.19] | 0.999 | 45.26 [44.52, 46.01] | 17, 18, 19, 18, 17 |
| 320 | 55.39 [54.65, 56.12] | 55.27 [52.50, 58.03] | 0.999 | 47.87 [47.12, 48.60] | 18, 18, 19, 19, 19 |
| 640 | 57.86 [57.12, 58.60] | 56.65 [53.96, 59.26] | 1.000 | 49.48 [48.73, 50.23] | 19, 20, 18, 18, 18 |
| 1,000 | 61.55 [60.81, 62.29] | 56.96 [54.27, 59.57] | 1.000 | 53.01 [52.25, 53.76] | 19, 18, 18, 18, 18 |
| 1,500 | 64.66 [63.95, 65.39] | 57.11 [54.42, 59.80] | 1.000 | 54.54 [53.79, 55.28] | 18, 21, 19, 19, 19 |
| 2,103 | 66.08 [65.35, 66.80] | 57.72 [54.96, 60.42] | 1.000 | 55.07 [54.31, 55.83] | 18, 20, 17, 18, 21 |

![MC and probe accuracy along the fine-tune](trajectory.png)

### Controls on the other dev sets

Probe "CV" is nested cross-validation within the split; "from MedMCQA" is the probe fitted on `medmcqa_dev` and applied to the split.

| Split | Measure | Base | Fine-tuned | Fine-tuned − base |
| --- | --- | --- | --- | --- |
| MMLU non-medical dev (1,301) | Multiple choice | 54.73 [52.04, 57.42] | 57.72 [54.96, 60.42] | 3.00 [0.38, 5.46] |
| | Cloze | 36.66 [34.05, 39.43] | 39.43 [36.82, 42.12] | 2.77 [0.85, 4.69] |
| | Probe, CV | 50.73 [47.96, 53.50] | 52.73 [49.96, 55.50] | 2.00 [−0.54, 4.53] |
| | Probe, from MedMCQA | 44.66 [41.97, 47.43] | 51.27 [48.58, 53.96] | 6.61 [3.77, 9.45] |
| | Verify | 52.19 [49.50, 54.88] | 54.34 [51.58, 57.03] | 2.15 [−0.61, 4.92] |
| MedQA dev (1,000) | Multiple choice | 42.70 [39.60, 45.70] | 48.60 [45.50, 51.60] | 5.90 [2.30, 9.40] |
| | Cloze | 33.50 [30.60, 36.40] | 30.20 [27.30, 33.00] | −3.30 [−6.00, −0.70] |
| | Probe, CV | 36.70 [33.70, 39.70] | 44.00 [40.90, 47.00] | 7.30 [3.80, 10.80] |
| | Probe, from MedMCQA | 41.40 [38.40, 44.50] | 44.10 [40.90, 47.20] | 2.70 [−0.70, 6.10] |
| | Verify | 40.60 [37.60, 43.50] | 46.00 [42.80, 49.10] | 5.40 [1.60, 9.20] |

In nested CV on these two small splits, the inner split picks lambda 10, the largest value in the grid, in 13 of 20 folds. The MedMCQA probe transfers to MMLU better from the fine-tuned model (51.27) than from the base model (44.66), which inflates the transfer gain there; the CV probe within MMLU gains 2.0.

### Probe fitted on a small split

`mmlu_nonmed_dev` and `medqa_dev` have 1,301 and 1,000 items, against 16,947 in `medmcqa_dev`. To see whether a probe fitted on so few items would also show a smaller gain on MedMCQA, the probe was fitted on a random subset of `medmcqa_dev` (layer and lambda chosen on an inner 20% of the subset) and scored on the rest of `medmcqa_dev`, three subsets per size (`small_split_check.py`):

| Items the probe is fitted on | Base | Fine-tuned | Fine-tuned − base |
| --- | --- | --- | --- |
| 1,000 | 37.5, 34.6, 39.3 | 49.5, 53.0, 52.4 | 12.0, 18.4, 13.1 |
| 1,301 | 38.3, 39.1, 40.0 | 52.7, 52.4, 52.7 | 14.4, 13.3, 12.7 |
| 4,000 | 41.6, 41.0, 41.2 | 53.5, 54.7, 53.8 | 11.9, 13.7, 12.7 |

Both models lose 2-3 points of probe accuracy at 1,301 items and the gain stays at 13. The 18.4 at 1,000 items comes from one subset whose inner split chose layer 23 for the base model.

### Model size

Base models, `medmcqa_dev`, probe `plain` in nested CV.

| Model | Multiple choice | Cloze | Probe | Layers chosen |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B (28 layers, width 1,024) | 32.72 [32.01, 33.42] | 29.18 [28.49, 29.88] | 34.41 [33.69, 35.11] | 20, 20, 20, 17, 20 |
| Qwen3-1.7B (28 layers, width 2,048) | 46.72 [45.96, 47.48] | 33.49 [32.78, 34.20] | 41.97 [41.22, 42.71] | 18, 19, 18, 18, 19 |
| Qwen3-4B (36 layers, width 2,560) | 59.07 [58.32, 59.80] | 38.92 [38.20, 39.65] | 52.79 [52.04, 53.53] | 22, 24, 22, 22, 23 |

### Item level

`medmcqa_dev`, 16,947 items, from the MC and probe prediction files (`runs/2026-12-09-knowledge-probe/item_transitions.json`).

| Model | MC right, probe right | MC right, probe wrong | MC wrong, probe right | MC wrong, probe wrong |
| --- | --- | --- | --- | --- |
| Base | 4,598 | 3,319 | 2,515 | 6,515 |
| Fine-tuned | 7,930 | 3,269 | 1,402 | 4,346 |

What the probe does on the items whose MC answer changes between the base and fine-tuned models:

| Items | Count | Probe gains | Probe right in both | Probe wrong in both | Probe loses |
| --- | --- | --- | --- | --- | --- |
| MC gains (wrong to right) | 4,683 | 1,691 | 1,194 | 1,424 | 374 |
| MC loses (right to wrong) | 1,401 | 161 | 247 | 669 | 324 |

2,033 dev items share a question stem (lowercased, punctuation removed) with a dev item in a different CV fold. 1,132 stems occur more than once in `medmcqa_dev`, covering 2,440 items, and most of them are pairs (1,972 items). The repeated stems are mostly specific questions, such as "Clue cells are seen in" (6 items) and "Buruli ulcer is caused by" (5); a few are generic, such as "All of the following statements are true except" (8). The folds were left as they are. The `medmcqa_test` result below uses no folds: its probe is fitted on all of `medmcqa_dev`; it gains 13.61 points, against 13.09 in dev CV.

### Test splits

Scored once, after everything above was fixed. Every probe is fitted on the named dev split with its layer and lambda chosen there.

| Split | Measure | Base | Fine-tuned | Fine-tuned − base |
| --- | --- | --- | --- | --- |
| MedMCQA test (16,852) | Multiple choice | 46.13 [45.38, 46.89] | 66.00 [65.27, 66.72] | 19.87 [19.00, 20.75] |
| | Cloze | 32.87 [32.17, 33.57] | 33.13 [32.42, 33.83] | 0.26 [−0.36, 0.88] |
| | Probe, from MedMCQA dev | 40.60 [39.85, 41.34] | 54.21 [53.48, 54.97] | 13.61 [12.78, 14.47] |
| | Probe, options only, from MedMCQA dev | 30.89 [30.20, 31.59] | 31.56 [30.87, 32.26] | 0.66 [0.03, 1.31] |
| MedQA test (1,273) | Multiple choice | 42.73 [39.98, 45.40] | 51.30 [48.55, 54.05] | 8.56 [5.50, 11.63] |
| | Cloze | 32.36 [29.77, 34.96] | 31.34 [28.83, 33.86] | −1.02 [−3.30, 1.26] |
| | Probe, from MedQA dev | 38.41 [35.74, 41.01] | 43.13 [40.38, 45.88] | 4.71 [1.81, 7.78] |
| | Probe, from MedMCQA dev | 39.67 [37.00, 42.42] | 44.07 [41.32, 46.82] | 4.40 [1.41, 7.39] |
| MMLU non-medical test (11,930) | Multiple choice | 52.49 [51.60, 53.39] | 59.24 [58.36, 60.13] | 6.75 [5.86, 7.61] |
| | Cloze | 37.82 [36.96, 38.68] | 39.82 [38.94, 40.70] | 1.99 [1.37, 2.64] |
| | Probe, from MMLU non-medical dev | 49.02 [48.11, 49.94] | 52.83 [51.94, 53.74] | 3.81 [3.03, 4.60] |
| | Probe, from MedMCQA dev | 44.90 [44.02, 45.81] | 52.05 [51.17, 52.95] | 7.15 [6.22, 8.09] |

## Reproducing

```bash
S=data/splits
# Features and nested CV on medmcqa_dev (one model; repeat with --tag finetuned --model checkpoints/2026-11-18-qwen3-1.7b-medmcqa)
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/probe_knowledge.py extract --model Qwen/Qwen3-1.7B --tag base --split $S/medmcqa_dev.jsonl --variant plain
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/probe_knowledge.py cv --tag base --split $S/medmcqa_dev.jsonl --variant plain
# Options-only control: add --no-question to both commands. The chat input: --variant chat.
# Transfer to a test split (extract the test split's features first)
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/probe_knowledge.py transfer --tag base --train-split $S/medmcqa_dev.jsonl --split $S/medmcqa_test.jsonl --variant plain
# Verify and MC
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/evaluate_model.py --model Qwen/Qwen3-1.7B --split $S/medmcqa_dev.jsonl --format verify --out runs/2026-12-09-knowledge-probe/base/medmcqa_dev.verify.jsonl
# Snapshots: rerun of the Nov 18 fine-tune
CUDA_VISIBLE_DEVICES=1 uv run --no-sync python code/finetune.py --train $S/medmcqa_train.jsonl --eval $S/medmcqa_dev.jsonl \
    --out checkpoints/2026-12-09-qwen3-1.7b-medmcqa-snapshots --log-dir runs/2026-12-09-finetune-snapshots \
    --save-steps 10,20,40,80,160,320,640,1000,1500 --no-fp32-copy
# Paired difference
uv run --no-sync python code/score.py --gold $S/medmcqa_dev.jsonl --pred runs/2026-12-09-knowledge-probe/finetuned/medmcqa_dev.probe-plain.jsonl \
    --base runs/2026-12-09-knowledge-probe/base/medmcqa_dev.probe-plain.jsonl --json
# Probe fitted on a small subset of medmcqa_dev
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python research/format-vs-knowledge/experiments/2026-12-09-knowledge-probe/small_split_check.py
# trajectory.json and the figures
uv run --no-sync --with matplotlib python research/format-vs-knowledge/experiments/2026-12-09-knowledge-probe/make_figures.py
```

On one A100, feature extraction for `medmcqa_dev` takes about one minute for Qwen3-1.7B (7.24 GiB of float16 features) and four minutes for Qwen3-4B (11.64 GiB); nested CV takes about 2.5 minutes for 1.7B and 8 minutes for 4B; verify takes about five minutes; the snapshot rerun takes 38 minutes. Outputs are in `runs/2026-12-09-knowledge-probe/<tag>/`, with the paired comparisons in `runs/2026-12-09-knowledge-probe/paired.*.json`.
