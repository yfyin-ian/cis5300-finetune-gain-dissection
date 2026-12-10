# Fine-tuning targets

Question: what does each training target make the model learn? Four fine-tunes of Qwen3-1.7B use the same MedMCQA training items, the same optimizer and the same schedule, and differ only in the target: the letter and `<|im_end|>` (the Nov 18 run), the letter alone, the gold answer's text, and the letter followed by MedMCQA's explanation.

Setup: every final model and nine snapshots per run are scored with multiple choice, cloze and the knowledge probe of the [knowledge-probe experiment](../2026-12-09-knowledge-probe/README.md). The final models are also scored on MedQA and non-medical MMLU, then once on the test splits, with an options-only control for cloze and for the probe.

Conclusion: the three letter targets teach the same thing. On MedMCQA, letters only, letter + `<|im_end|>` and letter + explanation end within about one point of each other on multiple choice and the probe, dev and test. They reach 66.0-66.5 multiple choice on MedMCQA test (+20 over base) and 53.8-54.2 on the probe (+13.2 to +13.6). Training on `<|im_end|>` or on 97 tokens of explanation per item changes neither the multiple-choice gain nor the knowledge the probe reads. The explanations add 1-2 cloze points and no probe points; on MedQA the explanation model's probe gain is smaller than the Nov 18 model's (2.5 against 4.7 on test, CIs overlapping). Training on the answer text teaches a different thing. Cloze rises 13.0 points on MedMCQA test (32.9 to 45.8), where the letter targets give 0.3-2.1. But the probe rises only 4.9 points and multiple choice 3.3. Without the question, the answer-text model gains 1.8 cloze points and nothing on the probe (−0.2), so about 11 of its 13 cloze points come from relating the question to the answer, not from a prior over answer texts. Its gain carries over to other question sets in cloze (+4.6 MedQA test, +3.8 non-medical MMLU test) but not in the probe (−0.5, +0.9). The non-medical cloze gain is larger than any letter target's (1.9-2.6), so part of the answer-text cloze gain is the cloze format itself rather than medicine. Per point of cloze gain, answer-text training raises the linearly readable knowledge less than letter training does: on the 3,384 dev items whose cloze answer it fixes, its own probe is right on 1,849 and the Nov 18 probe on 2,252.

## Setup

**Training.** All four runs use `medmcqa_train` (134,580 items), Qwen3-1.7B, AdamW, lr 1e-5, cosine schedule with 3% warmup (64 steps), weight decay 0, batch 64, one epoch (2,103 steps), seed 5300, max length 1024, gradient clip 1.0 and fp32 master weights with bf16 autocast (`code/finetune.py --objective`; `docs/requirements/fine-tuning.md`). Snapshots are saved after steps 10, 20, 40, 80, 160, 320, 640, 1,000 and 1,500.

| Target (`--objective`) | Input | Tokens with loss | Supervised tokens per item | Loss |
| --- | --- | --- | --- | --- |
| Letter + `<|im_end|>` (`completion`, the Nov 18 run) | multiple-choice chat prompt, gold letter, `<|im_end|>` | letter, `<|im_end|>` | 2 | full-vocabulary cross-entropy, mean over tokens |
| Letters only (`letters`) | the same | letter | 1 | cross-entropy over the four logits A-D, mean over items |
| Answer text (`answer-text`) | `Question: ...\nAnswer:` + gold option text; no options, no letters, no chat template | the option text | 5.1 on average (median 4, max 93) | full-vocabulary cross-entropy, mean over tokens |
| Letter + explanation (`letter-explanation`) | multiple-choice chat prompt, gold letter, `"\n"` + explanation, `<|im_end|>` | everything after the prompt | 97.0 on average (median 78) | per item 0.5 x letter + 0.5 x mean over the tokens after it; mean over items |

The Nov 18 run's snapshots come from its rerun (`checkpoints/2026-12-09-qwen3-1.7b-medmcqa-snapshots/`), which matches it loss for loss and weight for weight; they were scored in the knowledge-probe experiment and are reused here.

The answer-text example is the cloze evaluation text itself (`evaluate_model.cloze_tokens`), ending at the option's last token as the cloze score and the probe do. A teammate trained the same target independently on Colab (branch `codex/matched-cloze-training`, commit `8a9c993`, `--training-format cloze`); its examples, loss and gradient match ours, and it reaches 46.50% cloze on `medmcqa_dev` against 46.43% here. The answer-text target keeps every item, including those whose gold option only makes sense next to the other options: 3,629 training items (2.7%) have a gold option of the "All of the above / None / Both" kind, and about 1,940 more (1.4%) have one that names option letters or numbers, such as "ab" or "acd" (the pattern also catches a few real terms such as "ACE").

Explanations are MedMCQA's `exp` field, joined to our items by id at training time with whitespace collapsed. 116,976 training items (86.9%) have one; the others get the letter + `<|im_end|>` example. With its leading newline an explanation is 129.5 tokens on average (median 90, 90th percentile 272); the 13,099 longer than 256 tokens are cut there and get no `<|im_end|>`, so the model never learns to stop mid-sentence. This target contradicts the prompt, which says "Reply with only the letter of the correct option".

The letter + explanation run uses micro-batch 8 (gradient accumulation 8) instead of 16. The first attempt, at micro-batch 16, ran out of GPU memory at about step 970: rows with a cut explanation make the logit window 259 positions wide, and its memory peak had grown to 72.7 GB. The rerun keeps the same 64 examples per step and the same mean over items; its step-1 loss is 8.334 against 8.349, the difference coming from summing the same batch in a different bf16 shape. The crashed run is kept, unscored, in `checkpoints/2026-12-09-qwen3-1.7b-medmcqa-letter-explanation-out-of-memory/`.

| Run | Training time on one A100 | Peak GPU memory |
| --- | --- | --- |
| Letter + `<|im_end|>` (Nov 18) | 36 min | 55.7 GB |
| Letters only | 39 min | 55.7 GB |
| Answer text | 28 min | 51.2 GB |
| Letter + explanation (micro-batch 8) | 88 min | 51.2 GB |

**Measures.** Multiple choice reads the letter A-D with the highest log-probability after the chat prompt. Cloze picks the option whose text has the highest per-character log-probability after `Question: ...\nAnswer:`. The probe is the linear probe on the hidden state at the last token of `Question: ...\nAnswer: <option>`, fitted per model with nested 5-fold CV on a dev split; a test split is scored once by a probe fitted on the matching dev split. Each model gets its own probe. The two options-only controls replace the question with an empty string: for the probe as in the knowledge-probe experiment, and for cloze with `options_only_cloze.sh` (prompt `Question: \nAnswer:`). CIs are 95% percentile bootstraps from `code/score.py` (10,000 resamples, seed 5300), and every difference is paired. Nothing was chosen on any split: the hyperparameters are copied from the Nov 18 run, and the test splits were scored once, after the dev numbers.

## Results

### Final models, dev

**MedMCQA dev (16,947 items)**

| Model | Multiple choice | − base | Cloze | − base | Probe | − base | Cloze, options only | − base | Probe, options only | − base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 46.72 [45.96, 47.48] | | 33.49 [32.78, 34.20] | | 41.97 [41.22, 42.71] | | 28.52 [27.85, 29.21] | | 31.69 [30.99, 32.40] | |
| Letter + `<|im_end|>` (Nov 18) | 66.08 [65.35, 66.80] | 19.37 [18.48, 20.23] | 34.08 [33.37, 34.79] | 0.60 [−0.00, 1.21] | 55.07 [54.31, 55.83] | 13.09 [12.26, 13.95] | 28.71 [28.04, 29.37] | 0.18 [−0.29, 0.66] | 33.02 [32.31, 33.72] | 1.33 [0.58, 2.08] |
| Letters only | 65.91 [65.19, 66.64] | 19.20 [18.31, 20.04] | 35.39 [34.67, 36.12] | 1.91 [1.33, 2.47] | 55.11 [54.35, 55.86] | 13.14 [12.27, 14.01] | 28.98 [28.31, 29.67] | 0.46 [−0.01, 0.92] | 32.74 [32.04, 33.44] | 1.05 [0.28, 1.80] |
| Answer text | 49.86 [49.12, 50.62] | 3.15 [2.36, 3.94] | 46.43 [45.68, 47.19] | 12.95 [12.19, 13.70] | 47.54 [46.80, 48.29] | 5.57 [4.76, 6.38] | 30.84 [30.17, 31.55] | 2.32 [1.71, 2.93] | 32.05 [31.36, 32.76] | 0.37 [−0.43, 1.17] |
| Letter + explanation | 66.14 [65.42, 66.86] | 19.43 [18.55, 20.27] | 36.03 [35.31, 36.77] | 2.54 [1.94, 3.15] | 54.03 [53.27, 54.79] | 12.06 [11.23, 12.89] | 29.33 [28.65, 30.02] | 0.80 [0.31, 1.30] | 32.84 [32.14, 33.54] | 1.16 [0.44, 1.85] |

**MedQA dev (1,000 items)**

| Model | Multiple choice | − base | Cloze | − base | Probe | − base |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 42.70 [39.60, 45.70] | | 33.50 [30.60, 36.40] | | 36.70 [33.70, 39.70] | |
| Letter + `<|im_end|>` (Nov 18) | 48.60 [45.50, 51.60] | 5.90 [2.30, 9.40] | 30.20 [27.30, 33.00] | −3.30 [−6.00, −0.70] | 44.00 [40.90, 47.00] | 7.30 [3.80, 10.80] |
| Letters only | 49.20 [46.10, 52.20] | 6.50 [3.00, 10.00] | 33.70 [30.80, 36.60] | 0.20 [−2.30, 2.70] | 42.80 [39.80, 45.90] | 6.10 [2.40, 9.80] |
| Answer text | 46.30 [43.30, 49.40] | 3.60 [0.60, 6.70] | 38.20 [35.20, 41.20] | 4.70 [1.60, 7.80] | 34.40 [31.40, 37.30] | −2.30 [−5.60, 1.10] |
| Letter + explanation | 49.80 [46.70, 52.90] | 7.10 [3.70, 10.40] | 33.30 [30.40, 36.20] | −0.20 [−2.60, 2.20] | 40.10 [37.10, 43.10] | 3.40 [−0.10, 6.90] |

**MMLU non-medical dev (1,301 items)**

| Model | Multiple choice | − base | Cloze | − base | Probe | − base |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 54.73 [52.04, 57.42] | | 36.66 [34.05, 39.43] | | 50.73 [47.96, 53.50] | |
| Letter + `<|im_end|>` (Nov 18) | 57.72 [54.96, 60.42] | 3.00 [0.38, 5.46] | 39.43 [36.82, 42.12] | 2.77 [0.85, 4.69] | 52.73 [49.96, 55.50] | 2.00 [−0.54, 4.53] |
| Letters only | 56.19 [53.42, 58.88] | 1.46 [−1.15, 4.07] | 39.89 [37.28, 42.58] | 3.23 [1.23, 5.15] | 50.88 [48.19, 53.65] | 0.15 [−2.46, 2.77] |
| Answer text | 55.27 [52.50, 58.03] | 0.54 [−1.92, 2.92] | 40.20 [37.59, 42.89] | 3.54 [1.31, 5.76] | 51.81 [49.04, 54.50] | 1.08 [−1.61, 3.77] |
| Letter + explanation | 58.42 [55.73, 61.03] | 3.69 [1.00, 6.30] | 38.74 [36.13, 41.51] | 2.08 [0.15, 3.92] | 50.88 [48.12, 53.65] | 0.15 [−2.15, 2.46] |

### Final models, test

Scored once, after everything above. Each probe is fitted on the matching dev split.

**MedMCQA test (16,852 items)**

| Model | Multiple choice | − base | Cloze | − base | Probe | − base | Cloze, options only | − base | Probe, options only | − base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 46.13 [45.38, 46.89] | | 32.87 [32.17, 33.57] | | 40.60 [39.85, 41.34] | | 27.68 [27.00, 28.33] | | 30.89 [30.20, 31.59] | |
| Letter + `<|im_end|>` (Nov 18) | 66.00 [65.27, 66.72] | 19.87 [19.00, 20.75] | 33.13 [32.42, 33.83] | 0.26 [−0.36, 0.88] | 54.21 [53.48, 54.97] | 13.61 [12.78, 14.47] | 27.98 [27.31, 28.66] | 0.31 [−0.18, 0.78] | 31.56 [30.87, 32.26] | 0.66 [0.03, 1.31] |
| Letters only | 66.41 [65.68, 67.13] | 20.28 [19.42, 21.14] | 34.31 [33.61, 35.02] | 1.44 [0.87, 2.04] | 54.12 [53.38, 54.87] | 13.52 [12.63, 14.40] | 28.07 [27.40, 28.73] | 0.39 [−0.07, 0.87] | 32.39 [31.69, 33.08] | 1.50 [0.66, 2.31] |
| Answer text | 49.45 [48.69, 50.20] | 3.32 [2.53, 4.09] | 45.82 [45.07, 46.57] | 12.95 [12.18, 13.70] | 45.51 [44.76, 46.27] | 4.91 [4.06, 5.77] | 29.48 [28.81, 30.17] | 1.80 [1.20, 2.42] | 30.71 [30.02, 31.42] | −0.18 [−1.04, 0.66] |
| Letter + explanation | 66.47 [65.74, 67.19] | 20.34 [19.48, 21.19] | 35.00 [34.28, 35.72] | 2.14 [1.53, 2.72] | 53.77 [53.04, 54.52] | 13.17 [12.35, 13.99] | 28.61 [27.93, 29.28] | 0.94 [0.43, 1.44] | 31.02 [30.31, 31.73] | 0.12 [−0.58, 0.81] |

**MedQA test (1,273 items)**

| Model | Multiple choice | − base | Cloze | − base | Probe | − base |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 42.73 [39.98, 45.40] | | 32.36 [29.77, 34.96] | | 38.41 [35.74, 41.01] | |
| Letter + `<|im_end|>` (Nov 18) | 51.30 [48.55, 54.05] | 8.56 [5.50, 11.63] | 31.34 [28.83, 33.86] | −1.02 [−3.30, 1.26] | 43.13 [40.38, 45.88] | 4.71 [1.81, 7.78] |
| Letters only | 50.67 [47.99, 53.34] | 7.93 [4.95, 11.00] | 34.56 [31.89, 37.16] | 2.20 [−0.08, 4.40] | 45.01 [42.26, 47.76] | 6.60 [3.53, 9.74] |
| Answer text | 45.17 [42.42, 47.92] | 2.44 [−0.16, 5.11] | 37.00 [34.41, 39.59] | 4.63 [1.96, 7.38] | 37.94 [35.35, 40.61] | −0.47 [−3.46, 2.67] |
| Letter + explanation | 51.06 [48.31, 53.81] | 8.33 [5.34, 11.39] | 33.07 [30.48, 35.66] | 0.71 [−1.41, 2.83] | 40.93 [38.26, 43.68] | 2.51 [−0.39, 5.42] |

**MMLU non-medical test (11,930 items)**

| Model | Multiple choice | − base | Cloze | − base | Probe | − base |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 52.49 [51.60, 53.39] | | 37.82 [36.96, 38.68] | | 49.02 [48.11, 49.94] | |
| Letter + `<|im_end|>` (Nov 18) | 59.24 [58.36, 60.13] | 6.75 [5.86, 7.61] | 39.82 [38.94, 40.70] | 1.99 [1.37, 2.64] | 52.83 [51.94, 53.74] | 3.81 [3.03, 4.60] |
| Letters only | 59.17 [58.29, 60.07] | 6.68 [5.80, 7.59] | 40.39 [39.51, 41.27] | 2.56 [1.94, 3.19] | 53.15 [52.24, 54.06] | 4.13 [3.34, 4.95] |
| Answer text | 55.67 [54.78, 56.56] | 3.18 [2.36, 4.02] | 41.66 [40.80, 42.53] | 3.84 [3.08, 4.59] | 49.91 [49.01, 50.80] | 0.89 [−0.01, 1.78] |
| Letter + explanation | 59.85 [58.97, 60.75] | 7.36 [6.46, 8.26] | 39.75 [38.88, 40.63] | 1.93 [1.32, 2.55] | 51.47 [50.56, 52.37] | 2.45 [1.68, 3.23] |

Against the Nov 18 model (paired), letters only is within one point on multiple choice and the probe on MedMCQA, dev and test; it is 1.2-1.3 points above on MedMCQA cloze and 3.2-3.5 on MedQA cloze. Letter + explanation is within 0.5 on multiple choice, +1.9 on cloze and −1.0 [−1.66, −0.37] on the MedMCQA dev probe (−0.44 [−1.01, 0.13] on test); on MedQA its probe is 3.9 (dev) and 2.2 (test) points lower. Answer text is 16.2 (dev) and 16.5 (test) points below Nov 18 on multiple choice, 12.4 and 12.7 above it on cloze, and 7.5 and 8.7 below it on the probe. Every paired comparison is in `runs/2026-12-09-fine-tuning-targets/finals.json`.

### Along each run

MedMCQA dev, except the second column; step 0 is the base model and 2,103 the final model. "Mass" is the mean probability on A-D after the multiple-choice prompt; "Layers" are the probe's choices in the five folds. The Nov 18 rows are in the [knowledge-probe experiment](../2026-12-09-knowledge-probe/README.md#along-the-fine-tune); its snapshots have no cloze score, so the figure joins its first and last cloze points with a dashed line.

**Letters only**

| Step | MC | MC, MMLU non-medical dev | Mass on A-D | Cloze | Probe | Layers |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 46.72 [45.96, 47.48] | 54.73 [52.04, 57.42] | 0.837 | 33.49 [32.78, 34.20] | 41.97 [41.22, 42.71] | 18, 19, 18, 18, 19 |
| 10 | 43.76 [43.02, 44.52] | 49.19 [46.35, 51.88] | 0.103 | 33.34 [32.64, 34.05] | 41.95 [41.19, 42.70] | 18, 19, 18, 18, 19 |
| 20 | 28.46 [27.78, 29.15] | 30.75 [28.21, 33.28] | 0.000 | 33.19 [32.48, 33.89] | 42.15 [41.41, 42.90] | 17, 19, 18, 18, 19 |
| 40 | 35.62 [34.92, 36.35] | 40.89 [38.20, 43.58] | 0.000 | 33.07 [32.36, 33.79] | 42.18 [41.43, 42.93] | 17, 19, 18, 18, 19 |
| 80 | 49.72 [48.98, 50.48] | 54.57 [51.81, 57.26] | 0.146 | 33.42 [32.71, 34.14] | 43.71 [42.97, 44.46] | 17, 17, 18, 17, 19 |
| 160 | 52.07 [51.32, 52.81] | 56.26 [53.57, 58.88] | 0.011 | 33.51 [32.81, 34.22] | 44.40 [43.66, 45.15] | 18, 16, 19, 19, 19 |
| 320 | 54.88 [54.14, 55.61] | 54.88 [52.11, 57.57] | 0.004 | 34.07 [33.35, 34.78] | 47.25 [46.50, 47.98] | 18, 18, 17, 18, 18 |
| 640 | 57.56 [56.79, 58.29] | 56.96 [54.19, 59.65] | 0.006 | 34.51 [33.79, 35.22] | 49.29 [48.52, 50.03] | 18, 22, 22, 21, 18 |
| 1,000 | 61.18 [60.44, 61.92] | 56.42 [53.73, 59.11] | 0.009 | 35.26 [34.54, 35.98] | 53.35 [52.59, 54.10] | 28, 19, 21, 18, 18 |
| 1,500 | 64.73 [64.01, 65.46] | 56.19 [53.42, 58.88] | 0.008 | 35.38 [34.67, 36.09] | 54.75 [53.98, 55.50] | 17, 19, 17, 20, 18 |
| 2,103 | 65.91 [65.19, 66.64] | 56.19 [53.42, 58.88] | 0.009 | 35.39 [34.67, 36.12] | 55.11 [54.35, 55.86] | 28, 20, 20, 20, 21 |

**Answer text**

| Step | MC | MC, MMLU non-medical dev | Mass on A-D | Cloze | Probe | Layers |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 46.72 [45.96, 47.48] | 54.73 [52.04, 57.42] | 0.837 | 33.49 [32.78, 34.20] | 41.97 [41.22, 42.71] | 18, 19, 18, 18, 19 |
| 10 | 46.75 [46.00, 47.51] | 54.80 [52.11, 57.49] | 0.837 | 33.71 [33.00, 34.42] | 42.03 [41.29, 42.77] | 18, 19, 18, 18, 19 |
| 20 | 47.15 [46.40, 47.90] | 55.50 [52.81, 58.19] | 0.861 | 33.55 [32.83, 34.25] | 42.69 [41.94, 43.44] | 17, 19, 18, 18, 19 |
| 40 | 48.16 [47.40, 48.91] | 55.27 [52.50, 57.88] | 0.970 | 35.02 [34.30, 35.76] | 42.19 [41.44, 42.92] | 18, 17, 16, 18, 16 |
| 80 | 48.23 [47.49, 48.98] | 55.50 [52.81, 58.19] | 0.991 | 36.91 [36.17, 37.63] | 44.76 [44.00, 45.49] | 19, 17, 19, 18, 18 |
| 160 | 47.84 [47.09, 48.59] | 55.80 [53.11, 58.49] | 0.993 | 37.59 [36.86, 38.33] | 45.51 [44.76, 46.24] | 18, 18, 19, 18, 17 |
| 320 | 46.31 [45.56, 47.06] | 54.27 [51.50, 56.96] | 0.993 | 38.77 [38.03, 39.52] | 45.98 [45.22, 46.73] | 16, 17, 17, 20, 17 |
| 640 | 47.62 [46.89, 48.39] | 54.04 [51.27, 56.73] | 0.995 | 41.84 [41.10, 42.59] | 46.07 [45.31, 46.82] | 20, 20, 17, 20, 17 |
| 1,000 | 48.52 [47.77, 49.26] | 54.19 [51.50, 56.88] | 0.991 | 43.77 [43.01, 44.51] | 46.50 [45.75, 47.25] | 17, 17, 17, 20, 17 |
| 1,500 | 49.33 [48.59, 50.08] | 54.27 [51.50, 57.03] | 0.995 | 46.21 [45.45, 46.96] | 47.58 [46.83, 48.33] | 20, 20, 18, 18, 17 |
| 2,103 | 49.86 [49.12, 50.62] | 55.27 [52.50, 58.03] | 0.994 | 46.43 [45.68, 47.19] | 47.54 [46.80, 48.29] | 20, 20, 18, 18, 17 |

**Letter + explanation**

| Step | MC | MC, MMLU non-medical dev | Mass on A-D | Cloze | Probe | Layers |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 46.72 [45.96, 47.48] | 54.73 [52.04, 57.42] | 0.837 | 33.49 [32.78, 34.20] | 41.97 [41.22, 42.71] | 18, 19, 18, 18, 19 |
| 10 | 47.13 [46.37, 47.88] | 54.65 [51.96, 57.34] | 0.986 | 33.37 [32.67, 34.08] | 42.44 [41.71, 43.21] | 17, 16, 18, 18, 18 |
| 20 | 42.50 [41.76, 43.25] | 50.35 [47.58, 53.19] | 0.997 | 33.07 [32.37, 33.78] | 42.28 [41.54, 43.03] | 18, 19, 18, 18, 19 |
| 40 | 49.40 [48.65, 50.15] | 56.42 [53.65, 59.11] | 0.996 | 32.78 [32.06, 33.48] | 42.45 [41.73, 43.19] | 18, 16, 18, 18, 19 |
| 80 | 51.60 [50.85, 52.36] | 56.73 [54.04, 59.42] | 0.999 | 34.17 [33.46, 34.90] | 44.33 [43.59, 45.06] | 16, 16, 19, 19, 19 |
| 160 | 53.51 [52.76, 54.28] | 56.26 [53.57, 58.95] | 0.999 | 34.51 [33.81, 35.22] | 45.15 [44.43, 45.90] | 17, 17, 18, 19, 17 |
| 320 | 55.70 [54.96, 56.43] | 56.57 [53.88, 59.26] | 0.999 | 34.12 [33.41, 34.83] | 47.63 [46.88, 48.39] | 18, 18, 19, 18, 20 |
| 640 | 57.77 [57.01, 58.53] | 56.65 [53.88, 59.42] | 1.000 | 35.45 [34.74, 36.18] | 49.78 [49.02, 50.54] | 17, 18, 18, 20, 19 |
| 1,000 | 61.89 [61.14, 62.63] | 56.73 [53.96, 59.42] | 1.000 | 36.16 [35.43, 36.89] | 52.35 [51.58, 53.11] | 17, 18, 20, 19, 19 |
| 1,500 | 64.96 [64.22, 65.68] | 57.11 [54.34, 59.80] | 1.000 | 36.02 [35.29, 36.76] | 53.58 [52.84, 54.33] | 18, 18, 18, 20, 17 |
| 2,103 | 66.14 [65.42, 66.86] | 58.42 [55.73, 61.03] | 1.000 | 36.03 [35.31, 36.77] | 54.03 [53.27, 54.79] | 20, 18, 20, 21, 18 |

![MC, cloze, probe and mass on A-D along the four fine-tunes](trajectory.png)

The three letter targets have the same probe curve: 42 for the first 40 steps, then a rise together with multiple choice to 54-55. The answer-text probe leaves them after step 160 and levels off near 46-47.5, while its cloze climbs steadily to 46.4. Answer text raises the mass on A-D from 0.84 to 0.99 without ever training a letter.

### What the training logs show

Letters only trains nothing outside A-D. The log tracks two losses it does not train. The full-vocabulary loss on the gold letter goes from 4.80 at step 1 to 14.2 at step 20, then settles at 6.2-6.7 (dev 6.34 at the end), while the four-way loss falls to 0.76 (dev 0.87). The `<|im_end|>` loss after the letter falls from 45.3 to 10.9 by step 160 and stays there. The letters keep the highest logits but carry almost no probability: on 100 dev items, the letters-only model's top token after the prompt is a letter with probability 0.011 on average, and the entropy of its next-token distribution is 11.57 nats, close to a uniform distribution's 11.93 (base 0.20, Nov 18 0.77). Greedy decoding still starts with a letter (200 of 200 items), then rambles, e.g. "B. B\n\nC. C\n\nB and C are correct.". The multiple-choice score reads only the argmax among A-D, so it does not see this. Its dip to 28.5 at step 20 comes at the step where the full-vocabulary letter loss peaks (14.2).

Letter + explanation learns the stop token through the explanations: the `<|im_end|>` loss falls from 15.6 to 1.04 and the explanation loss from 4.09 to 2.07 per token (dev 2.02). Its letter loss and letter accuracy follow the Nov 18 run's (0.758 and 0.700 against 0.761 and 0.691 on the last logged steps).

Answer text's token loss falls from 3.64 to 1.90 (dev 1.98).

### Where the answer-text cloze gain comes from

MedMCQA dev, cloze accuracy by the kind of gold option:

| Items | Count | Base | Nov 18 | Letters only | Answer text |
| --- | --- | --- | --- | --- | --- |
| No "of the above"-type option | 15,414 | 33.6 | 34.0 | 35.1 | 46.5 |
| Gold is "All / None / Both (of the above)" | 476 | 49.4 | 58.0 | 59.5 | 57.8 |
| Such an option is present but not gold | 827 | 25.0 | 24.3 | 27.3 | 38.5 |
| Gold names option letters ("ab", "acd") | 230 | 22.6 | 23.9 | 33.0 | 47.4 |

The gain is on ordinary items, not on answers that only make sense next to the option list. The options-only cloze, which sees the option texts but not the question, gains 2.3 points (dev) and 1.8 (test), so about 11 of the 13 cloze points need the question. The options-only probe gains 0.4 and −0.2, so none of the answer-text model's 5.6 probe points come from the answer texts alone.

Cloze and probe disagree on how much the answer-text model knows: 46.4 against 47.5, where the letter-trained models have 34-36 cloze and 54-55 probe. On the 3,384 dev items whose cloze answer goes from wrong to right with answer-text training, the answer-text probe is right on 1,849, the base probe on 1,555 and the Nov 18 probe on 2,252. So the answer-text model makes the gold answer likelier as a continuation on items where the Nov 18 model's hidden state already separates it better. Per layer, the answer-text probe peaks at 47.5 at layer 18 and falls to 44.3 at the last layer, against 55.7 and 54.2 for letters only.

## Reproducing

```bash
S=data/splits
COMMON="--train $S/medmcqa_train.jsonl --eval $S/medmcqa_dev.jsonl --save-steps 10,20,40,80,160,320,640,1000,1500"
# The three fine-tunes (the other settings are finetune.py's defaults)
CUDA_VISIBLE_DEVICES=1 uv run --no-sync python code/finetune.py $COMMON --objective letters \
    --out checkpoints/2026-12-09-qwen3-1.7b-medmcqa-letters-only --log-dir runs/2026-12-09-finetune-letters-only
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/finetune.py $COMMON --objective answer-text \
    --out checkpoints/2026-12-09-qwen3-1.7b-medmcqa-answer-text --log-dir runs/2026-12-09-finetune-answer-text
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/finetune.py $COMMON \
    --objective letter-explanation --micro-batch 8 \
    --out checkpoints/2026-12-09-qwen3-1.7b-medmcqa-letter-explanation --log-dir runs/2026-12-09-finetune-letter-explanation
# Scoring: every snapshot, then the final model (dev, then test), the paired comparisons, then delete the features
CUDA_VISIBLE_DEVICES=1 bash runs/2026-12-09-fine-tuning-targets/score.sh all letters-only
# Options-only cloze for the base model, Nov 18 and the three final models
CUDA_VISIBLE_DEVICES=1 bash research/format-vs-knowledge/experiments/2026-12-09-fine-tuning-targets/options_only_cloze.sh
# Tables, finals.json, trajectory.json and the figure
uv run --no-sync --with matplotlib python research/format-vs-knowledge/experiments/2026-12-09-fine-tuning-targets/make_figures.py
```

`score.sh` waits for each model's "saved" line in its `train.log`, so it can start while the fine-tune runs. Outputs are in `runs/2026-12-09-fine-tuning-targets/<run>/<step-NNNN|final>/`, and the paired comparisons are also in `paired.*.json` next to each final model's predictions. With three scoring streams sharing one A100 and four CPU cores, one model's along-the-run measures took about 10 minutes and a final model's dev and test scoring about 40 minutes; all scoring took 3 hours 10 minutes.
