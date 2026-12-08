# The setting of Panigrahi et al. (2023) on Qwen3-1.7B and MedMCQA

Question: when Qwen3-1.7B is fine-tuned and grafted the way Panigrahi et al. (2023) do it (SGD with the embedding, LM head and final norm frozen, then a mask learned on the task loss from the top magnitude entries), how small a graft keeps most of the MedMCQA multiple-choice accuracy, by their metric and by ours?

Conclusion: in their setting no sparse graft keeps 95% of fine-tuned accuracy on MedMCQA. The SGD fine-tune reaches 62.9 on `medmcqa_dev` multiple choice (base 46.7). Magnitude grafts of 0.001% to 1% of the block parameters score 44.8-46.4, at or below the base model; their accuracy ratio is 0.71-0.74, where the untouched base model already has 0.74. Grafting 10% gives 53.5 (ratio 0.85, gain recovery 0.42), against 0.91 recovery at 10% for the Nov 18 AdamW fine-tune. The learned mask depends on the task loss. With our fine-tuning loss (letter and `<|im_end|>`) it does worse than its starting point: from the top-1e-5 start it grows to 47,125 entries (0.0033% of the blocks) and scores 39.5 (ratio 0.63, recovery -0.45); the starts at 1e-4 and 1e-3 end at 38.5 and 41.2. With their loss, cross-entropy over the four letter logits at the answer position, the starts at 1e-4 and 1e-3 end at 145,001 and 1,412,260 entries and both score 49.1-49.2 (ratio 0.78, recovery 0.15-0.16), 3.7-4.4 points above the magnitude grafts of the same size and 2.4 above the base model; the start at 1e-5 collapses to 28.9. So their loss gives the best sparse grafts of this run, but they keep 78% of fine-tuned accuracy and a sixth of the gain, not 95%. On test, under the rule fixed beforehand for the first loss, the learned graft scores 39.5 and the magnitude graft at 1e-4 scores 44.5, against 62.4 fine-tuned and 46.1 base; the letters-loss masks were scored on dev only.

Each loss is first lowered by something other than the letter choice. Most of our fine-tuning loss is the `<|im_end|>` token after the letter, which the base model gives a log-probability near -45; that mask lowers the loss from 22.3 to about 0.64 by making the model put almost all probability on A-D and then stop (probability on A-D 0.999, against 0.84 for the base model), while the choice among the letters gets worse and drifts toward A. The letters loss starts at 3.3-5.2 because the base model is overconfident among the letters: its top letter gets 0.94 of the A-D probability on average while it is right 46.7% of the time. The letters-loss masks first flatten that distribution (top letter 0.50 at the end) and end with a loss of 1.10, just under the 1.39 of a uniform guess. From top-1e-5 the mask finds a cheaper way to flatten it: it moves probability off the letters altogether (0.4% left on A-D), the four letters tie in bf16, and ties go to A, which it predicts 90% of the time.

## Setup

**Fine-tuning.** `code/finetune.py --optimizer sgd --trainable blocks`: plain SGD (no momentum, constant learning rate, no warmup), weight decay 1e-4 on every trainable tensor except the norm weights (Qwen3 has no biases), batch 8, seed 5300. The tied input embedding / LM head matrix and the final norm are frozen, so the 1,409,408,000 parameters of the 28 transformer blocks train. Their step rule, 16·n·k steps capped at 16·n·512 for 4096-shot, gives 16 × 4 × 512 = 32,768 steps, about 1.95 epochs of `medmcqa_train`. Data, prompt, target (the letter and `<|im_end|>`), fp32 master weights with bf16 autocast and the gradient clip at 1.0 are those of the Nov 18 AdamW run. The learning rate comes from their grid {1e-2, 5e-3, 1e-3}, chosen by letter accuracy on the first 1,000 `medmcqa_dev` items at the end of training; because the best of the three was more than 3 points under the AdamW run's 65.9, 2e-2 and 5e-2 were added. Nothing else was tuned. Run logs are in `runs/2026-12-08-finetune-sgd-frozen-embedding/lr-<lr>/`.

**Magnitude grafts.** `code/graft.py --eligible blocks`: the top-s fraction of the eligible (block) entries by |θ_ft − θ_pre|, exactly k = round(s × 1,409,408,000) entries, at s = 1e-5, 1e-4, 5e-4, 1e-3, 1e-2, 1e-1. The embedding / LM head and the final norm stay at base values, which equal the fine-tuned values since they were frozen.

**Learned masks.** `code/learn_graft_mask.py`, following their `src/graft_trainer.py`: γ_base is the block entries strictly above the k-th largest |Δ|, k = int(s × 1,409,408,000); S starts Uniform[0, 1); γ = γ_base + (1 − 2γ_base)·σ(S − 10). Each of 100 steps grafts the soft mask into the fp32 model, averages the gradient of our fine-tuning loss over 1,024 random training examples (micro-batches of 8, bf16 autocast) and takes a gradient step on S with learning rate 1e7. After each step the rounded mask is grafted in bf16 and scored by letter accuracy on a fresh draw of 1,024 training items and on the first 1,000 `medmcqa_dev` items; the mask with the best sum is kept. Starts: s = 1e-5 (their headline), 1e-4 and 1e-3. Seed 5300. Each start was run with two task losses: our fine-tuning loss, mean cross-entropy over the whole vocabulary on the letter and `<|im_end|>` (`--task-loss completion`, the first runs), and their GPT-2 loss, cross-entropy over the four A-D logits at the answer position with nothing on `<|im_end|>` (`--task-loss letters`). Everything else is identical.

**Scoring.** Base, fine-tuned and grafted models are scored in bf16 on the three dev splits in both formats with `code/evaluate_model.py` functions; `runs/2026-12-08-panigrahi-setting/summarize.py` runs `code/score.py` against the Nov 18 base-model predictions and the SGD model's predictions. Two metrics, both with 95% paired-bootstrap CIs (10,000 resamples, seed 5300): their accuracy ratio acc_graft / acc_ft, and our gain recovery (acc_graft − acc_base) / (acc_ft − acc_base), their Equation 5.

**Test rule, fixed before any test split was scored** (`runs/2026-12-08-panigrahi-setting/selection.json`): test is scored for the SGD fine-tuned model, the learned graft from γ_base = top-1e-5, and the magnitude graft at the budget nearest that learned graft's final size. Nothing else touches test.

## Fine-tuning: learning rate

Letter accuracy on the first 1,000 `medmcqa_dev` items after 32,768 steps (the AdamW run reached 65.9 on the same items):

| lr | 1e-3 | 5e-3 | 1e-2 | 2e-2 | 5e-2 |
| --- | --- | --- | --- | --- | --- |
| Accuracy | 57.1 | 59.8 | 61.8 | **62.7** | 61.0 |

The best of their grid, 61.8, was 4.1 points under 65.9, so 2e-2 and 5e-2 were added as the rule fixed before the sweep required; 2e-2 was selected. At batch 8 the gradient norm stays at 20-60 after the first steps, so the clip at 1.0 is active on every step and each update has norm lr. The selected model is `checkpoints/2026-12-08-qwen3-1.7b-medmcqa-sgd-frozen-embedding/`; the other four are kept in bf16 only in `checkpoints/2026-12-08-sgd-lr-sweep/`. The update is spread out: at budget 1.0 only 1,182,500 block entries (0.08%) round back to the base value in bf16, against 37.9% of all entries for the AdamW fine-tune.

The blocks-only graft at budget 1.0 reproduces the SGD checkpoint: on `mmlu_nonmed_dev` multiple choice its predictions and scores match on all 1,301 items.

## Dev results

The learned rows in these two tables use our fine-tuning loss; the letters-loss masks are in the next section. Accuracy in percent; "ratio" is acc_graft / acc_ft, their headline metric; "rec" is gain recovery (acc_graft - acc_base) / (acc_ft - acc_base), their Equation 5. Both with 95% paired-bootstrap CIs. Shares are of the 1,409,408,000 block parameters and of all 1,720,574,976. The base model scores 46.7, 42.7 and 54.7 in multiple choice and 33.5, 33.5 and 36.7 in cloze.

Multiple choice:

| System | Entries | Share of blocks | Share of all | medmcqa_dev | medqa_dev | mmlu_nonmed_dev |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned (SGD) |  |  |  | 62.9 | 47.3 | 54.2 |
| Magnitude 1e-5 | 14,094 | 1.00e-05 | 8.19e-06 | 45.1; ratio 0.72 [0.71, 0.73]; rec -0.10 [-0.14, -0.06] | 40.0; ratio 0.85 [0.78, 0.92]; rec -0.59 [-3.23, 0.02] | 51.3; ratio 0.95 [0.89, 1.00]; rec 6.43 [-23.00, 23.50] |
| Magnitude 1e-4 | 140,941 | 1.00e-04 | 8.19e-05 | 45.4; ratio 0.72 [0.71, 0.73]; rec -0.08 [-0.13, -0.04] | 41.6; ratio 0.88 [0.81, 0.95]; rec -0.24 [-2.05, 0.36] | 51.7; ratio 0.95 [0.90, 1.01]; rec 5.71 [-20.00, 21.00] |
| Magnitude 5e-4 | 704,704 | 5.00e-04 | 4.10e-04 | 44.9; ratio 0.71 [0.70, 0.73]; rec -0.11 [-0.16, -0.06] | 41.4; ratio 0.88 [0.81, 0.95]; rec -0.28 [-2.40, 0.33] | 51.3; ratio 0.95 [0.90, 1.00]; rec 6.43 [-22.85, 24.00] |
| Magnitude 1e-3 | 1,409,408 | 1.00e-03 | 8.19e-04 | 44.8; ratio 0.71 [0.70, 0.72]; rec -0.12 [-0.17, -0.07] | 41.9; ratio 0.89 [0.82, 0.96]; rec -0.17 [-2.05, 0.44] | 50.5; ratio 0.93 [0.88, 0.98]; rec 7.86 [-28.00, 28.50] |
| Magnitude 1e-2 | 14,094,080 | 1.00e-02 | 8.19e-03 | 46.4; ratio 0.74 [0.73, 0.75]; rec -0.02 [-0.07, 0.03] | 44.4; ratio 0.94 [0.87, 1.01]; rec 0.37 [-0.50, 1.27] | 50.8; ratio 0.94 [0.89, 0.99]; rec 7.29 [-25.00, 26.50] |
| Magnitude 1e-1 | 140,940,800 | 1.00e-01 | 8.19e-02 | 53.5; ratio 0.85 [0.84, 0.86]; rec 0.42 [0.38, 0.46] | 46.5; ratio 0.98 [0.92, 1.05]; rec 0.83 [0.18, 2.08] | 54.9; ratio 1.01 [0.97, 1.06]; rec -0.29 [-6.00, 6.67] |
| Learned from top-1e-5, completion loss | 47,125 | 3.34e-05 | 2.74e-05 | 39.5; ratio 0.63 [0.62, 0.64]; rec -0.45 [-0.52, -0.38] | 36.3; ratio 0.77 [0.70, 0.84]; rec -1.39 [-6.67, -0.40] | 44.0; ratio 0.81 [0.76, 0.87]; rec 19.86 [-71.50, 73.00] |
| Learned from top-1e-4, completion loss | 183,391 | 1.30e-04 | 1.07e-04 | 38.5; ratio 0.61 [0.60, 0.62]; rec -0.51 [-0.59, -0.44] | 35.4; ratio 0.75 [0.68, 0.82]; rec -1.59 [-7.30, -0.52] | 42.2; ratio 0.78 [0.73, 0.83]; rec 23.29 [-83.28, 82.50] |
| Learned from top-1e-3, completion loss | 1,434,178 | 1.02e-03 | 8.34e-04 | 41.2; ratio 0.66 [0.64, 0.67]; rec -0.34 [-0.41, -0.28] | 37.4; ratio 0.79 [0.72, 0.86]; rec -1.15 [-5.79, -0.24] | 45.7; ratio 0.84 [0.79, 0.90]; rec 16.71 [-59.28, 61.50] |

On `mmlu_nonmed_dev` the SGD model scores 0.5 points under the base model, so its recovery there has no meaning (181 of 10,000 resamples had a zero gain and were left out).

Cloze:

| System | Entries | Share of blocks | Share of all | medmcqa_dev | medqa_dev | mmlu_nonmed_dev |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned (SGD) |  |  |  | 31.6 | 30.0 | 38.4 |
| Magnitude 1e-5 | 14,094 | 1.00e-05 | 8.19e-06 | 32.8; ratio 1.04 [1.02, 1.06]; rec 0.36 [0.10, 0.62] | 33.2; ratio 1.11 [1.01, 1.21]; rec 0.09 [-1.33, 0.85] | 36.3; ratio 0.94 [0.89, 1.00]; rec -0.22 [-4.67, 3.60] |
| Magnitude 1e-4 | 140,941 | 1.00e-04 | 8.19e-05 | 32.8; ratio 1.04 [1.02, 1.06]; rec 0.36 [0.05, 0.64] | 33.1; ratio 1.10 [1.01, 1.20]; rec 0.11 [-1.68, 0.84] | 36.3; ratio 0.94 [0.89, 1.00]; rec -0.22 [-5.76, 4.21] |
| Magnitude 5e-4 | 704,704 | 5.00e-04 | 4.10e-04 | 32.4; ratio 1.02 [1.01, 1.04]; rec 0.58 [0.29, 0.88] | 31.7; ratio 1.06 [0.97, 1.15]; rec 0.51 [-0.62, 1.53] | 36.8; ratio 0.96 [0.91, 1.01]; rec 0.09 [-4.00, 3.25] |
| Magnitude 1e-3 | 1,409,408 | 1.00e-03 | 8.19e-04 | 32.3; ratio 1.02 [1.00, 1.04]; rec 0.64 [0.36, 0.95] | 32.0; ratio 1.07 [0.98, 1.16]; rec 0.43 [-0.83, 1.29] | 36.1; ratio 0.94 [0.89, 0.99]; rec -0.30 [-7.25, 5.17] |
| Magnitude 1e-2 | 14,094,080 | 1.00e-02 | 8.19e-03 | 32.0; ratio 1.01 [0.99, 1.03]; rec 0.78 [0.51, 1.12] | 30.9; ratio 1.03 [0.95, 1.11]; rec 0.74 [-0.08, 1.92] | 35.8; ratio 0.93 [0.88, 0.98]; rec -0.48 [-8.67, 6.71] |
| Magnitude 1e-1 | 140,940,800 | 1.00e-01 | 8.19e-02 | 32.5; ratio 1.03 [1.01, 1.04]; rec 0.54 [0.23, 0.78] | 30.6; ratio 1.02 [0.95, 1.10]; rec 0.83 [-0.04, 1.92] | 36.6; ratio 0.95 [0.91, 1.00]; rec -0.04 [-5.50, 4.50] |
| Learned from top-1e-5, completion loss | 47,125 | 3.34e-05 | 2.74e-05 | 28.2; ratio 0.89 [0.87, 0.91]; rec 2.88 [2.19, 4.32] | 27.6; ratio 0.92 [0.84, 1.01]; rec 1.69 [0.85, 6.00] | 30.2; ratio 0.79 [0.73, 0.85]; rec -3.65 [-33.67, 23.20] |
| Learned from top-1e-4, completion loss | 183,391 | 1.30e-04 | 1.07e-04 | 28.3; ratio 0.89 [0.88, 0.91]; rec 2.79 [2.14, 4.24] | 25.4; ratio 0.85 [0.77, 0.94]; rec 2.31 [1.28, 8.95] | 30.6; ratio 0.80 [0.74, 0.86]; rec -3.43 [-31.00, 21.58] |
| Learned from top-1e-3, completion loss | 1,434,178 | 1.02e-03 | 8.34e-04 | 28.9; ratio 0.91 [0.90, 0.93]; rec 2.45 [1.89, 3.63] | 27.4; ratio 0.91 [0.83, 1.00]; rec 1.74 [0.92, 6.00] | 31.6; ratio 0.82 [0.77, 0.88]; rec -2.87 [-28.00, 19.85] |

The SGD fine-tune lowers medical cloze accuracy (MedMCQA 31.6 against 33.5, MedQA 30.0 against 33.5), so cloze recovery on the medical sets is a ratio of two negative gains and not a usable score.

## Dev results: learned masks with the letters loss

The same three starts with `--task-loss letters`, beside the completion-loss masks of the tables above. Same metrics and CIs. For reference, the magnitude grafts of about the same size score 45.4 (1e-4) and 44.8 (1e-3) on `medmcqa_dev` multiple choice.

Multiple choice:

| System | Entries | Share of blocks | Share of all | medmcqa_dev | medqa_dev | mmlu_nonmed_dev |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned (SGD) |  |  |  | 62.9 | 47.3 | 54.2 |
| Learned from top-1e-5, completion loss | 47,125 | 3.34e-05 | 2.74e-05 | 39.5; ratio 0.63 [0.62, 0.64]; rec -0.45 [-0.52, -0.38] | 36.3; ratio 0.77 [0.70, 0.84]; rec -1.39 [-6.67, -0.40] | 44.0; ratio 0.81 [0.76, 0.87]; rec 19.86 [-71.50, 73.00] |
| Learned from top-1e-4, completion loss | 183,391 | 1.30e-04 | 1.07e-04 | 38.5; ratio 0.61 [0.60, 0.62]; rec -0.51 [-0.59, -0.44] | 35.4; ratio 0.75 [0.68, 0.82]; rec -1.59 [-7.30, -0.52] | 42.2; ratio 0.78 [0.73, 0.83]; rec 23.29 [-83.28, 82.50] |
| Learned from top-1e-3, completion loss | 1,434,178 | 1.02e-03 | 8.34e-04 | 41.2; ratio 0.66 [0.64, 0.67]; rec -0.34 [-0.41, -0.28] | 37.4; ratio 0.79 [0.72, 0.86]; rec -1.15 [-5.79, -0.24] | 45.7; ratio 0.84 [0.79, 0.90]; rec 16.71 [-59.28, 61.50] |
| Learned from top-1e-5, letters loss | 18,110 | 1.28e-05 | 1.05e-05 | 28.9; ratio 0.46 [0.45, 0.47]; rec -1.10 [-1.21, -1.01] | 23.6; ratio 0.50 [0.44, 0.57]; rec -4.15 [-16.64, -2.01] | 26.7; ratio 0.49 [0.45, 0.54]; rec 52.00 [-184.00, 185.50] |
| Learned from top-1e-4, letters loss | 145,001 | 1.03e-04 | 8.43e-05 | 49.1; ratio 0.78 [0.77, 0.79]; rec 0.15 [0.11, 0.19] | 44.1; ratio 0.93 [0.86, 1.01]; rec 0.30 [-0.75, 1.13] | 54.6; ratio 1.01 [0.96, 1.06]; rec 0.29 [-6.00, 6.75] |
| Learned from top-1e-3, letters loss | 1,412,260 | 1.00e-03 | 8.21e-04 | 49.2; ratio 0.78 [0.77, 0.80]; rec 0.16 [0.11, 0.20] | 42.3; ratio 0.89 [0.83, 0.97]; rec -0.09 [-1.67, 0.53] | 54.3; ratio 1.00 [0.95, 1.05]; rec 0.86 [-6.00, 7.23] |

Cloze:

| System | Entries | Share of blocks | Share of all | medmcqa_dev | medqa_dev | mmlu_nonmed_dev |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned (SGD) |  |  |  | 31.6 | 30.0 | 38.4 |
| Learned from top-1e-5, completion loss | 47,125 | 3.34e-05 | 2.74e-05 | 28.2; ratio 0.89 [0.87, 0.91]; rec 2.88 [2.19, 4.32] | 27.6; ratio 0.92 [0.84, 1.01]; rec 1.69 [0.85, 6.00] | 30.2; ratio 0.79 [0.73, 0.85]; rec -3.65 [-33.67, 23.20] |
| Learned from top-1e-4, completion loss | 183,391 | 1.30e-04 | 1.07e-04 | 28.3; ratio 0.89 [0.88, 0.91]; rec 2.79 [2.14, 4.24] | 25.4; ratio 0.85 [0.77, 0.94]; rec 2.31 [1.28, 8.95] | 30.6; ratio 0.80 [0.74, 0.86]; rec -3.43 [-31.00, 21.58] |
| Learned from top-1e-3, completion loss | 1,434,178 | 1.02e-03 | 8.34e-04 | 28.9; ratio 0.91 [0.90, 0.93]; rec 2.45 [1.89, 3.63] | 27.4; ratio 0.91 [0.83, 1.00]; rec 1.74 [0.92, 6.00] | 31.6; ratio 0.82 [0.77, 0.88]; rec -2.87 [-28.00, 19.85] |
| Learned from top-1e-5, letters loss | 18,110 | 1.28e-05 | 1.05e-05 | 30.1; ratio 0.95 [0.93, 0.97]; rec 1.80 [1.37, 2.67] | 27.9; ratio 0.93 [0.85, 1.02]; rec 1.60 [0.83, 5.56] | 31.2; ratio 0.81 [0.76, 0.87]; rec -3.09 [-29.33, 21.00] |
| Learned from top-1e-4, letters loss | 145,001 | 1.03e-04 | 8.43e-05 | 31.9; ratio 1.01 [0.99, 1.03]; rec 0.88 [0.61, 1.28] | 30.3; ratio 1.01 [0.92, 1.10]; rec 0.91 [0.22, 2.92] | 36.2; ratio 0.94 [0.90, 0.99]; rec -0.26 [-6.00, 5.00] |
| Learned from top-1e-3, letters loss | 1,412,260 | 1.00e-03 | 8.21e-04 | 31.4; ratio 0.99 [0.97, 1.01]; rec 1.14 [0.86, 1.63] | 29.7; ratio 0.99 [0.91, 1.08]; rec 1.09 [0.37, 3.31] | 35.2; ratio 0.92 [0.87, 0.97]; rec -0.83 [-10.81, 8.33] |

The letters-loss masks from top-1e-4 and top-1e-3 are the only sparse grafts in this run that score above the base model on `medmcqa_dev` multiple choice (49.1 and 49.2 against 46.7); on `medqa_dev` and `mmlu_nonmed_dev` they stay within 1.5 points of the base model. On `medmcqa_dev` all three spread their predictions over the letters less evenly than the fine-tuned model (A 35-36% from top-1e-4 and top-1e-3, against 24% fine-tuned); the top-1e-5 mask predicts A on 90% of items.

## The learned masks step by step

lr 1e7 neither leaves the mask unchanged nor flips most of it. The first two steps add the most entries; after step 10 the mask grows by a few hundred entries per step. Accuracies are letter accuracy of the rounded mask on that step's draw of 1,024 training items and on the first 1,000 `medmcqa_dev` items.

| Start | γ_base | Step 0 (γ_base) train / dev | Step 1: added / dropped, train / dev | Step 10 size | Step 100 size | Kept step | Kept size (added / dropped) | Kept train / dev | Best dev at any step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top-1e-5 | 14,093 | 46.6 / 46.7 | 9,482 / 58, 33.7 / 37.2 | 41,656 | 48,375 | 82 | 47,125 (33,232 / 200) | 44.2 / 41.9 | 42.6 |
| top-1e-4 | 140,939 | 47.6 / 47.3 | 4,283 / 182, 27.7 / 29.7 | 176,335 | 186,238 | 65 | 183,391 (43,356 / 904) | 42.6 / 37.7 | 39.3 |
| top-1e-3 | 1,409,404 | 46.9 / 46.9 | 1,968 / 405, 28.2 / 30.2 | 1,428,118 | 1,434,920 | 90 | 1,434,178 (26,432 / 1,658) | 45.4 / 42.2 | 43.5 |

With the completion loss, on dev every step's rounded mask scores below γ_base alone, which the reference procedure never considers as a candidate. The loss falls from 22.3, 5.4 and 3.4 at step 1 to 0.62-0.64 at step 100. The kept top-1e-5 mask leans to early layers (layers 0-11 hold 66% of its entries) and to v_proj (22%), gate_proj (17%) and down_proj (15%); the norm weights hold 0.9%. Per-step logs are `learn-top-<s>.steps.jsonl` in `runs/2026-12-08-panigrahi-setting/learned-mask/`.

With the letters loss the masks change less: each run adds 3,300-4,700 entries over 100 steps, against 26,000-43,000 with the completion loss, and γ_base differs from the magnitude graft only by the ties at the threshold.

| Start | γ_base | Step 0 (γ_base) train / dev | Step 1: added / dropped, train / dev | Step 10 size | Step 100 size | Kept step | Kept size (added / dropped) | Kept train / dev | Best dev at any step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top-1e-5 | 14,093 | 46.6 / 46.7 | 1,161 / 33, 27.4 / 28.8 | 17,336 | 18,471 | 71 | 18,110 (4,068 / 51) | 32.4 / 30.0 | 30.8 (step 87) |
| top-1e-4 | 140,939 | 47.6 / 47.3 | 675 / 131, 30.5 / 33.4 | 142,732 | 145,386 | 87 | 145,001 (4,256 / 194) | 53.4 / 48.8 | 48.9 (step 89) |
| top-1e-3 | 1,409,404 | 46.9 / 46.9 | 359 / 282, 35.9 / 39.3 | 1,410,334 | 1,412,595 | 87 | 1,412,260 (3,319 / 463) | 52.5 / 50.0 | 50.6 (step 91) |

The first step hurts every start: the update on S is large enough (the largest score reaches 400-640 after one step, against under 1 at the start) that the entries it flips overshoot. From top-1e-4 and top-1e-3 dev accuracy then climbs back past γ_base by step 12-24 and stays at 47-51 on the first 1,000 dev items from step 25: 49 of the 100 rounded masks from top-1e-4 and 86 of those from top-1e-3 score above γ_base on them. From top-1e-5 no step reaches γ_base; the loss falls from 3.26 to 1.41 by step 5 and to 1.37 at step 100 while dev accuracy stays at 25-31. The loss falls from 5.23 (top-1e-4) and 3.71 (top-1e-3) at step 1 to 1.10 at step 100. Layers 0-11 hold 37-49% of these masks, against 66% for the completion-loss mask from top-1e-5; from top-1e-4 and top-1e-3, q_proj and gate_proj hold 63-65% of the kept mask. Per-step logs are `learn-letters-loss-top-<s>.steps.jsonl`; each line also carries `gamma_base_dev_acc`.

## Test results

Selected by the rule in `runs/2026-12-08-panigrahi-setting/selection.json`, written before any test split was scored: the learned graft from top-1e-5 has 47,125 entries, 3.34e-5 of the blocks, which on the log scale of the budget grid is nearest 1e-4 (a linear reading would have picked 1e-5). The base model scores 46.1, 42.7 and 52.5 in multiple choice and 32.9, 32.4 and 37.8 in cloze.

Multiple choice:

| System | Entries | Share of blocks | Share of all | medmcqa_test | medqa_test | mmlu_nonmed_test |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned (SGD) |  |  |  | 62.4 | 47.4 | 56.1 |
| Magnitude 1e-4 | 140,941 | 1.00e-04 | 8.19e-05 | 44.5; ratio 0.71 [0.70, 0.73]; rec -0.10 [-0.15, -0.05] | 40.7; ratio 0.86 [0.80, 0.92]; rec -0.44 [-2.16, 0.10] | 52.0; ratio 0.93 [0.91, 0.94]; rec -0.13 [-0.41, 0.07] |
| Learned from top-1e-5 | 47,125 | 3.34e-05 | 2.74e-05 | 39.5; ratio 0.63 [0.62, 0.65]; rec -0.41 [-0.48, -0.34] | 36.0; ratio 0.76 [0.70, 0.82]; rec -1.46 [-5.11, -0.54] | 43.3; ratio 0.77 [0.75, 0.79]; rec -2.54 [-3.70, -1.86] |

Cloze:

| System | Entries | Share of blocks | Share of all | medmcqa_test | medqa_test | mmlu_nonmed_test |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuned (SGD) |  |  |  | 31.5 | 30.6 | 38.5 |
| Magnitude 1e-4 | 140,941 | 1.00e-04 | 8.19e-05 | 31.8; ratio 1.01 [0.99, 1.03]; rec 0.83 [0.45, 1.48] | 32.6; ratio 1.07 [0.99, 1.16]; rec -0.13 [-5.23, 4.70] | 37.5; ratio 0.97 [0.95, 0.99]; rec -0.46 [-5.52, 2.62] |
| Learned from top-1e-5 | 47,125 | 3.34e-05 | 2.74e-05 | 28.2; ratio 0.90 [0.87, 0.92]; rec 3.48 [2.42, 6.63] | 28.3; ratio 0.93 [0.85, 1.01]; rec 2.26 [-10.92, 15.00] | 31.4; ratio 0.81 [0.80, 0.83]; rec -8.84 [-60.92, 29.61] |

## What differs from the paper

- Model and task: Qwen3-1.7B, a decoder with 1.72B parameters, answering 4-option medical questions by the letter, against RoBERTa-base (and GPT-2 small in their appendix) on 2- to 6-class classification.
- Data and length: 134,580 training items and 32,768 steps of 8 (about 1.95 epochs) by their step rule; they train k-shot sets to 100% training accuracy. Our fine-tune reaches 62.9 on dev, under the AdamW run's 66.1, and we keep the last checkpoint where their trainers keep the best dev checkpoint.
- Loss: the fine-tune uses cross-entropy over the whole vocabulary on the letter and `<|im_end|>`, the target of our existing fine-tune. Their GPT-2 loss is cross-entropy over the label words only, at the answer position, so it carries no format term. The mask was learned with both: our loss in the first runs, theirs (over the four letter logits) in the letters-loss runs.
- Precision: fp32 weights with bf16 autocast in training and in the mask's gradient; every model is scored in bf16.
- Optimization details: the gradient is clipped at 1.0 (as in their RoBERTa trainer; their GPT-2 loop does not clip), weight decay skips the norm weights, and the learning-rate grid was extended to 2e-2 and 5e-2 by the rule above.
- Mask selection: the training accuracy for the kept mask comes from a fresh draw of 1,024 items, as in their code; the dev half uses the first 1,000 `medmcqa_dev` items, not a full dev set.

## Runs and timings

On one A100 80GB unless noted.

- SGD fine-tunes, `runs/2026-12-08-finetune-sgd-frozen-embedding/lr-<lr>/` and `selection.json`: 7,686 s for lr 5e-3 alone on a GPU shared with another lane's process; about 10,900 s for each of the others, run two at a time on one GPU.
- `runs/2026-12-08-panigrahi-setting/`: `finetuned-sgd/` (SGD model, dev 5 minutes, test 10 minutes), `graft-magnitude/` (six budgets, dev, 15.6 minutes), `learned-mask/` (three runs of 100 steps with the completion loss: 44, 47 and 39 minutes including scoring, 21-26 s per step alone on the GPU; three with the letters loss: 39.7, 40.1 and 40.5 minutes, about 22 s per step, top-1e-5 and top-1e-4 at the same time on the two GPUs; peak 46 GB), `graft-magnitude-test/` and `learned-mask-test/` (5 minutes each), `sanity-1.0/`, `summary-dev.txt`, `summary-test.txt`, and the scripts that ran them (`*.sh`, `summarize.py`, `table.py`).
- Masks are saved as per-tensor indices in `learned-mask/learn-top-<s>.mask.pt` and `learned-mask/learn-letters-loss-top-<s>.mask.pt`; with breakdowns in `learn-*.breakdown.json` and `graft-<budget>.breakdown.json`. `learn_mask_letters.sh GPU FRACTION...` ran the letters-loss masks; `table.py dev mc learned` prints the letters-loss tables.
