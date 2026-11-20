# Strong baseline

Our project asks how much of the gain from fine-tuning on medical questions is answer format and how much is medical knowledge, by grafting parts of the weight update back onto the base model. The strong baseline has two parts:

1. **Fine-tuned model.** Qwen3-1.7B, every parameter fine-tuned on the MedMCQA training split. It sets the full gain that grafts are measured against.
2. **Magnitude grafting** (Panigrahi et al., 2023). Keep the k entries of the update $\theta_{\text{ft}} - \theta_{\text{pre}}$ with the largest absolute value and add only those to the base model:

$$\theta_{\text{graft}} = \theta_{\text{pre}} + m \odot (\theta_{\text{ft}} - \theta_{\text{pre}}), \qquad m_j = \mathbb{1}\big[\,|\theta_{\text{ft},j} - \theta_{\text{pre},j}| \text{ is among the top } k\,\big]$$

Panigrahi et al. start from this mask before learning a better one; it is the baseline any learned or importance-ranked mask in our later milestones has to beat. Nothing is retrained after grafting.

## Setup

- **Model:** `Qwen/Qwen3-1.7B` with thinking mode off.
- **Prompt:** the question and lettered options in one chat turn, with the instruction "Reply with only the letter of the correct option." Training and evaluation build the prompt with the same function.
- **Fine-tuning:** one epoch over 134,580 MedMCQA training questions (2,103 steps of 64), with the loss only on the answer letter and the end-of-turn token. AdamW, learning rate 1e-5 with cosine decay and 64 warmup steps, weight decay 0, seed 5300. It took 36 minutes on one A100.
- **Grafting:** all 1.72B parameters are ranked together by the size of their fp32 update. We tried budgets of 0.001%, 0.01%, 0.1%, 1% and 10% of the parameters on the dev splits. The test budget was fixed by a rule set before any run: the smallest budget that recovers at least 90% of the MedMCQA dev multiple-choice gain. That was 10%.
- **Scoring:** both formats are described in `scoring.md`. Multiple choice takes the letter A-D with the highest log-probability. Cloze shows no options and picks the option text with the highest log-probability per character.

## Usage

The code is `finetune.py`, `evaluate_model.py`, `graft.py` and `prompts.py` in this folder, copies of `code/` in the repository; they import each other, so keep them together. Run from the repository root. Each command writes prediction files that `score.py` reads.

```bash
# 1. Fine-tune (one A100, about 36 minutes)
python code/finetune.py --train data/splits/medmcqa_train.jsonl \
    --eval data/splits/medmcqa_dev.jsonl \
    --out checkpoints/2026-11-18-qwen3-1.7b-medmcqa \
    --log-dir runs/2026-11-18-finetune

# 2. Score the base and fine-tuned models (repeat per split and format)
python code/evaluate_model.py --model Qwen/Qwen3-1.7B \
    --split data/splits/medmcqa_test.jsonl --format mc \
    --out runs/2026-11-18-base-model/medmcqa_test.mc.jsonl
python code/evaluate_model.py --model checkpoints/2026-11-18-qwen3-1.7b-medmcqa \
    --split data/splits/medmcqa_test.jsonl --format mc \
    --out runs/2026-11-18-finetuned/medmcqa_test.mc.jsonl

# 3. Graft and score: the update is computed once from the fp32 weights
#    (bf16 rounds small updates away), then each budget is scored
python code/graft.py --ft checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32 \
    --budgets 1e-5 1e-4 1e-3 1e-2 1e-1 \
    --splits data/splits/medmcqa_dev.jsonl data/splits/medqa_dev.jsonl data/splits/mmlu_nonmed_dev.jsonl \
    --formats mc cloze --out-dir runs/2026-11-18-graft-magnitude

# 4. Gain recovery of a graft
python code/score.py --gold data/splits/medmcqa_test.jsonl \
    --pred runs/2026-11-18-graft-magnitude/medmcqa_test.mc.graft-1e-1.jsonl \
    --base runs/2026-11-18-base-model/medmcqa_test.mc.jsonl \
    --ft runs/2026-11-18-finetuned/medmcqa_test.mc.jsonl
```

The last command prints:

```
n          16852
accuracy   64.22%  95% CI [63.50, 64.95]
base       46.13%  95% CI [45.38, 46.89]
pred-base  18.09 points  paired 95% CI [17.29, 18.92]
ft         66.00%  95% CI [65.27, 66.72]
recovery   0.911  paired 95% CI [0.887, 0.934]  (0 of 10000 resamples skipped: zero gain)
```

## Test results

Accuracy (%) with 95% bootstrap CIs. For the graft, "rec" is gain recovery with its paired CI.

| Test set | Format | Base | Fine-tuned | Graft, 10% of parameters |
| --- | --- | --- | --- | --- |
| MedMCQA (n=16,852) | Multiple choice | 46.1 [45.4, 46.9] | 66.0 [65.3, 66.7] | 64.2 [63.5, 64.9]; rec 0.91 [0.89, 0.93] |
| | Cloze | 32.9 [32.2, 33.6] | 33.1 [32.4, 33.8] | 33.5 [32.8, 34.2] |
| MedQA (n=1,273) | Multiple choice | 42.7 [40.0, 45.4] | 51.3 [48.5, 54.0] | 51.2 [48.5, 54.0]; rec 0.99 [0.81, 1.25] |
| | Cloze | 32.4 [29.8, 35.0] | 31.3 [28.8, 33.9] | 32.6 [30.0, 35.1] |
| Non-medical MMLU (n=11,930) | Multiple choice | 52.5 [51.6, 53.4] | 59.2 [58.4, 60.1] | 60.0 [59.1, 60.9]; rec 1.11 [1.03, 1.21] |
| | Cloze | 37.8 [37.0, 38.7] | 39.8 [38.9, 40.7] | 39.7 [38.8, 40.6]; rec 0.95 [0.74, 1.25] |

The simple baselines score 29.3 (majority class) and 25.0 (random) on MedMCQA test; see `simple-baseline.md`.

Fine-tuning raises multiple-choice accuracy on all three sets, including non-medical MMLU (+6.7 points), which it never trained on. Cloze accuracy on the medical sets does not move (+0.3 and -1.0 points, both CIs include zero), so the medical cloze recovery has no stable value and is left out of the table.

## Dev sweep: recovery by budget

Multiple-choice gain recovery on the dev splits:

| Budget (share of parameters) | MedMCQA | MedQA | Non-medical MMLU |
| --- | --- | --- | --- |
| 0.001% | 0.00 | 0.00 | 0.05 |
| 0.01% | 0.00 | 0.02 | 0.23 |
| 0.1% | 0.06 | 0.12 | 0.08 |
| 1% | 0.31 | 0.46 | 0.67 |
| 10% | 0.91 | 1.10 | 0.90 |

The dev gains on MedQA (+5.9 points) and MMLU (+3.0) are small, so their recovery CIs are wide: at 10%, [0.75, 1.90] and [0.15, 2.00]. MedMCQA, with a 19.4-point gain on 16,947 items, gives the tightest estimates.

## Comparison with the published result

Panigrahi et al. (2023) recover at least 95% of the fine-tuning gain on GLUE-style classification by grafting 0.01% of RoBERTa-base's parameters. On medical multiple choice with Qwen3-1.7B, magnitude grafting needs 10% for 91%, and 0.01% recovers essentially nothing. The setups differ in model, task and in their use of a learned mask (magnitude is their starting point, and learning the mask helps most at small budgets), so the numbers are not directly comparable. Still, the gap is three orders of magnitude.

Our MedMCQA test split is a re-split of the official training and validation data (the official test answers are not public), so our accuracies are not comparable to leaderboard numbers on the official validation set.
