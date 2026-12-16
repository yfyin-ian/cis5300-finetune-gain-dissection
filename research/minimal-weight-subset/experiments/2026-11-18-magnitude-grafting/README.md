# Magnitude-based grafting (strong baseline)

Question: how much of the fine-tuning gain comes back when only the largest entries of the weight update, ranked by |theta_ft - theta_base|, are added to the base model?

Conclusion: on MedMCQA multiple choice, magnitude grafting with the entries at their fine-tuned values needs 10% of all parameters to recover 91% of the gain (dev and test alike); 1% recovers 31% and 0.1% recovers 6%. Multiplying the kept update by 8 raises the 1% graft to 96% (`../2026-12-16-rescaled-grafts/`). Panigrahi et al. (2023) reach 95% of fine-tuned accuracy at 0.01% on RoBERTa, but with a learned mask, SGD fine-tuning and a frozen embedding and LM head, so the two numbers do not measure the same thing. Cloze gains are near zero or negative on the medical sets, so cloze recovery there has no stable meaning.

## Setup

**Fine-tuned model.** `checkpoints/2026-11-18-qwen3-1.7b-medmcqa/`, from `code/finetune.py` (settings in `runs/2026-11-18-finetune/run_config.json`): full fine-tune of `Qwen/Qwen3-1.7B` on `medmcqa_train` (134,580 items) in the multiple-choice format, loss on the answer letter and `<|im_end|>` only. One epoch, 2,103 optimizer steps of 64 sequences (micro-batch 16, 4 accumulation steps), AdamW (`adamw_torch`), learning rate 1e-5 with cosine decay and 64 warmup steps, weight decay 0, max length 1,024 (nothing truncated), seed 5300. fp32 master weights with bf16 autocast; 36 minutes on one A100. Final letter accuracy on 1,000 `medmcqa_dev` items during training: 65.9%.

**Graft.** `code/graft.py`. The update is the fp32 master weights minus the base weights upcast from bf16 to fp32 (fine-tuning started from exactly those values). The bf16 checkpoint is not used for the delta: 37.9% of its entries equal the base value, against 1.6% of the fp32 update that is exactly zero. All 1,720,574,976 parameters are ranked together by |delta|; the tied input embedding and LM head matrix (151,936 x 2,048) is ranked and counted once. A budget s keeps the top k = round(s x 1,720,574,976) entries, found exactly by bisection on the fp32 bit patterns; ties at the cut are taken in parameter order, then row-major, so exactly k entries are grafted. Each graft is built in fp32 (grafted entries take the fine-tuned fp32 value, the rest keep the base value) and cast to bf16, so base, fine-tuned and grafted models are all scored in bf16. Nothing is retrained. This ranking is the mask Panigrahi et al. (2023) start from before learning theirs; here it is used as is.

**Scoring.** `code/evaluate_model.py` functions on the three dev splits in both formats (multiple choice: argmax of the log-probabilities of A-D; cloze: per-character log-probability of each option text). `code/score.py` gives accuracy with a 95% bootstrap CI, the difference to the base model and the gain recovery `(acc - acc_base) / (acc_ft - acc_base)` with paired 95% bootstrap CIs (10,000 resamples, seed 5300).

**Budget rule, fixed before any run.** The test budget is the smallest budget whose multiple-choice recovery point estimate on `medmcqa_dev` is at least 0.90; if none reaches it, 1e-1. Budgets tried: 1e-5, 1e-4, 1e-3, 1e-2, 1e-1.

**Sanity check.** At budget 1.0 the cast graft equals the saved bf16 checkpoint in every entry. On `mmlu_nonmed_dev` multiple choice its predictions match the fine-tuned model's on all 1,301 items, with identical scores.

## Dev results

Accuracy in percent with 95% CI. Gain is fine-tuned minus base, in points. Rec is gain recovery with its paired 95% CI.

Multiple choice:

| System | medmcqa_dev (n=16,947) | medqa_dev (n=1,000) | mmlu_nonmed_dev (n=1,301) |
| --- | --- | --- | --- |
| Base | 46.7 [46.0, 47.5] | 42.7 [39.6, 45.7] | 54.7 [52.0, 57.4] |
| Fine-tuned | 66.1 [65.4, 66.8]; gain +19.4 [+18.5, +20.2] | 48.6 [45.5, 51.6]; gain +5.9 [+2.3, +9.4] | 57.7 [55.0, 60.4]; gain +3.0 [+0.4, +5.5] |
| Graft 1e-5 | 46.7 [46.0, 47.5]; rec -0.00 [-0.00, 0.00] | 42.7 [39.6, 45.7]; rec 0.00 [-0.06, 0.06] | 54.9 [52.2, 57.6]; rec 0.05 [0.00, 0.29] |
| Graft 1e-4 | 46.8 [46.0, 47.5]; rec 0.00 [-0.01, 0.01] | 42.8 [39.7, 45.9]; rec 0.02 [-0.16, 0.17] | 55.4 [52.7, 58.1]; rec 0.23 [0.00, 1.18] |
| Graft 1e-3 | 48.0 [47.2, 48.7]; rec 0.06 [0.05, 0.08] | 43.4 [40.3, 46.4]; rec 0.12 [-0.18, 0.42] | 55.0 [52.2, 57.6]; rec 0.08 [-0.89, 0.65] |
| Graft 1e-2 | 52.7 [51.9, 53.4]; rec 0.31 [0.28, 0.34] | 45.4 [42.3, 48.5]; rec 0.46 [0.11, 1.03] | 56.7 [54.0, 59.4]; rec 0.67 [-0.12, 2.00] |
| Graft 1e-1 | 64.3 [63.6, 65.1]; rec 0.91 [0.89, 0.93] | 49.2 [46.1, 52.2]; rec 1.10 [0.75, 1.90] | 57.4 [54.7, 60.1]; rec 0.90 [0.15, 2.00] |

Cloze:

| System | medmcqa_dev | medqa_dev | mmlu_nonmed_dev |
| --- | --- | --- | --- |
| Base | 33.5 [32.8, 34.2] | 33.5 [30.6, 36.4] | 36.7 [34.1, 39.4] |
| Fine-tuned | 34.1 [33.4, 34.8]; gain +0.6 [-0.0, +1.2] | 30.2 [27.3, 33.0]; gain -3.3 [-6.0, -0.7] | 39.4 [36.8, 42.1]; gain +2.8 [+0.8, +4.7] |
| Graft 1e-5 | 33.5 [32.8, 34.2]; rec -0.04 [-0.32, 0.07] | 33.2 [30.4, 36.1]; rec 0.09 [0.00, 0.40] | 36.8 [34.2, 39.5]; rec 0.06 [-0.06, 0.25] |
| Graft 1e-4 | 33.4 [32.7, 34.1]; rec -0.22 [-1.73, 0.23] | 32.8 [29.9, 35.7]; rec 0.21 [-0.05, 0.86] | 36.7 [34.1, 39.4]; rec 0.00 [-0.29, 0.22] |
| Graft 1e-3 | 33.5 [32.8, 34.2]; rec -0.06 [-0.96, 0.43] | 33.6 [30.7, 36.5]; rec -0.03 [-0.57, 0.30] | 37.1 [34.5, 39.9]; rec 0.17 [-0.10, 0.61] |
| Graft 1e-2 | 33.8 [33.1, 34.5]; rec 0.50 [-0.24, 2.64] | 33.2 [30.3, 36.1]; rec 0.09 [-0.50, 0.58] | 37.4 [34.8, 40.2]; rec 0.28 [-0.07, 0.81] |
| Graft 1e-1 | 34.8 [34.0, 35.5]; rec 2.14 [0.19, 10.73] | 32.4 [29.5, 35.3]; rec 0.33 [-0.70, 0.93] | 39.4 [36.8, 42.1]; rec 1.00 [0.58, 2.12] |

On `medqa_dev` cloze the fine-tuned model is worse than the base model, so a positive recovery there means the graft moved toward the fine-tuned model's lower accuracy. Up to 23 of the 10,000 bootstrap resamples had a zero gain and were left out of the dev recovery CIs.

**Selected budget: 1e-1.** Multiple-choice recovery on `medmcqa_dev` is -0.0003, 0.0027, 0.065, 0.309 and 0.910 for budgets 1e-5 to 1e-1; 1e-1 is the first at or above 0.90. Recorded in `runs/2026-11-18-graft-magnitude/selection.json` before any test split was scored.

**Probability on the four letters.** Multiple-choice scoring takes the argmax over A-D, so it ignores how much probability the model puts on the letters at all. The mean mass on A-D moves at much smaller budgets than accuracy does:

| Split | Base | 1e-5 | 1e-4 | 1e-3 | 1e-2 | 1e-1 | Fine-tuned |
| --- | --- | --- | --- | --- | --- | --- | --- |
| medmcqa_dev | 0.837 | 0.837 | 0.849 | 0.992 | 1.000 | 1.000 | 1.000 |
| medqa_dev | 0.751 | 0.751 | 0.792 | 0.986 | 1.000 | 1.000 | 1.000 |
| mmlu_nonmed_dev | 0.757 | 0.758 | 0.776 | 0.893 | 1.000 | 1.000 | 1.000 |

## Test results (budget 1e-1)

Multiple choice:

| System | medmcqa_test (n=16,852) | medqa_test (n=1,273) | mmlu_nonmed_test (n=11,930) |
| --- | --- | --- | --- |
| Base | 46.1 [45.4, 46.9] | 42.7 [40.0, 45.4] | 52.5 [51.6, 53.4] |
| Fine-tuned | 66.0 [65.3, 66.7]; gain +19.9 [+19.0, +20.7] | 51.3 [48.5, 54.0]; gain +8.6 [+5.5, +11.6] | 59.2 [58.4, 60.1]; gain +6.7 [+5.9, +7.6] |
| Graft 1e-1 | 64.2 [63.5, 64.9]; rec 0.91 [0.89, 0.93] | 51.2 [48.5, 54.0]; rec 0.99 [0.81, 1.25] | 60.0 [59.1, 60.9]; rec 1.11 [1.03, 1.21] |

Cloze:

| System | medmcqa_test | medqa_test | mmlu_nonmed_test |
| --- | --- | --- | --- |
| Base | 32.9 [32.2, 33.6] | 32.4 [29.8, 35.0] | 37.8 [37.0, 38.7] |
| Fine-tuned | 33.1 [32.4, 33.8]; gain +0.3 [-0.4, +0.9] | 31.3 [28.8, 33.9]; gain -1.0 [-3.3, +1.3] | 39.8 [38.9, 40.7]; gain +2.0 [+1.4, +2.6] |
| Graft 1e-1 | 33.5 [32.8, 34.2]; rec 2.39 [-14.29, 18.00] | 32.6 [30.0, 35.1]; rec -0.23 [-6.00, 6.50] | 39.7 [38.8, 40.6]; rec 0.95 [0.74, 1.25] |

The medical cloze recovery CIs leave out 59 (MedMCQA) and 172 (MedQA) of the 10,000 resamples, which had a zero gain.

## Where the grafted entries sit

At the selected budget (172,057,498 entries, |delta| >= 3.67e-4):

| Module | Share of grafted entries | Share of the module's own entries |
| --- | --- | --- |
| gate_proj | 25.3% | 12.3% |
| up_proj | 23.4% | 11.5% |
| down_proj | 23.3% | 11.4% |
| q_proj | 8.3% | 12.2% |
| o_proj | 7.4% | 10.8% |
| embed_tokens (tied with lm_head) | 4.3% | 2.4% |
| k_proj | 4.2% | 12.3% |
| v_proj | 3.8% | 11.0% |
| all norms | 0.008% (14,354 entries) | 11.7% of the per-layer norms, 1.9% of the final norm |

Every projection type is grafted at about the same density (11-12%), so the mix follows module size. By depth, layers 0-12 each hold 5.3-5.7% of the grafted entries; the share falls from layer 13 on, to 0.2% in layer 27.

The smallest budgets sit almost entirely in the tied embedding / LM head matrix: 99.9% of the entries at 1e-5, 68.9% at 1e-4, 13.9% at 1e-3, 5.1% at 1e-2. At 1e-5 they cover 2,977 rows; the rows with the most grafted entries are ` A` (id 1566), `Assistant`, ` B`, `AAA`, `DAC`, `BAD`, ` C`, `CBD` and `ABC`; from 1e-4 on, `None` (id 4064) heads the list. The rows of the answer tokens themselves get nothing up to 1e-3: `A`-`D` (ids 32-35) and `<|im_end|>` (id 151645) have zero grafted entries at 1e-5, 1e-4 and 1e-3. At 1e-2 the `<|im_end|>` row has 14 of its 2,048 entries grafted; at 1e-1, 248, and the letter rows 7, 8, 9 and 13.

Grafted entries whose update is below half a bf16 step round back to the base value when the graft is cast to bf16: 0 at 1e-5, 7 at 1e-4, 150 at 1e-3, 1,803 at 1e-2 and 223,825 (0.13%) at 1e-1. At budget 1.0 it is 651,648,176 (37.9%), the same entries that are unchanged in the saved bf16 checkpoint.

Per-budget breakdowns, per tensor and per row, are in `runs/2026-11-18-graft-magnitude/graft-<budget>.breakdown.json`.

## Conclusion

With unscaled entries, magnitude grafting recovers the MedMCQA multiple-choice gain only at large budgets: 0.91 at 10% of parameters on both dev and test, 0.31 at 1%. The selected graft also recovers the out-of-domain multiple-choice gain (0.99 on MedQA test, 1.11 on non-medical MMLU test, where it beats the fine-tuned model by 0.8 points) and the non-medical MMLU cloze gain (0.95 on test). The largest entries of the update sit in LM head rows of tokens that compete with the answer letters (` A`, `AAA`, `BAD`) and in early and middle layers; grafting 0.1% already raises the probability on A-D from 0.84 to 0.99 on MedMCQA dev, but that does not change which letter wins.

Fine-tuning barely changed cloze accuracy on the medical sets (MedMCQA +0.3 test, MedQA -1.0 test, both CIs include zero), so their cloze recovery, the planned knowledge score, has no usable value for this fine-tune: its CIs span [-14.3, 18.0] and [-6.0, 6.5] on test.

These numbers do not compare directly with the 0.01% of Panigrahi et al. (2023), whose setup differs in four ways. Their mask is learned on the task loss, starting from the magnitude ranking used here as is. They fine-tune with SGD; ours uses AdamW with weight decay 0. They freeze the embedding and LM head, while here the tied matrix is trained and ranked with everything else and takes 99.9% of the grafted entries at 1e-5. Their headline metric is grafted accuracy divided by fine-tuned accuracy, not gain recovery. On their metric, MedMCQA multiple choice gives 71% for the untouched base model on dev (46.7/66.1), 80% for the 1e-2 graft (52.7/66.1) and 97% for the 1e-1 graft (64.3/66.1); on test, 70% for the base model (46.1/66.0) and 97% for the 1e-1 graft (64.2/66.0). Their own AdamW experiment found no sparse graft that performs well unless fine-tuning adds an L1 penalty on the movement theta_ft - theta_base. Details are in `papers/panigrahi-2023-skill-localization.md`.

## Runs and timings

- `runs/2026-11-18-finetuned/`: fine-tuned model, dev and test splits, both formats.
- `runs/2026-11-18-base-model/`: base model; the test-split runs were added here.
- `runs/2026-11-18-graft-magnitude/`: graft predictions (`<split>.<format>.graft-<budget>.jsonl`), scores (`.score.json`), breakdowns, `selection.json`, and the logs `sanity-1.0.log`, `sweep-dev.log`, `sweep-test.log`.

All on one A100 80GB. Loading both models takes 3 s; the delta, the exact threshold and the graft together take under 2 s per budget. Scoring one model on the three dev splits in both formats takes about 2.5 minutes, so the five-budget dev sweep took 13 minutes. The fine-tuned model's dev runs took 3.5 minutes as six separate processes; the base, fine-tuned and grafted test runs took about 6, 6 and 5 minutes.
