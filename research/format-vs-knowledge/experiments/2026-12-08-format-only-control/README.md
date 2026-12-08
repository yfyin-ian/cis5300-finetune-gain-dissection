# Format-only control fine-tune

Question: how much of the MedMCQA fine-tune's gain on medical multiple choice comes from learning the answer format alone? We fine-tune the same model with the same settings on non-medical multiple-choice questions. That model learns the format but no medical facts, so its gain on the medical sets is the format part. The MedMCQA model's gain minus it is the medical-specific part. A second question is whether the two weight updates point the same way and change the same entries.

This is an exploratory Milestone 3 candidate, one of several (see `docs/decisions.md` and `STATUS.md`); it has not been chosen as the extension. It approaches the question the Milestone 2 knowledge score could not answer: cloze recovery has no usable value because fine-tuning barely moved medical cloze accuracy (`research/minimal-weight-subset/experiments/2026-11-18-magnitude-grafting/`).

## Setup

**Training data.** `data/splits/aux_mc_train.jsonl`, built by `code/prepare_data.py` from MMLU's `auxiliary_train` split (`cais/mmlu`, config `all`): 99,842 four-option questions, mostly RACE reading passages plus short ARC/OBQA-style science questions. In order, the script drops 1,315 exact duplicates and 6 items with conflicting labels, 9 items whose question stem appears in any of the seven evaluation or MedMCQA splits, and 195 items whose training example is longer than 1,024 tokens. 98,317 items remain. Answers are 22.2/25.8/26.9/25.1% A/B/C/D, against 29.3/26.1/23.1/21.5% in `medmcqa_train`. Examples are 389 tokens long on average (median 413, 99th percentile 797, maximum 1,024), against 82 for MedMCQA. The set is not filtered for medical content: 9,511 items (9.7%) contain disease, patient, symptom, diagnosis, drug, medicine, clinical, infection, cancer, surgery or therapy as a whole word, almost all in reading passages. Details are in `data/data.md`.

**Training.** `code/finetune.py` with its default AdamW path, every setting copied from the Nov 18 MedMCQA run (`runs/2026-11-18-finetune/run_config.json`), not tuned:

| Setting | Nov 18 MedMCQA run | Format-only run |
| --- | --- | --- |
| Base model | Qwen3-1.7B, thinking off | same |
| Prompt and loss | multiple-choice prompt; loss on the letter and the end-of-turn token | same |
| Optimizer | AdamW (`adamw_torch`), lr 1e-5, cosine, 64 warmup steps, weight decay 0, gradient clipping at 1.0 | same |
| Batch | 64 sequences | same |
| Micro-batch | 16 | 4 (16 accumulation steps) |
| Steps | 2,103 (one epoch) | 2,103 (`--max-steps`; 1.37 epochs) |
| Sequences seen | 134,580 | 134,592 |
| Tokens seen | 11.0M | about 52.4M |
| Max length, seed | 1,024 (nothing truncated), 5300 | same |
| Precision | fp32 master weights, bf16 autocast | same |

The step count, the batch and the learning-rate schedule match, and so does the number of supervised tokens (two per sequence). The format-only run reads 4.7 times as many prompt tokens, because its questions are longer. At 1,537 steps per epoch, the Trainer reshuffles and runs 566 steps into a second epoch; the last step of the first epoch has 13 sequences. The smaller micro-batch keeps peak GPU memory under 50 GB on the longest batches and does not change the loss, which is the mean over the 64-sequence batch either way. The fine-tune also scores letter accuracy on the first 1,000 `medmcqa_dev` items at step 0 and every 500 steps, a learning curve to set beside the Nov 18 run's.

**Evaluation.** `code/evaluate_model.py` scores the format-only model on all three dev and all three test splits in both formats, dev first. The hyperparameters are copied, not chosen, so scoring the test splits does not select anything. `code/score.py` then compares, for every split and format:

- format-only against the base model: the format-only gain, with a paired 95% CI;
- format-only as the system, the base model as `--base` and the MedMCQA model as `--ft`: the share of the MedMCQA gain that format-only training gives, (acc_format − acc_base) / (acc_MedMCQA − acc_base);
- the MedMCQA model against format-only: the medical-specific gain, acc_MedMCQA − acc_format, with a paired 95% CI.

**Update comparison.** `code/compare_updates.py` takes the base model and the two fp32 checkpoints and reports, without retraining:

- the cosine similarity and the relative L2 norms of the two updates, overall, per module type and per layer;
- for budgets 1e-5 to 1e-1, the Jaccard overlap of the two magnitude top-k entry sets, ranked as in `code/graft.py`, next to the overlap two random sets of the same sizes would have;
- cross-grafts at budgets 1e-2 and 1e-1: the MedMCQA update grafted only at the format-only update's top-k entries, the reverse, and the format-only update at its own mask, scored on the three dev splits in both formats. Recovery is measured against the gain of the update being grafted. The MedMCQA update at its own mask is in `runs/2026-11-18-graft-magnitude/`.

## Running it

```bash
bash runs/2026-12-08-format-only-control/run_all.sh 0
```

The script runs on GPU 0 only, one step after another: fine-tune, scoring, comparisons, update comparison. GPU 0 is shared with the SGD run of the Panigrahi-setting reproduction (27 GB), so each step is sized to stay under 50 GB. Estimates, from the Nov 18 run (63.5 sequences per second, 18.7M padded tokens in 35 minutes) and the token lengths above:

| Step | Peak GPU memory | Time on an unshared A100 |
| --- | --- | --- |
| Fine-tune | about 44 GB: 27.5 GB of fp32 weights, gradients and AdamW states, plus about 4 MB per padded token at 4 x 1,024 tokens | about 2.5 hours (71.6M padded tokens) |
| Scoring, 6 splits x 2 formats | under 15 GB | about 10 minutes |
| Update comparison | about 35 GB | about 20 minutes (6 grafts x 3 dev splits x 2 formats) |

Sharing the GPU with the SGD run will make each step slower.

Outputs:

- `checkpoints/2026-12-08-format-only-aux/`: the bf16 model; fp32 master weights in `fp32/`.
- `runs/2026-12-08-finetune-format-only/`: `train.log`, `run_config.json`, `trainer_state.json`.
- `runs/2026-12-08-format-only-control/`: predictions (`<split>.<format>.jsonl`), the three comparisons (`<split>.<format>.vs-base.score.json`, `.share-of-medmcqa-gain.score.json`, `.medmcqa-vs-format-only.score.json`), and `update-comparison/` with `update-comparison.json`, the cross-graft predictions, their breakdowns and scores.

## Reading the results

The aux set is not a pure format signal. The RACE items train reading comprehension on long passages, and about a tenth of the items mention medical words, so part of the control's medical gain could come from general question answering or from that text; the control also reads more tokens per step. These would make the control's share of the MedMCQA gain larger than the pure format part. Its answer distribution and question style differ from MedMCQA's, which could make the share smaller. The comparison measures what training on non-medical multiple-choice questions gives, and the answer format is one part of that.

## Results

Not run yet. The fine-tune waits until GPU 0 has room next to the SGD run.
