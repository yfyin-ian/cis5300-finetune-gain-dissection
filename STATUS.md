# Status: for the user and agents

Where the project stands. What each piece of code does lives in `docs/requirements/`; each section here is overwritten, never appended.

## Now

Milestone 2 is submitted; its files in `deliverables/milestone-2/` are frozen.

- Fine-tuning Qwen3-1.7B (thinking off) on MedMCQA raises multiple-choice test accuracy from 46.1 to 66.0 on MedMCQA, from 42.7 to 51.3 on MedQA and from 52.5 to 59.2 on non-medical MMLU. Medical cloze accuracy does not move.
- Magnitude grafting recovers 91% of the MedMCQA gain at 10% of the parameters and 31% at 1%; see `research/minimal-weight-subset/`.
- With thinking on, the base model scores 6.7-12.8 points higher on dev than our log-prob letter score.

## Next

1. Reproducing the setting of Panigrahi et al. (2023) on Qwen3-1.7B and MedMCQA is under way: SGD fine-tuning with the tied embedding / LM head and the final norm frozen, magnitude grafts over the transformer blocks, and their learned mask; see `research/minimal-weight-subset/experiments/2026-12-08-panigrahi-setting/`. It corrects the Milestone 2 comparison, where our 10% from AdamW magnitude grafting stood beside their 0.01%, a learned mask on an SGD fine-tune measured as a share of fine-tuned accuracy.
2. Milestone 3 (Dec 7, 2026): one extension and draft slides.

## Waiting on the user

- The remaining Milestone 3 candidates. SGD retraining and the learned mask are being done as the Panigrahi correction. Ranking over the transformer blocks only and ranking within each tensor (both on the AdamW checkpoint, no retraining) and retraining AdamW with an L1 penalty on the weight movement stay open; the user will instruct them in other sessions. Details of their method are in `papers/panigrahi-2023-skill-localization.md`.
- How to measure knowledge now that the medical cloze gain is near zero, so medical cloze recovery has no usable value.
- Whether to stay with thinking off. Grafting needs per-item log-probability scores; fine-tuning with thinking on would need reasoning traces.
- Whether to retrain on the answer letter alone; the current target also includes `<|im_end|>`, a format change the letter score does not see.

## Later

- Final report, slides and video (Dec 17, 2026).
