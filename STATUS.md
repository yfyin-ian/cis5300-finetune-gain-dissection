# Status: for the user and agents

Where the project stands. What each piece of code does lives in `docs/requirements/`; each section here is overwritten, never appended.

## Now

Milestone 2 is submitted; its files in `deliverables/milestone-2/` are frozen.

- Fine-tuning Qwen3-1.7B (thinking off) on MedMCQA raises multiple-choice test accuracy from 46.1 to 66.0 on MedMCQA, from 42.7 to 51.3 on MedQA and from 52.5 to 59.2 on non-medical MMLU. Medical cloze accuracy does not move.
- Magnitude grafting recovers 91% of the MedMCQA gain at 10% of the parameters and 31% at 1%; see `research/minimal-weight-subset/`.
- With thinking on, the base model scores 6.7-12.8 points higher on dev than our log-prob letter score.

## Next

1. Milestone 3 (Dec 7, 2026): one extension, a learned or importance-ranked mask against the magnitude baseline, and draft slides. Its report corrects the Milestone 2 comparison with Panigrahi et al. (2023): their 0.01% comes from a learned mask on an SGD fine-tune with a frozen embedding and LM head, and it is a share of fine-tuned accuracy, so it does not compare with our 10%; see `research/minimal-weight-subset/experiments/2026-11-18-magnitude-grafting/`.

## Waiting on the user

- Which Milestone 3 run comes first. Candidates, cheapest first: rank over the transformer blocks only, leaving the tied embedding / LM head at base values; rank within each tensor instead of over the whole model; learn the mask from the magnitude start, as Panigrahi et al. (2023) do; retrain with SGD or with an L1 penalty on the weight movement. The first two need no retraining. Details of their method are in `papers/panigrahi-2023-skill-localization.md`.
- How to measure knowledge now that the medical cloze gain is near zero, so medical cloze recovery has no usable value.
- Whether to stay with thinking off. Grafting needs per-item log-probability scores; fine-tuning with thinking on would need reasoning traces.
- Whether to retrain on the answer letter alone; the current target also includes `<|im_end|>`, a format change the letter score does not see.

## Later

- Final report, slides and video (Dec 17, 2026).
