# Status: for the user and agents

Where the project stands. What each piece of code does lives in `docs/requirements/`; each section here is overwritten, never appended.

## Now

Milestone 1 is submitted. The data splits are final: MedMCQA is split 80/10/10 by question stem; MedQA and non-medical MMLU serve only as evaluation sets. The model is Qwen3-1.7B with thinking mode on (changed from Qwen2.5-1.5B on Nov 10, 2026); no model has been evaluated or fine-tuned yet.

## Next

Milestone 2, due Nov 18, 2026, in this order:

1. Scoring script with gain recovery and paired-bootstrap 95% CIs, plus `scoring.md`.
2. Evaluate the untouched Qwen3-1.7B on the dev sets in both formats. Nothing is fine-tuned before these numbers exist.
3. Simple baseline (majority class and random), plus `simple-baseline.md`.
4. Strong baseline: fine-tune Qwen3-1.7B on `medmcqa_train`, then magnitude-based grafting (Panigrahi et al., 2023), plus `strong-baseline.md`.

## Blocked

Nothing.

## Waiting on the user

- Push to `origin` (`yfyin-ian/cis5300-finetune-gain-dissection`); the remote is set up over SSH.

## Later

- Milestone 3 (Dec 7, 2026): one extension and draft slides.
- Final report, slides and video (Dec 17, 2026).
