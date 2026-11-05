# Status: for the user and agents

Where the project stands. What each piece of code does lives in `docs/requirements/`; each section here is overwritten, never appended.

## Now

Milestone 1 (due Nov 4, 2026) is written: the report is in `deliverables/milestone-1/`, and the splits are described in `data/data.md`. MedMCQA is split 80/10/10 by question stem; MedQA and non-medical MMLU serve only as evaluation sets.

## Next

Milestone 2, due Nov 18, 2026:

- Scoring script with gain recovery and paired-bootstrap 95% CIs, plus `scoring.md`.
- Simple baseline (majority class and random), plus `simple-baseline.md`.
- Strong baseline: fine-tune Qwen2.5-1.5B on `medmcqa_train`, then magnitude-based grafting (Panigrahi et al., 2023), plus `strong-baseline.md`.

## Blocked

Nothing.

## Waiting on the user

- Submit Milestone 1: compile the report PDF, upload it with `data/data.md` and the data archive, and schedule the mentor meeting.
- Create the GitHub repo `yfyin-ian/cis5300-finetune-gain-dissection` (empty, no README) so this repo can be pushed.

## Later

- Milestone 3 (Dec 7, 2026): one extension and draft slides.
- Final report, slides and video (Dec 17, 2026).
