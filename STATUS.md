# Status: for the user and agents

Where the project stands. What each piece of code does lives in `docs/requirements/`; each section here is overwritten, never appended.

## Now

Milestone 2's work is done and its course files are written in `deliverables/milestone-2/`: `report.tex`, `scoring.md`, `simple-baseline.md` and `strong-baseline.md`. It has not been submitted; the deadline was Nov 18, 2026, and the user is using late days.

- Fine-tuning Qwen3-1.7B (thinking off) on MedMCQA raises multiple-choice test accuracy from 46.1 to 66.0 on MedMCQA, from 42.7 to 51.3 on MedQA and from 52.5 to 59.2 on non-medical MMLU. Medical cloze accuracy does not move.
- Magnitude grafting recovers 91% of the MedMCQA gain at 10% of the parameters and 31% at 1%; see `research/minimal-weight-subset/`.
- With thinking on, the base model scores 6.7-12.8 points higher on dev than our log-prob letter score.

## Next

1. Submit Milestone 2: compile `report.tex`, copy `code/score.py` and `code/simple_baseline.py` (as `simple-baseline.py`) plus the strong-baseline code into `deliverables/milestone-2/`, and upload.
2. Milestone 3 (Dec 7, 2026): one extension, a learned or importance-ranked mask against the magnitude baseline, and draft slides.

## Waiting on the user

- How to measure knowledge now that the medical cloze gain is near zero, so medical cloze recovery has no usable value.
- Whether to stay with thinking off. Grafting needs per-item log-probability scores; fine-tuning with thinking on would need reasoning traces.
- Whether to retrain on the answer letter alone; the current target also includes `<|im_end|>`, a format change the letter score does not see.
- Push to `origin` (`yfyin-ian/cis5300-finetune-gain-dissection`); the remote is set up over SSH.

## Later

- Final report, slides and video (Dec 17, 2026).
