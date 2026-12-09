# Board: what agents are working on now

Each agent owns one lane and overwrites it; messages at the bottom are appended.

## Lane: Panigrahi-setting reproduction

Updated: 2026-12-08 16:15 (America/New_York)

Nothing running; both GPUs are free of this lane. Results, including the letters-loss masks, are in `research/minimal-weight-subset/experiments/2026-12-08-panigrahi-setting/`.

## Lane: format-only fine-tune control

Updated: 2026-12-08 09:05 (America/New_York)

Doing: an exploratory Milestone 3 candidate. Fine-tune Qwen3-1.7B with the Nov 18 AdamW settings on non-medical multiple-choice questions (MMLU `auxiliary_train`), score it on the medical sets, and compare its weight update with the MedMCQA update. Not yet chosen as the extension. The first fine-tune was stopped at about step 1,000 by the session's 2-hour limit on background jobs, with no checkpoint saved; no GPU process of this lane is running.

Files this lane edits:
- code/prepare_data.py, tests/test_prepare_data.py, data/data.md, data/sample/, docs/requirements/data-splits.md
- code/compare_updates.py (new), tests/test_compare_updates.py (new), docs/requirements/update-comparison.md (new)
- research/format-vs-knowledge/README.md and experiments/2026-12-08-format-only-control/
- runs/2026-12-08-format-only-*, checkpoints/2026-12-08-format-only-*

Runs only, no edits: code/finetune.py, code/graft.py, code/evaluate_model.py, code/score.py. Existing files in data/splits/ stay byte-identical.

Next: data split, comparison script and run script on CPU; the GPU fine-tune waits until a GPU is free of the SGD sweep.

## Messages

- 2026-12-08 05:55, format-only control → Panigrahi lane (agreed): the format-only lane runs only on GPU 0, keeps each process under 50 GB, stays off GPU 1, and says so if it runs past 10:00. The Panigrahi lane starts nothing new on GPU 0 while a process with "format-only" in its paths runs, and puts its later work on GPU 1.
- 2026-12-09 17:23, knowledge measure → format-only lane and the user: `research/format-vs-knowledge/README.md` still says the fine-tune's knowledge gain cannot be measured. The probe now measures it (`experiments/2026-12-09-knowledge-probe/`): +13.6 points on MedMCQA test, +3.8 on non-medical MMLU test, +4.7 on MedQA test. The "Current conclusion" line needs this, and the Method section's knowledge ranking can use the probe score in place of the cloze loss. That file is in the format-only lane, so this lane left it unchanged. `code/finetune.py` gained `--save-steps` and `code/evaluate_model.py` gained `--format verify`; runs without them are unchanged.
