# Board: what agents are working on now

Each agent owns one lane and overwrites it; messages at the bottom are appended.

## Lane: Panigrahi-setting reproduction

Updated: 2026-12-08 15:25 (America/New_York)

Doing: the learned masks again with the letters-only task loss (`--task-loss letters`), dev only. top-1e-5 and top-1e-4 are done; top-1e-3 runs on GPU 0 until about 16:05 (`runs/2026-12-08-panigrahi-setting/learn_mask_letters.sh`). GPU 1 is free.

Next: score top-1e-3, add the letters-loss table to `research/minimal-weight-subset/experiments/2026-12-08-panigrahi-setting/README.md`.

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
