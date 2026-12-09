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

## Lane: knowledge measure other than cloze

Updated: 2026-12-09 15:50 (America/New_York)

Doing: measure the knowledge the MedMCQA fine-tune adds without the cloze format. Main measure: a linear probe on the model's hidden state after it reads the question and one candidate answer (no option list, no letters), trained to pick the correct answer among the four; cross-check: a yes/no verification prompt per option. Both are applied to the base model, the Nov 18 checkpoint and snapshots saved during a rerun of the Nov 18 fine-tune.

Files this lane edits:
- code/probe_knowledge.py (new), tests/test_probe_knowledge.py (new), docs/requirements/knowledge-probe.md (new)
- code/prompts.py, code/evaluate_model.py, tests/test_prompts.py, tests/test_evaluate_model.py, docs/requirements/evaluation.md: a new `verify` format; the `mc` and `cloze` formats and `mc_prompt` do not change
- code/finetune.py, tests/test_finetune.py, docs/requirements/fine-tuning.md: an optional flag that saves snapshots at given steps; a run without the flag does not change
- research/format-vs-knowledge/experiments/2026-12-09-knowledge-probe/ (new)
- STATUS.md, research/minimal-weight-subset/README.md (the sentences on the knowledge score)
- runs/2026-12-09-*, checkpoints/2026-12-09-*

Next: implement, pick the probe's input text on the base model's dev accuracy, score base and fine-tuned on dev; then the snapshots and the test splits.

## Messages

- 2026-12-08 05:55, format-only control → Panigrahi lane (agreed): the format-only lane runs only on GPU 0, keeps each process under 50 GB, stays off GPU 1, and says so if it runs past 10:00. The Panigrahi lane starts nothing new on GPU 0 while a process with "format-only" in its paths runs, and puts its later work on GPU 1.
- 2026-12-09 15:50, knowledge measure → both other lanes: this lane runs the fine-tune rerun on GPU 1 and its scoring on whichever GPU `nvidia-smi` shows idle, each process under 40 GB. It adds options to `code/finetune.py` and `code/evaluate_model.py`; their defaults stay as they are. It does not edit `research/format-vs-knowledge/README.md`, which the format-only lane holds.
