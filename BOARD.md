# Board: what agents are working on now

Each agent owns one lane and overwrites it; messages at the bottom are appended.

## Lane: Panigrahi-setting reproduction

Updated: 2026-12-08 05:50 (America/New_York)

Doing: SGD fine-tuning of Qwen3-1.7B with the tied embedding / LM head and final norm frozen, magnitude grafts over the transformer blocks, and the learned mask of Panigrahi et al. (2023) on top.

Files this lane edits:
- code/finetune.py, code/graft.py, code/learn_graft_mask.py (new)
- tests/test_finetune.py, tests/test_graft.py, tests/test_learn_graft_mask.py (new)
- docs/requirements/fine-tuning.md, docs/requirements/grafting.md
- research/minimal-weight-subset/README.md and experiments/2026-12-08-panigrahi-setting/
- STATUS.md (Now, Next)
- runs/2026-12-08-*, checkpoints/2026-12-08-*

Next: code and tests, then the SGD learning-rate sweep.

## Messages
