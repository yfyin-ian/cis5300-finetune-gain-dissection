# Rescaled grafts

## 现在

`code/rescale_graft.py` builds a graft whose kept update is multiplied by a factor c: θ_base + c · m · update. The update is the fine-tuned fp32 weights minus the base weights, from `graft.weight_delta` (the tied embedding / LM head counts once). The mask m keeps exactly round(f × 1,720,574,976) entries and is either `magnitude`, the global top entries by |update| from `graft.magnitude_threshold` and `graft.graft_masks` with grafting's tie rule, or `random`, `graft_parts.RandomSubset` for a seed (default 5300): the entries that `random-<f>` and `random-<f>-rescaled` use, drawn on the base model's device. The graft is built in fp32, cast to bf16 and saved with `save_pretrained`, so `graft.load_ft` loads it and `graft_parts.py --checkpoint NAME=PATH --parts checkpoint-NAME` scores it.

c is a positive number or `sum`. `sum` sets c = Σ|update| over all entries / Σ|update| over the kept entries, which gives the kept update the same total absolute size as the whole update; for a uniformly random subset, the 1/f of `random-<f>-rescaled` does the same in expectation. At c = 1 a kept entry takes the fine-tuned value itself, so a magnitude graft equals `graft.apply_graft(..., ft_model=ft)` entry for entry. When c equals 1/f the update is divided by f, as `graft_parts.py` does, so a random graft equals `random-<f>-rescaled` entry for entry. Otherwise a kept entry takes base + c · update.

Next to the checkpoint (or at `--stats`) it writes `rescale.json`: the mask type, the seed (random masks), k, N, the |update| threshold (magnitude masks), c, the share of Σ|update| kept, the share of ‖update‖² kept, ‖update‖, ‖c · m · update‖ and its ratio to ‖update‖, with sums in float64.

The run `runs/2026-12-16-rescaled-grafts/` scores these grafts as `checkpoint-magnitude-<f>-x<c>` and `checkpoint-random-<f>-x<c>` through `launch.py` there, which gives each Slurm job its own probe feature directory, builds each checkpoint from the models `graft_parts.py` already holds (the random mask with the run's `--seed`), scores it and deletes it, and writes its `rescale.json` into the part directory. Random rescaled grafts with other seeds run through the same launcher with `--seed` and their own `--out-dir`.

The results are in `research/minimal-weight-subset/experiments/2026-12-16-rescaled-grafts/`, where `make_figures.py` splits each graft into its part along and off the update and `item_analysis.py` does the error analysis.

## 规则

- The magnitude factor scored on test is chosen on dev by the rule in `runs/2026-12-16-rescaled-grafts/selection-rule.md`, fixed on 2026-12-16 before any run: for f = 1e-2 and f = 1e-1 separately, the factor with the highest `medmcqa_dev` multiple-choice accuracy, ties to the smaller c. Seeds 5301 and 5302 of `random-1e-1-rescaled` and `random-1e-2-rescaled` are scored on test too; nothing at 1e-3 or 1e-4 is.
- `selection.json` is written by `select_test.py` from the finished dev summary, before any test split is scored, and never rewritten.
- The follow-up factor sweep in `runs/2026-12-16-rescaled-grafts/dev-followup/` was decided after the first dev and test results were seen; it is dev only and nothing from it goes to test.

## 不能坏

- At c = 1 a magnitude graft equals `graft.apply_graft` with the fine-tuned model in every entry.
- A random graft with c = 1/f equals `graft_parts.py`'s `random-<f>-rescaled` with the same seed in every entry.
- Entries outside the mask keep their base values.

## 牵连

- Grafting: the magnitude mask and its tie rule come from `code/graft.py`, the random mask from `graft_parts.RandomSubset`; a change there changes these grafts.
- Grafting: scoring uses `code/graft_parts.py` unchanged, through its `checkpoint-<name>` part and `--test --selection`.

## 代码

- code/rescale_graft.py: parse_factor, mask_source, update_sizes, rescaled_graft, save_checkpoint, main

## 测试

- tests/test_rescale_graft.py
