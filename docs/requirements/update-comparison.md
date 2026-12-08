# Update comparison

## 现在

`code/compare_updates.py` compares two fine-tuning updates of the same base model, delta_A = theta_A − theta_base and delta_B = theta_B − theta_base, without retraining. It loads the base model in bf16 and both fine-tuned models' fp32 master weights, computes the updates in fp32 with `graft.weight_delta`, and reports three things.

- Geometry: cosine similarity of the two updates, their L2 norms, and each norm relative to the base weights' norm over the same entries. It reports these overall, per module type (q/k/v/o/gate/up/down proj, the tied embedding / LM head as `embed_tokens`, each norm type and `all_norms`) and per layer. Sums are accumulated in float64.
- Top-k overlap: for each budget (default 1e-5 to 1e-1), the magnitude top-k entries of each update, ranked over all 1,720,574,976 parameters exactly as `code/graft.py` ranks them (the tied matrix counts once). It reports the intersection, the Jaccard overlap, the share of shared entries whose updates have the same sign, and what two random k-subsets would share: k_A·k_B/N entries, Jaccard E[I]/(k_A + k_B − E[I]). It also counts the shared entries per module type.
- Cross-grafts: at each cross budget (default 1e-2 and 1e-1), the base model with A's update grafted only at B's top-k entries, and the reverse. Grafted entries take the fine-tuned fp32 value, and the graft is cast to bf16 as in `code/graft.py`. `--self-grafts` adds own-mask grafts for comparison. Each graft is scored on the given splits with `evaluate_model.predict` and written in the evaluation format, so `code/score.py` computes recovery. A breakdown file records the mask threshold, where the grafted entries sit, how many round back to the base value in bf16, and the share of the grafted update's squared norm that falls inside the mask.

Everything except the scoring goes to `update-comparison.json` in `--out-dir`, with a short printed summary. Grafts are named `<split>.<format>.graft-<X>-update-at-<Y>-mask-<budget>.jsonl`.

The base model and both updates sit on `--device`; the fine-tuned models stay on the CPU in fp32 and lend one tensor at a time. For Qwen3-1.7B on a GPU this needs about 35 GB at peak: base 3.4 GB, the two updates 13.8 GB, one grafted copy 3.4 GB, per-tensor temporaries and scoring activations. With `--device cpu` it needs 37.5 GB of RAM, and on 4 shared CPU cores the geometry takes under a minute but each overlap budget about 20 minutes, so the full run belongs on a GPU.

## 规则

- Cross-grafts are scored on dev splits only.
- The recovery of a graft of update X is measured against X's own fine-tuning gain: `--base` the base model, `--ft` the model X came from.

## 牵连

- Grafting: masks, thresholds and breakdowns come from `code/graft.py` (`magnitude_threshold`, `graft_masks`, `graft_breakdown`), so a change to its ranking or tie rule changes these results.
- Evaluation: predictions come from `evaluate_model.predict` and `write_predictions`.

## 代码

- code/compare_updates.py: update_geometry, chance_overlap, topk_overlap, graft_with_masks, captured_energy, graft_label, parse_args, main

## 测试

- tests/test_compare_updates.py
