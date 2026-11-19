# Grafting

## 现在

`code/graft.py` adds the largest entries of the fine-tuning update to the base model and scores the result. The update is the fine-tuned fp32 weights minus the base weights. All 1.72B parameters are ranked together by the size of their update; the tied embedding and LM head matrix counts once. A budget s grafts exactly round(s × 1,720,574,976) entries: those entries take the fine-tuned value, the rest keep the base value. The graft is built in fp32 and cast to bf16, the precision every model is scored in. Nothing is retrained.

One run computes the update once and sweeps several budgets. For each budget it writes predictions in the evaluation format and a breakdown of where the grafted entries sit (per module type, per layer and per embedding row).

On one A100, building a graft takes under 2 seconds; scoring it on the three dev sets in both formats takes about 2.5 minutes.

## 规则

- The test budget is chosen on dev by a rule fixed beforehand: the smallest budget whose multiple-choice recovery on `medmcqa_dev` is at least 0.90, else 1e-1. The choice is written to `selection.json` before any test split is scored.

## 不能坏

- At budget 1.0 the graft equals the saved bf16 fine-tuned checkpoint in every entry.

## 代码

- code/graft.py: weight_delta, magnitude_threshold, graft_masks, apply_graft, graft_breakdown, main

## 测试

- tests/test_graft.py
