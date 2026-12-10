# Grafting

## 现在

`code/graft.py` adds the largest entries of the fine-tuning update to the base model and scores the result. The update is the fine-tuned fp32 weights minus the base weights. All 1.72B parameters are ranked together by the size of their update; the tied embedding and LM head matrix counts once. A budget s grafts exactly round(s × 1,720,574,976) entries: those entries take the fine-tuned value, the rest keep the base value. The graft is built in fp32 and cast to bf16, the precision every model is scored in. Nothing is retrained.

`--eligible blocks` restricts ranking, counting and budgets to the transformer blocks (1,409,408,000 parameters), leaving the tied embedding / LM head and the final norm at their base values; the default ranks all parameters.

`code/learn_graft_mask.py` learns the mask as Panigrahi et al. (2023) do. It starts from γ_base, the eligible entries whose |update| is strictly above the k-th largest with k = int(s × eligible count), gives every entry a score S drawn from Uniform[0, 1), and uses the soft mask γ = γ_base + (1 − 2γ_base)·σ(S − 10). Each step grafts the soft mask into the fp32 model, takes the gradient of the task loss (bf16 autocast) over 1,024 random training examples, and moves S by plain gradient descent with learning rate 1e7. The task loss is by default the fine-tuning loss (`finetune.completion_loss`, letter and `<|im_end|>`); `--task-loss letters` uses cross-entropy over the four A-D logits at the answer position only, the analogue of the label-word loss in their GPT-2 runs. After each step the rounded mask is grafted in bf16 and scored by letter accuracy on a fresh draw of 1,024 training items and on the first 1,000 `medmcqa_dev` items; the rounded mask with the best sum is kept, whatever its size. The run logs every step, with the dev accuracy of γ_base alone on each line, saves the kept mask as per-tensor indices, and writes predictions in the evaluation format and a breakdown like the magnitude grafts. On one A100 a step takes 21-26 seconds alone on the GPU and memory peaks at 46 GB, so a 100-step run with scoring on the three dev sets takes about 40-47 minutes. `--mask` loads a saved mask and only scores it.

One run computes the update once and sweeps several budgets. For each budget it writes predictions in the evaluation format and a breakdown of where the grafted entries sit (per module type, per layer and per embedding row).

On one A100, building a graft takes under 2 seconds; scoring it on the three dev sets in both formats takes about 2.5 minutes.

## 规则

- The test budget is chosen on dev by a rule fixed beforehand: the smallest budget whose multiple-choice recovery on `medmcqa_dev` is at least 0.90, else 1e-1. The choice is written to `selection.json` before any test split is scored.

- Learned masks are trained on `medmcqa_train` and selected on train plus the first 1,000 `medmcqa_dev` items; test splits are scored only under the rule in the run's `selection.json`.

## 不能坏

- At budget 1.0 the graft equals the saved bf16 fine-tuned checkpoint in every entry.
- Parameters outside the eligible set keep their base values in every graft.

## 牵连

- Knowledge probe: `code/probe_grafts.py` builds grafts with `graft.py`'s functions, so a change to how a graft is built changes the probe features of every graft.

## 代码

- code/graft.py: weight_delta, eligible_deltas, kth_largest_bits, magnitude_threshold, graft_masks, apply_graft, graft_breakdown, main
- code/learn_graft_mask.py: soft_mask, rounded_mask, base_mask, MaskLearner, save_mask, load_mask, main
- code/finetune.py: letter_loss

## 测试

- tests/test_graft.py
- tests/test_learn_graft_mask.py
