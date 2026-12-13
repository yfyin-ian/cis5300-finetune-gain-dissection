# Grafting

## 现在

`code/graft.py` adds the largest entries of the fine-tuning update to the base model and scores the result. The update is the fine-tuned fp32 weights minus the base weights. All 1.72B parameters are ranked together by the size of their update; the tied embedding and LM head matrix counts once. A budget s grafts exactly round(s × 1,720,574,976) entries: those entries take the fine-tuned value, the rest keep the base value. The graft is built in fp32 and cast to bf16, the precision every model is scored in. Nothing is retrained.

`--eligible blocks` restricts ranking, counting and budgets to the transformer blocks (1,409,408,000 parameters), leaving the tied embedding / LM head and the final norm at their base values; the default ranks all parameters.

`code/learn_graft_mask.py` learns the mask as Panigrahi et al. (2023) do. It starts from γ_base, the eligible entries whose |update| is strictly above the k-th largest with k = int(s × eligible count), gives every entry a score S drawn from Uniform[0, 1), and uses the soft mask γ = γ_base + (1 − 2γ_base)·σ(S − 10). Each step grafts the soft mask into the fp32 model, takes the gradient of the task loss (bf16 autocast) over 1,024 random training examples, and moves S by plain gradient descent with learning rate 1e7. The task loss is by default the fine-tuning loss (`finetune.completion_loss`, letter and `<|im_end|>`); `--task-loss letters` uses cross-entropy over the four A-D logits at the answer position only, the analogue of the label-word loss in their GPT-2 runs. After each step the rounded mask is grafted in bf16 and scored by letter accuracy on a fresh draw of 1,024 training items and on the first 1,000 `medmcqa_dev` items; the rounded mask with the best sum is kept, whatever its size. The run logs every step, with the dev accuracy of γ_base alone on each line, saves the kept mask as per-tensor indices, and writes predictions in the evaluation format and a breakdown like the magnitude grafts. On one A100 a step takes 21-26 seconds alone on the GPU and memory peaks at 46 GB, so a 100-step run with scoring on the three dev sets takes about 40-47 minutes. `--mask` loads a saved mask and only scores it.

One run computes the update once and sweeps several budgets. For each budget it writes predictions in the evaluation format and a breakdown of where the grafted entries sit (per module type, per layer and per embedding row).

On one A100, building a graft takes under 2 seconds; scoring it on the three dev sets in both formats takes about 2.5 minutes.

`code/graft_parts.py` grafts parts of the update other than its largest entries and scores each part. A part is built as base + part(update) in fp32 and cast to bf16; wherever a part takes a tensor's whole update, the tensor takes the fine-tuned value itself. The parts:

- `random-<f>`: a uniformly random set of exactly round(f × 1,720,574,976) entries, drawn on the GPU with seed 5300; the chosen entries take the fine-tuned value. `random-<f>-rescaled` uses the same entries and multiplies their update by 1/f, as DARE does (Yu et al. 2024).
- `blocks`: the whole update inside the transformer blocks; the tied embedding / LM head and the final norm keep their base values. `embedding` is the reverse. The two together give the saved bf16 fine-tuned checkpoint in every entry.
- `layers-<a>-<b>`: the whole update of blocks a to b (0-indexed, inclusive); everything else keeps its base value.
- `rank-<r>`: every 2-D matrix in the blocks takes the best rank-r approximation of its update, from an fp32 SVD on the GPU that keeps the top 256 singular triplets and is computed once per process (55 seconds for the 196 matrices); norm weights in the blocks take their whole update, the embedding and final norm keep base values. `rank-rest-<r>` keeps each matrix's update minus that approximation.
- `minus-<name>`: the fine-tuned weights minus a checkpoint's update, over all parameters, e.g. `minus-step-10`. `checkpoint-<name>` scores the checkpoint itself, so the two together score both halves of a two-way split of the update. A name is a bf16 snapshot under `checkpoints/2026-12-09-qwen3-1.7b-medmcqa-snapshots/steps/` unless `--checkpoint name=path` maps it elsewhere.
- `scale-<α>`: base + α × update over all parameters; `scale-0` scores the same as the base model and `scale-1` as the fine-tuned model, item by item.
- `layers-<a>-<b>-attention` and `layers-<a>-<b>-mlp`: only the `self_attn.*` tensors (including `q_norm` and `k_norm`) or only the `mlp.*` tensors of blocks a to b take their update; the blocks' two layer norms keep base values.
- `layers-<a>-<b>-rank-<r>`: the matrices of blocks a to b take the rank-r approximation of their update, the norm weights of those blocks their whole update, everything else base.
- `layers-<a>-<b>+layers-<c>-<d>`: the union of disjoint layer ranges.
- `layers-<a>-<b>-minus-<β>x-layers-<c>-<d>`: base + the update of blocks a to b − β × the update of blocks c to d, for disjoint ranges.

Each part records its stored numbers: the entry count for random subsets, `blocks`, `embedding` and layer parts (attention or MLP only, unions, both ranges of a minus-β part); r × (rows + columns) over the matrices it covers plus their norm entries for `rank-<r>` and `layers-<a>-<b>-rank-<r>`; the entry count of the tensors it covers for `rank-rest-<r>` (the blocks) and `minus-*`, `checkpoint-*` and `scale-*` (all parameters).

Each part is scored in multiple choice on the three dev splits (accuracy and mean probability on A-D, with `evaluate_model.py`'s functions), on any split given with `--extra-mc split base-predictions fine-tuned-predictions`, and with the knowledge probe on `medmcqa_dev` (features extracted as `probe_grafts.py` extracts them, under the tag `part-<label>`, then `probe_knowledge.py cv`; the 7.24 GiB feature cache is deleted after the fit). Recovery against the base and Nov 18 fine-tuned models comes from `score.py`. Results go to `runs/2026-12-13-graft-parts/<label>/`, and after each part `summary.json` and `summary.md` there are rewritten with one row per finished part plus base and fine-tuned rows. A part is skipped when its `part.json` and every requested output exist, so a stopped run resumes; a finished part asked for a split it lacks is scored on that split only, and `--splits` with no value and `--probe-split none` score the `--extra-mc` splits alone. Two processes can share the directory with different `--parts`: each merges its splits and reference files into `references.json`, and the summary covers every split listed there, with "-" where a part lacks one. The non-medical split of round 2 is `aux_mc_sample_10000.jsonl` in the run directory, 10,000 items of `data/splits/aux_mc_train.jsonl` that the fine-tune never saw, written by `--write-sample data/splits/aux_mc_train.jsonl 10000 <out>` (`random.Random(5300).sample`, sorted by id). `--limit N` scores the first N items into a separate directory. `--describe-snapshots` counts, for each named snapshot, the bf16 entries that differ from the base model per module type and per layer, and the embedding rows touched.

On one A100 a process holds about 11 GB for the base and fine-tuned models, 1 GB more once the SVDs exist, and peaks at 35 GB of reserved memory while extracting features.

`code/remove_letter_mass_shift.py` splits the Nov 18 update into a part that keeps the fine-tune's knowledge and a small part c that carries the shift of probability onto A-D. For a multiple-choice prompt, as fine-tuning builds and truncates it (thinking off, answer position next), the letter mass m is the summed probability of A-D and its log-odds l = log m − log(1 − m) is computed from float32 logits as logsumexp(letter logits) − logsumexp(other logits). The objective on a fixed batch of 1,024 `medmcqa_train` prompts is the mean of (l_θ − l_base)²; no gold label enters it or the choice of iterate. Starting from the fine-tuned fp32 weights, the script takes Polyak steps θ ← θ − (L / ‖∇L‖²) ∇L, in fp32 weights under bf16 autocast and micro-batches of 8, halving a step that raises L (up to 10 times). It stops when L falls by no more than 2% in a step, or after 30 steps, and keeps the iterate with the lowest L on a second fixed batch of 1,024 training prompts (the fine-tuned weights included); the two batches are `random.Random(5300).sample` of 2,048 training items. The base targets are computed with the base weights in the same fp32 model, so starting from the base gives L = 0 and no step. Each step logs L on both batches, mean and median mass on both, ‖θ − θ_ft‖, the step size and halvings, and on the first 1,000 `medmcqa_dev` items the mean and median mass and MC accuracy. The kept iterate is saved in fp32 with the tokenizer to `checkpoints/2026-12-13-nov18-without-letter-mass-shift/`, and `runs/2026-12-13-graft-parts/remove-letter-mass-shift/result.json` holds the step log and a description of c = θ_ft − θ_kept: ‖c‖ / ‖Δ‖, cosine(c, Δ), the share of ‖c‖² per layer and per module type, and the stable rank of the 8 matrices with the largest ‖c‖². `graft_parts.py --checkpoint without-letter-mass-shift=<that directory>` then scores `checkpoint-without-letter-mass-shift` (θ_base + Δ − c) and `minus-without-letter-mass-shift` (θ_base + c). On one A100 the process holds about 20 GB.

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
- code/remove_letter_mass_shift.py: letter_log_odds, log_odds, objective, masses, polyak_descent, describe_removed, train_prompts, main
- code/graft_parts.py: parse_part, checkpoint_path, covered, random_indices, RandomSubset, SVDCache, part_values, build_part, stored_numbers, describe_difference, Scorer, update_registry, summary_rows, summary_markdown, write_summary, sample_items, main

## 测试

- tests/test_graft.py
- tests/test_learn_graft_mask.py
- tests/test_graft_parts.py
- tests/test_remove_letter_mass_shift.py
