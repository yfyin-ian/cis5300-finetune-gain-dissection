# Scaling the update, splitting it by depth and module, and subtracting its upper layers

Question: at what size of the Nov 18 update, and in which of its parts, do three effects arrive: the shift of probability onto the letters A-D, general skill at answering multiple-choice questions, and the medical knowledge the probe measures? And can the knowledge be kept without the letter shift?

Conclusion: the three effects arrive at different sizes of the update and sit in different parts of it. The letter shift needs 5% of the update's size and fits in rank 1 of layers 19-27. General answering skill needs a fifth of the size, and many different parts of layers 0-15 supply it. The knowledge gain grows with the size of the update until three quarters of it and sits in layers 0-15, mostly in their MLP update. Subtracting the layers 19-27 update from the update of layers 0-18 keeps the knowledge and removes the letter shift. On `medmcqa_dev` and the 10,000 held-out non-medical questions:

1. **The three effects arrive at different sizes of the update.** Under θ_base + αΔ, the mean probability on A-D is 0.86, 0.89, 0.99 and 1.00 at α = 0.01, 0.02, 0.05 and 0.1 (base model 0.837). Non-medical MC recovery is 0.29, 0.52, 0.94, 1.24, 1.31 and 1.27 at α = 0.05, 0.1, 0.2, 0.35, 0.5 and 0.75: the half-size update answers the non-medical questions better than the fine-tuned model (78.39% against 77.04%). Past the full update it falls, to 0.24 at α = 1.5 and −0.86 at α = 2. MedMCQA MC recovery rises more slowly, 0.06, 0.15, 0.39, 0.67, 0.84 and 0.96 at the same α, and probe recovery more slowly still, 0.03, 0.09, 0.27, 0.50, 0.67 and 0.97. At α = 1.5 and 2 the two stay high: 0.91 / 0.96 and 0.73 / 0.79 (MC / probe).
2. **General answering skill needs little of the update, and many different parts supply it.** Rank 2 per block matrix (0.13% of N) recovers 0.97 of the non-medical gain with 0.34 of the probe gain; ranks 4 to 256 recover 1.10 to 1.18. The update without its top 1, 4, 16 and 64 directions recovers 1.00, 1.15, 1.09 and 0.85. Each four-layer band alone recovers 0.81 (layers 0-3), 0.82 (4-7), 0.77 (8-11) and 0.41 (12-15). In layers 0-15 the attention update alone recovers 1.14 and the MLP update alone 1.19. The unrescaled random 10% of the entries recovers 0.74, with 0.16 of the probe gain. The upper layers do not supply it: layers 16-27 recover 0.22 and layers 19-27 0.03.
3. **The knowledge gain is spread over layers 0-15 and sits mostly in their MLP update.** Each four-layer band alone recovers 0.22 to 0.39 of the probe gain and 0.26 to 0.44 of the MedMCQA MC gain. The bands overlap: their probe recoveries sum to 1.32 and their MC recoveries to 1.57, while layers 0-15 together recover 1.01 and 0.98. The four ways of taking three bands recover 0.82 to 0.90 of the MC gain and 0.71 to 0.91 of the probe gain: layers 0-11 (round 1) 0.85 / 0.91, layers 0-3 and 8-15 0.90 / 0.87, layers 0-7 and 12-15 0.87 / 0.88, layers 4-15 0.82 / 0.71 (MC / probe). The MLP update of layers 0-15 alone (35.1% of N) recovers 0.83 of the probe gain and 0.88 of the MC gain; the attention update alone (11.7% of N) recovers 0.48 and 0.58.
4. **The letter shift alone fits in very few numbers.** The rank-1 approximation of each layers 19-27 matrix, with those layers' norm weights (389,376 stored numbers, 0.023% of N), moves the mean probability on A-D to 0.996 on `medmcqa_dev` and 0.997 on the non-medical sample, with probe recovery 0.00. It brings no MC gain: MedMCQA recovery −0.06 [−0.09, −0.03], non-medical recovery −0.31 [−0.48, −0.18]. Fewer layers move the mass less. The whole update of layer 27 (2.9% of N) raises it to 0.897 on `medmcqa_dev` and 0.931 on the non-medical sample, with MedMCQA MC recovery 0.01 and probe recovery 0.00. Rank 1 in layers 25-27 (129,792 numbers, 0.008% of N) raises it to 0.940 and 0.953, with MedMCQA recovery −0.01 [−0.02, 0.01] and non-medical recovery −0.09 [−0.17, −0.03]. Rank 1 in layers 19-27 moves the mass further than the whole update of layers 25-27 in round 1 (0.962).
5. **Subtracting the upper layers keeps the knowledge and removes the letter shift.** θ_base + Δ[layers 0-18] − β·Δ[layers 19-27] for β = 0.25, 0.5, 0.75 and 1 has mean mass on A-D 1.00, 0.99, 0.94 and 0.79 (base model 0.837), probe recovery 0.98 to 1.00, MedMCQA MC recovery 0.99, 0.97, 0.95 and 0.93, and non-medical recovery 0.92, 0.86, 0.80 and 0.67. With layers 0-15 in place of 0-18, β = 1 gives mass 0.53, MC recovery 0.86 and non-medical recovery 0.16; β = 3 gives mass 0.00 and MC recovery −0.59 with the probe unchanged (1.00). The probe's features at layers 1 to 19 do not depend on blocks 19-27, so a probe whose folds all choose layers up to 19 gives the same predictions whatever is subtracted. For layers 0-15 minus β = 1 and β = 3, all five folds chose layer 17 or 18, and the two probes predict every item alike (55.08%). They differ from the probe of layers 0-15 alone (55.23%) on 1,323 items, because two of its folds chose layer 20. For layers 0-18 minus β, the folds chose layers 17 to 20 (one fold chose 21 at β = 0.75), as the probe of layers 0-18 alone did; layers 20 and 21 depend on the subtracted blocks, and the predictions differ from those of layers 0-18 alone on 30, 40, 337 and 63 of 16,947 items at β = 0.25, 0.5, 0.75 and 1. Together with round 1, where the layers 19-27 update added alone gives the letter shift without knowledge (mass 0.997, MC and probe recovery 0.00), the layers 19-27 update carries the letter shift: added alone it gives the shift without knowledge, and subtracted it gives the knowledge without the shift.
6. **MedMCQA MC and probe recovery stay close; non-medical recovery separates from both.** Across the 66 parts of both rounds, the correlation between MedMCQA MC recovery and probe recovery is 0.98 without `layers-0-15-minus-3x-layers-19-27`, and 0.85 with it: that part has MC recovery −0.59 with probe recovery 1.00. The other largest gaps are the update without its top 16 directions (0.79 MC against 0.56 probe) and without its top 64 (0.64 / 0.46), α = 0.5 (0.84 / 0.67), α = 0.35 (0.67 / 0.50) and layers 0-15 minus layers 19-27 (0.86 / 1.00). Non-medical recovery correlates with probe recovery at 0.58 and with MedMCQA MC recovery at 0.66 (both without the β = 3 part). Non-medical recovery exceeds probe recovery most at α = 0.35 (1.24 against 0.50), rank 4 (1.12 / 0.41), α = 0.2 (0.94 / 0.27), the attention update of layers 0-15 (1.14 / 0.48), α = 0.5 (1.31 / 0.67), rank 8 (1.15 / 0.51) and rank 2 (0.97 / 0.34). It falls below most at α = 2 (−0.86 / 0.79), layers 0-15 minus layers 19-27 (0.16 / 1.00) and α = 1.5 (0.24 / 0.96).

**Removing the letter shift by gradient steps did not work.** `code/remove_letter_mass_shift.py` (commit 67fd74c) started from the fine-tuned weights and took gradient steps on the mean squared difference between each item's log-odds of the letters A-D and the base model's, on 1,024 `medmcqa_train` prompts. The first step moved the weights by 0.093 (‖Δ‖ = 8.97), lowered the mean mass on the first 1,000 `medmcqa_dev` items from 1.000 to 0.939 and MC accuracy from 65.9% to 61.8%, and lowered the loss by only 1.5% (49.10 to 48.38), below the 2% the script required to continue. The loss on the second batch, which chose the iterate to keep, rose (49.33 to 50.67), so the run kept θ_ft itself. The script was removed after this run; subtracting the layers 19-27 update (point 5) does what it was meant to do. Its step log is in `runs/2026-12-13-graft-parts/remove-letter-mass-shift/`.

## Setup

**Update and parts.** As in round 1 (`../2026-12-13-grafting-directions-layers-early-steps/`): Δ = θ_ft − θ_base, with θ_ft the fp32 weights of the Nov 18 fine-tune (`checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32`) and θ_base `Qwen/Qwen3-1.7B`; N = 1,720,574,976. Each part is built in fp32 and cast to bf16 by `code/graft_parts.py`. Round 2 adds 28 parts:

- `scale-<α>`: θ_base + αΔ over all parameters, α from 0.01 to 2 (stored numbers N).
- `layers-<a>-<b>` for the four-layer bands 4-7, 8-11, 12-15, and 4-15, 16-18 and 27-27; `layers-<a>-<b>+layers-<c>-<d>`: two bands of layers 0-15 together.
- `layers-0-15-attention` and `layers-0-15-mlp`: only the `self_attn.*` tensors (with `q_norm` and `k_norm`) or only the `mlp.*` tensors of layers 0-15 take their update; the blocks' two layer norms keep base values.
- `layers-<a>-<b>-rank-1`: every matrix of layers a to b takes the rank-1 approximation of its update, the norm weights of those layers their whole update.
- `layers-<a>-<b>-minus-<β>x-layers-19-27`: θ_base + Δ[layers a to b] − β·Δ[layers 19-27], for layers 0-15 (β = 1, 3) and layers 0-18 (β = 0.25, 0.5, 0.75, 1). The stored numbers count both ranges.

**Non-medical sample.** `runs/2026-12-13-graft-parts/aux_mc_sample_10000.jsonl` holds 10,000 multiple-choice questions drawn from MMLU's `auxiliary_train` (`data/splits/aux_mc_train.jsonl`, `random.Random(5300).sample`). The Nov 18 fine-tune never saw them, and their questions are not medical, so recovery on them measures general skill at answering multiple-choice questions. The base model answers 72.70% and the fine-tuned model 77.04%. Round 2 scores it for all 28 new parts and the 38 parts of round 1.

**Scoring.** As in round 1: multiple choice on `medmcqa_dev` (16,947 items), `medqa_dev` (1,000), `mmlu_nonmed_dev` (1,301) and the non-medical sample, with accuracy and mean probability on A-D; the knowledge probe refitted for each part on `medmcqa_dev` by nested 5-fold cross-validation over layer and lambda. Recovery from `code/score.py`, with a paired 95% bootstrap CI (10,000 resamples, seed 5300). Probe layers are counted from 1: layer L is the output of block L − 1, so layers 1 to 19 do not depend on blocks 19-27.

## Dev results

![Recovery and mass on A-D against the size of the update](scale.png)

*θ_base + α·Δ. Top: recovery of the MedMCQA MC gain, the non-medical MC gain and the probe gain; α = 1 is the fine-tuned model. Bottom: mean probability on A-D on `medmcqa_dev`; the dashed line is the base model.*

![Recovery of rank-r parts and of the update without its top directions](rank.png)

*Left: every block matrix takes the rank-r approximation of its update, plotted at its stored numbers; crosses are the random 1% and 10% of the entries, rescaled. Right: every block matrix keeps its update minus the top r directions (0 is `blocks`).*

![Recovery of layer prefixes and suffixes](depth.png)

*Left: the update of layers 0 to b (27 is `blocks`). Right: the update of layers a to 27 (0 is `blocks`, 27 is `layers-27-27`).*

![MedMCQA MC and non-medical MC recovery against probe recovery for every part](mc-against-probe.png)

*Every part of rounds 1 and 2, except `layers-0-15-minus-3x-layers-19-27` (MedMCQA MC recovery −0.59, non-medical −10.6, probe 1.00), which lies far outside the frame. Dashed: the diagonal.*

`medmcqa_dev` (n = 16,947) and the non-medical sample (n = 10,000) for the 28 parts of round 2. Accuracy in percent; recovery with its paired 95% CI; mass is the mean probability on A-D.

| Part | Stored numbers (share of N) | MC accuracy | MC recovery | Mass on A-D | Non-medical accuracy | Non-medical recovery | Non-medical mass | Probe accuracy | Probe recovery |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0 (0%) | 46.72 | 0.00 | 0.837 | 72.70 | 0.00 | 0.897 | 41.97 | 0.00 |
| finetuned | 1,720,574,976 (100.0%) | 66.08 | 1.00 | 1.000 | 77.04 | 1.00 | 1.000 | 55.07 | 1.00 |
| `scale-0.01` | 1,720,574,976 (100.0%) | 46.70 | -0.00 [-0.01, 0.01] | 0.860 | 72.76 | 0.01 [-0.04, 0.06] | 0.909 | 41.98 | 0.00 [-0.01, 0.02] |
| `scale-0.02` | 1,720,574,976 (100.0%) | 47.00 | 0.01 [0.00, 0.03] | 0.892 | 72.98 | 0.06 [0.01, 0.12] | 0.928 | 42.08 | 0.01 [-0.01, 0.02] |
| `scale-0.05` | 1,720,574,976 (100.0%) | 47.87 | 0.06 [0.04, 0.08] | 0.993 | 73.95 | 0.29 [0.20, 0.39] | 0.996 | 42.38 | 0.03 [0.01, 0.06] |
| `scale-0.1` | 1,720,574,976 (100.0%) | 49.66 | 0.15 [0.13, 0.18] | 1.000 | 74.94 | 0.52 [0.40, 0.65] | 1.000 | 43.18 | 0.09 [0.06, 0.12] |
| `scale-0.2` | 1,720,574,976 (100.0%) | 54.33 | 0.39 [0.37, 0.42] | 1.000 | 76.76 | 0.94 [0.79, 1.13] | 1.000 | 45.54 | 0.27 [0.24, 0.31] |
| `scale-0.35` | 1,720,574,976 (100.0%) | 59.60 | 0.67 [0.64, 0.69] | 1.000 | 78.09 | 1.24 [1.09, 1.45] | 1.000 | 48.46 | 0.50 [0.45, 0.54] |
| `scale-0.5` | 1,720,574,976 (100.0%) | 63.00 | 0.84 [0.82, 0.87] | 1.000 | 78.39 | 1.31 [1.17, 1.51] | 1.000 | 50.69 | 0.67 [0.62, 0.71] |
| `scale-0.75` | 1,720,574,976 (100.0%) | 65.40 | 0.96 [0.95, 0.98] | 1.000 | 78.20 | 1.27 [1.17, 1.40] | 1.000 | 54.63 | 0.97 [0.93, 1.01] |
| `scale-1.5` | 1,720,574,976 (100.0%) | 64.39 | 0.91 [0.89, 0.93] | 1.000 | 73.72 | 0.24 [0.03, 0.39] | 1.000 | 54.53 | 0.96 [0.92, 1.00] |
| `scale-2` | 1,720,574,976 (100.0%) | 60.90 | 0.73 [0.70, 0.76] | 1.000 | 68.97 | -0.86 [-1.32, -0.55] | 1.000 | 52.27 | 0.79 [0.74, 0.84] |
| `layers-4-7` | 201,344,000 (11.7%) | 55.25 | 0.44 [0.41, 0.47] | 1.000 | 76.27 | 0.82 [0.69, 0.99] | 1.000 | 46.75 | 0.37 [0.32, 0.41] |
| `layers-8-11` | 201,344,000 (11.7%) | 54.99 | 0.43 [0.40, 0.46] | 0.999 | 76.03 | 0.77 [0.63, 0.93] | 1.000 | 46.42 | 0.34 [0.30, 0.38] |
| `layers-12-15` | 201,344,000 (11.7%) | 51.73 | 0.26 [0.23, 0.29] | 0.995 | 74.50 | 0.41 [0.27, 0.56] | 1.000 | 44.89 | 0.22 [0.18, 0.26] |
| `layers-4-15` | 604,032,000 (35.1%) | 62.66 | 0.82 [0.80, 0.85] | 0.998 | 75.51 | 0.65 [0.51, 0.78] | 1.000 | 51.24 | 0.71 [0.66, 0.75] |
| `layers-16-18` | 151,008,000 (8.78%) | 47.83 | 0.06 [0.03, 0.08] | 0.993 | 73.88 | 0.27 [0.17, 0.38] | 0.996 | 42.76 | 0.06 [0.02, 0.09] |
| `layers-0-3+layers-8-15` | 604,032,000 (35.1%) | 64.19 | 0.90 [0.88, 0.93] | 0.998 | 76.66 | 0.91 [0.80, 1.03] | 1.000 | 53.38 | 0.87 [0.83, 0.92] |
| `layers-0-7+layers-12-15` | 604,032,000 (35.1%) | 63.56 | 0.87 [0.85, 0.89] | 0.999 | 76.92 | 0.97 [0.86, 1.10] | 1.000 | 53.43 | 0.87 [0.83, 0.92] |
| `layers-27-27` | 50,336,000 (2.93%) | 46.82 | 0.01 [-0.00, 0.01] | 0.897 | 72.66 | -0.01 [-0.04, 0.02] | 0.931 | 41.97 | 0.00 [0.00, 0.00] |
| `layers-0-15-attention` | 201,330,688 (11.7%) | 58.01 | 0.58 [0.55, 0.61] | 1.000 | 77.64 | 1.14 [1.00, 1.32] | 1.000 | 48.29 | 0.48 [0.44, 0.53] |
| `layers-0-15-mlp` | 603,979,776 (35.1%) | 63.77 | 0.88 [0.86, 0.91] | 0.999 | 77.88 | 1.19 [1.06, 1.37] | 1.000 | 52.82 | 0.83 [0.79, 0.87] |
| `layers-19-27-rank-1` | 389,376 (0.023%) | 45.48 | -0.06 [-0.09, -0.03] | 0.996 | 71.35 | -0.31 [-0.48, -0.18] | 0.997 | 41.97 | 0.00 [0.00, 0.00] |
| `layers-25-27-rank-1` | 129,792 (0.0075%) | 46.62 | -0.01 [-0.02, 0.01] | 0.940 | 72.30 | -0.09 [-0.17, -0.03] | 0.953 | 41.97 | 0.00 [0.00, 0.00] |
| `layers-0-15-minus-1x-layers-19-27` | 1,258,400,000 (73.1%) | 63.30 | 0.86 [0.83, 0.88] | 0.532 | 73.41 | 0.16 [-0.06, 0.33] | 0.612 | 55.08 | 1.00 [0.97, 1.04] |
| `layers-0-15-minus-3x-layers-19-27` | 1,258,400,000 (73.1%) | 35.27 | -0.59 [-0.66, -0.52] | 0.000 | 26.69 | -10.60 [-13.40, -8.78] | 0.000 | 55.08 | 1.00 [0.97, 1.04] |
| `layers-0-18-minus-0.25x-layers-19-27` | 1,409,408,000 (81.9%) | 65.80 | 0.99 [0.97, 1.00] | 0.998 | 76.69 | 0.92 [0.84, 1.00] | 1.000 | 54.97 | 0.99 [0.96, 1.03] |
| `layers-0-18-minus-0.5x-layers-19-27` | 1,409,408,000 (81.9%) | 65.42 | 0.97 [0.95, 0.99] | 0.990 | 76.43 | 0.86 [0.76, 0.96] | 0.999 | 54.98 | 0.99 [0.96, 1.03] |
| `layers-0-18-minus-0.75x-layers-19-27` | 1,409,408,000 (81.9%) | 65.04 | 0.95 [0.92, 0.97] | 0.940 | 76.17 | 0.80 [0.69, 0.90] | 0.995 | 54.82 | 0.98 [0.95, 1.02] |
| `layers-0-18-minus-1x-layers-19-27` | 1,409,408,000 (81.9%) | 64.80 | 0.93 [0.91, 0.96] | 0.793 | 75.59 | 0.67 [0.53, 0.78] | 0.961 | 55.01 | 1.00 [0.96, 1.03] |

The other two dev splits for the same parts. Their gains are small (5.9 points on `medqa_dev`, 3.0 on `mmlu_nonmed_dev`), so their recovery intervals are wide.

| Part | medqa_dev MC accuracy | medqa_dev MC recovery | medqa_dev mass | mmlu_nonmed_dev MC accuracy | mmlu_nonmed_dev MC recovery | mmlu_nonmed_dev mass |
| --- | --- | --- | --- | --- | --- | --- |
| base | 42.70 | 0.00 | 0.751 | 54.73 | 0.00 | 0.757 |
| finetuned | 48.60 | 1.00 | 1.000 | 57.72 | 1.00 | 1.000 |
| `scale-0.01` | 42.80 | 0.02 [-0.13, 0.16] | 0.789 | 55.11 | 0.13 [-0.13, 0.71] | 0.774 |
| `scale-0.02` | 42.40 | -0.05 [-0.32, 0.11] | 0.839 | 55.27 | 0.18 [-0.09, 0.85] | 0.798 |
| `scale-0.05` | 43.10 | 0.07 [-0.27, 0.35] | 0.988 | 55.11 | 0.13 [-0.74, 0.78] | 0.895 |
| `scale-0.1` | 44.20 | 0.25 [-0.10, 0.70] | 1.000 | 54.65 | -0.03 [-2.11, 0.63] | 0.993 |
| `scale-0.2` | 45.50 | 0.47 [0.11, 1.04] | 1.000 | 57.72 | 1.00 [0.40, 3.18] | 1.000 |
| `scale-0.35` | 48.10 | 0.92 [0.54, 1.76] | 1.000 | 58.03 | 1.10 [0.50, 3.20] | 1.000 |
| `scale-0.5` | 49.70 | 1.19 [0.82, 2.19] | 1.000 | 57.49 | 0.92 [0.26, 2.18] | 1.000 |
| `scale-0.75` | 49.80 | 1.20 [0.94, 1.86] | 1.000 | 56.96 | 0.74 [-0.14, 1.27] | 1.000 |
| `scale-1.5` | 47.30 | 0.78 [0.27, 1.19] | 1.000 | 56.57 | 0.62 [-0.74, 1.16] | 1.000 |
| `scale-2` | 42.70 | 0.00 [-1.42, 0.52] | 1.000 | 54.42 | -0.10 [-3.70, 0.64] | 1.000 |
| `layers-4-7` | 47.90 | 0.88 [0.47, 1.83] | 1.000 | 57.11 | 0.79 [0.04, 2.43] | 1.000 |
| `layers-8-11` | 47.20 | 0.76 [0.37, 1.53] | 0.998 | 57.19 | 0.82 [0.00, 2.40] | 1.000 |
| `layers-12-15` | 42.90 | 0.03 [-0.72, 0.44] | 0.997 | 54.88 | 0.05 [-2.36, 0.78] | 0.999 |
| `layers-4-15` | 48.80 | 1.03 [0.66, 1.79] | 1.000 | 57.34 | 0.87 [0.09, 2.21] | 1.000 |
| `layers-16-18` | 44.50 | 0.31 [-0.03, 0.83] | 0.980 | 55.96 | 0.41 [-0.21, 1.57] | 0.904 |
| `layers-0-3+layers-8-15` | 48.10 | 0.92 [0.53, 1.52] | 1.000 | 57.80 | 1.03 [0.29, 2.40] | 1.000 |
| `layers-0-7+layers-12-15` | 48.70 | 1.02 [0.65, 1.71] | 1.000 | 57.49 | 0.92 [0.25, 2.17] | 1.000 |
| `layers-27-27` | 42.80 | 0.02 [-0.11, 0.14] | 0.817 | 54.65 | -0.03 [-0.39, 0.21] | 0.797 |
| `layers-0-15-attention` | 48.90 | 1.05 [0.64, 2.09] | 1.000 | 58.11 | 1.13 [0.54, 3.17] | 1.000 |
| `layers-0-15-mlp` | 48.00 | 0.90 [0.51, 1.55] | 1.000 | 58.19 | 1.15 [0.60, 3.21] | 1.000 |
| `layers-19-27-rank-1` | 42.90 | 0.03 [-0.53, 0.44] | 0.984 | 53.11 | -0.54 [-3.38, -0.02] | 0.902 |
| `layers-25-27-rank-1` | 42.70 | 0.00 [-0.26, 0.20] | 0.866 | 54.04 | -0.23 [-1.61, 0.12] | 0.830 |
| `layers-0-15-minus-1x-layers-19-27` | 47.60 | 0.83 [0.34, 1.42] | 0.517 | 56.73 | 0.67 [-0.43, 1.62] | 0.565 |
| `layers-0-15-minus-3x-layers-19-27` | 24.30 | -3.12 [-8.77, -1.64] | 0.001 | 29.82 | -8.31 [-41.75, -4.05] | 0.001 |
| `layers-0-18-minus-0.25x-layers-19-27` | 48.60 | 1.00 [0.73, 1.38] | 0.999 | 58.72 | 1.33 [0.91, 3.00] | 1.000 |
| `layers-0-18-minus-0.5x-layers-19-27` | 49.30 | 1.12 [0.84, 1.67] | 0.991 | 58.95 | 1.41 [0.93, 3.62] | 0.999 |
| `layers-0-18-minus-0.75x-layers-19-27` | 48.70 | 1.02 [0.71, 1.50] | 0.907 | 58.95 | 1.41 [0.91, 3.83] | 0.994 |
| `layers-0-18-minus-1x-layers-19-27` | 48.60 | 1.00 [0.67, 1.51] | 0.707 | 58.26 | 1.18 [0.64, 2.82] | 0.947 |

The non-medical sample for the 38 parts of round 1, with their MedMCQA MC and probe recovery from round 1 for comparison.

| Part | Non-medical accuracy | Non-medical recovery | Non-medical mass | MedMCQA MC recovery | Probe recovery |
| --- | --- | --- | --- | --- | --- |
| `random-1e-1` | 75.90 | 0.74 [0.61, 0.91] | 1.000 | 0.29 | 0.16 |
| `random-1e-1-rescaled` | 76.60 | 0.90 [0.82, 0.98] | 1.000 | 0.98 | 1.01 |
| `random-1e-2` | 73.75 | 0.24 [0.16, 0.33] | 0.986 | 0.06 | 0.01 |
| `random-1e-2-rescaled` | 75.11 | 0.56 [0.41, 0.69] | 1.000 | 0.87 | 0.78 |
| `blocks` | 76.94 | 0.98 [0.94, 1.02] | 1.000 | 1.00 | 0.99 |
| `embedding` | 73.15 | 0.10 [0.05, 0.17] | 0.937 | 0.05 | 0.04 |
| `rank-1` | 74.60 | 0.44 [0.31, 0.58] | 1.000 | 0.20 | 0.29 |
| `rank-2` | 76.91 | 0.97 [0.84, 1.14] | 1.000 | 0.35 | 0.34 |
| `rank-4` | 77.58 | 1.12 [1.00, 1.29] | 1.000 | 0.47 | 0.41 |
| `rank-8` | 77.69 | 1.15 [1.03, 1.31] | 1.000 | 0.55 | 0.51 |
| `rank-16` | 77.74 | 1.16 [1.06, 1.30] | 1.000 | 0.60 | 0.58 |
| `rank-32` | 77.84 | 1.18 [1.08, 1.32] | 1.000 | 0.68 | 0.67 |
| `rank-64` | 77.72 | 1.16 [1.07, 1.27] | 1.000 | 0.77 | 0.73 |
| `rank-128` | 77.58 | 1.12 [1.05, 1.22] | 1.000 | 0.85 | 0.82 |
| `rank-256` | 77.49 | 1.10 [1.04, 1.18] | 1.000 | 0.93 | 0.90 |
| `rank-rest-1` | 77.06 | 1.00 [0.89, 1.14] | 1.000 | 0.91 | 0.91 |
| `rank-rest-4` | 77.71 | 1.15 [1.01, 1.34] | 1.000 | 0.87 | 0.74 |
| `rank-rest-16` | 77.43 | 1.09 [0.94, 1.29] | 1.000 | 0.79 | 0.56 |
| `rank-rest-64` | 76.41 | 0.85 [0.72, 1.03] | 1.000 | 0.64 | 0.46 |
| `layers-0-3` | 76.23 | 0.81 [0.68, 0.98] | 1.000 | 0.44 | 0.39 |
| `layers-0-7` | 76.86 | 0.96 [0.83, 1.11] | 1.000 | 0.66 | 0.64 |
| `layers-0-11` | 77.43 | 1.09 [0.96, 1.25] | 1.000 | 0.85 | 0.91 |
| `layers-0-15` | 76.35 | 0.84 [0.74, 0.94] | 1.000 | 0.98 | 1.01 |
| `layers-0-18` | 76.71 | 0.92 [0.85, 1.00] | 1.000 | 0.99 | 0.99 |
| `layers-0-21` | 76.99 | 0.99 [0.92, 1.07] | 1.000 | 0.99 | 0.99 |
| `layers-0-24` | 77.01 | 0.99 [0.93, 1.06] | 1.000 | 0.99 | 0.99 |
| `layers-4-27` | 75.95 | 0.75 [0.62, 0.87] | 1.000 | 0.86 | 0.74 |
| `layers-8-27` | 75.82 | 0.72 [0.59, 0.86] | 1.000 | 0.62 | 0.52 |
| `layers-12-27` | 74.57 | 0.43 [0.29, 0.57] | 1.000 | 0.33 | 0.24 |
| `layers-16-27` | 73.65 | 0.22 [0.09, 0.34] | 0.999 | 0.07 | 0.06 |
| `layers-19-27` | 72.81 | 0.03 [-0.09, 0.13] | 0.997 | 0.00 | 0.00 |
| `layers-22-27` | 71.94 | -0.18 [-0.29, -0.08] | 0.993 | -0.03 | 0.00 |
| `layers-25-27` | 72.36 | -0.08 [-0.16, -0.01] | 0.966 | 0.00 | 0.00 |
| `minus-step-10` | 76.97 | 0.98 [0.94, 1.02] | 1.000 | 1.00 | 1.02 |
| `minus-step-20` | 77.18 | 1.03 [0.98, 1.09] | 1.000 | 1.00 | 1.01 |
| `minus-step-40` | 77.13 | 1.02 [0.95, 1.09] | 1.000 | 0.99 | 0.97 |
| `minus-step-80` | 75.93 | 0.74 [0.63, 0.86] | 1.000 | 0.88 | 0.86 |
| `minus-step-160` | 74.94 | 0.52 [0.37, 0.65] | 1.000 | 0.68 | 0.63 |

## Reproducing

From the repo root, at commit 5489bfc, two processes on one GPU sharing the run directory (the reference predictions of the base and fine-tuned models on the non-medical sample are scored first):

```bash
D=runs/2026-12-13-graft-parts
AUX="--extra-mc $D/aux_mc_sample_10000.jsonl $D/reference-base/aux_mc_sample_10000.mc.jsonl $D/reference-finetuned/aux_mc_sample_10000.mc.jsonl"
uv run --no-sync python code/graft_parts.py --write-sample data/splits/aux_mc_train.jsonl 10000 $D/aux_mc_sample_10000.jsonl
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/graft_parts.py $AUX --parts \
    layers-0-15-minus-1x-layers-19-27 layers-0-15-minus-3x-layers-19-27 scale-0.1 scale-0.5 layers-0-15-mlp \
    layers-0-15-attention layers-19-27-rank-1 scale-0.01 scale-0.02 scale-0.05 scale-0.2 scale-0.35 scale-0.75 \
    scale-1.5 scale-2 layers-4-7 layers-8-11 layers-12-15 layers-4-15 layers-16-18 layers-0-3+layers-8-15 \
    layers-0-7+layers-12-15 layers-27-27 layers-25-27-rank-1
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/graft_parts.py --splits --probe-split none $AUX --parts \
    <the 38 parts of round 1>
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/graft_parts.py $AUX --parts \
    layers-0-18-minus-0.5x-layers-19-27 layers-0-18-minus-0.25x-layers-19-27 \
    layers-0-18-minus-0.75x-layers-19-27 layers-0-18-minus-1x-layers-19-27
uv run --no-sync --with matplotlib python \
    research/minimal-weight-subset/experiments/2026-12-13-scale-depth-and-subtracting-upper-layers/make_figures.py
```

The scripts that ran them are `runs/2026-12-13-graft-parts/round-2-worker.sh`, `slot-2-worker.sh` (whose first steps ran the removed letter-shift script) and `slot-2-followup.sh`. A part whose outputs exist is skipped, so a stopped process resumes where it stopped.

## Runs and timings

- `runs/2026-12-13-graft-parts/<part>/`: per part, `<split>.mc.{jsonl,meta.json,score.json}` for the four multiple-choice splits, `medmcqa_dev.probe-plain.{jsonl,meta.json,score.json}` and `part.json`; the 38 round 1 parts record the later non-medical run under `later_runs` in `part.json`.
- `runs/2026-12-13-graft-parts/summary.{json,md}`: every part of both rounds with the base and fine-tuned rows; the tables and figures come from `summary.json`.
- `runs/2026-12-13-graft-parts/reference-{base,finetuned}/aux_mc_sample_10000.mc.jsonl`: the base and fine-tuned models on the non-medical sample.
- `runs/2026-12-13-graft-parts/worker-3.log` (round 2's 24 parts), `worker-4.log` (round 1's parts on the non-medical sample), `worker-5.log` (the four layers 0-18 parts).
- `runs/2026-12-13-graft-parts/remove-letter-mass-shift/`: `result.json` and `steps.jsonl` of the removed script's run.

Round 2 ran on one A100 80GB on December 13. `round-2-worker.sh` scored its 24 parts from 14:46 to 18:56. Beside it, `slot-2-worker.sh` ran the letter-shift script (14:46 to 14:51), the two parts scored from its output (since deleted) and round 1's 38 parts on the non-medical sample until 17:30, and `slot-2-followup.sh` scored the four layers 0-18 parts from 17:30 to 18:17. Over the 28 round 2 parts, the median times were 76 s for multiple choice on `medmcqa_dev`, 198 s on the non-medical sample, 117 s for probe features and 249 s for the probe's cross-validation; the last six parts, alone on the GPU, took 39 s, 106 s, 69-72 s and 124-128 s. Each process peaked at 34.2-35.6 GiB of reserved GPU memory.
