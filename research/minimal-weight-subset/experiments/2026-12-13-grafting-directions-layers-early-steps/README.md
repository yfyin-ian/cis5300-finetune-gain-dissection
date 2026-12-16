# Grafting random entries, singular directions, layer ranges and the update without its first steps

Question: which parts of the Nov 18 update, other than its largest entries, carry the multiple-choice gain, the knowledge gain measured by the probe, and the shift of probability onto the letters A-D?

Conclusion: the gain depends first on how far a graft moves the model along the update, and at 1% of the entries or fewer also on which entries it keeps. It is spread over many singular directions, it sits in layers 0-15, and the shift of probability onto A-D happens under almost any part of the update. On `medmcqa_dev`:

1. **Scale matters most; the choice of entries matters when few are kept.** A random 10% of the entries, rescaled ×10 as DARE does (Yu et al., 2024, arXiv 2311.03099), recovers 0.98 of the multiple-choice gain and 1.01 of the probe gain; a random 1% rescaled ×100 recovers 0.87 and 0.78. The same subsets without rescaling recover 0.29 / 0.16 and 0.06 / 0.01, and the largest 10% and 1% of the entries (`../2026-12-09-graft-knowledge-probe/`, unrescaled) recover 0.91 / 0.83 and 0.31 / 0.22. So the earlier finding that magnitude grafting needs 10% of the parameters holds for unscaled grafts only. With the largest entries scaled as well (`../2026-12-16-rescaled-grafts/`), they recover 0.96 of the multiple-choice gain at 1%, more than random entries at any factor tried, and about the same as random entries at 10%.
2. **The gain is spread over many directions.** Giving every block matrix the rank-1 approximation of its update (1,211,392 stored numbers, 0.07% of N) recovers 0.20 / 0.29; rank 16 (1.0% of N) recovers 0.60 / 0.58 and rank 256 (16%) 0.93 / 0.90. The update without the top 64 directions of each matrix still recovers 0.64 / 0.46.
3. **By depth, the gain is in layers 0-15.** The update of layers 0-15 alone recovers 0.98 / 1.01. The update of layers 19-27 alone raises the mean probability on A-D from 0.837 to 0.997 and recovers 0.00 / 0.00. The embedding and final norm alone recover 0.05 / 0.04 with a mean probability on A-D of 0.906; the blocks alone recover 1.00 / 0.99.
4. **The shift onto A-D is not located in one part, and the early steps are not needed for it.** The mean probability on A-D is 0.998 or more on `medmcqa_dev` under 33 of the 38 parts. The exceptions are the embedding (0.906), layers 25-27 (0.962), the unrescaled random 1% (0.984), layers 22-27 (0.993) and layers 19-27 (0.997). Removing the update of the first 10, 20 or 40 steps leaves the fine-tune's result: multiple-choice recovery 1.00, 1.00 and 0.99, probe recovery 1.02, 1.01 and 0.97, mean probability on A-D 1.000. On `mmlu_nonmed_dev` the same parts and three more stay further below 1: the embedding 0.814, layers 25-27 0.848, the unrescaled random 1% 0.873, layers 22-27 0.895, layers 19-27 0.919, layers 16-27 0.975 and rank 1 0.984.
5. **Multiple-choice and probe recovery move together.** Across the 38 parts their correlation is 0.98. The largest gaps toward the probe are rank 1 (0.20 MC, 0.29 probe) and layers 0-11 (0.85, 0.91); rank 2 to rank 256 lean the other way, by 0.01 to 0.07. The largest gaps toward multiple choice are the update without its top directions: without the top 16, 0.79 against 0.56, and without the top 64, 0.64 against 0.46.

The base model's mean probability on A-D on `medmcqa_dev` is 0.837, but its median is 0.999 (`runs/2026-11-18-base-model/medmcqa_dev.mc.meta.json`): most items already put nearly all probability on the letters, and the mean is pulled down by a minority that do not. The snapshot at step 10, in bf16, differs from the base model in 3.77% of its entries (64,939,944 of 1,720,574,976; `runs/2026-12-13-graft-parts/snapshot-differences.json`).

## Setup

**Update.** Δ = θ_ft − θ_base, with θ_ft the fp32 master weights of the Nov 18 fine-tune (`checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32`) and θ_base `Qwen/Qwen3-1.7B`. N = 1,720,574,976; the tied embedding and LM head count once. Each part is built as θ_base + part(Δ) in fp32 and cast to bf16, the precision every model is scored in.

**Parts** (`code/graft_parts.py`, described in `docs/requirements/grafting.md`):

- `random-1e-1`, `random-1e-2`: a uniformly random 10% or 1% of all entries (seed 5300) take the fine-tuned value. `-rescaled`: the same entries take θ_base + Δ / f.
- `blocks`: the update of the 28 transformer blocks; `embedding`: the update of the tied embedding and final norm.
- `rank-<r>`: every matrix in the blocks takes the best rank-r approximation of its update (fp32 SVD); the blocks' norm weights take their whole update. `rank-rest-<r>`: each matrix takes its update minus that approximation.
- `layers-<a>-<b>`: the whole update of blocks a to b (counted from 0).
- `minus-step-<n>`: θ_ft minus the update of the bf16 snapshot after n optimizer steps of the same fine-tune (`checkpoints/2026-12-09-qwen3-1.7b-medmcqa-snapshots/steps/`).

"Stored numbers" counts the entries a part changes, or for `rank-<r>` the r × (rows + columns) numbers of the factors plus the norm entries.

**Scoring.** Each part is scored in multiple choice on `medmcqa_dev` (16,947 items), `medqa_dev` (1,000) and `mmlu_nonmed_dev` (1,301), with accuracy and the mean probability on A-D at the answer position. The knowledge probe is refitted for each part on `medmcqa_dev` by the procedure in `docs/requirements/knowledge-probe.md` (plain input, nested 5-fold cross-validation over layer and lambda). Recovery is (acc − acc_base) / (acc_ft − acc_base) from `code/score.py`, with a paired 95% bootstrap CI (10,000 resamples, seed 5300); base and fine-tuned references are `runs/2026-11-18-base-model`, `runs/2026-11-18-finetuned` and `runs/2026-12-09-knowledge-probe/{base,finetuned}`.

## Dev results

`medmcqa_dev`, n = 16,947. Accuracy in percent; recovery with its paired 95% CI; mass is the mean probability on A-D.

| Part | Stored numbers (share of N) | MC accuracy | MC recovery | Mass on A-D | Probe accuracy | Probe recovery |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0 (0.00%) | 46.72 | 0.00 | 0.837 | 41.97 | 0.00 |
| finetuned | 1,720,574,976 (100.0%) | 66.08 | 1.00 | 1.000 | 55.07 | 1.00 |
| random-1e-1 | 172,057,498 (10.0%) | 52.25 | 0.29 [0.26, 0.31] | 1.000 | 44.10 | 0.16 [0.13, 0.20] |
| random-1e-1-rescaled | 172,057,498 (10.0%) | 65.72 | 0.98 [0.97, 1.00] | 1.000 | 55.15 | 1.01 [0.97, 1.05] |
| random-1e-2 | 17,205,750 (1.0%) | 47.78 | 0.06 [0.04, 0.07] | 0.984 | 42.17 | 0.01 [-0.00, 0.03] |
| random-1e-2-rescaled | 17,205,750 (1.0%) | 63.49 | 0.87 [0.84, 0.89] | 1.000 | 52.21 | 0.78 [0.74, 0.83] |
| blocks | 1,409,408,000 (81.9%) | 66.05 | 1.00 [0.99, 1.01] | 1.000 | 54.91 | 0.99 [0.95, 1.02] |
| embedding | 311,166,976 (18.1%) | 47.71 | 0.05 [0.04, 0.07] | 0.906 | 42.44 | 0.04 [0.00, 0.07] |
| rank-1 | 1,211,392 (0.07%) | 50.65 | 0.20 [0.17, 0.24] | 1.000 | 45.82 | 0.29 [0.25, 0.34] |
| rank-2 | 2,300,928 (0.13%) | 53.52 | 0.35 [0.32, 0.38] | 1.000 | 46.39 | 0.34 [0.29, 0.38] |
| rank-4 | 4,480,000 (0.26%) | 55.84 | 0.47 [0.44, 0.50] | 1.000 | 47.29 | 0.41 [0.36, 0.45] |
| rank-8 | 8,838,144 (0.51%) | 57.40 | 0.55 [0.52, 0.58] | 1.000 | 48.67 | 0.51 [0.47, 0.56] |
| rank-16 | 17,554,432 (1.0%) | 58.33 | 0.60 [0.57, 0.63] | 1.000 | 49.50 | 0.58 [0.53, 0.62] |
| rank-32 | 34,987,008 (2.0%) | 59.80 | 0.68 [0.65, 0.70] | 1.000 | 50.75 | 0.67 [0.63, 0.72] |
| rank-64 | 69,852,160 (4.1%) | 61.63 | 0.77 [0.75, 0.79] | 1.000 | 51.48 | 0.73 [0.68, 0.77] |
| rank-128 | 139,582,464 (8.1%) | 63.16 | 0.85 [0.83, 0.87] | 1.000 | 52.65 | 0.82 [0.77, 0.86] |
| rank-256 | 279,043,072 (16.2%) | 64.70 | 0.93 [0.91, 0.95] | 1.000 | 53.75 | 0.90 [0.86, 0.94] |
| rank-rest-1 | 1,409,408,000 (81.9%) | 64.42 | 0.91 [0.89, 0.94] | 1.000 | 53.85 | 0.91 [0.86, 0.95] |
| rank-rest-4 | 1,409,408,000 (81.9%) | 63.57 | 0.87 [0.84, 0.90] | 1.000 | 51.66 | 0.74 [0.70, 0.79] |
| rank-rest-16 | 1,409,408,000 (81.9%) | 61.92 | 0.79 [0.76, 0.81] | 1.000 | 49.28 | 0.56 [0.51, 0.60] |
| rank-rest-64 | 1,409,408,000 (81.9%) | 59.14 | 0.64 [0.61, 0.67] | 1.000 | 48.05 | 0.46 [0.42, 0.51] |
| layers-0-3 | 201,344,000 (11.7%) | 55.20 | 0.44 [0.41, 0.47] | 1.000 | 47.12 | 0.39 [0.35, 0.44] |
| layers-0-7 | 402,688,000 (23.4%) | 59.56 | 0.66 [0.64, 0.69] | 0.999 | 50.39 | 0.64 [0.60, 0.69] |
| layers-0-11 | 604,032,000 (35.1%) | 63.13 | 0.85 [0.82, 0.87] | 0.999 | 53.84 | 0.91 [0.87, 0.95] |
| layers-0-15 | 805,376,000 (46.8%) | 65.60 | 0.98 [0.96, 0.99] | 0.998 | 55.23 | 1.01 [0.97, 1.06] |
| layers-0-18 | 956,384,000 (55.6%) | 65.87 | 0.99 [0.97, 1.01] | 0.999 | 54.97 | 0.99 [0.96, 1.03] |
| layers-0-21 | 1,107,392,000 (64.4%) | 65.97 | 0.99 [0.98, 1.01] | 0.999 | 54.91 | 0.99 [0.95, 1.02] |
| layers-0-24 | 1,258,400,000 (73.1%) | 65.81 | 0.99 [0.97, 1.00] | 1.000 | 54.91 | 0.99 [0.95, 1.02] |
| layers-4-27 | 1,208,064,000 (70.2%) | 63.38 | 0.86 [0.83, 0.89] | 1.000 | 51.71 | 0.74 [0.70, 0.79] |
| layers-8-27 | 1,006,720,000 (58.5%) | 58.72 | 0.62 [0.59, 0.65] | 1.000 | 48.78 | 0.52 [0.47, 0.56] |
| layers-12-27 | 805,376,000 (46.8%) | 53.15 | 0.33 [0.30, 0.36] | 1.000 | 45.14 | 0.24 [0.20, 0.28] |
| layers-16-27 | 604,032,000 (35.1%) | 48.05 | 0.07 [0.04, 0.10] | 0.999 | 42.76 | 0.06 [0.02, 0.09] |
| layers-19-27 | 453,024,000 (26.3%) | 46.75 | 0.00 [-0.02, 0.03] | 0.997 | 41.97 | 0.00 [0.00, 0.00] |
| layers-22-27 | 302,016,000 (17.6%) | 46.08 | -0.03 [-0.06, -0.01] | 0.993 | 41.97 | 0.00 [0.00, 0.00] |
| layers-25-27 | 151,008,000 (8.8%) | 46.73 | 0.00 [-0.01, 0.02] | 0.962 | 41.97 | 0.00 [0.00, 0.00] |
| minus-step-10 | 1,720,574,976 (100.0%) | 66.09 | 1.00 [0.99, 1.01] | 1.000 | 55.31 | 1.02 [1.00, 1.04] |
| minus-step-20 | 1,720,574,976 (100.0%) | 66.10 | 1.00 [0.99, 1.01] | 1.000 | 55.16 | 1.01 [0.98, 1.04] |
| minus-step-40 | 1,720,574,976 (100.0%) | 65.89 | 0.99 [0.97, 1.01] | 1.000 | 54.72 | 0.97 [0.94, 1.01] |
| minus-step-80 | 1,720,574,976 (100.0%) | 63.81 | 0.88 [0.86, 0.91] | 1.000 | 53.22 | 0.86 [0.82, 0.90] |
| minus-step-160 | 1,720,574,976 (100.0%) | 59.92 | 0.68 [0.65, 0.71] | 1.000 | 50.16 | 0.63 [0.58, 0.67] |

The other two dev splits. Their gains are small (5.9 points on `medqa_dev`, 3.0 on `mmlu_nonmed_dev`), so their recovery intervals are wide.

| Part | medqa_dev MC accuracy | medqa_dev MC recovery | medqa_dev mass | mmlu_nonmed_dev MC accuracy | mmlu_nonmed_dev MC recovery | mmlu_nonmed_dev mass |
| --- | --- | --- | --- | --- | --- | --- |
| base | 42.70 | 0.00 | 0.751 | 54.73 | 0.00 | 0.757 |
| finetuned | 48.60 | 1.00 | 1.000 | 57.72 | 1.00 | 1.000 |
| random-1e-1 | 44.70 | 0.34 [-0.03, 0.82] | 1.000 | 56.80 | 0.69 [-0.07, 2.05] | 1.000 |
| random-1e-1-rescaled | 49.60 | 1.17 [0.95, 1.68] | 1.000 | 56.88 | 0.72 [-0.29, 1.06] | 1.000 |
| random-1e-2 | 43.00 | 0.05 [-0.26, 0.31] | 0.970 | 55.42 | 0.23 [-0.29, 1.01] | 0.873 |
| random-1e-2-rescaled | 46.10 | 0.58 [-0.06, 0.96] | 1.000 | 54.80 | 0.03 [-3.00, 0.65] | 1.000 |
| blocks | 48.50 | 0.98 [0.79, 1.19] | 1.000 | 57.42 | 0.90 [0.38, 1.30] | 1.000 |
| embedding | 42.80 | 0.02 [-0.21, 0.20] | 0.857 | 55.19 | 0.15 [-0.24, 0.78] | 0.814 |
| rank-1 | 45.80 | 0.53 [0.01, 1.12] | 1.000 | 55.73 | 0.33 [-0.75, 1.21] | 0.984 |
| rank-2 | 47.60 | 0.83 [0.40, 1.69] | 1.000 | 57.26 | 0.85 [0.12, 2.50] | 0.999 |
| rank-4 | 48.80 | 1.03 [0.63, 2.06] | 1.000 | 57.88 | 1.05 [0.44, 2.82] | 1.000 |
| rank-8 | 49.20 | 1.10 [0.69, 2.15] | 1.000 | 57.34 | 0.87 [0.20, 2.00] | 1.000 |
| rank-16 | 50.30 | 1.29 [0.88, 2.44] | 1.000 | 57.42 | 0.90 [0.23, 2.00] | 1.000 |
| rank-32 | 51.10 | 1.42 [1.03, 2.58] | 1.000 | 57.34 | 0.87 [0.25, 1.78] | 1.000 |
| rank-64 | 50.10 | 1.25 [0.93, 2.07] | 1.000 | 57.49 | 0.92 [0.37, 1.75] | 1.000 |
| rank-128 | 49.80 | 1.20 [0.91, 1.89] | 1.000 | 57.19 | 0.82 [0.09, 1.30] | 1.000 |
| rank-256 | 49.70 | 1.19 [0.92, 1.80] | 1.000 | 57.03 | 0.77 [-0.06, 1.13] | 1.000 |
| rank-rest-1 | 49.80 | 1.20 [0.83, 2.10] | 1.000 | 57.26 | 0.85 [-0.14, 1.92] | 1.000 |
| rank-rest-4 | 48.90 | 1.05 [0.64, 1.91] | 1.000 | 56.96 | 0.74 [-0.20, 1.73] | 1.000 |
| rank-rest-16 | 47.50 | 0.81 [0.40, 1.55] | 1.000 | 57.80 | 1.03 [0.38, 3.00] | 1.000 |
| rank-rest-64 | 46.80 | 0.69 [0.30, 1.41] | 1.000 | 56.57 | 0.62 [-0.22, 1.80] | 1.000 |
| layers-0-3 | 45.30 | 0.44 [-0.04, 0.97] | 1.000 | 57.57 | 0.95 [0.26, 3.00] | 1.000 |
| layers-0-7 | 47.30 | 0.78 [0.34, 1.42] | 1.000 | 57.96 | 1.08 [0.42, 3.22] | 1.000 |
| layers-0-11 | 49.60 | 1.17 [0.79, 2.06] | 1.000 | 57.26 | 0.85 [0.06, 2.00] | 1.000 |
| layers-0-15 | 49.00 | 1.07 [0.77, 1.60] | 1.000 | 57.80 | 1.03 [0.50, 2.07] | 1.000 |
| layers-0-18 | 48.60 | 1.00 [0.75, 1.37] | 1.000 | 58.11 | 1.13 [0.72, 2.18] | 1.000 |
| layers-0-21 | 50.10 | 1.25 [1.01, 1.92] | 0.999 | 57.57 | 0.95 [0.33, 1.58] | 1.000 |
| layers-0-24 | 49.00 | 1.07 [0.84, 1.47] | 1.000 | 57.42 | 0.90 [0.33, 1.37] | 1.000 |
| layers-4-27 | 50.00 | 1.24 [0.88, 2.18] | 1.000 | 56.73 | 0.67 [-0.33, 1.54] | 1.000 |
| layers-8-27 | 48.90 | 1.05 [0.66, 2.00] | 1.000 | 57.11 | 0.79 [-0.07, 2.04] | 1.000 |
| layers-12-27 | 43.00 | 0.05 [-0.72, 0.44] | 1.000 | 56.26 | 0.51 [-0.63, 1.50] | 1.000 |
| layers-16-27 | 44.00 | 0.22 [-0.26, 0.69] | 0.999 | 55.42 | 0.23 [-0.86, 1.15] | 0.975 |
| layers-19-27 | 43.20 | 0.08 [-0.40, 0.50] | 0.989 | 54.80 | 0.03 [-1.00, 0.64] | 0.919 |
| layers-22-27 | 43.00 | 0.05 [-0.37, 0.38] | 0.979 | 53.65 | -0.36 [-2.33, 0.04] | 0.895 |
| layers-25-27 | 42.90 | 0.03 [-0.19, 0.25] | 0.907 | 54.11 | -0.21 [-1.43, 0.11] | 0.848 |
| minus-step-10 | 48.70 | 1.02 [0.88, 1.19] | 1.000 | 57.26 | 0.85 [0.25, 1.08] | 1.000 |
| minus-step-20 | 49.10 | 1.08 [0.91, 1.39] | 1.000 | 57.34 | 0.87 [0.27, 1.27] | 1.000 |
| minus-step-40 | 49.40 | 1.14 [0.92, 1.59] | 1.000 | 56.80 | 0.69 [-0.56, 1.07] | 1.000 |
| minus-step-80 | 47.40 | 0.80 [0.36, 1.28] | 1.000 | 57.03 | 0.77 [-0.10, 1.59] | 1.000 |
| minus-step-160 | 44.90 | 0.37 [-0.39, 0.81] | 1.000 | 56.34 | 0.54 [-0.75, 1.41] | 0.999 |

## Reproducing

From the repo root, at commit 9d45364, two workers on one GPU sharing the run directory:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/graft_parts.py --parts \
    blocks random-1e-1 rank-16 rank-rest-16 layers-0-11 minus-step-20 random-1e-1-rescaled rank-1 rank-4 rank-64 \
    rank-256 rank-rest-4 layers-0-3 layers-0-15 layers-0-21 layers-12-27 layers-19-27 layers-25-27 minus-step-80
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python code/graft_parts.py --parts \
    embedding random-1e-2 rank-8 rank-rest-1 layers-16-27 minus-step-10 random-1e-2-rescaled rank-2 rank-32 rank-128 \
    rank-rest-64 layers-0-7 layers-0-18 layers-0-24 layers-4-27 layers-8-27 layers-22-27 minus-step-40 minus-step-160
uv run --no-sync python code/graft_parts.py --describe-snapshots step-10 step-20 step-40 --device cpu
```

A part whose outputs exist is skipped, so a stopped worker resumes where it stopped. The feature cache of each part (`/tmp/knowledge-probe-features/part-<label>/`, 7.24 GiB) is deleted after its probe is fitted.

## Runs and timings

- `runs/2026-12-13-graft-parts/<part>/`: `<split>.mc.{jsonl,meta.json,score.json}` for the three dev splits, `medmcqa_dev.probe-plain.{jsonl,meta.json,score.json}`, and `part.json` (stored numbers, timings, memory).
- `runs/2026-12-13-graft-parts/summary.{json,md}`: every finished part with the base and fine-tuned rows; the tables above come from `summary.json`.
- `runs/2026-12-13-graft-parts/snapshot-differences.json`: entries of the step-10, 20 and 40 snapshots that differ from the base model, per module type and layer.
- `runs/2026-12-13-graft-parts/worker-{1,2}.log`: the two workers' output.

The two workers shared one A100 80GB and scored the 38 parts in 2 hours 35 minutes (04:45 to 07:20, Dec 13). Per part, the median times were 63 s for multiple choice on `medmcqa_dev`, 111 s for probe features and 257 s for the probe's cross-validation; the first rank part of each worker spent 112-117 s on the SVDs of the 196 block matrices. Each worker peaked at 33.5-37.8 GiB of reserved GPU memory.
