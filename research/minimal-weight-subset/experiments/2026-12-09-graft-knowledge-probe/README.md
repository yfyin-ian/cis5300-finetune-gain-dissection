# Knowledge probe on the magnitude grafts

Question: when a magnitude graft recovers part of the multiple-choice gain, does it also recover the knowledge gain, as measured by the knowledge probe?

Conclusion: probe recovery tracks multiple-choice recovery and stays slightly below it. On `medmcqa_dev` it is 0.00, 0.01, 0.04, 0.22 and 0.83 at budgets 1e-5 to 1e-1, against 0.00, 0.00, 0.06, 0.31 and 0.91 for multiple choice. At 1e-2 and 1e-1, multiple-choice recovery is higher by 0.09 [0.04, 0.13] and 0.08 [0.03, 0.13]. On test at 1e-1, probe recovery is 0.81 and the gap is 0.10 [0.05, 0.14]. So a small unscaled graft does not bring the knowledge gain: 1% of the parameters brings about a fifth of it, and 10% about five sixths. The same 1% of the entries multiplied by 8 bring 97% of it on test (`../2026-12-16-rescaled-grafts/`), so the unscaled graft has the entries it needs and lacks the scale.

The smallest grafts change only the answer format in the narrow sense. At 1e-3 the mean probability on A-D rises from 0.837 to 0.992 (table in `../2026-11-18-magnitude-grafting/`), while the probe moves 0.6 points and multiple choice 1.2. The fine-tune's first 20 steps do the same (`../../../format-vs-knowledge/experiments/2026-12-09-knowledge-probe/`): the letters take the probability mass and the probe stays flat. The largest entries of the update lean mildly toward format. The share of a graft's multiple-choice gain that also shows on the probe is 0.48 [0.38, 0.59] at 1e-2 and 0.62 [0.57, 0.66] at 1e-1, against 0.68 [0.63, 0.72] for the full fine-tune.

## Setup

**Grafts.** The grafts of `../2026-11-18-magnitude-grafting/`: the Nov 18 fine-tune (`checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32`) grafted onto `Qwen/Qwen3-1.7B` at budgets 1e-5, 1e-4, 1e-3, 1e-2 and 1e-1. The largest entries of |theta_ft - theta_base| are ranked over all parameters, and each graft is built in fp32 and cast to bf16. `code/probe_grafts.py` rebuilds each graft with `code/graft.py`'s functions, so it is the same model that run scored. At budget 1.0 its probe features equal those of the saved bf16 checkpoint exactly.

**Probe.** Every graft gets its own probe, fitted by the procedure in `docs/requirements/knowledge-probe.md`: `plain` input (`Question: ...\nAnswer: <option>`), last-token hidden states of all 28 layers, and nested 5-fold cross-validation on `medmcqa_dev` choosing the layer and lambda. The probes of the base and fine-tuned models were fitted earlier, in `../../../format-vs-knowledge/experiments/2026-12-09-knowledge-probe/`, and are reused here (`runs/2026-12-09-knowledge-probe/{base,finetuned}/`).

**Test.** Only the budget selected in `runs/2026-11-18-graft-magnitude/selection.json` (1e-1) is scored on `medmcqa_test`. Its probe is fitted on the graft's `medmcqa_dev` features, with the layer and lambda chosen on an inner 20% of dev, and then predicts test. The base and fine-tuned test scores come from the same transfer.

**Scoring.** `code/score.py` gives accuracy with a 95% bootstrap CI, the difference to the base model and the gain recovery `(acc - acc_base) / (acc_ft - acc_base)`, each with a paired 95% bootstrap CI (10,000 resamples, seed 5300). Multiple-choice numbers are from `runs/2026-11-18-graft-magnitude/`. `recovery_gap.py` uses the same resamples to compare the two recoveries of each graft.

## Dev results

`medmcqa_dev`, n = 16,947. Accuracy in percent with 95% CI; the probe difference to the base model is in points. Recovery has its paired 95% CI.

| System | Multiple choice | MC recovery | Probe | Probe − base | Probe recovery |
| --- | --- | --- | --- | --- | --- |
| Base | 46.72 [45.96, 47.48] | | 41.97 [41.22, 42.71] | | |
| Graft 1e-5 | 46.71 [45.96, 47.47] | -0.000 [-0.001, 0.000] | 42.04 [41.29, 42.79] | 0.06 [-0.18, 0.31] | 0.005 [-0.014, 0.024] |
| Graft 1e-4 | 46.77 [46.03, 47.52] | 0.003 [-0.007, 0.012] | 42.09 [41.35, 42.84] | 0.12 [-0.07, 0.31] | 0.009 [-0.005, 0.023] |
| Graft 1e-3 | 47.97 [47.22, 48.72] | 0.065 [0.046, 0.084] | 42.54 [41.80, 43.28] | 0.57 [0.25, 0.88] | 0.043 [0.019, 0.067] |
| Graft 1e-2 | 52.69 [51.94, 53.44] | 0.309 [0.280, 0.337] | 44.85 [44.10, 45.61] | 2.88 [2.35, 3.39] | 0.220 [0.183, 0.256] |
| Graft 1e-1 | 64.33 [63.60, 65.06] | 0.910 [0.886, 0.933] | 52.84 [52.09, 53.57] | 10.86 [10.11, 11.62] | 0.830 [0.787, 0.871] |
| Fine-tuned | 66.08 [65.35, 66.80] | | 55.07 [54.31, 55.83] | 13.09 | |

## Test results (budget 1e-1)

`medmcqa_test`, n = 16,852. The graft's probe chose layer 19 and lambda 0.1 on dev.

| System | Multiple choice | MC recovery | Probe | Probe − base | Probe recovery |
| --- | --- | --- | --- | --- | --- |
| Base | 46.13 [45.38, 46.89] | | 40.60 [39.85, 41.34] | | |
| Graft 1e-1 | 64.22 [63.50, 64.95] | 0.911 [0.887, 0.934] | 51.65 [50.91, 52.39] | 11.05 [10.28, 11.85] | 0.812 [0.773, 0.852] |
| Fine-tuned | 66.00 [65.27, 66.72] | | 54.21 [53.48, 54.97] | 13.61 | |

## Multiple-choice and probe recovery compared

From `recovery_gap.py`, with one paired bootstrap over items for all six prediction files of a split. Gap is MC recovery minus probe recovery. Share is the graft's probe gain divided by its multiple-choice gain, both in points: the part of the multiple-choice gain that also shows on the probe. For the fine-tuned model, share is its own probe gain over its own multiple-choice gain.

| Split | System | Gap (MC − probe) | Share |
| --- | --- | --- | --- |
| medmcqa_dev | Graft 1e-3 | 0.022 [-0.009, 0.052] | 0.45 [0.19, 0.79] |
| medmcqa_dev | Graft 1e-2 | 0.089 [0.044, 0.135] | 0.48 [0.38, 0.59] |
| medmcqa_dev | Graft 1e-1 | 0.080 [0.033, 0.127] | 0.62 [0.57, 0.66] |
| medmcqa_dev | Fine-tuned | | 0.68 [0.63, 0.72] |
| medmcqa_test | Graft 1e-1 | 0.099 [0.054, 0.143] | 0.61 [0.56, 0.66] |
| medmcqa_test | Fine-tuned | | 0.69 [0.64, 0.73] |

Budgets 1e-5 and 1e-4 are left out: their multiple-choice gain is zero within its CI, so the share has no stable value.

## Layers chosen

Layer and lambda chosen in the five outer folds on `medmcqa_dev`. Layers are counted from 1.

| System | Layers chosen | Lambda |
| --- | --- | --- |
| Base | 18, 19, 18, 18, 19 | 1, 0.1, 0.1, 0.1, 0.1 |
| Graft 1e-5 | 18, 19, 18, 18, 19 | 1, 0.1, 0.1, 1, 0.1 |
| Graft 1e-4 | 18, 19, 18, 18, 19 | 1, 0.1, 0.1, 0.1, 0.1 |
| Graft 1e-3 | 18, 19, 18, 18, 19 | 1, 0.1, 0.1, 1, 0.1 |
| Graft 1e-2 | 17, 19, 18, 18, 18 | 0.1, 0.1, 0.1, 1, 0.1 |
| Graft 1e-1 | 18, 19, 18, 19, 21 | 0.1, 0.1, 0.1, 0.1, 0.1 |
| Fine-tuned | 18, 20, 17, 18, 21 | 0.1, 1, 1, 0.1, 1 |

## Reproducing

From the repo root, on one GPU:

```bash
bash research/minimal-weight-subset/experiments/2026-12-09-graft-knowledge-probe/run.sh <gpu index>
uv run --no-sync python research/minimal-weight-subset/experiments/2026-12-09-graft-knowledge-probe/recovery_gap.py
```

`run.sh` extracts the five grafts' features on `medmcqa_dev`, cross-validates each probe, then extracts the selected graft on `medmcqa_test` and scores it by transfer. Finally it writes the `score.py` results. Each feature cache in `/tmp/knowledge-probe-features/graft-<budget>/` (7.24 GiB) is deleted once it has been scored. `recovery_gap.py` runs on the CPU in seconds.

## Runs and timings

- `runs/2026-12-09-graft-probe/graft-<budget>/`: `medmcqa_dev.probe-plain.{jsonl,meta.json,score.json}` for the five budgets. `graft-1e-1/` also holds `medmcqa_test.probe-plain.from-medmcqa_dev.{jsonl,meta.json,score.json}`.
- `runs/2026-12-09-graft-probe/recovery_gap.json`: the comparison table above.
- `runs/2026-12-09-graft-probe/run.log`, `gpu1-memory.log`: the run's output and the card's memory use per process every 5 seconds.

The run shared an A100 80GB with another lane's probe jobs and took 59 minutes (22:28 to 23:27, Dec 9). Building one graft took 18-47 s. Extracting one split took 2.5-3.6 minutes, one cross-validation 4.7-8.9 minutes and the transfer 80 s. The extraction process peaked at 23,346 MiB on the card. Alone on a card, the timings in `docs/requirements/knowledge-probe.md` apply.
