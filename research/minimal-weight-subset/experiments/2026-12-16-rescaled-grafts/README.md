# Rescaled grafts: multiplying the kept entries by a factor

Question: magnitude grafting needed 10% of the update's entries to recover 91% of the MedMCQA multiple-choice (MC) gain. How much of that is because a graft keeps too few entries, and how much because the kept entries move the model too little?

Conclusion: mostly the second. Keeping the largest 1% of the entries and multiplying them by 8 recovers 96% of the MC gain and 97% of the knowledge-probe gain on `medmcqa_test`. This graft is 1.0 point more accurate than the unscaled 10% graft of Milestone 2 with a tenth of the entries, and 0.8 points below the fine-tuned model.

1. **Scaling does most of the work.** On `medmcqa_dev` the largest 1% recover 0.31 of the MC gain unscaled and 0.96 at ×8. A random 1% recovers 0.06 unscaled and 0.87 at ×100.
2. **Which entries are kept matters below 10%.** At the best factor tried for each, the largest entries and random entries recover 0.99 and 0.98 at 10%, 0.96 and 0.87 at 1%, and 0.80 and 0.53 at 0.1%.
3. **One quantity accounts for most of the differences:** how far a graft moves the model along the fine-tuning update. The rest of the graft, which points off the update, costs little until it is several times the size of the update.
4. **The best graft makes the fine-tuned model's mistakes.** For 76% of its errors the fine-tuned model gives the same wrong answer.

## Setup

**Grafts.** θ = θ_base + c · m · Δ, where Δ is the update of the Nov 18 fine-tune (fp32), m keeps a share f of its 1,720,574,976 entries and c is the factor. The mask is either the largest entries by |Δ|, as in `../2026-11-18-magnitude-grafting/`, or a uniformly random subset. For the random subset, c = 1/f is DARE (Yu et al., 2024, arXiv 2311.03099), which keeps the expected update unchanged. Grafts are built in fp32 and scored in bf16 (`code/rescale_graft.py`, `docs/requirements/rescaled-grafts.md`).

**Factors.** Largest entries: 2, 4, 8, 16 and 20.0 at 1%; 2, 3.07 and 4 at 10%; 4, 16, 32 and 64 at 0.1%. The values 20.0 and 3.07 restore the total absolute size of the update. Random entries: 25, 50, 100 and 200 at 1%; 10 at 10%; 30, 100, 300 and 1,000 at 0.1%; 10,000 at 0.01%. The unscaled grafts and the first random subset (seed 5300) come from earlier experiments; seeds 5301 and 5302 are new.

**Scoring.** MC and the knowledge probe as in `../2026-12-13-grafting-directions-layers-early-steps/`. Recovery is (acc − acc_base) / (acc_ft − acc_base), with paired 95% bootstrap intervals from `code/score.py`.

**What went to test.** The rule was written before any run (`runs/2026-12-16-rescaled-grafts/selection-rule.md`): at 1% and at 10%, the magnitude factor with the highest `medmcqa_dev` MC accuracy, plus seeds 5301 and 5302 of the random grafts at c = 1/f. The random factors other than 1/f, and ×32 at 0.1%, were added after these results were seen. They are scored on dev only.

## Test results

Accuracy in percent on `medmcqa_test` (16,852 items); recovery with its paired 95% interval.

| Model | Entries kept | MC accuracy | MC recovery | Probe accuracy | Probe recovery |
| --- | --- | --- | --- | --- | --- |
| Base | 0 | 46.13 | 0 | 40.60 | 0 |
| Largest 10%, unscaled (Milestone 2) | 172,057,498 | 64.22 | 0.91 [0.89, 0.93] | 51.65 | 0.81 |
| Largest 10%, ×2 | 172,057,498 | 65.64 | 0.98 [0.96, 1.00] | 54.18 | 1.00 [0.96, 1.04] |
| Random 10%, ×10, seed 5300 | 172,057,498 | 66.11 | 1.01 [0.99, 1.02] | 54.11 | 0.99 [0.97, 1.02] |
| Random 10%, ×10, seed 5301 | 172,057,498 | 65.56 | 0.98 [0.96, 0.99] | 54.04 | 0.99 [0.96, 1.01] |
| Random 10%, ×10, seed 5302 | 172,057,498 | 65.97 | 1.00 [0.98, 1.01] | 53.61 | 0.96 [0.92, 1.00] |
| **Largest 1%, ×8** | **17,205,750** | **65.18** | **0.96 [0.94, 0.98]** | **53.80** | **0.97 [0.94, 1.00]** |
| Random 1%, ×100, seed 5300 | 17,205,750 | 63.69 | 0.88 [0.86, 0.91] | 51.86 | 0.83 [0.78, 0.87] |
| Random 1%, ×100, seed 5301 | 17,205,750 | 63.95 | 0.90 [0.87, 0.92] | 50.92 | 0.76 [0.71, 0.81] |
| Random 1%, ×100, seed 5302 | 17,205,750 | 63.68 | 0.88 [0.86, 0.91] | 51.19 | 0.78 [0.73, 0.82] |
| Fine-tuned | 1,720,574,976 | 66.00 | 1 | 54.21 | 1 |

Paired MC differences of the largest 1% at ×8 on `medmcqa_test`, in points:

| Against | Difference [95% CI] |
| --- | --- |
| Largest 10%, unscaled | +0.96 [0.45, 1.47] |
| Random 1%, ×100, seeds 5300 / 5301 / 5302 | +1.49 [0.91, 2.05] / +1.23 [0.66, 1.78] / +1.50 [0.93, 2.06] |
| Fine-tuned | −0.82 [−1.27, −0.37] |

On the probe it leads the three random subsets by 1.9, 2.9 and 2.6 points; every interval is above 0.

MC recovery on the other two test sets:

| Model | MedQA test | Non-medical MMLU test |
| --- | --- | --- |
| Largest 1%, ×8 | 1.00 [0.82, 1.21] | 0.90 [0.82, 0.98] |
| Random 1%, ×100, three seeds | 0.72, 0.75, 0.73 | 0.68, 0.74, 0.76 |
| Largest 10%, ×2 | 0.87 [0.69, 1.04] | 0.98 [0.92, 1.05] |
| Random 10%, ×10, three seeds | 0.86, 1.02, 0.84 | 0.98, 0.99, 0.98 |

## How few entries are enough

![Recovery by share of entries kept](budget.png)

*`medmcqa_dev`. Each solid point is the best factor tried for that mask and share; the factor is printed beside it. Random 10% was run at ×10 only.*

The factor has to fit the mask and the share. At 1%, the largest entries recover 0.56, 0.83, 0.96, 0.60 and 0.26 at ×2, ×4, ×8, ×16 and ×20, and random entries 0.56, 0.81, 0.87 and 0.00 at ×25, ×50, ×100 and ×200. Two general rules fail on the sparse grafts. Restoring the total absolute size of the update (×20) overshoots for the largest entries. Multiplying by 1/f breaks random grafts at 0.1% and 0.01%, which score below the base model (recovery −0.64 and −1.05).

## Why scaling works

Split a graft g into the part along the update and the part off it:

- along = ⟨g, Δ⟩ / ‖Δ‖² = c × (share of ‖Δ‖² the mask keeps);
- off = the norm of the rest of g, divided by ‖Δ‖.

The scaled update θ_base + αΔ from `../2026-12-13-scale-depth-and-subtracting-upper-layers/` has along = α and off = 0, so it shows what movement along the update gives by itself.

![Recovery against the part along the update](along-off.png)

*`medmcqa_dev`. Filled marks: the part off the update is at most 3.2 times the update. Hollow marks: 4.9 times or more. Six overscaled grafts lie outside the frame: the largest 10% at ×4, the largest 1% at ×16 and ×20, random 1% at ×200, 0.1% at ×1,000 and 0.01% at ×10,000.*

Grafts with a small part off the update stay within 0.13 of the scaled update's recovery at the same distance along it, whichever entries they keep. This explains three results:

- **The unscaled 10% graft does well because its entries carry 56% of ‖Δ‖².** It sits at along = 0.56, where the scaled update recovers 0.87 and the graft 0.91. The unscaled 1% graft carries 13% and recovers 0.31.
- **The largest entries win at 1% because they need a smaller factor.** Both 1% grafts sit at along ≈ 1.0. The largest entries get there at ×8 with 2.7 times the update's size pointing off it; random entries need ×100 and carry 9.9 times.
- **Very sparse grafts fail when the part off the update dominates.** Random 0.1% at ×1,000 is also at along = 1.0, with a part off the update 32 times its size, and falls below the base model.

| Mask | Kept | Factor | Along | Off | MC recovery | Scaled update, MC | Probe recovery | Scaled update, probe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Largest | 10% | 1 | 0.56 | 0.50 | 0.91 | 0.87 | 0.83 | 0.73 |
| Largest | 10% | 2 | 1.11 | 0.99 | 0.99 | 0.98 | 1.05 | 0.99 |
| Random | 10% | 10 | 1.00 | 3.00 | 0.98 | 1.00 | 1.01 | 1.00 |
| Largest | 1% | 1 | 0.13 | 0.33 | 0.31 | 0.22 | 0.22 | 0.14 |
| Largest | 1% | 2 | 0.25 | 0.67 | 0.56 | 0.49 | 0.38 | 0.35 |
| Random | 1% | 25 | 0.25 | 2.49 | 0.56 | 0.48 | 0.39 | 0.35 |
| Largest | 1% | 4 | 0.51 | 1.33 | 0.83 | 0.84 | 0.69 | 0.68 |
| Random | 1% | 50 | 0.50 | 4.98 | 0.81 | 0.84 | 0.65 | 0.67 |
| Largest | 1% | 8 | 1.02 | 2.67 | 0.96 | 1.00 | 1.01 | 1.00 |
| Random | 1% | 100 | 1.00 | 9.95 | 0.87 | 1.00 | 0.78 | 1.00 |
| Largest | 0.1% | 32 | 0.77 | 4.90 | 0.80 | 0.97 | 0.66 | 0.97 |
| Random | 0.1% | 300 | 0.30 | 9.48 | 0.53 | 0.58 | 0.31 | 0.42 |
| Random | 0.1% | 1,000 | 1.00 | 31.61 | −0.64 | 1.00 | −0.82 | 1.00 |

All 27 grafts are in `runs/2026-12-16-rescaled-grafts/along_off.json`. The split was worked out after the results were in, so it describes these runs; a test of it would predict a new graft's recovery first.

## Format and knowledge

Scaling brings back both gains together: the largest 1% at ×8 recovers 0.96 of the MC gain and 0.97 of the probe gain on test. No share of entries here recovers the MC gain while leaving the probe gain behind, so the largest entries are not specifically the format part of the update.

## Error analysis

Multiple choice on `medmcqa_dev` (16,947 items), for the best graft (largest 1%, ×8) against its baseline (largest 1%, unscaled).

**How close each graft is to the fine-tuned model:**

| Model | Accuracy | Same answer as fine-tuned | Fine-tuning's newly correct items kept |
| --- | --- | --- | --- |
| Base | 46.7 | 53.0% | 0% |
| Largest 1%, unscaled | 52.7 | 62.0% | 33.1% |
| Random 1%, ×100, three seeds | 63.5, 63.4, 64.0 | 84.5%, 84.6%, 84.6% | 84.5%, 84.6%, 85.3% |
| Largest 1%, ×8 | 65.4 | 87.6% | 90.3% |

Two random subsets (seeds 5301 and 5302) agree with each other on 80.0% of the items.

**Where the 5,865 errors come from:**

| Source | Share of errors |
| --- | --- |
| Inherited: the fine-tuned model gives the same wrong answer | 75.8% |
| Wrong in both, with different answers | 10.7% |
| Introduced by the graft: the fine-tuned model is right | 13.6% |

**By question type.** Types are assigned by keyword rules in `item_analysis.py`, checked in the order of the table's last row to its first.

| Type | Items | Share of errors | Base | Largest 1%, unscaled | Largest 1%, ×8 | Fine-tuned |
| --- | --- | --- | --- | --- | --- | --- |
| Self-contained stem | 9,892 | 58.3% | 47.4 | 52.9 | 65.4 | 66.2 |
| Stem points at the list ("which of the following") | 2,228 | 13.1% | 48.7 | 53.0 | 65.6 | 67.0 |
| Negated stem ("except", "not", "false") | 3,415 | 20.4% | 42.7 | 50.7 | 65.0 | 64.7 |
| An option refers to the others ("all of the above") | 1,412 | 8.2% | 48.8 | 55.3 | 65.8 | 66.9 |

Errors are spread across the types almost in proportion to their size, and accuracy differs by less than a point between them. Subjects differ more: among those with at least 900 items, the best graft is weakest on Dental (52.6%), Anatomy (57.8%) and Gynaecology & Obstetrics (62.2%), and strongest on Microbiology (72.8%), Pharmacology (72.1%) and Pathology (70.7%). Dental and Anatomy are also the fine-tuned model's weakest, and the same three are its strongest.

**Against the baseline** the best graft fixes 3,548 items and breaks 1,396. Examples (gold answer in bold, the dataset's typos corrected):

| | Question | Options | Unscaled | ×8 |
| --- | --- | --- | --- | --- |
| Fixed | In lymphoplasmacytoid lymphoma which of the following monoclonal immunoglobulin is seen? | IgA, IgD, IgG, **IgM** | IgA | IgM |
| Fixed | Brock's Syndrome is | Bronchiectasis Sicca, **Middle Lobe Bronchiectasis**, Kartagener's Syndrome, Sarcoidosis | Bronchiectasis Sicca | Middle Lobe Bronchiectasis |
| Broken, introduced by the graft | Transport of the cholesterol from peripheral tissue to liver is through | **HDL**, LDL, VLDL, Chylomicrons | HDL | LDL |
| Broken, inherited | Irreversible ototoxicity is caused by | **Cisplatin**, Cyclophosphamide, Bleomycin, Chlorambucil | Cisplatin | Bleomycin |
| Wrong in both, inherited | Chymotrypsin cleaves carbonyl terminal of | Phenylalanine, Tryptophan, Tyrosine, **All of these** | Tyrosine | Phenylalanine |

Twelve randomly drawn examples of each kind are in `runs/2026-12-16-rescaled-grafts/item_analysis.json`.

## Reproducing

Runs, job scripts, logs and the selection files are in `runs/2026-12-16-rescaled-grafts/`: `job-magnitude-dev.sbatch`, `job-random-dev.sbatch`, `job-test.sbatch` and `job-followup-dev.sbatch`. The four jobs took 85 minutes on one H100. Then, from the repo root:

```bash
E=research/minimal-weight-subset/experiments/2026-12-16-rescaled-grafts
uv run --no-sync --with matplotlib python $E/make_figures.py   # budget.png, along-off.png, the along/off table
uv run --no-sync python $E/item_analysis.py                    # agreement and error analysis
```
