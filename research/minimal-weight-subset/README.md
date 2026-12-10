# Minimal weight subset

Question: does the smallest subset of the fine-tuning update that recovers most of the gain mainly encode answer format or medical knowledge?
Current conclusion: no sparse graft keeps most of the MedMCQA multiple-choice gain. On the AdamW fine-tune, magnitude grafting needs 10% of the parameters to recover 91% (1% recovers 31%; `experiments/2026-11-18-magnitude-grafting/`). In the setting of Panigrahi et al. (2023), SGD with the embedding frozen and their learned mask, grafts up to 1% of the blocks score at or below the base model, and their learned mask either drops below the base model (39.5 from 0.0033% of the blocks with our fine-tuning loss, which it spends on the answer format) or, with their letters-only loss, reaches 49.1 from 0.01% of the blocks, against 46.7 base and 62.9 fine-tuned: ratio 0.78, a sixth of the gain (`experiments/2026-12-08-panigrahi-setting/`). The knowledge gain, measured with a linear probe on the hidden states, is no more localized than the multiple-choice gain: magnitude grafts recover 22% of it at 1% of the parameters and 83% at 10% on MedMCQA dev (81% on test), slightly below their multiple-choice recovery (`experiments/2026-12-09-graft-knowledge-probe/`).
Next step: the remaining Milestone 3 candidates (blocks-only or per-tensor ranking of the AdamW update, an L1-penalized AdamW retrain) wait for the user.

## Method

Find a small subset $S$ of the weight update $\theta_{\text{ft}} - \theta_{\text{pre}}$ and add it to the base model. For each evaluation set, gain recovery is

$$\text{recovery} = \frac{\text{acc}_{\text{grafted}} - \text{acc}_{\text{base}}}{\text{acc}_{\text{fine-tuned}} - \text{acc}_{\text{base}}}$$

$S$'s format score is its recovery on out-of-domain multiple choice (non-medical MMLU); its knowledge score is its recovery of the knowledge-probe gain on MedMCQA, with its own probe fitted on `medmcqa_dev` (`docs/requirements/knowledge-probe.md`). The floor baseline is the base model; the strong baseline is magnitude-ranked grafting, the mask Panigrahi et al. (2023) start from before learning theirs; their learned mask is reproduced in `experiments/2026-12-08-panigrahi-setting/`. Results get 95% paired-bootstrap intervals, and medical results are split into knowledge-heavy and reasoning-heavy items with the classifier of Thapa et al. (2025).
