# Minimal weight subset

Question: does the smallest subset of the fine-tuning update that recovers most of the gain mainly encode answer format or medical knowledge?
Current conclusion: magnitude grafting needs 10% of the parameters to recover 91% of the MedMCQA multiple-choice gain (1% recovers 31%), and fine-tuning barely moves medical cloze accuracy, so the planned knowledge score has no usable value yet; see `experiments/2026-11-18-magnitude-grafting/`.
Next step: decide how to measure knowledge when the medical cloze gain is near zero, then try a learned or importance-ranked mask against the magnitude baseline.

## Method

Find a small subset $S$ of the weight update $\theta_{\text{ft}} - \theta_{\text{pre}}$ and add it to the base model. For each evaluation set, gain recovery is

$$\text{recovery} = \frac{\text{acc}_{\text{grafted}} - \text{acc}_{\text{base}}}{\text{acc}_{\text{fine-tuned}} - \text{acc}_{\text{base}}}$$

$S$'s format score is its recovery on out-of-domain multiple choice (non-medical MMLU); its knowledge score is its recovery on in-domain cloze (MedMCQA, MedQA). The floor baseline is the base model; the strong baseline is magnitude-ranked grafting, the mask Panigrahi et al. (2023) start from before learning theirs. Results get 95% paired-bootstrap intervals, and medical results are split into knowledge-heavy and reasoning-heavy items with the classifier of Thapa et al. (2025).
