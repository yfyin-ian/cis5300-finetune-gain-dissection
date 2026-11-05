# Minimal weight subset

Question: does the smallest subset of the fine-tuning update that recovers most of the gain mainly encode answer format or medical knowledge?
Current conclusion: none yet; no model has been fine-tuned.
Next step: fine-tune Qwen2.5-1.5B on `medmcqa_train` and measure the full gain on the four evaluation sets.

## Method

Find a small subset $S$ of the weight update $\theta_{\text{ft}} - \theta_{\text{pre}}$ and add it to the base model. For each evaluation set, gain recovery is

$$\text{recovery} = \frac{\text{acc}_{\text{grafted}} - \text{acc}_{\text{base}}}{\text{acc}_{\text{fine-tuned}} - \text{acc}_{\text{base}}}$$

$S$'s format score is its recovery on out-of-domain multiple choice (non-medical MMLU); its knowledge score is its recovery on in-domain cloze (MedMCQA, MedQA). The floor baseline is the base model; the strong baseline is magnitude-based grafting (Panigrahi et al., 2023). Results get 95% paired-bootstrap intervals, and medical results are split into knowledge-heavy and reasoning-heavy items with the classifier of Thapa et al. (2025).
