# Panigrahi et al., 2023: Task-specific skill localization in fine-tuned language models

Abhishek Panigrahi, Nikunj Saunshi, Haoyu Zhao, Sanjeev Arora. ICML 2023, PMLR 202. https://arxiv.org/abs/2302.06600

## What they did

They fine-tune RoBERTa-base with prompts on 13 classification tasks, mostly from GLUE (SST-2, MR, CR, MPQA, AG News, TREC, Subj, QNLI, SNLI, MNLI, RTE, MRPC, QQP), in 64-shot and 4096-shot settings. A "graft" is a binary mask $\gamma$ over parameters: the grafted model is $\gamma \odot \theta_{\text{ft}} + (1-\gamma) \odot \theta_{\text{pre}}$. They learn $\gamma$ by minimizing task loss under a sparsity budget, starting from the top-$s$ parameters ranked by $|\theta_{\text{ft}} - \theta_{\text{pre}}|$. Nothing is retrained after grafting.

## Results we rely on

- Grafting at most 0.01% of parameters (under 8,500 weights) recovers at least 95% of fine-tuned performance on every task (4096-shot).
- The grafted models are better calibrated: expected calibration error drops by 40-90% at sparsity levels that cost less than 5% accuracy. On SST-2, accuracy 92.3 → 92.4 and ECE 7.4 → 3.1.
- The learned mask beats the plain magnitude-ranked mask, most clearly at small budgets.
- In multi-task models the regions for different tasks are nearly disjoint, and their overlap tracks task similarity.
- GPT-2 small needs denser regions (about 0.05%).

## For this project

Gain recovery, our main metric, is their recovery measure applied per evaluation set. Their magnitude-ranked mask is our strong baseline. Their finding that task regions are nearly disjoint motivates Q2: we test whether format and knowledge are disjoint in the same sense. Their tasks are classification with RoBERTa; ours is generative multiple-choice QA with a 1.5B decoder.
