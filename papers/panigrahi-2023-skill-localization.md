# Panigrahi et al., 2023: Task-specific skill localization in fine-tuned language models

Abhishek Panigrahi, Nikunj Saunshi, Haoyu Zhao, Sanjeev Arora. ICML 2023, PMLR 202. https://arxiv.org/abs/2302.06600; code: https://github.com/abhishekpanigrahi1996/Skill-Localization-by-grafting

## What they did

They fine-tune RoBERTa-base with prompts on 13 classification tasks, mostly from GLUE (SST-2, MR, CR, MPQA, AG News, TREC, Subj, QNLI, SNLI, MNLI, RTE, MRPC, QQP), in 64-shot and 4096-shot settings. Fine-tuning uses SGD with the embeddings and LM head frozen (Appendix A.1), so only the encoder layers move and only they can be grafted. A "graft" is a binary mask $\gamma$ over parameters: the grafted model is $\gamma \odot \theta_{\text{ft}} + (1-\gamma) \odot \theta_{\text{pre}}$. Nothing is retrained after grafting.

The mask is learned. It starts from $\gamma_{\text{base}}$, the top-$s$ fraction of entries by $|\theta_{\text{ft}} - \theta_{\text{pre}}|$, and is parametrized as $\gamma = \gamma_{\text{base}} \odot (1 - \sigma(S)) + (1 - \gamma_{\text{base}}) \odot \sigma(S)$, so training $S$ can add entries to $\gamma_{\text{base}}$ and drop entries from it. $S$ starts with $\sigma(S) \approx 0$ and is trained on the task loss with SGD for 100 steps, batch size 1024 (full batch in the 64-shot setting), learning rate $10^7$ (Section 3; the release script uses the same value).

From the released code (`src/graft_trainer.py`): $\gamma_{\text{base}}$ uses one threshold over all eligible tensors together, a global ranking with no per-layer option. $S$ is drawn from Uniform[0, 1) and enters as $\sigma(S - 10)$. The final mask is obtained by rounding, so an entry flips only once its $S$ passes 10, and the final number of grafted entries is not forced to equal the budget. The mask kept is the one with the best train-plus-dev accuracy. The sparsity fraction is taken over the parameters eligible for the mask.

## Setting in detail

Checked against the paper and the released code on Dec 8, 2026. File names are from the code repository.

**Fine-tuning** (Section 3, Appendices A.1 and A.2; `src/trainer.py`, `src/gpt_trainer.py`, `run_experiment.sh`). Plain `torch.optim.SGD` with no momentum and a constant learning rate (`get_constant_schedule`, no warmup). The grid is batch size {2, 4, 8} and learning rate {1e-2, 5e-3, 1e-3}. Weight decay is 1e-4; the paper says it applies to all parameters, while the code puts parameters whose name contains `bias` or `LayerNorm.weight` in a group with no decay. That pattern matches RoBERTa's LayerNorm names but not GPT-2's (`ln_1`, `ln_2`), so the GPT-2 runs decay their layer-norm weights. A k-shot run on a task with n labels trains for 16·n·k steps, capped at 16·n·512 for 4096-shot; seed 0. The RoBERTa trainer clips the gradient norm at `max_grad_norm` (the Hugging Face default, 1.0); the GPT-2 training loop calls `optimizer.step()` without clipping. Both trainers evaluate on dev every `eval_steps` and keep the best dev checkpoint, not the last one.

**What is frozen.** RoBERTa runs freeze the embeddings and the LM head; only `encoder.layer.*` trains. GPT-2 runs freeze `wte` and `wpe` and, with `fix_head`, the final norm `ln_f`; only `transformer.h.*` trains (GPT-2's LM head is tied to `wte`). The trainable tensors are also the ones eligible for the mask. The GPT-2 loss is cross-entropy over the logits of the label words only, at the answer position.

**Mask** (Sections 2.3 and 3; `src/graft_trainer.py`, `Grafting.py`, `run_graft_experiment.sh`). $\gamma_{\text{base}}$ marks the eligible entries whose $|\theta_{\text{ft}} - \theta_{\text{pre}}|$ is strictly above the k-th largest, $k = \lfloor sN \rfloor$, with N the number of eligible parameters and one threshold over all eligible tensors. $S$ starts from Uniform[0, 1) per entry and the soft mask is $\gamma = \gamma_{\text{base}} + (1 - 2\gamma_{\text{base}})\,\sigma(S - 10)$, which equals Equation 4 with $\sigma(S)$ replaced by $\sigma(S - 10)$. One step:

1. Set the model to the soft-mask graft $\theta_{\text{pre}} + \gamma \odot \Delta$, $\Delta = \theta_{\text{ft}} - \theta_{\text{pre}}$.
2. Over 128 batches of 8 (1,024 examples) from the shuffled train loader, take the gradient $g$ of each batch's mean task loss with respect to the parameters and average $g \odot \Delta$ over the batches.
3. Update with no optimizer object: $S \leftarrow S - \text{lr}\,(1 - 2\gamma_{\text{base}}) \odot (g \odot \Delta) \odot \sigma'(S - 10)$, lr $= 10^7$. This is plain gradient descent on $S$.
4. Graft the rounded mask $\mathrm{round}(\gamma)$ and score it on train and on dev. The train score comes from a fresh pass over the shuffled loader (another 128 batches), not from the batches of step 2.

The $S$ with the best train-plus-dev accuracy is kept (a strict improvement over the best so far; $\gamma_{\text{base}}$ itself, before any step, is not a candidate). The final mask is $\mathrm{round}(\gamma)$, so its size is not forced to the budget. The paper runs 100 steps from $\gamma_{\text{base}} = $ top-$10^{-5}$ for its headline (Table 2). The released `run_graft_task.sh` sets `sparsitylevel=1e-07` and `num_train_epochs=10` (one epoch is one step), while the README example uses 100; we follow the paper.

**$\ell_1$ control** (Section 3.2, Figure 5; `src/models.py`). With AdamW fine-tuning, sparse grafts recover only when the fine-tuning loss adds $0.001 \cdot \|\theta - \theta_{\text{pre}}\|_1$, summed over the parameters of the RoBERTa body (`self.roberta`, embeddings included).

## Results we rely on

- Grafting at most 0.01% of the parameters reaches at least 95% of fine-tuned accuracy on every task (4096-shot). The 95% is grafted accuracy divided by fine-tuned accuracy; in Table 2, SST-2 goes from 92.3 fine-tuned to 92.4 grafted and QNLI from 88.0 to 84.7. RoBERTa-base's 12 encoder layers hold about 85M parameters, and 0.01% of that is about 8,500; by our arithmetic this matches the paper's figure of under 8,500 grafted parameters.
- The magnitude mask $\gamma_{\text{base}}$ on its own does poorly. Section 2.3 says it "by itself is not great", and Section 3.1 and Figure 2 (SST-2 and QNLI, 4096-shot) show the learned mask far ahead of it at low sparsity. The comparison is given only as curves in the figure.
- Fine-tuning with AdamW leaves no sparse graft that performs well (Section 3.2, Figure 5). Adding an $\ell_1$ penalty of strength 0.001 on the movement $\|\theta_{\text{ft}} - \theta_{\text{pre}}\|_1$ during fine-tuning restores them.
- The grafted models are better calibrated: expected calibration error drops by 40-90% at sparsity levels that cost less than 5% accuracy. On SST-2, accuracy 92.3 → 92.4 and ECE 7.4 → 3.1.
- In multi-task models the regions for different tasks are nearly disjoint, and their overlap tracks task similarity. This section (Section 5) measures grafts with Equation 5, the relative performance gain $(P_\gamma - P_0) / (P_1 - P_0)$.
- GPT-2 small needs denser regions (about 0.05%, Appendix B.5).

## For this project

Gain recovery, our main metric, is their Equation 5; their headline 95% is an accuracy ratio, a different quantity. Our strong baseline is their starting mask $\gamma_{\text{base}}$ with the same global ranking, used as is. Our main fine-tune also differs in two ways: it uses AdamW with weight decay 0 and no $\ell_1$ penalty, and it trains the tied input embedding / LM head matrix and ranks it with everything else. Their AdamW result predicts that a fine-tune like ours has no sparse graft. `research/minimal-weight-subset/experiments/2026-12-08-panigrahi-setting/` runs their whole setting (SGD with the embedding, LM head and final norm frozen, then the learned mask) on Qwen3-1.7B and MedMCQA; there too no sparse graft reaches 95% of fine-tuned accuracy, and the learned mask falls below the base model. Their finding that task regions are nearly disjoint motivates Q2: we test whether format and knowledge are disjoint in the same sense. Their tasks are classification with RoBERTa; ours is generative multiple-choice QA with Qwen3-1.7B, a decoder with 1.72B parameters.
