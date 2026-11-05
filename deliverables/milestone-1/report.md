---
title: "Dissecting the Fine-Tuning Gain on Medical QA: Related Work and Data"
subtitle: "CIS 5300 Term Project, Milestone 1"
author: "Ian Yin"
date: "November 4, 2026"
---

# Related work

**Skill localization by grafting (Panigrahi et al., 2023).** Panigrahi et al. ask where a fine-tuned model stores what it learned for a task. They fine-tune RoBERTa-base with prompts on 13 classification tasks, mostly from GLUE, and learn a sparse binary mask γ so that the grafted model γ⊙θ~ft~ + (1−γ)⊙θ~pre~ keeps the fine-tuned value only where γ = 1. The mask is optimized for task loss under a sparsity budget, starting from the parameters with the largest update magnitude, and nothing is retrained afterwards. Grafting at most 0.01% of the parameters (under 8,500 weights) recovers at least 95% of fine-tuned performance on every task in the 4096-shot setting, and the learned mask beats the plain magnitude-ranked mask, most clearly at small budgets. The grafted models are also better calibrated: expected calibration error falls by 40-90% at sparsity levels that cost less than 5% accuracy. In multi-task models the regions for different tasks are nearly disjoint.

We take their recovery measure as our main metric and their magnitude-ranked grafting as our strong baseline. Their observation that different tasks occupy nearly disjoint regions is what we test for two abilities inside one task: answer format and domain knowledge.

**Dynamic weight grafting (Nief et al., 2026).** Nief et al. localize facts learned during fine-tuning. They fine-tune Llama 3, Pythia-2.8B, GPT2-XL and Gemma 1.1 on about 10,000 templated documents and QA pairs about fictional movies, and graft fine-tuned weights into the pretrained model only at chosen token positions and components during generation. Grafting at the first entity and the last token nearly recovers full fine-tuning accuracy, while grafting everywhere else leaves the model near pretrained accuracy. The fact travels through two pathways: entity tokens are "enriched" with relation information, and the answer is "recalled" at the last token, a step they localize to the attention output and feed-forward weights of the final layers.

Their work shows that grafting can locate newly learned knowledge, but the facts are synthetic and the answer format is fixed, so it does not separate knowledge from format adaptation. We graft by parameter rather than by position and use a real domain where both kinds of learning happen at once.

**Medical adaptation (Jeong et al., 2024).** Jeong et al. compare seven medical LLMs and two medical vision-language models with the general-domain models they were adapted from, on 13 text QA datasets (including MedQA, MedMCQA and nine MMLU medical subjects) and eight visual QA datasets, zero-shot and 3-shot. They select the prompt format and few-shot examples separately for each model on validation data and count a win only when the 95% bootstrap confidence interval of the accuracy difference excludes zero. Under this protocol, 3-shot medical LLMs beat their base models in 12.1% of model-dataset pairs, tie in 49.8% and lose in 38.2%. When the prompt is tuned only for the medical model and no significance test is used, the zero-shot win rate rises to 70.5%.

Their result leaves open how much of the gain from medical fine-tuning is knowledge. If most of it is answer format, a base model with a well-chosen prompt would already match the medical model, which is what they observe. Our cloze score measures knowledge without relying on the answer format, so it can test this directly.

**Other related work.** Ilharco et al. (2023) treat the update θ~ft~ − θ~pre~ as a task vector that can be added or negated to edit model behavior; grafting adds a masked part of this vector to the base model. Liao et al. (2024) separate clinical alignment from knowledge in medical models by changing the training procedure, and note that their method does not decouple the two directly. OLMES (Gu et al., 2025) scores each question in both a cloze and a multiple-choice formulation because weaker models can often rank the correct answer before they can use the lettered format; we adopt the same pair of formats.

# Data

Every item is a four-option multiple-choice question with one correct answer. MedMCQA (Pal et al., 2022), from Indian medical entrance exams, is the fine-tuning set and is split 80/10/10. MedQA (Jin et al., 2021), from the US medical licensing exam, and the non-medical subjects of MMLU (Hendrycks et al., 2021) are evaluation-only.

| Dataset | Train | Dev | Test | Dev / test source |
|---|---:|---:|---:|---|
| MedMCQA | 134,580 | 16,947 | 16,852 | Official train + validation, re-split |
| MedQA | | 1,000 | 1,273 | Sample of official train; official test |
| Non-medical MMLU | | 1,301 | 11,930 | Official validation; official test |

MedMCQA's official test split has no public answers, so we pool its 187,005 labeled items, drop 17,773 exact duplicates and 853 items whose duplicates disagree on the answer, and assign each question stem to a split from a hash of its normalized text. The same question never appears in two splits. We also drop the 19 MMLU items whose question appears in the MedMCQA training split. MMLU excludes ten medical and biology subjects (anatomy, clinical knowledge, college biology and medicine, high school biology, human aging, medical genetics, nutrition, professional medicine, virology), so that it measures format rather than medical knowledge.

Each item is scored in two formats: multiple choice, where the model outputs a letter, and cloze, where we compare the log-probability of each option's text.

| | Multiple choice | Cloze |
|---|---|---|
| In-domain: MedMCQA, MedQA | Format + knowledge | Knowledge |
| Out-of-domain: non-medical MMLU | Format | Neither (control) |

An example from `medmcqa_train` (subject: Anatomy):

> | Supination and Pronation occurs at-
> | A. Wrist joint  B. Radio-ulnar joints  C. Elbowjoint  D. Midcarpaljont
> | Answer: B

In the multiple-choice format the model must output "B"; in the cloze format it sees only the question, and we check whether "Radio-ulnar joints" receives the highest log-probability among the four options. Correct answers in MedMCQA are skewed towards A (29.2% of the test split), which sets the majority-class baseline; non-medical MMLU is close to uniform.

# References

Yuling Gu, Oyvind Tafjord, Bailey Kuehl, Dany Haddad, Jesse Dodge, and Hannaneh Hajishirzi. 2025. OLMES: A standard for language model evaluations. In *Findings of NAACL 2025*.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. 2021. Measuring massive multitask language understanding. In *ICLR 2021*.

Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan, Ludwig Schmidt, Hannaneh Hajishirzi, and Ali Farhadi. 2023. Editing models with task arithmetic. In *ICLR 2023*.

Daniel P. Jeong, Saurabh Garg, Zachary C. Lipton, and Michael Oberst. 2024. Medical adaptation of large language and vision-language models: Are we making progress? In *EMNLP 2024*.

Di Jin, Eileen Pan, Nassim Oufattole, Wei-Hung Weng, Hanyi Fang, and Peter Szolovits. 2021. What disease does this patient have? A large-scale open domain question answering dataset from medical exams. *Applied Sciences*, 11(14):6421.

Yusheng Liao, Shuyang Jiang, Zhe Chen, Yu Wang, and Yanfeng Wang. 2024. MedCare: Advancing medical LLMs through decoupling clinical alignment and knowledge aggregation. In *Findings of EMNLP 2024*.

Todd Nief, David Reber, Sean Richardson, and Ari Holtzman. 2026. Dynamic weight grafting: Localizing finetuned factual knowledge in transformers. In *ICLR 2026*.

Ankit Pal, Logesh Kumar Umapathi, and Malaikannan Sankarasubbu. 2022. MedMCQA: A large-scale multi-subject multi-choice dataset for medical domain question answering. In *CHIL 2022*, PMLR 174.

Abhishek Panigrahi, Nikunj Saunshi, Haoyu Zhao, and Sanjeev Arora. 2023. Task-specific skill localization in fine-tuned language models. In *ICML 2023*, PMLR 202.
