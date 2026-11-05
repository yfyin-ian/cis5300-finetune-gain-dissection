# Jeong et al., 2024: Medical adaptation of LLMs and VLMs

Daniel P. Jeong, Saurabh Garg, Zachary C. Lipton, Michael Oberst. "Medical Adaptation of Large Language and Vision-Language Models: Are We Making Progress?" EMNLP 2024. https://arxiv.org/abs/2411.04118

## What they did

They compare seven medical LLMs and two medical VLMs with the general-domain base models they were adapted from (for example MediTron-7B vs Llama-2-7B, BioMistral-7B vs Mistral-7B-Instruct, OpenBioLLM-70B vs Llama-3-70B-Instruct), on 13 text QA datasets (MedQA 4- and 5-option, MedMCQA, PubMedQA, nine MMLU medical subjects) and eight visual QA datasets, zero-shot and 3-shot. For each model they select the prompt format and few-shot examples on validation data, and they count a win only when the 95% bootstrap confidence interval of the accuracy difference excludes zero.

## Results we rely on

- 3-shot, medical LLMs beat their base model in 12.1% of (model, dataset) pairs, tie in 49.8% and lose in 38.2%.
- When the prompt is tuned only for the medical model and accuracies are compared without a significance test, the zero-shot win rate rises to 70.5%. Much of the reported benefit of medical adaptation comes from the evaluation setup.

## For this project

This is the gap we want to explain. If fine-tuning on medical QA mostly teaches answer format, a base model given the right prompt would already have most of the knowledge, which fits their result. Our cloze score measures knowledge without relying on answer format, and we use the same 95% bootstrap intervals.
