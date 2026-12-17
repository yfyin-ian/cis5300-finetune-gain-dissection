# Decisions

Decisions the user made. When one is overturned, rewrite it and note the date.

## Scope and setup

- The user does all the work; there is no team split for now.
- The repo is written in English.
- Model: Qwen3-1.7B (`Qwen/Qwen3-1.7B`) with thinking mode off. Changed from Qwen2.5-1.5B on Nov 10, 2026; the proposal and the Milestone 1 report name the old model. Thinking mode was on until Nov 18, 2026.
- Fine-tuning data: MedMCQA.

## Evaluation

- The untouched base model is evaluated on every dev set before any fine-tuning.
- Any benchmark we compare against is evaluated on Qwen3-1.7B as well.
- Grafts are scored for knowledge with the knowledge probe (decided Dec 9, 2026).

## Data

- MedMCQA's official test split has no answer key, so the labeled train and validation splits are pooled, deduplicated and re-split 80/10/10. Items sharing a normalized question stem always land in the same split.
- MedQA (4-option, USMLE) and non-medical MMLU are evaluation-only. MedQA dev is 1,000 items sampled from its official train split; MedQA test is its official test split. MMLU dev and test are its official validation and test splits.
- "Non-medical MMLU" excludes ten subjects: anatomy, clinical knowledge, college biology, college medicine, high school biology, human aging, medical genetics, nutrition, professional medicine, virology.
- Evaluation items whose question stem also appears in `medmcqa_train` are removed.

## Milestone 3 and extensions

Decided Dec 8, 2026:

- The Panigrahi et al. (2023) correction is done whether or not it counts as the Milestone 3 extension: we reproduce their setting (SGD fine-tuning with the embedding, LM head and final norm frozen, then a learned mask) on Qwen3-1.7B and MedMCQA.
- Several extensions may be tried, and we choose what to report. Milestone 3 may report only part of the progress; the rest goes into the final report.
- Each extension is instructed in its own session.

Decided Dec 16, 2026:

- The final report's two extensions are the knowledge probe (extension 1) and the rescaled grafts (extension 2).
