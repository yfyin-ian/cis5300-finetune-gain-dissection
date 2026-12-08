# Format vs knowledge

Question: are answer format and medical knowledge encoded in separate subsets of the fine-tuning update?
Current conclusion: none yet. The MedMCQA fine-tune barely moved medical cloze accuracy, so its cloze accuracy cannot measure the knowledge it gained.
Next step: run the format-only control fine-tune (`experiments/2026-12-08-format-only-control/`), an exploratory Milestone 3 candidate: train on non-medical multiple-choice questions with the same settings and compare its gains and its weight update with the MedMCQA model's.

## Method

Compute first-order importance of each entry of the update twice on held-out dev items: with the out-of-domain multiple-choice loss (`mmlu_nonmed_dev`) for a format ranking, and with the in-domain cloze loss (`medmcqa_dev`, `medqa_dev`) for a knowledge ranking. Graft the top entries of each ranking separately and together, and measure the Jaccard overlap of the two subsets. Low overlap with clean recovery patterns means format and knowledge are learned separately. If fine-tuning produces little cloze gain, most of the gain is format, which would explain the result of Jeong et al. (2024).
