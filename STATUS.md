# Status: for the user and agents

Where the project stands. What each piece of code does lives in `docs/requirements/`; each section here is overwritten, never appended.

## Now

Milestone 2 is submitted; its files in `deliverables/milestone-2/` are frozen.

- Fine-tuning Qwen3-1.7B (thinking off) on MedMCQA raises multiple-choice test accuracy from 46.1 to 66.0 on MedMCQA, from 42.7 to 51.3 on MedQA and from 52.5 to 59.2 on non-medical MMLU. Medical cloze accuracy does not move.
- Knowledge is now measured with a linear probe: the model reads the question and one candidate answer, with no option list and no letters, and a probe on its hidden state picks the correct answer among the four. The fine-tune raises the probe score from 40.6 to 54.2 on MedMCQA test (+13.6, paired 95% CI [12.8, 14.5]), by 3.8 on non-medical MMLU test and by 4.7 on MedQA test. About 10 of the 13.6 points are therefore specific to MedMCQA's questions and do not carry over to MedQA. Along the fine-tune, the answer letters take all the probability mass within 20 steps while the probe stays flat; the probe then rises with multiple-choice accuracy to the end. See `research/format-vs-knowledge/experiments/2026-12-09-knowledge-probe/`.
- The training target decides which measure moves. Three more fine-tunes with the Nov 18 settings changed only the target. The letter alone (loss over A-D, no `<|im_end|>`) and the letter followed by MedMCQA's explanation both end within a point of the Nov 18 run on MedMCQA test: 66.4 and 66.5 multiple choice against 66.0, and 54.1 and 53.8 on the probe against 54.2; the explanations add 1.9 cloze points and no probe points. The letters-only model ranks the four letters as well as the Nov 18 model but puts 0.009 of its probability on them. Training on the gold answer's text, with no options or letters, raises cloze from 32.9 to 45.8 on MedMCQA test (about 11 of the 13 points need the question), the probe by 4.9 and multiple choice by 3.3; its probe gain does not carry to MedQA or non-medical MMLU. A teammate's independent run of the answer-text target on Colab reaches 46.50 cloze on dev against our 46.43. See `research/format-vs-knowledge/experiments/2026-12-09-fine-tuning-targets/`.
- Magnitude grafting recovers 91% of the MedMCQA gain at 10% of the parameters and 31% at 1%; see `research/minimal-weight-subset/`. Of the knowledge-probe gain the grafts recover 22% at 1% and 83% at 10% on dev (81% on test at 10%), so no small graft holds the knowledge gain.
- In the setting of Panigrahi et al. (2023), SGD fine-tuning with the embedding, LM head and final norm frozen reaches 62.4 on MedMCQA test (62.9 dev). No sparse graft keeps 95% of that accuracy: magnitude grafts up to 1% of the transformer blocks score at or below the base model on dev, and their learned mask (47,125 entries, 0.0033% of the blocks) scores 39.5 on test against 46.1 for the base model, because our fine-tuning loss lets it learn the answer format and lose the letter choice. With their letters-only loss the masks from 0.01% and 0.1% of the blocks reach 49.1-49.2 on dev (ratio 0.78, recovery 0.15-0.16) and the one from 0.001% collapses to 28.9; see `research/minimal-weight-subset/experiments/2026-12-08-panigrahi-setting/`.
- With thinking on, the base model scores 6.7-12.8 points higher on dev than our log-prob letter score.
- The draft slides for Milestone 3 are a Google Slides deck on the Penn Engineering template, 13 slides with presenter's notes: https://docs.google.com/presentation/d/1pR08JIqrIqQ6muq_6r9ElgjaP56cC1irzY7dvu--Fhw/edit. The knowledge probe is the extension and replaces cloze throughout: the deck shows the probe's setup, the gain on the three test sets with and without the answer format, the gap by question type, and both measures along the fine-tune, then magnitude grafting. Nine slides carry the ten figures from `deliverables/milestone-3/slides/figures/`, drawn by `deliverables/milestone-3/slides/make_figures.py`; a redrawn figure has to be inserted into the deck again. The earlier cloze version is kept as a copy: https://docs.google.com/presentation/d/1m1PIzKYxzihFFGZZVoVtr7w_q2yuiswBQHm89bm3cZU/edit.

## Next

1. Decide what the Panigrahi-setting result means for Milestone 3: it corrects the Milestone 2 comparison (their 0.01% does not carry over to Qwen3-1.7B on MedMCQA), and it shows their learned mask optimizing whatever the loss rewards first: the `<|im_end|>` format term of our loss, or the base model's overconfidence among the letters under theirs.
2. Milestone 3 (Dec 7, 2026): one extension and draft slides.

## Waiting on the user

- The remaining Milestone 3 candidates. SGD retraining and the learned mask are done as the Panigrahi correction. Ranking over the transformer blocks only and ranking within each tensor (both on the AdamW checkpoint, no retraining) and retraining AdamW with an L1 penalty on the weight movement stay open; the user will instruct them in other sessions. Details of their method are in `papers/panigrahi-2023-skill-localization.md`.
- Whether to stay with thinking off. Grafting needs per-item log-probability scores; fine-tuning with thinking on would need reasoning traces.
- Which checkpoint the grafting work uses from here on. The letters-only checkpoint matches the Nov 18 one on multiple choice and the probe and has no `<|im_end|>` term in its update, but it moves almost all probability off the letter tokens, a format change of its own. All three new checkpoints keep an `fp32/` copy.
- Which flag name survives when the teammate's branch `codex/matched-cloze-training` is merged: its `--training-format cloze` and our `--objective answer-text` are the same training, and both branches edit `code/finetune.py`.

## Later

- Final report, slides and video (Dec 17, 2026).
