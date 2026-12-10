# Fine-tuning

## 现在

`code/finetune.py` fine-tunes Qwen3-1.7B on `medmcqa_train`. `--objective` sets the training target:

- `completion` (default): the multiple-choice evaluation prompt (`prompts.mc_prompt`) followed by the gold letter and `<|im_end|>`; the loss is the full-vocabulary cross-entropy on those two tokens.
- `letters`: the same input; the loss is the cross-entropy over the four logits of A-D at the answer position, mean over the rows of the effective batch (`letter_loss`, which the mask learner also uses). The log also reports, untrained, the full-vocabulary loss on the letter and on `<|im_end|>`.
- `answer-text`: the cloze prompt (`prompts.cloze_prompt`: no chat template, no options, no letters) followed by the gold option's text, tokenized exactly as cloze evaluation does (`evaluate_model.cloze_tokens`), with no terminator. The loss is the full-vocabulary cross-entropy on the answer tokens, mean over the labeled tokens of the effective batch. The answer is 5.1 tokens on average (median 4, max 93).
- `letter-explanation`: the multiple-choice prompt, the gold letter, then `"\n"` + MedMCQA's explanation and `<|im_end|>`. Each row's loss is 0.5 x the full-vocabulary cross-entropy on the letter + 0.5 x the mean over the tokens after it; the batch loss is the mean over rows. An item without explanation gets the `completion` example, and with it exactly the `completion` loss. An explanation longer than `--max-explanation-tokens` (default 256) is cut there and the example has no `<|im_end|>`. Explanations are the `exp` column of the cached source dataset (`openlifescienceai/medmcqa`), with whitespace runs collapsed, joined to our items by id at training time. 116,976 of the 134,580 training items (86.9%) have one; with the leading newline it is 129.5 tokens on average (median 90, 90th percentile 272, max 5,343), and 13,099 are cut.

A long question loses tokens from its start until the example fits in `--max-length`; no item in `medmcqa_train` needs it at 1024. `run_config.json` records the objective and, per objective, the answer-token or explanation statistics. Training keeps fp32 master weights with bf16 autocast, and the gradient norm is clipped at 1.0 (the Hugging Face Trainer default) in every run.

By default it trains every parameter with AdamW on a cosine schedule with warmup. Two options give the setting of Panigrahi et al. (2023): `--optimizer sgd` is plain SGD with no momentum, a constant learning rate and no warmup; `--trainable blocks` freezes everything outside the transformer blocks, which in Qwen3 is the tied input embedding / LM head matrix and the final norm, leaving 1,409,408,000 trainable parameters. With weight decay above 0, biases and every norm weight are left out of the decay. `--max-steps` sets the run length in optimizer steps. `--save-steps 10,20,40` saves a bf16 snapshot of the weights plus the tokenizer to `<out>/steps/step-<n>/` after each listed optimizer step; the copy is cast tensor by tensor on the CPU, so the fp32 weights being trained do not change, and a run with snapshots trains exactly as one without.

The current checkpoint, `checkpoints/2026-11-18-qwen3-1.7b-medmcqa/`, came from one epoch (2,103 steps): AdamW, lr 1e-5, cosine schedule, 64 warmup steps, weight decay 0, batch 64, seed 5300. It took 36 minutes on one A100. The directory holds the bf16 model for evaluation and the fp32 weights in `fp32/`. `checkpoints/2026-12-09-qwen3-1.7b-medmcqa-snapshots/` is a rerun with the same settings and `--save-steps 10,20,40,80,160,320,640,1000,1500 --no-fp32-copy`: every logged loss matches the Nov 18 run and its final bf16 weights are identical tensor for tensor, so its snapshots are points on the Nov 18 trajectory. It took 38 minutes on one A100.

Three checkpoints train with the snapshot rerun's settings (fp32 copy kept, snapshots at the same nine steps) and another `--objective`; `research/format-vs-knowledge/experiments/2026-12-09-fine-tuning-targets/` compares them:

- `checkpoints/2026-12-09-qwen3-1.7b-medmcqa-letters-only/` (`letters`): 39 minutes on one A100, 55.7 GB peak.
- `checkpoints/2026-12-09-qwen3-1.7b-medmcqa-answer-text/` (`answer-text`): 28 minutes, 51.2 GB peak.
- `checkpoints/2026-12-09-qwen3-1.7b-medmcqa-letter-explanation/` (`letter-explanation`): 88 minutes, 51.2 GB peak, with `--micro-batch 8` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. With micro-batch 16, the memory use grew to 72.7 GB and the run ran out of memory at about step 970 of 2,103: rows with a cut explanation make the logits window 259 positions wide. Micro-batch 8 keeps the batch of 64 and the mean over its rows; its step-1 loss is 8.334 against 8.349 at micro-batch 16, the same 64 examples summed in a different bf16 shape.

The SGD checkpoint in the setting of Panigrahi et al. (2023), `checkpoints/2026-12-08-qwen3-1.7b-medmcqa-sgd-frozen-embedding/`, came from 32,768 steps of batch 8 (about 1.95 epochs) with `--optimizer sgd --trainable blocks`, lr 2e-2 (chosen on dev from 1e-3 to 5e-2), weight decay 1e-4, seed 5300; it reaches 62.9 on `medmcqa_dev` multiple choice. The other learning rates are kept in bf16 in `checkpoints/2026-12-08-sgd-lr-sweep/`.

An SGD run with batch 8 trains at about 6.2 steps per second alone on one A100 (17-22 GB of GPU memory), so 32,768 steps take about 1.5 hours alone and 3 hours with two runs on one GPU. At batch 8 the gradient norm is 20-60 after the first steps, so the clip at 1.0 is active on every step.

## 规则

- Grafting reads the weight update from the fp32 copy. In bf16, small updates round back to the base value, and the bf16 update is 24% off the fp32 one in relative L2.
- No hyperparameter is tuned on test; the dev loss on the first 1,000 `medmcqa_dev` items is logged every 500 steps.

## 牵连

- Knowledge probe: the snapshots are scored along the fine-tune.
- Evaluation: the training prompt is `prompts.mc_prompt`, so changing the prompt means retraining.
- Grafting ranks entries of `fp32/` minus the base weights; the mask learner uses `completion_loss` or `letter_loss` as its task loss.

## 代码

- code/finetune.py: fit_prompt, build_example, build_answer_text_example, build_letter_explanation_example, clean_explanation, load_explanations, build_examples, collate_left_padded, completion_loss, letter_loss, labeled_logits, answer_text_loss, letter_explanation_loss, objective_loss, make_objective_trainer_class, make_completion_trainer_class, freeze_outside_blocks, decay_groups, make_trainer_class, save_bf16_snapshot, make_snapshot_callback, training_arguments, main

## 测试

- tests/test_finetune.py
- tests/test_learn_graft_mask.py: test_letters_loss_is_cross_entropy_over_the_four_letter_logits_only

## 未定

- Which checkpoint the grafting work should use is the user's decision. `checkpoints/2026-12-09-qwen3-1.7b-medmcqa-letters-only/` matches the Nov 18 model on MedMCQA multiple choice and the probe (66.41 and 54.12 on test, against 66.00 and 54.21) without learning to stop after the letter. Its update makes a different format change instead: after the prompt its next-token distribution is nearly flat (entropy 11.6 nats; A-D hold 0.9% of the probability, still with the highest logits).
