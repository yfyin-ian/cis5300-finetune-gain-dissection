# Fine-tuning

## 现在

`--training-format cloze` uses the existing plain-text cloze prompt and its continuation tokenizer. The model sees the question and an `Answer:` prefix, and the loss covers every token in the correct answer text. `answer_loss` and `eval_answer_loss` are means per supervised token. The default remains `--training-format mc`.

`code/finetune.py` fine-tunes Qwen3-1.7B on `medmcqa_train` in the multiple-choice format. Each example is the evaluation prompt (`prompts.mc_prompt`) followed by the gold letter and `<|im_end|>`; the loss covers only those two tokens. Training keeps fp32 master weights with bf16 autocast, and the gradient norm is clipped at 1.0 (the Hugging Face Trainer default) in every run.

By default it trains every parameter with AdamW on a cosine schedule with warmup. Two options give the setting of Panigrahi et al. (2023): `--optimizer sgd` is plain SGD with no momentum, a constant learning rate and no warmup; `--trainable blocks` freezes everything outside the transformer blocks, which in Qwen3 is the tied input embedding / LM head matrix and the final norm, leaving 1,409,408,000 trainable parameters. With weight decay above 0, biases and every norm weight are left out of the decay. `--max-steps` sets the run length in optimizer steps. `--save-steps 10,20,40` saves a bf16 snapshot of the weights plus the tokenizer to `<out>/steps/step-<n>/` after each listed optimizer step; the copy is cast tensor by tensor on the CPU, so the fp32 weights being trained do not change, and a run with snapshots trains exactly as one without.

The current checkpoint, `checkpoints/2026-11-18-qwen3-1.7b-medmcqa/`, came from one epoch (2,103 steps): AdamW, lr 1e-5, cosine schedule, 64 warmup steps, weight decay 0, batch 64, seed 5300. It took 36 minutes on one A100. The directory holds the bf16 model for evaluation and the fp32 weights in `fp32/`. `checkpoints/2026-12-09-qwen3-1.7b-medmcqa-snapshots/` is a rerun with the same settings and `--save-steps 10,20,40,80,160,320,640,1000,1500 --no-fp32-copy`: every logged loss matches the Nov 18 run and its final bf16 weights are identical tensor for tensor, so its snapshots are points on the Nov 18 trajectory. It took 38 minutes on one A100.

The SGD checkpoint in the setting of Panigrahi et al. (2023), `checkpoints/2026-12-08-qwen3-1.7b-medmcqa-sgd-frozen-embedding/`, came from 32,768 steps of batch 8 (about 1.95 epochs) with `--optimizer sgd --trainable blocks`, lr 2e-2 (chosen on dev from 1e-3 to 5e-2), weight decay 1e-4, seed 5300; it reaches 62.9 on `medmcqa_dev` multiple choice. The other learning rates are kept in bf16 in `checkpoints/2026-12-08-sgd-lr-sweep/`.

An SGD run with batch 8 trains at about 6.2 steps per second alone on one A100 (17-22 GB of GPU memory), so 32,768 steps take about 1.5 hours alone and 3 hours with two runs on one GPU. At batch 8 the gradient norm is 20-60 after the first steps, so the clip at 1.0 is active on every step.

## 规则

- Grafting reads the weight update from the fp32 copy. In bf16, small updates round back to the base value, and the bf16 update is 24% off the fp32 one in relative L2.
- No hyperparameter is tuned on test; the dev loss on the first 1,000 `medmcqa_dev` items is logged every 500 steps.

## 牵连

- Knowledge probe: the snapshots are scored along the fine-tune.
- Evaluation: MC and cloze training use the same respective prompts as evaluation. Cloze training also shares the evaluation tokenizer boundary logic.
- Grafting ranks entries of `fp32/` minus the base weights; the mask learner uses `completion_loss` as its task loss.

## 代码

- code/finetune.py: build_example, collate_left_padded, completion_loss, freeze_outside_blocks, decay_groups, make_trainer_class, save_bf16_snapshot, make_snapshot_callback, training_arguments, main

## 测试

- tests/test_finetune.py

## 未定

- Whether to train on the letter alone. The base model gives `<|im_end|>` after the letter a log-probability of about -45, so the first ~20 updates mostly teach the model to stop after the letter. That is a format change that the letter-scoring metric does not see, but it is in the weight update.
