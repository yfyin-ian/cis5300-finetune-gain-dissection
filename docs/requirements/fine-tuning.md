# Fine-tuning

## 现在

`code/finetune.py` fine-tunes every parameter of Qwen3-1.7B on `medmcqa_train` in the multiple-choice format. Each example is the evaluation prompt (`prompts.mc_prompt`) followed by the gold letter and `<|im_end|>`; the loss covers only those two tokens. Training keeps fp32 master weights with bf16 autocast.

The current checkpoint, `checkpoints/2026-11-18-qwen3-1.7b-medmcqa/`, came from one epoch (2,103 steps): AdamW, lr 1e-5, cosine schedule, 64 warmup steps, weight decay 0, batch 64, seed 5300. It took 36 minutes on one A100. The directory holds the bf16 model for evaluation and the fp32 weights in `fp32/`.

## 规则

- Grafting reads the weight update from the fp32 copy. In bf16, small updates round back to the base value, and the bf16 update is 24% off the fp32 one in relative L2.
- No hyperparameter is tuned on test; the dev loss on the first 1,000 `medmcqa_dev` items is logged every 500 steps.

## 牵连

- Evaluation: the training prompt is `prompts.mc_prompt`, so changing the prompt means retraining.
- Grafting ranks entries of `fp32/` minus the base weights.

## 代码

- code/finetune.py: build_example, collate_left_padded, completion_loss, make_trainer_class, main

## 测试

- tests/test_finetune.py

## 未定

- Whether to train on the letter alone. The base model gives `<|im_end|>` after the letter a log-probability of about -45, so the first ~20 updates mostly teach the model to stop after the letter. That is a format change that the letter-scoring metric does not see, but it is in the weight update.
