# Evaluation

## 现在

`code/evaluate_model.py` runs a model over one split in one format and writes a prediction file: one JSON object per item with `id`, `pred` (0-3, or null) and `scores` (four floats). `code/score.py` reads a prediction file and the split's gold answers and prints accuracy with a 95% percentile-bootstrap CI. Given a second prediction file (`--base`) it adds the paired difference; given a third (`--ft`) it adds gain recovery, `(acc - acc_base) / (acc_ft - acc_base)`, with a paired-bootstrap CI.

Both formats score log-probabilities; nothing is generated.

- Multiple choice: the question and lettered options go in a Qwen3 chat turn with thinking off (`code/prompts.py`). The prediction is whichever of the tokens A-D has the highest log-probability as the first answer token.
- Cloze: plain text `Question: ...\nAnswer:` with no options shown. Each option text is scored as a continuation; the prediction is the option with the highest log-probability per character (OLMES normalization). `raw_scores` keeps the unnormalized sums.

Running the base model on all three dev sets in both formats takes about three minutes on one A100.

## 规则

- Fine-tuning and evaluation build the multiple-choice prompt with the same function, `prompts.mc_prompt`.
- Bootstrap: 10,000 resamples, seed 5300. Every system scored together uses the same resampled item indices.
- A prediction file must cover every gold id exactly once; otherwise `score.py` exits with an error.

## 不能坏

- The multiple-choice prompt used in evaluation is the one the fine-tuned model was trained on.

## 牵连

- Fine-tuning imports `code/prompts.py`; changing the prompt means retraining.
- Grafting scores its models with `predict` and `write_predictions`.

## 代码

- code/prompts.py: mc_prompt, mc_target, cloze_prompt, cloze_continuations
- code/evaluate_model.py: load_model, score_mc, score_cloze, cloze_tokens, predict, write_predictions, main
- code/score.py: load_gold, load_pred, bootstrap_ci, paired_diff_ci, recovery_ci, score

## 测试

- tests/test_prompts.py
- tests/test_evaluate_model.py
- tests/test_score.py

## 未定

- Generating an answer and parsing the letter, instead of scoring letter log-probabilities, with thinking on or off.
