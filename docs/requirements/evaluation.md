# Evaluation

## 现在

`code/evaluate_model.py` runs a model over one split in one format and writes a prediction file: one JSON object per item with `id`, `pred` (0-3, or null) and `scores` (four floats). `code/score.py` reads a prediction file and the split's gold answers and prints accuracy with a 95% percentile-bootstrap CI. Given a second prediction file (`--base`) it adds the paired difference; given a third (`--ft`) it adds gain recovery, `(acc - acc_base) / (acc_ft - acc_base)`, with a paired-bootstrap CI.

All three formats score log-probabilities; nothing is generated.

- Multiple choice: the question and lettered options go in a Qwen3 chat turn with thinking off (`code/prompts.py`). The prediction is whichever of the tokens A-D has the highest log-probability as the first answer token.
- Cloze: plain text `Question: ...\nAnswer:` with no options shown. Each option text is scored as a continuation; the prediction is the option with the highest log-probability per character (OLMES normalization). `raw_scores` keeps the unnormalized sums.
- Verify: one chat turn per option, thinking off, with the instruction "Decide whether the proposed answer to the question is correct. Reply with only Yes or No.", the question and that one option as `Proposed answer:`; no option list and no letters. Each option's score is log p(Yes) − log p(No) at the first answer token, and the prediction is the best of the four. The meta adds the probability mass on Yes + No and the share of gold and of non-gold options scored above 0. The base model puts all its mass on Yes or No (mean 1.000 on `medmcqa_dev`); the MedMCQA fine-tune answers this prompt with a letter, mostly A or B, and puts a mean of 0.004 (median 0.001) on Yes + No, so its verify score is read from a sliver of its distribution.

Running the base model on all three dev sets in the MC and cloze formats takes about three minutes on one A100; verify on `medmcqa_dev` takes about five.

`code/generate_answers.py` is the generate-and-parse alternative, used so far only as a reference on the base model. The model gets the same question and options, is asked to end with `Answer: X`, and generates with thinking on or off at Qwen's recommended sampling settings. The parser takes the last `Answer: X` after `</think>`, then falls back to "answer is X" and to a reply that is a single letter; anything else is null and counts as wrong. Its own decode loop drops finished rows from the batch; with thinking on, one dev set takes 11-17 minutes on one A100.

## 规则

- Fine-tuning and evaluation build the multiple-choice prompt with the same function, `prompts.mc_prompt`.
- Bootstrap: 10,000 resamples, seed 5300. Every system scored together uses the same resampled item indices.
- A prediction file must cover every gold id exactly once; otherwise `score.py` exits with an error.

## 不能坏

- The multiple-choice prompt used in evaluation is the one the fine-tuned model was trained on.

## 牵连

- Fine-tuning imports `code/prompts.py`; changing the prompt means retraining.
- The knowledge probe's `plain` input is the cloze text, built with `cloze_prompt`, `cloze_continuations` and `cloze_tokens`.
- Grafting scores its models with `predict` and `write_predictions`.

## 代码

- code/prompts.py: mc_prompt, mc_target, cloze_prompt, cloze_continuations, verify_prompt, mc_generation_message
- code/generate_answers.py: parse_answer, sample_items, generation_prompt, run_loop, main
- code/evaluate_model.py: load_model, score_mc, score_cloze, cloze_tokens, score_verify, verify_stats, predict, write_predictions, main
- code/score.py: load_gold, load_pred, bootstrap_ci, paired_diff_ci, recovery_ci, score

## 测试

- tests/test_prompts.py
- tests/test_evaluate_model.py
- tests/test_score.py
- tests/test_generate_answers.py

## 未定

- Whether to move the project to thinking on. On the base model, thinking-on generation beats the log-prob letter by 6.7-12.8 points on dev (`research/minimal-weight-subset/experiments/2026-11-18-thinking-reference/`), but grafting needs a per-item score that thinking-on generation does not give, and fine-tuning with thinking on needs reasoning traces as targets.
