# Knowledge probe

## 现在

`code/probe_knowledge.py` measures how well a model's hidden states pick the correct answer when the model reads the question and one candidate answer, with no option list and no letters. It has three subcommands.

- `extract` runs a model over a split and caches, for each item and each of its four options, the hidden state at the last token of every transformer layer output (`hidden_states[1:]`; in Hugging Face Qwen3 the last entry already has the final RMSNorm applied). The cache is float16 `[items, 4, layers, width]` in `/tmp/knowledge-probe-features/<tag>/<split>.<variant>.npy`, with ids and gold answers in a `.json` next to it. It reads the layer count and width from the model config. For `medmcqa_dev` and Qwen3-1.7B a file is 7.24 GiB and takes about one minute on one A100.
- `cv` fits and scores the probe with nested 5-fold cross-validation inside one split and writes `runs/2026-12-09-knowledge-probe/<tag>/<split>.probe-<variant>.jsonl` (`id`, `pred`, four `scores`; `score.py` reads it) and a `.meta.json` with accuracy, 95% CI, the layer and lambda chosen in each fold, the inner accuracy tables and a per-layer curve. It takes about 2.5 minutes for `medmcqa_dev` on one A100.
- `transfer` fits on all of one split and predicts another, and writes `<split>.probe-<variant>.from-<train split>.jsonl` and its `.meta.json`.

Two input texts:

- `plain`: the cloze text, `Question: {question}\nAnswer: {option}`, tokenized as the cloze format tokenizes it; the last token is the option's last token.
- `chat`: a Qwen3 chat with the question as the user turn and the option as the assistant turn, thinking off, ending at the `<|im_end|>` that closes the assistant turn.

`--no-question` replaces the question with an empty string, so the probe sees the options alone.

The probe for one layer: each item's mean over its four options is subtracted, then every dimension is standardized with the training items' mean and standard deviation. One weight vector scores each option as a dot product; the loss is the mean cross-entropy of the four-way softmax against the gold option plus lambda times the squared norm of the weights. Newton's method fits it in float32 to convergence.

Nested cross-validation: the outer fold of an item is `int(sha256(id)) % 5`. Inside the four training folds, the items with `int(sha256("inner:" + id)) % 5 == 0` (about 20%) are the inner validation set. Every layer is fitted with every lambda in {1e-3, 1e-2, 1e-1, 1, 10} on the rest; the layer and lambda with the best inner accuracy are refitted on all four folds and predict the outer fold. Ties go to the earlier layer, then the larger lambda. The per-layer curve does the same at each fixed layer, choosing only lambda. `transfer` chooses the layer and lambda the same way on an inner 20% of the training split.

`code/probe_grafts.py` caches the same features for magnitude grafts, which exist only in memory. It loads the base and fine-tuned models, computes the update once and builds each budget's graft with `graft.py`'s functions, so a graft here is the model `graft.py` scores at that budget. It writes each graft's features under the tag `graft-<budget>` (budget spelled as given, e.g. `graft-1e-2`), with the budget, eligible set, grafted count and fine-tuned path added to the `.json`; `cv` and `transfer` then run on that tag unchanged. The base model, the fine-tuned fp32 weights and the update stay in CPU memory; the update visits the GPU once to find the thresholds, and the GPU then holds one bf16 graft and the extraction batch at a time. Extracting a graft on `medmcqa_dev` peaked at 23,346 MiB on an A100; building one graft takes 18-47 seconds on the CPU.

## 规则

- The project's probe input is `plain`. It was chosen on the base model alone (nested CV on `medmcqa_dev`: 41.97% for `plain`, 40.44% for `chat`) before any fine-tuned model was scored.
- Every model gets its own probe, fitted with the same procedure, the same folds and the same lambda grid; a model's knowledge score is its own probe's accuracy.
- Test splits are scored only in `transfer` mode, from a dev split. There is no cross-validation inside a test split.
- A graft's knowledge score is its own probe's accuracy, fitted by the same procedure; its recovery is measured against the base and fine-tuned models' probes. A graft is scored on a test split only at the budget chosen by the grafting rule (`docs/requirements/grafting.md`), by transfer from dev.
- The lambda grid and the selection procedure are fixed; on the base model the best lambda at the good layers is 0.1 or 1, inside the grid.

## 牵连

- Evaluation: the `plain` text is the cloze format's text, built with `prompts.cloze_prompt`, `prompts.cloze_continuations` and `evaluate_model.cloze_tokens`; changing the cloze prompt changes the probe input.
- Grafting: scoring a grafted model with the probe needs its own feature extraction and probe fit; `code/probe_grafts.py` does the extraction.

## 代码

- code/probe_knowledge.py: option_token_ids, extract, load_features, hash_bucket, prepare, fit_probe, select_and_fit, fit_and_score, best_pair, cross_validate, transfer, write_scores, main
- code/probe_grafts.py: graft_tag, thresholds_on, extract_graft, main

## 测试

- tests/test_probe_knowledge.py
- tests/test_probe_grafts.py
