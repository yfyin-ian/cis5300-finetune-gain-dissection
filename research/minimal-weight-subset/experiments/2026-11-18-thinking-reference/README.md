# Thinking mode as a reference for the base model

Question: does Qwen3-1.7B score much higher with thinking mode on than in our evaluation format (log-probability of the letters A-D, thinking off)?

Conclusion: yes, by 5-9 points on top of what generation alone gives, and the gain is reasoning, not answer format. Generating an answer with thinking off adds 1-4 points over the log-prob letter; thinking on adds another 5-9. The parser costs under one point. Thinking on writes about ten times as many tokens as thinking-off generation.

## Setup

Base model `Qwen/Qwen3-1.7B`, dev splits only, three ways of answering:

1. **Log-prob letter, thinking off.** The existing predictions from `runs/2026-11-18-base-model/<split>.mc.jsonl`.
2. **Generate and parse, thinking off.** Temperature 0.7, top-p 0.8, top-k 20, up to 512 new tokens.
3. **Generate and parse, thinking on.** Temperature 0.6, top-p 0.95, top-k 20, up to 4,096 new tokens.

Rows 2 and 3 use `code/generate_answers.py`: one sample per item with fixed torch seeds, and the prompt `prompts.mc_generation_message`, which shows the same question and options as row 1 but asks the model to end with "Answer: X". The parser drops everything up to `</think>` and takes the last "Answer: X". If there is none, it takes the last "answer is X", and failing that a reply that is only a letter. Anything else counts as wrong.

Items: all of `medqa_dev` (1,000) and `mmlu_nonmed_dev` (1,301), and 1,000 items of `medmcqa_dev` drawn with `random.Random(5300).sample` over the file's items in file order. The medmcqa sample ids, gold and row-1 subset are in `runs/2026-11-18-thinking-reference/medmcqa_dev.sample1000.*`. All runs were on one A100 (GPU 0) and scored with `code/score.py`. Differences use the paired bootstrap against row 1 on the same items.

## Results

Accuracy (%) with 95% bootstrap CIs; differences are against row 1, in points, with paired 95% CIs.

| Split | Row 1: log-prob, off | Row 2: generate, off | Row 2 - row 1 | Row 3: generate, on | Row 3 - row 1 | Row 3 - row 2 |
| --- | --- | --- | --- | --- | --- | --- |
| MedQA dev (1,000) | 42.7 [39.6, 45.7] | 45.8 [42.7, 48.8] | +3.1 [0.3, 5.9] | 51.5 [48.4, 54.6] | +8.8 [5.6, 11.9] | +5.7 [2.7, 8.8] |
| MMLU non-medical dev (1,301) | 54.7 [52.0, 57.4] | 58.9 [56.2, 61.6] | +4.2 [1.7, 6.6] | 67.6 [65.0, 70.1] | +12.8 [10.1, 15.7] | +8.7 [6.2, 11.1] |
| MedMCQA dev sample (1,000) | 49.0 [46.0, 52.2] | 50.4 [47.3, 53.5] | +1.4 [-1.4, 4.3] | 55.7 [52.6, 58.7] | +6.7 [3.6, 9.7] | +5.3 [2.3, 8.2] |

Output length, parsing and run time:

| Run | Mean / median new tokens | Parse failures | Truncated at the cap | Generation time |
| --- | --- | --- | --- | --- |
| MedQA, off | 195 / 180 | 3 | 2 | 82 s |
| MedQA, on | 1,688 / 1,403 | 35 | 47 | 1,010 s |
| MMLU, off | 121 / 82 | 40 | 31 | 95 s |
| MMLU, on | 1,154 / 738 | 25 | 51 | 962 s |
| MedMCQA, off | 90 / 68 | 6 | 3 | 47 s |
| MedMCQA, on | 1,205 / 911 | 4 | 12 | 667 s |

Most parse failures are truncated outputs. Among the rest, two formats recur. With thinking on, the model sometimes ends its reasoning with "Answer: A" and then replies only "A. <option text>" after `</think>`. All 13 such MedQA failures were option A. With thinking off, it sometimes replies "B. <option text>" or writes "Answer: **C**". A looser parser that also accepts these (`analyze.py` in the run directory) changes accuracy by at most 0.7 points (MedQA thinking on: 51.5 to 52.2).

A truncated thinking-on output has no `</think>`, so the parser reads the unfinished reasoning. That gives a letter for about half of them (25 of 47 on MedQA), mostly from an "answer is X" mid-thought. They are 23-28% correct, so they hardly move the totals.

## Why the thinking-on gain is reasoning

- **It fixes the items row 1 misses.** On the items the log-prob letter gets wrong, thinking-off generation gets 21% (MedQA), 27% (MMLU) and 22% (MedMCQA) right, which is at or below the 25% of random guessing. Thinking on gets 31%, 45% and 31%. On the items row 1 gets right, both generation runs keep about 80% (MMLU 85-86%). That loss comes from sampling one answer at temperature 0.6-0.7, and it is the same with thinking on or off.
- **Answers change, not just their format.** Thinking-off generation already disagrees with the log-prob letter on 28-31% of answered items. Thinking on disagrees on 36-39%, and with thinking-off generation on 30-37%. All three agree on only 50-55% of items.
- **The MMLU gain sits in subjects that need calculation.** Elementary mathematics goes from 16 to 38 of 41, high school physics from 4 to 13 of 17, high school statistics from 11 to 20 of 22, and moral scenarios from 30 to 48 of 100. Recall-heavy subjects such as philosophy, jurisprudence and professional psychology stay flat.
- **Wrong answers come with longer reasoning.** Thinking-on outputs that end wrong average 1,430-1,890 tokens, against 920-1,500 for correct ones.

The thinking-off generation gain over row 1 (+1.4 to +4.2) is the format part: the same model and the same thinking-off mode do a little better when they write a short explanation before the letter than when they must put the letter first.

Cost: the three thinking-on runs took 44 minutes of generation on one A100, the three thinking-off runs under 4 minutes, and log-prob scoring of all three dev sets in both formats takes about 3 minutes.

## Files

- Code: `code/generate_answers.py` (generation and parser), `prompts.mc_generation_message`; tests in `tests/test_generate_answers.py`.
- Runs: `runs/2026-11-18-thinking-reference/` holds `<split>.gen-<on|off>.jsonl` (with `raw_output`), `.meta.json`, `.score.json`, the looser re-parse `.loose.jsonl`, `analysis.json`, and the scripts `run_all.sh`, `score_all.sh` and `analyze.py`. `timing/` holds the 64-item timing runs.
