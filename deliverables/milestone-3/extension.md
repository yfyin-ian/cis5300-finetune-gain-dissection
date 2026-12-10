# Extension: a linear probe as the knowledge score

Milestone 2 scored knowledge with cloze accuracy, which is near chance on the base model and does not move with fine-tuning. The extension scores knowledge with a linear probe on the model's hidden states. The model reads the question and one candidate answer as plain text (`Question: ...\nAnswer: <option>`), with no option list and no letters. The probe takes the hidden state at the last token and picks the correct answer among the item's four candidates. Each model gets its own probe, fitted the same way; the difference in probe accuracy between the fine-tuned and base models is the knowledge gain.

## Results

Test accuracy (%), with the paired 95% bootstrap interval of the difference.

| Test set | Measure | Base | Fine-tuned | Difference |
| --- | --- | --- | --- | --- |
| MedMCQA | Multiple choice | 46.1 | 66.0 | +19.9 [19.0, 20.8] |
| MedMCQA | Cloze | 32.9 | 33.1 | +0.3 [-0.4, 0.9] |
| MedMCQA | Probe | 40.6 | 54.2 | +13.6 [12.8, 14.5] |
| MedMCQA | Probe, question removed | 30.9 | 31.6 | +0.7 [0.0, 1.3] |
| MedQA | Probe | 38.4 | 43.1 | +4.7 [1.8, 7.8] |
| Non-medical MMLU | Probe | 49.0 | 52.8 | +3.8 [3.0, 4.6] |

## Files

- `probe_knowledge.py`: the extension. Three subcommands: `extract`, `cv`, `transfer`.
- `evaluate_model.py`, `prompts.py`, `score.py`: model loading, the prompt texts and the scoring functions it imports. `evaluate_model.py` also has a new `--format verify`, a yes/no prompt per option that we tried as a second measure.
- `finetune.py`: the Milestone 2 fine-tune with a new `--save-steps` option, which saves snapshots during training.

These are copies of `code/` in the repository (https://github.com/yfyin-ian/cis5300-finetune-gain-dissection); they import each other, so keep them together. Run from the repository root after `uv sync` and `uv run python code/prepare_data.py --out data/splits`.

## Usage

```bash
S=data/splits
BASE=Qwen/Qwen3-1.7B
FT=checkpoints/2026-11-18-qwen3-1.7b-medmcqa   # the Milestone 2 fine-tuned model

# 1. Cache hidden states: one text per (question, option), last token, every layer.
#    About one minute and 7 GB per model for medmcqa_dev on one A100;
#    files go to /tmp/knowledge-probe-features/<tag>/.
python code/probe_knowledge.py extract --model $BASE --tag base      --split $S/medmcqa_dev.jsonl --variant plain
python code/probe_knowledge.py extract --model $FT   --tag finetuned --split $S/medmcqa_dev.jsonl --variant plain

# 2. Dev score: nested 5-fold cross-validation. The layer and the L2 penalty
#    are chosen on an inner split of the training folds. About 2.5 minutes.
python code/probe_knowledge.py cv --tag base      --split $S/medmcqa_dev.jsonl --variant plain
python code/probe_knowledge.py cv --tag finetuned --split $S/medmcqa_dev.jsonl --variant plain

# 3. Test score: fit on the dev split, predict the test split once.
python code/probe_knowledge.py extract --model $BASE --tag base --split $S/medmcqa_test.jsonl --variant plain
python code/probe_knowledge.py transfer --tag base --train-split $S/medmcqa_dev.jsonl \
    --split $S/medmcqa_test.jsonl --variant plain
# (repeat with --model $FT --tag finetuned)

# 4. Knowledge gain: paired difference between the two prediction files.
python code/score.py --gold $S/medmcqa_test.jsonl \
    --pred runs/2026-12-09-knowledge-probe/finetuned/medmcqa_test.probe-plain.from-medmcqa_dev.jsonl \
    --base runs/2026-12-09-knowledge-probe/base/medmcqa_test.probe-plain.from-medmcqa_dev.jsonl
```

Step 4 prints:

```
n          16852
accuracy   54.21%  95% CI [53.48, 54.97]
base       40.60%  95% CI [39.85, 41.34]
pred-base  13.61 points  paired 95% CI [12.78, 14.47]
```

Options:

- `--no-question` (on `extract`, `cv` and `transfer`) replaces the question with an empty string, the control in the table.
- `--variant chat` puts the question in a user turn and the option in an assistant turn. It scored lower than `plain` on the base model (40.4 against 42.0 on MedMCQA dev), so `plain` is the input we use.

Prediction files are `runs/2026-12-09-knowledge-probe/<tag>/<split>.probe-plain.jsonl`, one line per item with `id`, `pred` and the four probe `scores`; the `.meta.json` next to each records the accuracy, the layer and penalty chosen, and the accuracy at every layer.

## Snapshots during fine-tuning

```bash
python code/finetune.py --train $S/medmcqa_train.jsonl --eval $S/medmcqa_dev.jsonl \
    --out checkpoints/2026-12-09-qwen3-1.7b-medmcqa-snapshots \
    --log-dir runs/2026-12-09-finetune-snapshots \
    --save-steps 10,20,40,80,160,320,640,1000,1500 --no-fp32-copy
```

Each snapshot in `<out>/steps/step-<n>/` loads like any model; run steps 1 and 2 on it with its own `--tag`.
