#!/usr/bin/env bash
# Options-only cloze: the cloze score with the question replaced by "" (prompt
# "Question: \nAnswer:"), on MedMCQA dev and then test, for the base model, the Nov 18
# fine-tune and the three fine-tuning-targets models. It measures how well a model picks
# the gold option from the option texts alone, the cloze counterpart of the
# options-only probe.
#
# The question-free splits are written to /tmp/fine-tuning-targets/ (ids and answers
# unchanged); predictions go to runs/2026-12-09-fine-tuning-targets/<model>/final/.
# Run from the repo root with CUDA_VISIBLE_DEVICES set.
set -euo pipefail
OUT=runs/2026-12-09-fine-tuning-targets
TMP=/tmp/fine-tuning-targets
mkdir -p "$TMP"
for split in medmcqa_dev medmcqa_test; do
    [[ -f $TMP/$split.no-question.jsonl ]] || uv run --no-sync python -c "
import json, sys
with open('data/splits/$split.jsonl') as src, open('$TMP/$split.no-question.jsonl', 'w') as dst:
    for line in src:
        item = json.loads(line)
        item['question'] = ''
        dst.write(json.dumps(item) + '\n')
"
done

declare -A MODEL=(
    [base]=Qwen/Qwen3-1.7B
    [nov18]=checkpoints/2026-11-18-qwen3-1.7b-medmcqa
    [letters-only]=checkpoints/2026-12-09-qwen3-1.7b-medmcqa-letters-only
    [answer-text]=checkpoints/2026-12-09-qwen3-1.7b-medmcqa-answer-text
    [letter-explanation]=checkpoints/2026-12-09-qwen3-1.7b-medmcqa-letter-explanation
)
for split in medmcqa_dev medmcqa_test; do
    for name in base nov18 letters-only answer-text letter-explanation; do
        out=$OUT/$name/final/$split.cloze-no-question.jsonl
        [[ -f ${out%.jsonl}.meta.json ]] && continue
        if [[ $name == letter-explanation ]]; then  # wait until the fine-tune has saved its final model
            until grep -qxF "saved model to ${MODEL[$name]}" runs/2026-12-09-finetune-letter-explanation/train.log; do sleep 30; done
        fi
        mkdir -p "$(dirname "$out")"
        echo "$(date '+%F %T') $name $split"
        HF_HUB_OFFLINE=1 uv run --no-sync python code/evaluate_model.py --model "${MODEL[$name]}" \
            --split "$TMP/$split.no-question.jsonl" --format cloze --out "$out" > "${out%.jsonl}.log" 2>&1
    done
done
