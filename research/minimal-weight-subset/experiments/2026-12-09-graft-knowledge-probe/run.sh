#!/usr/bin/env bash
# Score the magnitude grafts of the Nov 18 fine-tune with the knowledge probe.
# Usage, from the repo root:  bash research/minimal-weight-subset/experiments/2026-12-09-graft-knowledge-probe/run.sh <gpu index>
# Dev: every budget is cross-validated on medmcqa_dev. Test: only the budget
# selected in runs/2026-11-18-graft-magnitude/selection.json (1e-1), by a probe
# fitted on its dev features. Feature caches are deleted as soon as they are scored.
set -euo pipefail

export CUDA_VISIBLE_DEVICES="$1"
FT=checkpoints/2026-11-18-qwen3-1.7b-medmcqa/fp32
OUT=runs/2026-12-09-graft-probe
REF=runs/2026-12-09-knowledge-probe
FEATURES=/tmp/knowledge-probe-features
BUDGETS="1e-5 1e-4 1e-3 1e-2 1e-1"
SELECTED=1e-1
DEV=data/splits/medmcqa_dev.jsonl
TEST=data/splits/medmcqa_test.jsonl
PY="uv run --no-sync python"
mkdir -p "$OUT"

$PY code/probe_grafts.py --ft "$FT" --budgets $BUDGETS --splits "$DEV"
for b in $BUDGETS; do
  $PY code/probe_knowledge.py cv --tag "graft-$b" --split "$DEV" --variant plain --out-dir "$OUT"
  [ "$b" = "$SELECTED" ] || rm -r "$FEATURES/graft-$b"
done

$PY code/probe_grafts.py --ft "$FT" --budgets "$SELECTED" --splits "$TEST"
$PY code/probe_knowledge.py transfer --tag "graft-$SELECTED" --train-split "$DEV" --split "$TEST" \
  --variant plain --out-dir "$OUT"
rm -r "$FEATURES/graft-$SELECTED"

for b in $BUDGETS; do
  $PY code/score.py --gold "$DEV" --pred "$OUT/graft-$b/medmcqa_dev.probe-plain.jsonl" \
    --base "$REF/base/medmcqa_dev.probe-plain.jsonl" --ft "$REF/finetuned/medmcqa_dev.probe-plain.jsonl" \
    --json > "$OUT/graft-$b/medmcqa_dev.probe-plain.score.json"
done
$PY code/score.py --gold "$TEST" --pred "$OUT/graft-$SELECTED/medmcqa_test.probe-plain.from-medmcqa_dev.jsonl" \
  --base "$REF/base/medmcqa_test.probe-plain.from-medmcqa_dev.jsonl" \
  --ft "$REF/finetuned/medmcqa_test.probe-plain.from-medmcqa_dev.jsonl" \
  --json > "$OUT/graft-$SELECTED/medmcqa_test.probe-plain.from-medmcqa_dev.score.json"
echo "graft probe scoring finished"
