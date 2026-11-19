# Simple baseline

`simple-baseline.py` answers every question without reading it. It has two methods:

- **Majority class**: find the answer letter that is correct most often in the training split (`medmcqa_train`) and predict it for every item. In training the correct answer is A for 29.3% of items, B 26.1%, C 23.1% and D 21.5%, so this baseline always answers A.
- **Random**: pick A-D uniformly at random for each item, with seed 5300 so the output is the same on every run. Its expected accuracy is 25%.

These baselines show how much a system can score from the answer distribution alone. Any model has to clear them before its answers say anything about medical knowledge.

## Usage

```bash
python simple-baseline.py --train data/splits/medmcqa_train.jsonl \
    --split data/splits/medmcqa_test.jsonl --method majority \
    --out runs/2026-11-18-simple-baseline/medmcqa_test.majority.jsonl
python score.py --gold data/splits/medmcqa_test.jsonl \
    --pred runs/2026-11-18-simple-baseline/medmcqa_test.majority.jsonl
```

`--method random` gives the random baseline. The output has one line per item in the format that `score.py` reads (`pred` is the option index, 0 = A):

```json
{"id": "medmcqa-0006228f-045e-4ccc-9b74-0c56af678e3b", "pred": 0}
{"id": "medmcqa-0008e2db-0011-4d42-b804-f912139be44e", "pred": 0}
{"id": "medmcqa-000dd38b-1d32-4390-9840-27452bd2e383", "pred": 0}
```

## Test-set scores

Accuracy (%) from `score.py`, with 95% bootstrap confidence intervals:

| Test set | n | Majority class (A) | Random |
| --- | ---: | --- | --- |
| MedMCQA | 16,852 | 29.25 [28.55, 29.94] | 24.98 [24.34, 25.63] |
| MedQA | 1,273 | 27.73 [25.29, 30.16] | 25.37 [22.94, 27.73] |
| Non-medical MMLU | 11,930 | 22.97 [22.21, 23.72] | 25.06 [24.30, 25.85] |

The majority class beats random only on MedMCQA, whose answers lean towards A in every split. On MedQA and MMLU the answers are spread almost evenly, so always answering A gives about 25% or less.
