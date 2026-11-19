# Simple baseline

## 现在

`code/simple_baseline.py` writes a prediction file for any split without a model. `--method majority` predicts the most frequent answer in `medmcqa_train` (A) for every item; `--method random` picks uniformly from A-D with seed 5300. Its output is scored with `code/score.py` like any other system.

## 规则

- The simple baselines are scored on test as well as dev; they have nothing to tune.

## 代码

- code/simple_baseline.py: majority_answer, predict_majority, predict_random, write_predictions, main

## 测试

- tests/test_simple_baseline.py
