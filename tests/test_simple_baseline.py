import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("simple_baseline", ROOT / "code" / "simple_baseline.py")
simple_baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(simple_baseline)

score_spec = importlib.util.spec_from_file_location("score", ROOT / "code" / "score.py")
score = importlib.util.module_from_spec(score_spec)
score_spec.loader.exec_module(score)


def items(answers):
    return [{"id": f"q{i}", "answer": a} for i, a in enumerate(answers)]


def test_majority_answer_is_the_most_frequent_index():
    assert simple_baseline.majority_answer(items([2, 2, 1, 0, 2, 3])) == 2


def test_majority_answer_breaks_ties_by_lowest_index():
    assert simple_baseline.majority_answer(items([3, 1, 3, 1])) == 1


def test_random_predictions_are_reproducible_and_in_range():
    eval_items = items([0] * 2000)
    first = simple_baseline.predict_random(eval_items, seed=5300)
    assert first == simple_baseline.predict_random(eval_items, seed=5300)
    assert first != simple_baseline.predict_random(eval_items, seed=1)
    assert set(first) == {0, 1, 2, 3}
    for option in range(4):
        assert first.count(option) / len(first) == pytest.approx(0.25, abs=0.04)


def test_cli_writes_a_file_score_py_accepts(tmp_path):
    train = tmp_path / "train.jsonl"
    split = tmp_path / "split.jsonl"
    train.write_text("".join(json.dumps(x) + "\n" for x in items([1, 1, 0])))
    split.write_text("".join(json.dumps(x) + "\n" for x in items([1, 0, 1, 2])))
    out = tmp_path / "out" / "pred.jsonl"
    simple_baseline.main(["--train", str(train), "--split", str(split), "--method", "majority", "--out", str(out)])
    assert [json.loads(line)["pred"] for line in out.read_text().splitlines()] == [1, 1, 1, 1]
    assert score.score(split, out)["accuracy"] == pytest.approx(0.5)
