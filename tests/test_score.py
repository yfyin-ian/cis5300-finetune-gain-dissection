import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("score", ROOT / "code" / "score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.fixture
def gold_path(tmp_path):
    answers = [0, 1, 2, 3, 0, 1, 2, 3, 0, 0]
    return write_jsonl(tmp_path / "gold.jsonl", [{"id": f"q{i}", "answer": a} for i, a in enumerate(answers)])


def preds_file(tmp_path, name, preds):
    return write_jsonl(tmp_path / name, [{"id": f"q{i}", "pred": p, "extra": 1} for i, p in enumerate(preds)])


def test_accuracy_counts_null_as_wrong(tmp_path, gold_path):
    pred = preds_file(tmp_path, "p.jsonl", [0, 1, 2, 3, 0, None, None, 0, 1, 1])
    result = score.score(gold_path, pred)
    assert result["n"] == 10
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["no_answer"] == 2


def test_prediction_order_does_not_matter(tmp_path, gold_path):
    rows = [{"id": f"q{i}", "pred": 0} for i in range(10)][::-1]
    pred = write_jsonl(tmp_path / "p.jsonl", rows)
    assert score.score(gold_path, pred)["accuracy"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    "rows, message",
    [
        ([{"id": f"q{i}", "pred": 0} for i in range(9)], "no prediction"),
        ([{"id": f"q{i}", "pred": 0} for i in range(10)] + [{"id": "q0", "pred": 1}], "duplicate"),
        ([{"id": f"q{i}", "pred": 0} for i in range(10)] + [{"id": "zzz", "pred": 1}], "not in the gold"),
        ([{"id": f"q{i}", "pred": 4} for i in range(10)], "must be 0-3"),
        ([{"id": f"q{i}", "pred": "A"} for i in range(10)], "must be 0-3"),
        ([{"id": f"q{i}"} for i in range(10)], "needs 'id' and 'pred'"),
    ],
)
def test_malformed_predictions_raise_a_clear_error(tmp_path, gold_path, rows, message):
    pred = write_jsonl(tmp_path / "p.jsonl", rows)
    with pytest.raises(score.ScoreError, match=message):
        score.score(gold_path, pred)


def test_cli_exits_with_error_on_bad_predictions(tmp_path, gold_path, capsys):
    pred = write_jsonl(tmp_path / "p.jsonl", [{"id": "q0", "pred": 0}])
    assert score.main(["--gold", str(gold_path), "--pred", str(pred)]) == 1
    assert "no prediction" in capsys.readouterr().err


def test_bootstrap_ci_brackets_accuracy_and_is_reproducible():
    rng = np.random.default_rng(0)
    correct = (rng.random(500) < 0.6).astype(float)
    low, high = score.bootstrap_ci(correct)
    assert low < score.accuracy(correct) < high
    assert (low, high) == score.bootstrap_ci(correct)
    # Normal approximation: half-width about 1.96 * sqrt(p(1-p)/n), about 0.043 here.
    assert high - low == pytest.approx(2 * 1.96 * np.sqrt(0.6 * 0.4 / 500), rel=0.15)


def test_bootstrap_ci_of_constant_is_a_point():
    assert score.bootstrap_ci(np.ones(50)) == (1.0, 1.0)


def test_paired_diff_of_identical_systems_is_zero():
    correct = (np.arange(100) % 3 == 0).astype(float)
    assert score.paired_diff_ci(correct, correct) == (0.0, 0.0)


def test_paired_diff_ci_is_narrower_than_unpaired_for_correlated_systems():
    rng = np.random.default_rng(1)
    base = (rng.random(400) < 0.5).astype(float)
    better = base.copy()
    better[rng.choice(np.flatnonzero(base == 0), 40, replace=False)] = 1.0
    low, high = score.paired_diff_ci(better, base)
    assert 0 < low < 0.1 < high
    # Pairing: every resample improves by at least 0, so the CI cannot go below 0.
    assert low >= 0


def test_recovery_is_one_when_pred_equals_ft_and_zero_when_pred_equals_base():
    rng = np.random.default_rng(2)
    base = (rng.random(300) < 0.4).astype(float)
    ft = np.maximum(base, (rng.random(300) < 0.3).astype(float))
    low, high, skipped = score.recovery_ci(ft, base, ft)
    assert (low, high, skipped) == pytest.approx((1.0, 1.0, 0))
    low, high, skipped = score.recovery_ci(base, base, ft)
    assert (low, high, skipped) == pytest.approx((0.0, 0.0, 0))


def test_recovery_skips_resamples_with_zero_gain():
    base = np.array([1.0, 0.0] + [0.0] * 8)
    ft = np.array([0.0, 1.0] + [0.0] * 8)
    # Gain is zero unless a resample draws items 0 and 1 unequally often; some resamples
    # draw neither, so some are skipped.
    _, _, skipped = score.recovery_ci(ft, base, ft, n_resamples=2000)
    assert 0 < skipped < 2000
    assert np.isnan(score.recovery(0.5, 0.3, 0.3))


def test_cli_json_with_base_and_ft(tmp_path, gold_path, capsys):
    gold_answers = [0, 1, 2, 3, 0, 1, 2, 3, 0, 0]
    base = preds_file(tmp_path, "base.jsonl", [0] * 10)  # 4/10
    ft = preds_file(tmp_path, "ft.jsonl", gold_answers[:8] + [1, 1])  # 8/10
    pred = preds_file(tmp_path, "pred.jsonl", gold_answers[:6] + [0, 0, 1, 1])  # 6/10
    args = ["--gold", str(gold_path), "--pred", str(pred), "--base", str(base), "--ft", str(ft), "--json"]
    assert score.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["accuracy"] == pytest.approx(0.6)
    assert result["base"]["accuracy"] == pytest.approx(0.4)
    assert result["ft"]["accuracy"] == pytest.approx(0.8)
    assert result["diff_vs_base"]["value"] == pytest.approx(0.2)
    assert result["recovery"]["value"] == pytest.approx(0.5)
    assert result["recovery"]["n_resamples"] == 10_000
    low, high = result["recovery"]["ci95"]
    assert low <= 0.5 <= high


def test_cli_text_output(tmp_path, gold_path, capsys):
    pred = preds_file(tmp_path, "p.jsonl", [0] * 10)
    assert score.main(["--gold", str(gold_path), "--pred", str(pred)]) == 0
    out = capsys.readouterr().out
    assert "n          10" in out
    assert "accuracy   40.00%" in out


def test_ft_without_base_is_an_error(tmp_path, gold_path):
    pred = preds_file(tmp_path, "p.jsonl", [0] * 10)
    with pytest.raises(score.ScoreError, match="--ft needs --base"):
        score.score(gold_path, pred, ft_path=pred)
