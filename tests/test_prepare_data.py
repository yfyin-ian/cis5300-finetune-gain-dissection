import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"

spec = importlib.util.spec_from_file_location("prepare_data", ROOT / "code" / "prepare_data.py")
prepare_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_data)


def test_normalize_ignores_case_punctuation_and_spacing():
    assert prepare_data.normalize("Which  of the following:") == prepare_data.normalize("which of the following")


def test_split_bucket_is_stable_and_roughly_80_10_10():
    keys = [f"question {i}" for i in range(20000)]
    buckets = [prepare_data.split_bucket(k) for k in keys]
    assert buckets == [prepare_data.split_bucket(k) for k in keys]
    share = {name: buckets.count(name) / len(buckets) for name in ("train", "dev", "test")}
    assert share["train"] == pytest.approx(0.8, abs=0.02)
    assert share["dev"] == pytest.approx(0.1, abs=0.02)
    assert share["test"] == pytest.approx(0.1, abs=0.02)


def load_stems(name: str) -> set[str]:
    with (SPLITS / f"{name}.jsonl").open() as handle:
        return {prepare_data.normalize(json.loads(line)["question"]) for line in handle}


@pytest.mark.skipif(not SPLITS.exists(), reason="run code/prepare_data.py first")
def test_medmcqa_splits_share_no_question_stem():
    train, dev, test = (load_stems(f"medmcqa_{n}") for n in ("train", "dev", "test"))
    assert not train & dev
    assert not train & test
    assert not dev & test


@pytest.mark.skipif(not SPLITS.exists(), reason="run code/prepare_data.py first")
def test_eval_sets_share_no_stem_with_training_data():
    train = load_stems("medmcqa_train")
    for name in ("medqa_dev", "medqa_test", "mmlu_nonmed_dev", "mmlu_nonmed_test"):
        assert not train & load_stems(name), name


@pytest.mark.skipif(not SPLITS.exists(), reason="run code/prepare_data.py first")
def test_every_item_has_four_options_and_a_valid_answer():
    for path in SPLITS.glob("*.jsonl"):
        with path.open() as handle:
            for line in handle:
                item = json.loads(line)
                assert len(item["options"]) == 4, path.name
                assert 0 <= item["answer"] <= 3, path.name
