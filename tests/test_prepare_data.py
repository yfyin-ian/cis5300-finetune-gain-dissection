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


def item(i, question, options=("w", "x", "y", "z"), answer=0):
    return {"id": f"t-{i}", "source": "t", "question": question, "options": list(options), "answer": answer,
            "subject": ""}


def test_dedupe_keeps_first_of_each_group_and_drops_conflicting_labels():
    from collections import Counter

    items = [
        item(0, "What is x?"),
        item(1, "what is X", options=("z", "y", "x", "w"), answer=3),  # same question, options reordered, same answer
        item(2, "Other?"),
        item(3, "Other", answer=1),  # same question and options, different answer
        item(4, "What is x?", options=("a", "b", "c", "d")),  # same stem, different options: kept
    ]
    counts = Counter()
    kept = prepare_data.dedupe(items, counts)
    assert [i["id"] for i in kept] == ["t-0", "t-4"]
    assert counts == {"dropped_duplicate": 1, "dropped_conflicting_label": 2}


def test_filter_aux_applies_the_steps_in_order_and_counts_each():
    from collections import Counter

    items = [item(0, "Keep me"), item(1, "keep me!"), item(2, "In another split"), item(3, "Too long " * 5),
             item(4, "Short enough")]
    counts = Counter()
    kept = prepare_data.filter_aux(items, {prepare_data.normalize("In another split")},
                                   lambda it: len(it["question"]), 20, counts)
    assert [i["id"] for i in kept] == ["t-0", "t-4"]
    assert counts["dropped_duplicate"] == 1
    assert counts["dropped_overlap_with_other_splits"] == 1
    assert counts["dropped_too_long"] == 1
    assert counts["kept"] == 2


def test_medical_keywords_match_whole_words_only():
    assert prepare_data.medical_keywords(item(0, "The patient's symptoms:", ("Drug A", "b", "c", "d"))) == {
        "patient", "symptoms", "drug"}
    assert prepare_data.medical_keywords(item(0, "Drugstore cowboys and medicinal herbs")) == set()


def test_length_stats_match_finetune_definitions():
    stats = prepare_data.length_stats([5, 1, 300, 2000, 3])
    assert stats["median_length"] == 5
    assert stats["max_length"] == 2000
    assert stats["total_tokens"] == 2309
    assert stats["histogram"] == {"1-128": 3, "129-256": 0, "257-512": 1, "513-1024": 0, ">1024": 1}


def test_only_accepts_split_names():
    assert prepare_data.parse_args(["--only", "aux_mc_train"]).only == ["aux_mc_train"]
    assert prepare_data.parse_args([]).only is None
    with pytest.raises(SystemExit):
        prepare_data.parse_args(["--only", "nonsense"])


def test_training_example_length_is_the_untruncated_finetune_length():
    transformers = pytest.importorskip("transformers")
    import sys

    sys.path.insert(0, str(ROOT / "code"))
    import finetune

    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(finetune.MODEL, local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    example = item(0, "Which planet is largest? " * 3, ("Mars", "Jupiter", "Venus", "Earth"), 1)
    n = prepare_data.training_example_length(tokenizer, example)
    built = finetune.build_example(tokenizer, example, max_length=n)
    assert len(built["input_ids"]) == n and not built["truncated"]
    assert finetune.build_example(tokenizer, example, max_length=n - 1)["truncated"]


AUX = SPLITS / "aux_mc_train.jsonl"


@pytest.mark.skipif(not AUX.exists(), reason="run code/prepare_data.py --only aux_mc_train first")
def test_aux_train_shares_no_stem_with_any_other_split():
    aux = load_stems("aux_mc_train")
    for name in ("medmcqa_train", "medmcqa_dev", "medmcqa_test", "medqa_dev", "medqa_test",
                 "mmlu_nonmed_dev", "mmlu_nonmed_test"):
        assert not aux & load_stems(name), name


@pytest.mark.skipif(not AUX.exists(), reason="run code/prepare_data.py --only aux_mc_train first")
def test_aux_train_ids_are_unique_and_in_source_order():
    with AUX.open() as handle:
        rows = [int(json.loads(line)["id"].removeprefix("mmlu-aux-")) for line in handle]
    assert rows == sorted(set(rows))
