"""Checks for the knowledge probe: folds, preprocessing, fitting and output files.

CPU only, synthetic features; the input-text checks load the Qwen3-1.7B
tokenizer from the Hugging Face cache when it is there.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

spec = importlib.util.spec_from_file_location("probe_knowledge", ROOT / "code" / "probe_knowledge.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def synthetic(n=600, layers=3, d=8, signal_layer=1, strength=3.0, seed=0, random_labels=False):
    """Features [n, 4, layers, d] with the gold option shifted along one direction at one layer."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4, layers, d))
    x += rng.normal(size=(n, 1, layers, d)) * 5  # a per-item offset the probe must ignore
    answers = rng.integers(0, 4, size=n)
    direction = rng.normal(size=d)
    x[np.arange(n), answers, signal_layer] += strength * direction / np.linalg.norm(direction)
    if random_labels:
        answers = rng.integers(0, 4, size=n)
    ids = [f"item-{i}" for i in range(n)]
    return x.astype(np.float16), ids, answers


def test_folds_are_deterministic_item_disjoint_and_balanced():
    ids = [f"medmcqa-{i}" for i in range(5000)]
    folds = probe.folds_of(ids)
    assert np.array_equal(folds, probe.folds_of(list(ids)))
    assert probe.hash_bucket("medmcqa-7") == int(__import__("hashlib").sha256(b"medmcqa-7").hexdigest(), 16) % 5
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}
    counts = np.bincount(folds)
    assert counts.min() > 900 and counts.max() < 1100
    inner = probe.inner_mask(ids)
    assert 0.17 < inner.mean() < 0.23
    # The inner split is not the outer fold again: it cuts across every fold.
    assert all(0.15 < inner[folds == f].mean() < 0.25 for f in range(5))


def test_preprocessing_uses_training_statistics_only():
    rng = np.random.default_rng(1)
    train = torch.tensor(rng.normal(size=(50, 4, 6)) * 3 + 2, dtype=torch.float32)
    test = torch.tensor(rng.normal(size=(20, 4, 6)), dtype=torch.float32)
    x_train, x_test = probe.prepare(train, test)
    x_train2, x_test2 = probe.prepare(train, test * 100 + 7)
    assert torch.equal(x_train, x_train2)
    # Each item's options are centered; train is standardized to mean 0, std 1 per dimension.
    assert torch.allclose(x_train.mean(dim=1), torch.zeros(50, 6), atol=1e-5)
    assert torch.allclose(x_train.reshape(-1, 6).std(0), torch.ones(6), atol=1e-4)
    centered = train - train.mean(dim=1, keepdim=True)
    mean, std = centered.reshape(-1, 6).mean(0), centered.reshape(-1, 6).std(0)
    expected = (test - test.mean(dim=1, keepdim=True) - mean) / std
    assert torch.allclose(x_test, expected, atol=1e-5)


def test_fit_reaches_a_stationary_point_of_the_regularized_loss():
    x, _, answers = synthetic(n=300, layers=1, d=6, signal_layer=0)
    (xt,) = probe.prepare(torch.tensor(x[:, :, 0, :]))
    y = torch.tensor(answers)
    for lam in (1e-3, 1.0):
        w = probe.fit_probe(xt, y, lam).requires_grad_(True)
        probe.probe_loss(w, xt, y, lam).backward()
        assert w.grad.norm() < 1e-4


def test_planted_signal_is_recovered_at_its_layer():
    x, ids, answers = synthetic(n=600, layers=3, signal_layer=1)
    result = probe.cross_validate(x, ids, answers, device="cpu", log=lambda *_: None)
    accuracy = (result["scores"].argmax(-1) == answers).mean()
    assert accuracy > 0.85
    assert [c["layer"] for c in result["chosen"]] == [2] * 5  # layers are reported from 1
    curve = probe.per_layer_accuracy(result["per_layer_scores"], answers)
    assert curve[1] > 0.85 and curve[0] < 0.35 and curve[2] < 0.35


def test_random_labels_give_chance_accuracy():
    x, ids, answers = synthetic(n=1200, layers=2, random_labels=True, seed=3)
    result = probe.cross_validate(x, ids, answers, device="cpu", log=lambda *_: None)
    accuracy = (result["scores"].argmax(-1) == answers).mean()
    assert 0.20 < accuracy < 0.30


def test_every_item_gets_one_out_of_fold_prediction():
    x, ids, answers = synthetic(n=200, layers=2)
    folds = probe.folds_of(ids)
    result = probe.cross_validate(x, ids, answers, device="cpu", log=lambda *_: None)
    assert result["scores"].shape == (200, 4)
    assert sum(c["n_test"] for c in result["chosen"]) == 200
    assert [c["n_test"] for c in result["chosen"]] == np.bincount(folds).tolist()


def test_transfer_fits_on_one_split_and_scores_the_other():
    x, ids, answers = synthetic(n=600, layers=3, signal_layer=2, seed=4)
    x_b, _, answers_b = synthetic(n=200, layers=3, signal_layer=2, seed=5)
    result = probe.transfer(x, answers, ids, x_b, device="cpu")
    assert result["layer"] == 3
    assert result["scores"].shape == (200, 4)
    # The planted direction differs between the two synthetic sets, so only check the shapes and the choice.


def test_prediction_file_passes_score_load_pred(tmp_path):
    x, ids, answers = synthetic(n=50, layers=1, signal_layer=0)
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text("".join(json.dumps({"id": i, "answer": int(a)}) + "\n" for i, a in zip(ids, answers)))
    scores = np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32)
    out = tmp_path / "pred.jsonl"
    probe.write_scores(out, ids, scores)
    gold = probe.score.load_gold(gold_path)
    preds = probe.score.load_pred(out, gold)
    assert preds.tolist() == scores.argmax(-1).tolist()
    assert probe.summarize(ids, answers, out)["accuracy"] == float((scores.argmax(-1) == answers).mean())


ITEM = {
    "id": "x",
    "question": "Supination and Pronation occurs at-",
    "options": ["Wrist joint", "  Radio-ulnar joints ", "Elbowjoint", "Midcarpaljont"],
    "answer": 1,
}


def qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen3-1.7B tokenizer is not in the local Hugging Face cache")


def test_plain_texts_are_the_cloze_texts():
    tokenizer = qwen_tokenizer()
    seqs = probe.option_token_ids(tokenizer, ITEM, "plain")
    assert [tokenizer.decode(s) for s in seqs] == [
        "Question: Supination and Pronation occurs at-\nAnswer: " + o.strip() for o in ITEM["options"]]


def test_chat_texts_end_at_the_assistant_im_end():
    tokenizer = qwen_tokenizer()
    seqs = probe.option_token_ids(tokenizer, ITEM, "chat")
    assert all(s[-1] == tokenizer.convert_tokens_to_ids("<|im_end|>") for s in seqs)
    assert tokenizer.decode(seqs[1]) == (
        "<|im_start|>user\nSupination and Pronation occurs at-<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nRadio-ulnar joints<|im_end|>")
    no_question = probe.option_token_ids(tokenizer, dict(ITEM, question=""), "chat")
    assert tokenizer.decode(no_question[0]).startswith("<|im_start|>user\n<|im_end|>")
