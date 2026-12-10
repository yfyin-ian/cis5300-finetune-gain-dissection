"""Checks for probe_grafts.py on tiny Qwen3 models, CPU only.

The models share the Qwen3-1.7B tokenizer from the Hugging Face cache; the
tests skip when it is not there.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

spec = importlib.util.spec_from_file_location("probe_grafts", ROOT / "code" / "probe_grafts.py")
probe_grafts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe_grafts)
probe_knowledge = probe_grafts.probe_knowledge
evaluate_model = probe_grafts.evaluate_model

ITEMS = [
    {"id": "item-a", "question": "Supination and Pronation occurs at-",
     "options": ["Wrist joint", "Radio-ulnar joints", "Elbow joint", "Midcarpal joint"], "answer": 1},
    {"id": "item-b", "question": "The cell most sensitive to radiotherapy:",
     "options": ["Neutrophil", "Lymphocyte", "Monocyte", "Platelet"], "answer": 3},
    {"id": "item-c", "question": "Herpes zoster in geniculate ganglion causes:",
     "options": ["Bell's palsy", "Ramsay Hunt syndrome", "Merkelson Rosenthal syndrome", "Frey's syndrome"],
     "answer": 0},
]


def tiny_qwen3(seed: int):
    config = transformers.Qwen3Config(
        vocab_size=151936,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    model = transformers.Qwen3ForCausalLM(config).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    return model


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen3-1.7B tokenizer is not in the local Hugging Face cache")
    root = tmp_path_factory.mktemp("probe_grafts")
    paths = {}
    for name, seed in (("base", 0), ("ft", 1)):
        paths[name] = root / name
        tiny_qwen3(seed).save_pretrained(paths[name])
        tokenizer.save_pretrained(paths[name])
    split = root / "tiny_dev.jsonl"
    split.write_text("".join(json.dumps(item) + "\n" for item in ITEMS))
    features = root / "features"
    probe_grafts.main(["--base", str(paths["base"]), "--ft", str(paths["ft"]), "--budgets", "1e-2", "1.0",
                       "--splits", str(split), "--device", "cpu", "--feature-dir", str(features),
                       "--batch-size", "5"])
    return {"root": root, "split": split, "features": features, **paths}


def reference_features(model_path, split, out):
    """Features probe_knowledge.extract gives for a saved model loaded as evaluate_model loads it (bf16)."""
    model, tokenizer = evaluate_model.load_model(str(model_path), "cpu")
    probe_knowledge.extract(model, tokenizer, ITEMS, "plain", out, 5, 64 * 1024, "cpu")
    return np.load(out)


def test_tag_names_the_budget_as_given():
    assert probe_grafts.graft_tag("1e-2") == "graft-1e-2"
    assert probe_grafts.graft_tag("1.0") == "graft-1.0"


def test_budget_1_features_equal_the_fine_tuned_model_in_bf16(setup):
    probe_knowledge.FEATURE_DIR = setup["features"]
    features, ids, answers = probe_knowledge.load_features("graft-1.0", setup["split"], "plain")
    expected = reference_features(setup["ft"], setup["split"], setup["root"] / "ft.npy")
    assert features.shape == (3, 4, 2, 16)
    assert np.array_equal(np.asarray(features), expected)


def test_small_budget_differs_from_base_and_is_readable_by_load_features(setup):
    probe_knowledge.FEATURE_DIR = setup["features"]
    npy, meta = probe_knowledge.feature_paths("graft-1e-2", setup["split"], "plain")
    assert npy == setup["features"] / "graft-1e-2" / "tiny_dev.plain.npy"
    features, ids, answers = probe_knowledge.load_features("graft-1e-2", setup["split"], "plain")
    assert ids == [item["id"] for item in ITEMS]
    assert answers.tolist() == [item["answer"] for item in ITEMS]
    base = reference_features(setup["base"], setup["split"], setup["root"] / "base.npy")
    assert not np.array_equal(np.asarray(features), base)
    info = json.loads(meta.read_text())
    assert info["graft"]["budget"] == "1e-2" and info["graft"]["eligible"] == "all"
    assert info["graft"]["ft"] == str(setup["ft"])
    assert info["graft"]["k"] == round(0.01 * info["graft"]["eligible_total"])
    assert info["shape"] == [3, 4, 2, 16] and info["variant"] == "plain"
