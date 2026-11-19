import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

spec = importlib.util.spec_from_file_location("evaluate_model", ROOT / "code" / "evaluate_model.py")
evaluate_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_model)


def test_make_batches_covers_every_index_once_and_respects_limits():
    lengths = [5, 50, 7, 300, 12, 12, 1, 90]
    batches = evaluate_model.make_batches(lengths, batch_size=3, max_tokens=200)
    assert sorted(i for batch in batches for i in batch) == list(range(len(lengths)))
    assert batches[0] == [3]  # the 300-token item exceeds max_tokens and goes alone, first
    for batch in batches:
        assert len(batch) <= 3
        if len(batch) > 1:
            assert len(batch) * max(lengths[i] for i in batch) <= 200


def test_left_pad_masks_padding_and_restarts_positions():
    input_ids, mask, positions = evaluate_model.left_pad([[7, 8, 9], [5]], pad_id=0, device="cpu")
    assert input_ids.tolist() == [[7, 8, 9], [0, 0, 5]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]
    assert positions.tolist() == [[0, 1, 2], [0, 0, 0]]


def test_argmax_returns_none_on_nan():
    assert evaluate_model.argmax([-3.0, -1.0, -2.0, -5.0]) == 1
    assert evaluate_model.argmax([-3.0, float("nan"), -2.0, -5.0]) is None


def test_cloze_tokens_with_qwen_tokenizer_splits_at_the_prompt_boundary():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen3-1.7B tokenizer is not in the local Hugging Face cache")
    prompt = "Question: Supination and Pronation occurs at-\nAnswer:"
    prompt_ids, cont_ids, fell_back = evaluate_model.cloze_tokens(tokenizer, prompt, " Radio-ulnar joints")
    assert not fell_back
    assert tokenizer.decode(cont_ids) == " Radio-ulnar joints"
    assert prompt_ids + cont_ids == tokenizer.encode(prompt + " Radio-ulnar joints", add_special_tokens=False)
