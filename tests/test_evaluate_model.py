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


ITEMS = [
    {"id": "a", "question": "Supination and Pronation occurs at-",
     "options": ["Wrist joint", "Radio-ulnar joints", "Elbowjoint", "Midcarpaljont"], "answer": 1},
    {"id": "b", "question": "Which vitamin deficiency causes scurvy in adults who eat no fresh fruit?",
     "options": ["A", "C", "D", "K"], "answer": 1},
]


def test_verify_stats_counts_gold_and_non_gold_options_above_zero():
    scores = [[-1.0, 2.0, 0.5, -3.0], [0.1, -0.2, -0.3, -0.4]]
    masses = [[0.9, 0.8, 0.7, 0.6], [0.5, 0.4, 0.3, 0.2]]
    stats = evaluate_model.verify_stats(ITEMS, scores, masses)
    assert stats["share_yes_gold"] == 0.5
    assert stats["share_yes_non_gold"] == 2 / 6
    assert abs(stats["yes_no_mass_mean"] - 0.55) < 1e-12
    assert stats["yes_no_mass_median"] == 0.6


def test_score_verify_matches_unbatched_forward_passes_on_a_tiny_model():
    import torch
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen3-1.7B tokenizer is not in the local Hugging Face cache")
    assert evaluate_model.yes_no_token_ids(tokenizer) == (9454, 2753)
    config = transformers.Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(config).float().eval()
    scores, masses = evaluate_model.score_verify(model, tokenizer, ITEMS, batch_size=2, device="cpu")
    for item, item_scores, item_masses in zip(ITEMS, scores, masses):
        for option, value, mass in zip(item["options"], item_scores, item_masses):
            ids = tokenizer.encode(evaluate_model.prompts.verify_prompt(tokenizer, item, option),
                                   add_special_tokens=False)
            with torch.no_grad():
                logprobs = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0, -1].float(), -1)
            assert abs(value - float(logprobs[9454] - logprobs[2753])) < 1e-4
            assert abs(mass - float(logprobs[[9454, 2753]].exp().sum())) < 1e-5
