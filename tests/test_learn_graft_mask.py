"""Checks of the mask learner on a tiny random Qwen3 model (CPU)."""

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

spec = importlib.util.spec_from_file_location("learn_graft_mask", ROOT / "code" / "learn_graft_mask.py")
lgm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lgm)
graft = lgm.graft


def tiny_qwen3(seed: int):
    config = transformers.Qwen3Config(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    model = transformers.Qwen3ForCausalLM(config).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    return model


def fake_examples(n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    examples = []
    for i in range(n):
        length = 5 + i % 3
        ids = torch.randint(0, 64, (length,), generator=g).tolist()
        ids[-2] = 32 + i % 4  # a letter A-D
        ids[-1] = 63  # stands in for <|im_end|>
        examples.append({"input_ids": ids, "labels": [-100] * (length - 2) + ids[-2:]})
    return examples


def make_learner(fraction=0.05, seed=0):
    base, ft = tiny_qwen3(0), tiny_qwen3(1)
    eligible = graft.eligible_deltas({n: p for n, p in ft.named_parameters()}, "blocks")
    ft_params = {n: p.detach() for n, p in eligible.items()}
    learner = lgm.MaskLearner(base, ft_params, fraction, generator=torch.Generator().manual_seed(seed))
    return learner, base, ft


def test_soft_mask_at_init_is_within_sigmoid_of_minus_9_of_gamma_base():
    # S < 1 at the start, so |gamma - gamma_base| = sigmoid(S - 10) < sigmoid(-9) = 1.234e-4.
    learner, _, _ = make_learner()
    for n in learner.names:
        gamma = lgm.soft_mask(learner.gamma_base[n], learner.scores[n])
        assert (gamma - learner.gamma_base[n].float()).abs().max() < 1.24e-4
        assert torch.equal(lgm.rounded_mask(learner.gamma_base[n], learner.scores[n]), learner.gamma_base[n])


def test_gamma_base_is_strictly_above_the_kth_largest_over_blocks_only():
    learner, base, ft = make_learner(fraction=0.05)
    deltas = {n: learner.ft[n] - learner.pre[n] for n in learner.names}
    flat = torch.cat([d.abs().flatten() for d in deltas.values()])
    k = int(0.05 * flat.numel())
    kth = torch.sort(flat, descending=True).values[k - 1]
    assert learner.base_info["k"] == k
    assert learner.base_info["size"] == int((flat > kth).sum())
    assert all(n.startswith("model.layers.") for n in learner.names)
    assert "model.embed_tokens.weight" not in learner.names and "model.norm.weight" not in learner.names


def test_hand_built_update_equals_autograd_gradient_of_the_loss_wrt_S():
    learner, model, _ = make_learner(fraction=0.1)
    examples = fake_examples(12)
    # Give S a spread so sigmoid'(S - 10) is not tiny everywhere.
    with torch.no_grad():
        for n in learner.names:
            learner.scores[n].uniform_(6.0, 14.0)
    before = {n: learner.scores[n].clone() for n in learner.names}
    lr = 0.5
    learner.step(examples, pad_id=0, micro_batch=5, lr=lr, device="cpu", autocast=False)

    # Autograd: loss as a function of S through gamma, the graft and the model.
    s_leaf = {n: before[n].clone().requires_grad_(True) for n in learner.names}
    params = {n: learner.pre[n] + lgm.soft_mask(learner.gamma_base[n], s_leaf[n]) * learner.delta(n)
              for n in learner.names}
    batch = lgm.finetune.collate_left_padded(examples, 0)
    outputs = torch.func.functional_call(
        model, params,
        kwargs=dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"], logits_to_keep=3, use_cache=False),
        strict=False,
    )
    logits = outputs.logits[:, :2, :].float()
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), batch["labels"][:, -2:].reshape(-1))
    grads = torch.autograd.grad(loss, [s_leaf[n] for n in learner.names])
    for n, g in zip(learner.names, grads):
        expected = before[n] - lr * g
        torch.testing.assert_close(learner.scores[n], expected, rtol=1e-4, atol=1e-6)
    # The step leaves the model at the base weights.
    for n in learner.names:
        assert torch.equal(learner.params[n], learner.pre[n])


def test_rounding_flips_an_entry_exactly_when_S_passes_10():
    gamma_base = torch.tensor([False, False, True, True, False, True])
    scores = torch.tensor([9.99, 10.01, 9.99, 10.01, 30.0, -5.0])
    m = lgm.rounded_mask(gamma_base, scores)
    assert m.tolist() == [False, True, True, False, True, True]


def test_frozen_tensors_are_never_grafted():
    learner, base, ft = make_learner(fraction=0.2)
    base_state = {n: p.detach().clone() for n, p in base.named_parameters()}
    with torch.no_grad():
        for n in learner.names:
            learner.scores[n].fill_(20.0)  # flip everything
    masks = learner.rounded()
    target = copy.deepcopy(base)
    learner.write_graft(target, masks)
    got = dict(target.named_parameters())
    assert torch.equal(got["model.embed_tokens.weight"], base_state["model.embed_tokens.weight"])
    assert torch.equal(got["model.norm.weight"], base_state["model.norm.weight"])
    # Eligible grafted entries take the fine-tuned value exactly.
    ftp = dict(ft.named_parameters())
    for n in learner.names:
        assert torch.equal(got[n][masks[n]], ftp[n][masks[n]])
        assert torch.equal(got[n][~masks[n]], base_state[n][~masks[n]])


def test_mask_stats_and_save_load_roundtrip(tmp_path):
    learner, _, _ = make_learner(fraction=0.1)
    n0 = learner.names[0]
    with torch.no_grad():
        learner.scores[n0].view(-1)[:3] = 11.0
    masks = learner.rounded()
    stats = learner.mask_stats(masks)
    gb0 = learner.gamma_base[n0].view(-1)[:3]
    assert stats["added"] == int((~gb0).sum())
    assert stats["dropped"] == int(gb0.sum())
    assert stats["mask_size"] == learner.base_info["size"] + stats["added"] - stats["dropped"]
    lgm.save_mask(tmp_path / "m.pt", masks, {"x": 1})
    loaded, info = lgm.load_mask(tmp_path / "m.pt", "cpu")
    assert info == {"x": 1}
    for n in masks:
        assert torch.equal(loaded[n], masks[n])


def test_letters_loss_is_cross_entropy_over_the_four_letter_logits_only():
    learner, model, _ = make_learner(fraction=0.1)
    examples = fake_examples(6)
    batch = lgm.finetune.collate_left_padded(examples, 0)
    loss, outputs, per_row, correct = lgm.letter_loss(model, batch)
    logits = outputs.logits[:, 0, 32:36].float()
    target = batch["labels"][:, -2] - 32
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, target))
    assert per_row.shape == (6, 1)
    assert correct.tolist() == (logits.argmax(-1) == target).tolist()
    # Changing the <|im_end|> label leaves the letters loss unchanged.
    batch2 = dict(batch, labels=batch["labels"].clone())
    batch2["labels"][:, -1] = 5
    torch.testing.assert_close(lgm.letter_loss(model, batch2)[0], loss)


def test_letters_step_equals_autograd_gradient_of_the_letters_loss_wrt_S():
    learner, model, _ = make_learner(fraction=0.1)
    examples = fake_examples(10)
    with torch.no_grad():
        for n in learner.names:
            learner.scores[n].uniform_(6.0, 14.0)
    before = {n: learner.scores[n].clone() for n in learner.names}
    lr = 0.5
    learner.step(examples, pad_id=0, micro_batch=4, lr=lr, device="cpu", autocast=False, task_loss="letters")
    s_leaf = {n: before[n].clone().requires_grad_(True) for n in learner.names}
    params = {n: learner.pre[n] + lgm.soft_mask(learner.gamma_base[n], s_leaf[n]) * learner.delta(n)
              for n in learner.names}
    batch = lgm.finetune.collate_left_padded(examples, 0)
    outputs = torch.func.functional_call(
        model, params,
        kwargs=dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"], logits_to_keep=3, use_cache=False),
        strict=False,
    )
    loss = torch.nn.functional.cross_entropy(outputs.logits[:, 0, 32:36].float(), batch["labels"][:, -2] - 32)
    grads = torch.autograd.grad(loss, [s_leaf[n] for n in learner.names])
    for n, g in zip(learner.names, grads):
        torch.testing.assert_close(learner.scores[n], before[n] - lr * g, rtol=1e-4, atol=1e-6)
