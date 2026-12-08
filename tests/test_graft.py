import copy
import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

spec = importlib.util.spec_from_file_location("graft", ROOT / "code" / "graft.py")
graft = importlib.util.module_from_spec(spec)
sys.modules["graft"] = graft  # dataclasses look the module up while building Threshold
spec.loader.exec_module(graft)


def tiny_qwen3(seed: int):
    config = transformers.Qwen3Config(
        vocab_size=64,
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
    # Norm weights start at exactly 1; perturb them so every tensor has a nonzero delta.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    return model


@pytest.fixture(scope="module")
def pair():
    return tiny_qwen3(0), tiny_qwen3(1)


def state(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def test_budget_0_gives_base_and_budget_1_gives_ft(pair):
    base, ft = pair
    deltas = graft.weight_delta(base, ft)
    zero = graft.apply_graft(base, deltas, graft.magnitude_threshold(deltas, 0.0))
    full = graft.apply_graft(base, deltas, graft.magnitude_threshold(deltas, 1.0))
    for name, p in state(base).items():
        assert torch.equal(dict(zero.named_parameters())[name], p)
    for name, p in state(ft).items():
        assert torch.allclose(dict(full.named_parameters())[name], p, rtol=0, atol=1e-7)
    # Given the fine-tuned model, grafted entries take its values exactly.
    exact = graft.apply_graft(base, deltas, graft.magnitude_threshold(deltas, 1.0), ft_model=ft)
    for name, p in state(ft).items():
        assert torch.equal(dict(exact.named_parameters())[name], p)
    # apply_graft works on a copy by default.
    assert torch.equal(dict(base.named_parameters())["model.norm.weight"], state(base)["model.norm.weight"])


def test_grafted_count_equals_k_and_picks_the_largest(pair):
    base, ft = pair
    deltas = graft.weight_delta(base, ft)
    flat = torch.cat([d.abs().flatten() for d in deltas.values()])
    for fraction in (0.001, 0.01, 0.137, 0.5):
        threshold = graft.magnitude_threshold(deltas, fraction)
        k = round(fraction * flat.numel())
        assert threshold.k == k
        assert threshold.value == torch.sort(flat, descending=True).values[k - 1].item()
        model = graft.apply_graft(base, deltas, threshold)
        changed = sum(
            int((dict(model.named_parameters())[n] != p).sum()) for n, p in base.named_parameters()
        )
        assert changed == k
        assert graft.graft_breakdown(deltas, threshold)["grafted"] == k


def test_ties_are_broken_in_a_fixed_order_and_count_stays_k():
    deltas = {
        "a": torch.tensor([3.0, 1.0, 1.0, 0.0]),
        "b": torch.tensor([[1.0, -1.0], [2.0, 0.0]]),
    }
    threshold = graft.magnitude_threshold(deltas, 0.5)  # k = 4 of 8; four entries tie at 1.0
    assert (threshold.k, threshold.value, threshold.n_above, threshold.n_tied, threshold.n_tied_taken) == (
        4, 1.0, 2, 4, 2
    )
    masks = dict(graft.graft_masks(deltas, threshold))
    assert masks["a"].tolist() == [True, True, True, False]
    assert masks["b"].tolist() == [[False, False], [True, False]]


def test_tied_embedding_is_counted_once(pair):
    base, ft = pair
    assert base.lm_head.weight is base.model.embed_tokens.weight
    deltas = graft.weight_delta(base, ft)
    assert "lm_head.weight" not in deltas
    total = graft.magnitude_threshold(deltas, 1.0).total
    unique = sum(p.numel() for p in base.parameters())
    embedding = base.model.embed_tokens.weight.numel()
    assert total == unique
    assert sum(p.numel() for _, p in base.named_parameters(remove_duplicate=False)) == total + embedding
    # The grafted model still ties the two, so the LM head moves with the embedding.
    model = graft.apply_graft(base, deltas, graft.magnitude_threshold(deltas, 1.0))
    assert model.lm_head.weight is model.model.embed_tokens.weight


def test_module_type_and_layer_index():
    assert graft.module_type("model.layers.3.self_attn.q_proj.weight") == "q_proj"
    assert graft.module_type("model.layers.3.input_layernorm.weight") == "input_layernorm"
    assert graft.module_type("model.norm.weight") == "final_norm"
    assert graft.module_type("model.embed_tokens.weight") == "embed_tokens"
    assert graft.layer_index("model.layers.12.mlp.down_proj.weight") == "12"
    assert graft.layer_index("model.embed_tokens.weight") == "none"


def test_bf16_graft_counts_updates_that_round_back_and_embedding_rows(pair):
    base32, ft32 = pair
    base = copy.deepcopy(base32).to(torch.bfloat16)
    ft = copy.deepcopy(base).float()
    with torch.no_grad():
        # Row 3 of the tied embedding gets a large update, one entry of row 5 a
        # tiny one that bf16 cannot represent on top of the base value.
        ft.model.embed_tokens.weight[3] += 1.0
        ft.model.embed_tokens.weight[5, 0] += 1e-6 * ft.model.embed_tokens.weight[5, 0].abs().clamp(min=1e-3)
    deltas = graft.weight_delta(base, ft)
    threshold = graft.magnitude_threshold(deltas, 1.0)
    grafted = graft.apply_graft(base, deltas, threshold, ft_model=ft)
    report = graft.graft_breakdown(deltas, threshold, base, grafted, watch_rows={3: "x", 7: "y"})
    hidden = base.config.hidden_size
    # Every entry is grafted; all but row 3 have a zero or sub-bf16 update and come back unchanged.
    assert report["grafted"] == threshold.total
    assert report["rounded_back"] == threshold.total - hidden
    rows = report["embedding_rows"]
    assert rows["rows_touched"] == base.config.vocab_size
    assert rows["watch_rows"]["3"]["grafted"] == hidden
    # With a small budget only row 3 is grafted.
    small = graft.magnitude_threshold(deltas, hidden / threshold.total)
    report = graft.graft_breakdown(deltas, small, base, graft.apply_graft(base, deltas, small, ft_model=ft), {3: "x"})
    assert report["rounded_back"] == 0
    assert report["embedding_rows"]["rows_touched"] == 1
    assert report["embedding_rows"]["top_rows"] == [{"row": 3, "grafted": hidden}]


def test_blocks_only_ranks_counts_and_grafts_the_blocks(pair):
    base, ft = pair
    deltas = graft.weight_delta(base, ft)
    blocks = graft.eligible_deltas(deltas, "blocks")
    assert set(deltas) - set(blocks) == {"model.embed_tokens.weight", "model.norm.weight"}
    assert graft.eligible_deltas(deltas, "all") is deltas
    threshold = graft.magnitude_threshold(blocks, 0.1)
    assert threshold.total == sum(d.numel() for d in blocks.values())
    model = graft.apply_graft(base, blocks, threshold, ft_model=ft)
    got, ref = dict(model.named_parameters()), dict(base.named_parameters())
    for name in ("model.embed_tokens.weight", "model.norm.weight"):
        assert torch.equal(got[name], ref[name])
    changed = sum(int((got[n] != ref[n]).sum()) for n in blocks)
    assert changed == threshold.k
    # A fine-tune that froze the embedding and final norm is reproduced exactly at budget 1.0.
    frozen_ft = copy.deepcopy(ft)
    with torch.no_grad():
        frozen_ft.model.embed_tokens.weight.copy_(base.model.embed_tokens.weight)
        frozen_ft.model.norm.weight.copy_(base.model.norm.weight)
    blocks = graft.eligible_deltas(graft.weight_delta(base, frozen_ft), "blocks")
    full = graft.apply_graft(base, blocks, graft.magnitude_threshold(blocks, 1.0), ft_model=frozen_ft)
    for name, p in frozen_ft.named_parameters():
        assert torch.equal(dict(full.named_parameters())[name], p)


def test_breakdown_of_given_masks_matches_magnitude_masks(pair):
    base, ft = pair
    deltas = graft.weight_delta(base, ft)
    threshold = graft.magnitude_threshold(deltas, 0.05)
    masks = list(graft.graft_masks(deltas, threshold))
    a = graft.graft_breakdown(deltas, threshold)
    b = graft.graft_breakdown(None, None, masks=masks)
    assert a == b
