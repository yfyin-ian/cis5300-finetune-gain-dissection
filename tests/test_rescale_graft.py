"""Checks for rescale_graft.py on tiny Qwen3 models, CPU only."""

import importlib.util
import json
import math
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

spec = importlib.util.spec_from_file_location("graft_parts", ROOT / "code" / "graft_parts.py")
graft_parts = importlib.util.module_from_spec(spec)
sys.modules["graft_parts"] = graft_parts  # dataclasses look the module up while building Part
spec.loader.exec_module(graft_parts)

spec = importlib.util.spec_from_file_location("rescale_graft", ROOT / "code" / "rescale_graft.py")
rescale = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rescale)


def tiny_qwen3(seed: int, dtype=torch.float32):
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
    return model.to(dtype)


@pytest.fixture(scope="module")
def pair():
    """A bf16 base and an fp32 fine-tuned model, as in the real runs."""
    return tiny_qwen3(0, torch.bfloat16), tiny_qwen3(1)


def state(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def masks(base, ft, fraction):
    deltas = graft.weight_delta(base, ft)
    return deltas, dict(graft.graft_masks(deltas, graft.magnitude_threshold(deltas, fraction)))


@pytest.mark.parametrize("fraction", [0.0, 0.05, 0.3, 1.0])
def test_factor_1_equals_apply_graft(pair, fraction):
    base, ft = pair
    deltas = graft.weight_delta(base, ft)
    expected = state(graft.apply_graft(base, deltas, graft.magnitude_threshold(deltas, fraction), ft_model=ft))
    model, stats = rescale.rescaled_graft(base, ft, fraction, 1.0)
    for name, value in state(model).items():
        assert value.dtype == torch.bfloat16
        assert torch.equal(value, expected[name]), name
    assert stats["c"] == 1.0


@pytest.mark.parametrize("factor", [2.0, 16.0])
def test_kept_entries_move_by_c_delta_and_others_stay_at_base(pair, factor):
    base, ft = pair
    deltas, kept = masks(base, ft, 0.1)
    model, stats = rescale.rescaled_graft(base, ft, 0.1, factor)
    b, out = state(base), state(model)
    assert sum(int(m.sum()) for m in kept.values()) == stats["k"] == round(0.1 * stats["total"])
    for name, mask in kept.items():
        expected = (b[name].float() + factor * deltas[name]).to(torch.bfloat16)
        assert torch.equal(out[name][mask], expected[mask]), name
        assert torch.equal(out[name][~mask], b[name][~mask]), name


def test_sum_factor_is_the_ratio_of_absolute_sums(pair):
    base, ft = pair
    deltas, kept = masks(base, ft, 0.1)
    abs_all = sum(float(d.double().abs().sum()) for d in deltas.values())
    abs_kept = sum(float(deltas[n].double().abs()[m].sum()) for n, m in kept.items())
    sq_all = sum(float(d.double().square().sum()) for d in deltas.values())
    sq_kept = sum(float(deltas[n].double().square()[m].sum()) for n, m in kept.items())
    _, stats = rescale.rescaled_graft(base, ft, 0.1, "sum")
    assert stats["c"] == pytest.approx(abs_all / abs_kept, rel=1e-9)
    assert stats["share_abs_kept"] == pytest.approx(abs_kept / abs_all, rel=1e-9)
    assert stats["share_sq_kept"] == pytest.approx(sq_kept / sq_all, rel=1e-9)
    assert stats["delta_norm"] == pytest.approx(math.sqrt(sq_all), rel=1e-9)
    assert stats["grafted_update_norm"] == pytest.approx(stats["c"] * math.sqrt(sq_kept), rel=1e-9)
    assert stats["grafted_update_norm_ratio"] == pytest.approx(stats["c"] * math.sqrt(sq_kept / sq_all), rel=1e-9)
    # Keeping the largest entries keeps more than their share of the absolute size, so c < 1/f.
    assert 1 < stats["c"] < 1 / 0.1


def test_tied_embedding_counts_once(pair):
    base, ft = pair
    _, stats = rescale.rescaled_graft(base, ft, 0.1, 2.0)
    assert stats["total"] == sum(p.numel() for p in base.parameters())
    assert stats["total"] < sum(p.numel() for p in base.state_dict().values())


def test_saved_checkpoint_round_trips_through_load_ft(pair, tmp_path):
    base, ft = pair
    model, stats = rescale.rescaled_graft(base, ft, 0.05, 4.0)
    stats_path = rescale.save_checkpoint(model, tmp_path / "ckpt", stats)
    loaded = graft.load_ft(str(tmp_path / "ckpt"), "cpu")
    assert loaded.get_output_embeddings().weight is loaded.get_input_embeddings().weight
    saved = state(model)
    for name, value in state(loaded).items():
        assert value.dtype == torch.float32
        assert torch.equal(value, saved[name].float()), name
    assert json.loads(stats_path.read_text())["k"] == stats["k"]


@pytest.mark.parametrize("fraction", [0.1, 0.05, 0.01])
def test_random_mask_with_inverse_fraction_equals_random_rescaled_part(pair, fraction):
    base, ft = pair
    part = graft_parts.parse_part(f"random-{fraction}-rescaled")
    for seed in (5300, 5301):
        expected = state(graft_parts.build_part(part, base, ft, seed=seed))
        model, stats = rescale.rescaled_graft(base, ft, fraction, 1 / fraction, mask="random", seed=seed)
        for name, value in state(model).items():
            assert torch.equal(value, expected[name]), (seed, name)
        assert (stats["mask"], stats["seed"]) == ("random", seed)
        assert stats["k"] == graft_parts.random_k(stats["total"], fraction)


def test_random_mask_keeps_the_random_part_entries_and_scales_them(pair):
    base, ft = pair
    deltas = graft.weight_delta(base, ft)
    plain = state(graft_parts.build_part(graft_parts.parse_part("random-0.1"), base, ft))
    model, stats = rescale.rescaled_graft(base, ft, 0.1, 3.0, mask="random")
    b, out = state(base), state(model)
    kept = sum(int((plain[n] != b[n]).sum()) for n in b)
    for name in b:
        moved = plain[name] != b[name]  # entries of random-0.1 whose bf16 value changed
        expected = (b[name].float() + 3.0 * deltas[name]).to(torch.bfloat16)
        assert torch.equal(out[name][moved], expected[moved]), name
    assert 0 < kept <= stats["k"]
    _, summed = rescale.rescaled_graft(base, ft, 0.1, "sum", mask="random")
    assert summed["c"] == pytest.approx(1 / summed["share_abs_kept"], rel=1e-9)


def test_parse_factor():
    assert rescale.parse_factor("sum") == "sum"
    assert rescale.parse_factor("4") == 4.0
    for bad in ("0", "-2", "nan", "twice"):
        with pytest.raises(ValueError):
            rescale.parse_factor(bad)
