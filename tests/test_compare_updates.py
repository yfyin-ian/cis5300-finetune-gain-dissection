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

import graft  # noqa: E402

spec = importlib.util.spec_from_file_location("compare_updates", ROOT / "code" / "compare_updates.py")
compare_updates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_updates)


def tiny_qwen3(seed: int, vocab_size: int = 64):
    config = transformers.Qwen3Config(
        vocab_size=vocab_size,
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


def perturbed(base, seed: int, scale: float = 0.01):
    """A copy of base with a random update on every parameter."""
    import copy

    model = copy.deepcopy(base)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=gen))
    return model


@pytest.fixture(scope="module")
def trio():
    base = tiny_qwen3(0)
    return base, perturbed(base, 1), perturbed(base, 2)


def flat(deltas):
    return torch.cat([d.reshape(-1) for d in deltas.values()]).double()


def test_geometry_matches_flat_vectors(trio):
    base, a, b = trio
    da, db = graft.weight_delta(base, a), graft.weight_delta(base, b)
    params = dict(base.named_parameters())
    geo = compare_updates.update_geometry(params, da, db)
    x, y = flat(da), flat(db)
    w = torch.cat([p.detach().reshape(-1) for p in params.values()]).double()
    overall = geo["overall"]
    assert overall["numel"] == sum(p.numel() for p in base.parameters())  # tied embedding counted once
    assert overall["cosine"] == pytest.approx(float(x @ y / (x.norm() * y.norm())), rel=1e-9)
    assert overall["rel_norm_a"] == pytest.approx(float(x.norm() / w.norm()), rel=1e-9)
    assert overall["norm_b_over_a"] == pytest.approx(float(y.norm() / x.norm()), rel=1e-9)
    assert sum(v["numel"] for k, v in geo["by_module_type"].items() if k != "all_norms") == overall["numel"]
    assert sum(v["numel"] for v in geo["by_layer"].values()) == overall["numel"]
    assert "embed_tokens" in geo["by_module_type"] and "lm_head" not in geo["by_module_type"]
    norms = [k for k in geo["by_module_type"] if k.endswith("norm") and k != "all_norms"]
    assert geo["by_module_type"]["all_norms"]["numel"] == sum(geo["by_module_type"][k]["numel"] for k in norms)


def test_geometry_of_an_update_with_itself_and_its_negative(trio):
    base, a, _ = trio
    da = graft.weight_delta(base, a)
    params = dict(base.named_parameters())
    assert compare_updates.update_geometry(params, da, da)["overall"]["cosine"] == pytest.approx(1.0)
    neg = {k: -v for k, v in da.items()}
    geo = compare_updates.update_geometry(params, da, neg)
    assert geo["overall"]["cosine"] == pytest.approx(-1.0)
    for row in geo["by_layer"].values():
        assert row["cosine"] == pytest.approx(-1.0)


def brute_force_topk(deltas, k):
    values = flat(deltas).abs()
    return set(values.topk(k).indices.tolist())


@pytest.mark.parametrize("fraction", [0.001, 0.01, 0.1, 0.5])
def test_topk_overlap_matches_brute_force(trio, fraction):
    base, a, b = trio
    da, db = graft.weight_delta(base, a), graft.weight_delta(base, b)
    ta, tb = graft.magnitude_threshold(da, fraction), graft.magnitude_threshold(db, fraction)
    result = compare_updates.topk_overlap(da, db, ta, tb)
    sa, sb = brute_force_topk(da, ta.k), brute_force_topk(db, tb.k)
    assert result["intersection"] == len(sa & sb)
    assert result["jaccard"] == pytest.approx(len(sa & sb) / len(sa | sb))
    assert result["chance_intersection"] == pytest.approx(ta.k * tb.k / ta.total)
    assert sum(v["both"] for v in result["by_module_type"].values()) == result["intersection"]
    sign_a, sign_b = flat(da).sign(), flat(db).sign()
    shared = sorted(sa & sb)
    if shared:
        same = int((sign_a[shared] == sign_b[shared]).sum())
        assert result["same_sign_share"] == pytest.approx(same / len(shared))


def test_topk_overlap_of_identical_and_negated_updates(trio):
    base, a, _ = trio
    da = graft.weight_delta(base, a)
    neg = {k: -v for k, v in da.items()}
    t = graft.magnitude_threshold(da, 0.05)
    same = compare_updates.topk_overlap(da, da, t, t)
    assert same["jaccard"] == 1.0 and same["same_sign_share"] == 1.0
    opposite = compare_updates.topk_overlap(da, neg, t, graft.magnitude_threshold(neg, 0.05))
    assert opposite["jaccard"] == 1.0 and opposite["same_sign_share"] == 0.0


def test_chance_overlap():
    chance = compare_updates.chance_overlap(10, 20, 100)
    assert chance["intersection"] == pytest.approx(2.0)
    assert chance["jaccard"] == pytest.approx(2.0 / 28.0)


def test_cross_graft_takes_a_values_at_b_mask(trio):
    base, a, b = trio
    da, db = graft.weight_delta(base, a), graft.weight_delta(base, b)
    tb = graft.magnitude_threshold(db, 0.1)
    model = compare_updates.graft_with_masks(base, graft.graft_masks(db, tb), a)
    grafted, base_p, a_p = (dict(m.named_parameters()) for m in (model, base, a))
    n = 0
    for name, mask in graft.graft_masks(db, tb):
        assert torch.equal(grafted[name][mask], a_p[name][mask])
        assert torch.equal(grafted[name][~mask], base_p[name][~mask])
        n += int(mask.sum())
    assert n == tb.k
    # The own-mask graft equals graft.apply_graft with the fine-tuned model.
    ta = graft.magnitude_threshold(da, 0.1)
    own = compare_updates.graft_with_masks(base, graft.graft_masks(da, ta), a)
    ref = graft.apply_graft(base, da, ta, ft_model=a)
    for (name, p), q in zip(own.named_parameters(), ref.parameters()):
        assert torch.equal(p, q), name


def test_captured_energy(trio):
    base, a, _ = trio
    da = graft.weight_delta(base, a)
    full = graft.magnitude_threshold(da, 1.0)
    assert compare_updates.captured_energy(da, graft.graft_masks(da, full)) == pytest.approx(1.0)
    none = graft.magnitude_threshold(da, 0.0)
    assert compare_updates.captured_energy(da, graft.graft_masks(da, none)) == 0.0
    half = graft.magnitude_threshold(da, 0.5)
    assert compare_updates.captured_energy(da, graft.graft_masks(da, half)) > 0.5  # the larger half


def test_parse_args_rejects_equal_names():
    with pytest.raises(SystemExit):
        compare_updates.parse_args(["--ft-a", "x", "--ft-b", "y", "--name-a", "m", "--name-b", "m", "--out-dir", "o"])


SPLIT = ROOT / "data" / "splits" / "medqa_dev.jsonl"


@pytest.mark.skipif(not SPLIT.exists(), reason="run code/prepare_data.py first")
def test_main_end_to_end_on_cpu(tmp_path):
    """Tiny Qwen3 models with the real vocabulary, scored on three medqa_dev items on the CPU."""
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    base = tiny_qwen3(0, vocab_size=len(tokenizer)).to(torch.bfloat16).float()  # exactly representable in bf16
    paths = {}
    for name, model in (("base", base), ("a", perturbed(base, 1)), ("b", perturbed(base, 2))):
        paths[name] = tmp_path / name
        model.save_pretrained(paths[name])
    tokenizer.save_pretrained(paths["base"])
    out = tmp_path / "out"
    compare_updates.main([
        "--base", str(paths["base"]), "--ft-a", str(paths["a"]), "--ft-b", str(paths["b"]),
        "--name-a", "med", "--name-b", "fmt", "--overlap-budgets", "1e-3", "1e-1",
        "--cross-budgets", "1e-1", "--self-grafts", "b", "--splits", str(SPLIT), "--limit", "3",
        "--out-dir", str(out), "--device", "cpu",
    ])
    report = json.loads((out / "update-comparison.json").read_text())
    assert set(report["topk_overlap"]) == {"1e-3", "1e-1"}
    assert -1.0 <= report["geometry"]["overall"]["cosine"] <= 1.0
    for label in ("graft-med-update-at-fmt-mask-1e-1", "graft-fmt-update-at-med-mask-1e-1",
                  "graft-fmt-update-at-fmt-mask-1e-1"):
        for fmt in ("mc", "cloze"):
            rows = [json.loads(line) for line in (out / f"medqa_dev.{fmt}.{label}.jsonl").read_text().splitlines()]
            assert len(rows) == 3 and all(0 <= r["pred"] <= 3 for r in rows)
        breakdown = json.loads((out / f"{label}.breakdown.json").read_text())
        assert breakdown["grafted"] == breakdown["threshold"]["k"]
        assert 0.0 <= breakdown["captured_energy"] <= 1.0 and not math.isnan(breakdown["captured_energy"])
    assert not (out / "medqa_dev.mc.graft-med-update-at-med-mask-1e-1.jsonl").exists()
