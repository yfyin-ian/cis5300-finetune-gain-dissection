"""Checks for graft_parts.py on tiny Qwen3 models, CPU only."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

spec = importlib.util.spec_from_file_location("graft_parts", ROOT / "code" / "graft_parts.py")
graft_parts = importlib.util.module_from_spec(spec)
sys.modules["graft_parts"] = graft_parts  # dataclasses look the module up while building Part
spec.loader.exec_module(graft_parts)

N_LAYERS = 2


def tiny_qwen3(seed: int):
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=N_LAYERS,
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


def params(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def build(label, base, ft, svd=None, ckpt=None, seed=graft_parts.SEED):
    return params(graft_parts.build_part(graft_parts.parse_part(label), base, ft, svd, ckpt, seed))


def update(label, base, ft, **kwargs):
    b = params(base)
    return {name: value - b[name] for name, value in build(label, base, ft, **kwargs).items()}


def test_parse_part_labels():
    parse = graft_parts.parse_part
    assert parse("random-1e-2") == graft_parts.Part("random-1e-2", "random", fraction=0.01)
    assert parse("random-1e-1-rescaled").rescaled and parse("random-1e-1-rescaled").fraction == 0.1
    assert (parse("layers-4-27").first, parse("layers-4-27").last) == (4, 27)
    assert parse("rank-16").kind == "rank" and parse("rank-16").rank == 16
    assert parse("rank-rest-4").kind == "rank-rest" and parse("rank-rest-4").rank == 4
    assert parse("minus-step-10", "snapshots").checkpoint == str(Path("snapshots") / "step-10")
    with pytest.raises(ValueError):
        parse("top-1e-2")


def test_blocks_and_embedding_together_give_the_fine_tuned_model(pair):
    base, ft = pair
    blocks, embedding, f, b = build("blocks", base, ft), build("embedding", base, ft), params(ft), params(base)
    for name in b:
        in_block = name.startswith("model.layers.")
        assert torch.equal(blocks[name], f[name] if in_block else b[name])
        assert torch.equal(embedding[name], b[name] if in_block else f[name])
    assert {n for n in b if not n.startswith("model.layers.")} == {"model.embed_tokens.weight", "model.norm.weight"}


def test_all_layers_equal_blocks_and_a_range_touches_only_its_layers(pair):
    base, ft = pair
    blocks = build("blocks", base, ft)
    every = build(f"layers-0-{N_LAYERS - 1}", base, ft)
    assert all(torch.equal(blocks[n], every[n]) for n in blocks)
    first, b, f = build("layers-0-0", base, ft), params(base), params(ft)
    for name in b:
        expected = f[name] if name.startswith("model.layers.0.") else b[name]
        assert torch.equal(first[name], expected)


def test_rank_and_rest_sum_to_the_blocks_update_and_rank_is_bounded(pair):
    base, ft = pair
    svd = graft_parts.SVDCache()
    blocks = update("blocks", base, ft)
    for r in (1, 3):
        low = update(f"rank-{r}", base, ft, svd=svd)
        rest = update(f"rank-rest-{r}", base, ft, svd=svd)
        for name, p in base.named_parameters():
            if not name.startswith("model.layers."):
                assert not low[name].any() and not rest[name].any()
                continue
            if p.dim() == 1:  # norm weights take their full update in both
                assert torch.equal(low[name], blocks[name]) and torch.equal(rest[name], blocks[name])
                continue
            assert torch.allclose(low[name] + rest[name], blocks[name], atol=1e-6)
            assert torch.linalg.matrix_rank(low[name], atol=1e-5) <= r
    # Full rank reproduces the blocks part.
    full = update("rank-32", base, ft, svd=svd)
    assert all(torch.allclose(full[n], blocks[n], atol=1e-6) for n in blocks)
    # The SVDs were computed once, one per block matrix.
    assert len(svd.cache) == sum(p.dim() == 2 for n, p in base.named_parameters() if n.startswith("model.layers."))


def test_random_part_grafts_exactly_k_entries_reproducibly(pair):
    base, ft = pair
    b, f = params(base), params(ft)
    total = sum(p.numel() for p in b.values())
    for fraction in ("1e-1", "0.37"):
        k = round(float(fraction) * total)
        grafted = build(f"random-{fraction}", base, ft)
        changed = sum(int((grafted[n] != b[n]).sum()) for n in b)
        assert changed == k
        # Chosen entries take the fine-tuned value itself.
        assert all(torch.equal(grafted[n][grafted[n] != b[n]], f[n][grafted[n] != b[n]]) for n in b)
        again = build(f"random-{fraction}", base, ft)
        assert all(torch.equal(grafted[n], again[n]) for n in b)
        other = build(f"random-{fraction}", base, ft, seed=1)
        assert any(not torch.equal(grafted[n], other[n]) for n in b)
        # The rescaled variant adds mask * delta / f on the same entries.
        rescaled = update(f"random-{fraction}-rescaled", base, ft)
        for n in b:
            mask = grafted[n] != b[n]
            expected = torch.where(mask, (f[n] - b[n]) / float(fraction), torch.zeros_like(b[n]))
            assert torch.allclose(rescaled[n], expected, rtol=1e-5, atol=1e-7)


def test_random_indices_are_distinct_sorted_and_in_range():
    idx = graft_parts.random_indices(1000, 400, 5300, "cpu")
    assert idx.numel() == 400 and torch.unique(idx).numel() == 400
    assert torch.equal(idx, idx.sort().values) and int(idx.min()) >= 0 and int(idx.max()) < 1000
    assert torch.equal(idx, graft_parts.random_indices(1000, 400, 5300, "cpu"))
    assert graft_parts.random_indices(1000, 1000, 1, "cpu").tolist() == list(range(1000))


def test_minus_a_checkpoint(pair):
    base, ft = pair
    b, f = params(base), params(ft)
    minus_base = build("minus-x", base, ft, ckpt=base)
    assert all(torch.equal(minus_base[n], f[n]) for n in b)
    minus_ft = build("minus-x", base, ft, ckpt=ft)
    assert all(torch.allclose(minus_ft[n], b[n], atol=1e-7) for n in b)
    with pytest.raises(ValueError):
        build("minus-x", base, ft)


def test_stored_numbers(pair):
    base, _ = pair
    p = dict(base.named_parameters())
    total = sum(t.numel() for t in p.values())
    block = sum(t.numel() for n, t in p.items() if n.startswith("model.layers."))
    layer0 = sum(t.numel() for n, t in p.items() if n.startswith("model.layers.0."))
    one_d = sum(t.numel() for n, t in p.items() if n.startswith("model.layers.") and t.dim() == 1)
    rows_cols = sum(sum(t.shape) for n, t in p.items() if n.startswith("model.layers.") and t.dim() == 2)
    count = lambda label: graft_parts.stored_numbers(graft_parts.parse_part(label), base)  # noqa: E731
    assert count("random-1e-1") == round(0.1 * total)
    assert count("random-1e-1-rescaled") == round(0.1 * total)
    assert count("blocks") == block and count("embedding") == total - block
    assert count("layers-0-0") == layer0
    assert count("rank-2") == 2 * rows_cols + one_d
    assert count("rank-rest-2") == block
    assert count("minus-step-10") == total


def test_snapshot_description_counts_changed_entries_and_rows(pair):
    base, _ = pair
    other = graft_parts.copy.deepcopy(base)
    with torch.no_grad():
        other.model.embed_tokens.weight[[3, 5], 0] += 1.0
        other.model.layers[1].mlp.down_proj.weight[0, :4] += 1.0
    report = graft_parts.describe_difference(base, other)
    assert report["changed"] == 6
    assert report["by_module_type"]["embed_tokens"]["changed"] == 2
    assert report["by_module_type"]["down_proj"]["changed"] == 4
    assert report["by_layer"]["1"]["changed"] == 4 and report["by_layer"]["0"]["changed"] == 0
    assert report["embedding"]["rows_touched"] == 2
    json.dumps(report)


def norm_names(model):
    return {n for n in params(model) if n.endswith("layernorm.weight")}


def test_parse_new_part_labels(pair):
    parse = graft_parts.parse_part
    assert parse("scale-0.5").kind == "scale" and parse("scale-0.5").scale == 0.5
    assert parse("scale-1e-2").scale == 0.01
    attention = parse("layers-0-15-attention")
    assert (attention.kind, attention.module, attention.first, attention.last) == ("layers-module", "self_attn", 0, 15)
    assert parse("layers-0-15-mlp").module == "mlp"
    low = parse("layers-19-27-rank-1")
    assert (low.kind, low.first, low.last, low.rank) == ("layers-rank", 19, 27, 1)
    union = parse("layers-0-3+layers-8-15")
    assert union.kind == "layers-union" and union.ranges == ((0, 3), (8, 15))
    minus = parse("layers-0-15-minus-3x-layers-19-27")
    assert (minus.kind, minus.first, minus.last, minus.scale, minus.minus_first, minus.minus_last) == \
        ("layers-minus", 0, 15, 3.0, 19, 27)
    assert parse("layers-0-15-minus-0.5x-layers-19-27").scale == 0.5
    assert parse("checkpoint-x", "snapshots", {"x": "elsewhere/x"}).checkpoint == "elsewhere/x"
    assert parse("minus-x", "snapshots", {"x": "elsewhere/x"}).checkpoint == "elsewhere/x"
    assert parse("checkpoint-step-10", "snapshots").checkpoint == str(Path("snapshots") / "step-10")
    for bad in ("layers-0-8+layers-8-15", "layers-0-15-minus-1x-layers-10-27", "layers-3-1-mlp"):
        with pytest.raises(ValueError):
            parse(bad)
    # Round-1 labels keep their kinds.
    assert parse("layers-0-15").kind == "layers" and parse("rank-rest-4").kind == "rank-rest"


def test_scale_zero_is_base_and_one_is_fine_tuned(pair):
    base, ft = pair
    b, f = params(base), params(ft)
    zero, one, half = build("scale-0", base, ft), build("scale-1", base, ft), update("scale-0.5", base, ft)
    assert all(torch.equal(zero[n], b[n]) for n in b)
    assert all(torch.equal(one[n], f[n]) for n in b)
    assert all(torch.allclose(half[n], 0.5 * (f[n] - b[n]), atol=1e-7) for n in b)


def test_attention_mlp_and_norms_reproduce_the_range(pair):
    base, ft = pair
    b = params(base)
    whole = update("layers-1-1", base, ft)
    attention, mlp = update("layers-1-1-attention", base, ft), update("layers-1-1-mlp", base, ft)
    norms = norm_names(base)
    for name in b:
        in_layer = name.startswith("model.layers.1.")
        if not in_layer:
            assert not attention[name].any() and not mlp[name].any()
            continue
        if ".self_attn." in name:
            assert torch.equal(attention[name], whole[name]) and not mlp[name].any()
        elif ".mlp." in name:
            assert torch.equal(mlp[name], whole[name]) and not attention[name].any()
        else:  # the block's two layer norms take nothing
            assert name in norms and not attention[name].any() and not mlp[name].any()
        together = attention[name] + mlp[name] + (whole[name] if name in norms else 0)
        assert torch.equal(together, whole[name])
    # q_norm and k_norm sit under self_attn.
    assert any(attention[n].any() for n in b if n.endswith("self_attn.q_norm.weight"))


def test_union_of_ranges_is_the_sum_of_the_ranges(pair):
    base, ft = pair
    union = update("layers-0-0+layers-1-1", base, ft)
    first, second = update("layers-0-0", base, ft), update("layers-1-1", base, ft)
    assert all(torch.equal(union[n], first[n] + second[n]) for n in union)
    every = update(f"layers-0-{N_LAYERS - 1}", base, ft)
    assert all(torch.equal(union[n], every[n]) for n in union)


def test_minus_beta_is_linear_and_beta_zero_is_the_range(pair):
    base, ft = pair
    plain = build("layers-0-0", base, ft)
    zero = build("layers-0-0-minus-0x-layers-1-1", base, ft)
    assert all(torch.equal(zero[n], plain[n]) for n in plain)
    u0 = update("layers-0-0-minus-0x-layers-1-1", base, ft)
    u1 = update("layers-0-0-minus-1x-layers-1-1", base, ft)
    u3 = update("layers-0-0-minus-3x-layers-1-1", base, ft)
    second = update("layers-1-1", base, ft)
    for n in u0:
        assert torch.allclose(u1[n], u0[n] - second[n], atol=1e-6)
        assert torch.allclose(u3[n], u0[n] - 3 * second[n], atol=1e-6)
        assert torch.allclose(u3[n] - u0[n], 3 * (u1[n] - u0[n]), atol=1e-6)


def test_layer_range_rank(pair):
    base, ft = pair
    svd = graft_parts.SVDCache()
    low = update("layers-1-1-rank-1", base, ft, svd=svd)
    whole = update("layers-1-1", base, ft)
    full = update("layers-1-1-rank-32", base, ft, svd=svd)
    for name, p in base.named_parameters():
        if not name.startswith("model.layers.1."):
            assert not low[name].any()
        elif p.dim() == 1:
            assert torch.equal(low[name], whole[name])
        else:
            assert torch.linalg.matrix_rank(low[name], atol=1e-5) <= 1
        assert torch.allclose(full[name], whole[name], atol=1e-6)


def test_checkpoint_and_minus_checkpoint_split_the_update(pair):
    base, ft = pair
    b, f = params(base), params(ft)
    middle = graft_parts.copy.deepcopy(base)
    with torch.no_grad():
        for (name, p), q in zip(middle.named_parameters(), ft.parameters()):
            p.copy_(0.3 * p + 0.7 * q + 0.01 * torch.randn_like(p))
    ckpt = update("checkpoint-mid", base, ft, ckpt=middle)
    assert all(torch.equal(build("checkpoint-mid", base, ft, ckpt=middle)[n], params(middle)[n]) for n in b)
    rest = update("minus-mid", base, ft, ckpt=middle)
    assert all(torch.allclose(ckpt[n] + rest[n], f[n] - b[n], atol=1e-6) for n in b)


def test_stored_numbers_of_new_kinds(pair):
    base, _ = pair
    p = dict(base.named_parameters())
    total = sum(t.numel() for t in p.values())
    count = lambda label: graft_parts.stored_numbers(graft_parts.parse_part(label), base)  # noqa: E731
    layer = {i: sum(t.numel() for n, t in p.items() if n.startswith(f"model.layers.{i}.")) for i in range(N_LAYERS)}
    attention = sum(t.numel() for n, t in p.items() if n.startswith("model.layers.1.self_attn."))
    mlp = sum(t.numel() for n, t in p.items() if n.startswith("model.layers.1.mlp."))
    assert count("scale-0.5") == total and count("checkpoint-x") == total
    assert count("layers-1-1-attention") == attention and count("layers-1-1-mlp") == mlp
    assert count("layers-0-0+layers-1-1") == layer[0] + layer[1]
    assert count("layers-0-0-minus-2x-layers-1-1") == layer[0] + layer[1]
    one = [t for n, t in p.items() if n.startswith("model.layers.1.")]
    assert count("layers-1-1-rank-2") == sum(2 * sum(t.shape) if t.dim() == 2 else t.numel() for t in one)


def test_sample_items_is_seeded_and_sorted(tmp_path):
    src = tmp_path / "src.jsonl"
    src.write_text("".join(json.dumps({"id": f"q{i:03d}", "answer": 0}) + "\n" for i in range(100)))
    first = graft_parts.sample_items(src, 10, 5300)
    assert len(first) == 10 and [r["id"] for r in first] == sorted(r["id"] for r in first)
    assert first == graft_parts.sample_items(src, 10, 5300)
    assert first != graft_parts.sample_items(src, 10, 1)


def write_selection(path: Path, parts: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rule": "test", "parts": parts}))
    return path


def test_test_mode_refuses_without_a_selection(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        graft_parts.check_selection(["layers-0-15"], tmp_path / "selection.json", tmp_path / "test-run")


def test_test_mode_refuses_a_part_the_selection_does_not_list(tmp_path):
    selection = write_selection(tmp_path / "selection.json", ["layers-0-15", "rank-2"])
    with pytest.raises(SystemExit, match="rank-16 not listed"):
        graft_parts.check_selection(["rank-2", "rank-16"], selection, tmp_path / "test-run")
    assert graft_parts.check_selection(["rank-2", "layers-0-15"], selection, tmp_path / "test-run")["parts"]


def test_test_mode_refuses_test_outputs_older_than_the_selection(tmp_path):
    import os

    out = tmp_path / "test-run"
    early = out / "rank-2" / "medmcqa_test.mc.jsonl"
    early.parent.mkdir(parents=True)
    early.write_text("")
    selection = write_selection(tmp_path / "selection.json", ["rank-2"])
    os.utime(early, (selection.stat().st_mtime - 60,) * 2)
    with pytest.raises(SystemExit, match="older than"):
        graft_parts.check_selection(["rank-2"], selection, out)
    os.utime(early, (selection.stat().st_mtime + 60,) * 2)
    graft_parts.check_selection(["rank-2"], selection, out)


def test_main_refuses_before_loading_any_model(tmp_path):
    selection = write_selection(tmp_path / "selection.json", ["rank-2"])
    out = str(tmp_path / "test-run")
    with pytest.raises(SystemExit, match="rank-16 not listed"):
        graft_parts.main(["--test", "--parts", "rank-16", "--selection", str(selection), "--out-dir", out])
    with pytest.raises(SystemExit, match="does not exist"):
        graft_parts.main(["--test", "--parts", "rank-2", "--selection", str(tmp_path / "none.json"), "--out-dir", out])
    # A --limit smoke writes to <out>-limit-N, and is checked against that directory.
    with pytest.raises(SystemExit, match="rank-16 not listed"):
        graft_parts.main(["--test", "--limit", "8", "--parts", "rank-16", "--selection", str(selection),
                          "--out-dir", out])
    with pytest.raises(SystemExit):
        graft_parts.main(["--test", "--parts", "rank-2", "--splits", "data/splits/medmcqa_dev.jsonl",
                          "--selection", str(selection), "--out-dir", out])
    # Without --test, a test split is refused whatever the selection says.
    with pytest.raises(SystemExit):
        graft_parts.main(["--parts", "rank-2", "--splits", "data/splits/medmcqa_test.jsonl", "--out-dir", out])


def test_probe_file_names_for_cv_and_transfer():
    assert graft_parts.probe_name("data/splits/medmcqa_dev.jsonl") == "medmcqa_dev.probe-plain.jsonl"
    assert (graft_parts.probe_name("data/splits/medmcqa_test.jsonl", "data/splits/medmcqa_dev.jsonl")
            == "medmcqa_test.probe-plain.from-medmcqa_dev.jsonl")


def a_checkpoint(base, ft):
    """A third model between base and ft, so its update is neither zero nor parallel to the fine-tuned update."""
    middle = graft_parts.copy.deepcopy(base)
    torch.manual_seed(7)
    with torch.no_grad():
        for p, q in zip(middle.parameters(), ft.parameters()):
            p.copy_(0.6 * p + 0.4 * q + 0.01 * torch.randn_like(p))
    return middle


def test_parse_minus_beta_and_projection_labels():
    parse = graft_parts.parse_part
    ckpts = {"non-medical-mc": "ck/fp32"}
    beta = parse("minus-0.25x-non-medical-mc", checkpoints=ckpts)
    assert (beta.kind, beta.scale, beta.checkpoint) == ("minus", 0.25, "ck/fp32")
    assert parse("minus-1e-1x-step-10", "snapshots").scale == 0.1
    # Plain minus-<name> parses exactly as before, also for names with digits and dashes.
    assert parse("minus-step-10", "snapshots") == graft_parts.Part(
        "minus-step-10", "minus", checkpoint=str(Path("snapshots") / "step-10"))
    assert parse("minus-non-medical-mc", checkpoints=ckpts) == graft_parts.Part(
        "minus-non-medical-mc", "minus", checkpoint="ck/fp32")
    without = parse("without-projection-on-non-medical-mc", checkpoints=ckpts)
    along = parse("projection-on-non-medical-mc", checkpoints=ckpts)
    assert (without.kind, without.checkpoint) == ("without-projection", "ck/fp32")
    assert (along.kind, along.checkpoint) == ("projection", "ck/fp32")


def test_minus_one_x_equals_minus_and_beta_is_linear(pair):
    base, ft = pair
    ckpt = a_checkpoint(base, ft)
    b, c = params(base), params(ckpt)
    plain = build("minus-mid", base, ft, ckpt=ckpt)
    one = build("minus-1x-mid", base, ft, ckpt=ckpt)
    assert all(torch.equal(plain[n], one[n]) for n in b)
    zero = build("minus-0x-mid", base, ft, ckpt=ckpt)
    assert all(torch.equal(zero[n], params(ft)[n]) for n in b)
    half = update("minus-0.5x-mid", base, ft, ckpt=ckpt)
    full = update("minus-mid", base, ft, ckpt=ckpt)
    ft_update = {n: params(ft)[n] - b[n] for n in b}
    for n in b:
        assert torch.allclose(half[n], ft_update[n] - 0.5 * (c[n] - b[n]), atol=1e-6)
        assert torch.allclose(full[n], ft_update[n] - (c[n] - b[n]), atol=1e-6)


def test_projection_parts_split_the_update_into_parallel_and_orthogonal_pieces(pair):
    base, ft = pair
    ckpt = a_checkpoint(base, ft)
    b, f, c = params(base), params(ft), params(ckpt)
    along = update("projection-on-mid", base, ft, ckpt=ckpt)
    rest = update("without-projection-on-mid", base, ft, ckpt=ckpt)
    for n in b:
        delta, direction = (f[n] - b[n]).double(), (c[n] - b[n]).double()
        # The two parts sum to the fine-tuned update.
        assert torch.allclose(along[n] + rest[n], f[n] - b[n], atol=1e-6)
        # The projection part is parallel to the checkpoint's update, with the least-squares coefficient.
        coefficient = (delta * direction).sum() / (direction * direction).sum()
        assert torch.allclose(along[n].double(), coefficient * direction, atol=1e-6)
        # The rest is orthogonal to the checkpoint's update and to the projection part, tensor by tensor.
        scale = delta.norm() * direction.norm()
        assert abs(float((rest[n].double() * direction).sum())) < 1e-5 * float(scale)
        assert abs(float((rest[n].double() * along[n].double()).sum())) < 1e-5 * float(delta.norm()) ** 2


def test_projection_on_a_zero_update_keeps_the_whole_update(pair):
    base, ft = pair
    b, f = params(base), params(ft)
    along = build("projection-on-base", base, ft, ckpt=base)
    rest = build("without-projection-on-base", base, ft, ckpt=base)
    assert all(torch.equal(along[n], b[n]) for n in b)
    assert all(torch.equal(rest[n], f[n]) for n in b)


def test_projection_onto_uses_chunks_like_one_inner_product():
    torch.manual_seed(3)
    delta, direction = torch.randn(3 * 2**23 + 5), torch.randn(3 * 2**23 + 5)
    got = graft_parts.projection_onto(delta, direction)
    coefficient = float((delta.double() * direction.double()).sum() / (direction.double() ** 2).sum())
    assert torch.allclose(got, direction * coefficient, rtol=1e-6, atol=1e-9)


def test_stored_numbers_of_checkpoint_kinds(pair):
    base, _ = pair
    total = sum(t.numel() for t in base.parameters())
    for label in ("minus-0.5x-x", "projection-on-x", "without-projection-on-x"):
        assert graft_parts.stored_numbers(graft_parts.parse_part(label), base) == total
