"""Checks for remove_letter_mass_shift.py on tiny Qwen3 models, CPU only."""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

spec = importlib.util.spec_from_file_location("remove_letter_mass_shift", ROOT / "code" / "remove_letter_mass_shift.py")
rlms = importlib.util.module_from_spec(spec)
sys.modules["remove_letter_mass_shift"] = rlms
spec.loader.exec_module(rlms)

LETTERS = torch.tensor([3, 4, 5, 6])
PAD = 0


def tiny_qwen3(seed: int):
    config = transformers.Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                      tie_word_embeddings=True)
    torch.manual_seed(seed)
    model = transformers.Qwen3ForCausalLM(config).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model


def sequences(n: int, seed: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 64, (int(torch.randint(3, 9, (1,), generator=g)),), generator=g).tolist()
            for _ in range(n)]


ARGS = dict(pad_id=PAD, letter_ids=LETTERS, micro_batch=3, device="cpu", autocast=False)


def test_log_odds_matches_softmax():
    logits = torch.randn(5, 64) * 4
    p = torch.softmax(logits.double(), dim=-1)
    m = p[:, LETTERS].sum(-1)
    direct = torch.log(m) - torch.log(1 - m)
    assert torch.allclose(rlms.letter_log_odds(logits, LETTERS).double(), direct, atol=1e-5)
    # Stable where the mass is nearly 1: float32 softmax would round 1 - m to 0.
    sharp = torch.zeros(1, 64)
    sharp[0, LETTERS] = 40.0
    value = rlms.letter_log_odds(sharp, LETTERS)
    assert torch.isfinite(value).all() and abs(float(value) - (40 + torch.log(torch.tensor(4 / 60.)).item())) < 1e-4


def test_log_odds_of_a_model_matches_its_last_position():
    model = tiny_qwen3(0)
    seqs = sequences(4, 1)
    ell = rlms.log_odds(model, seqs, **ARGS)
    for seq, value in zip(seqs, ell):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([seq])).logits[0, -1].double()
        p = torch.softmax(logits, -1)[LETTERS].sum()
        assert abs(float(value) - float(torch.log(p) - torch.log(1 - p))) < 1e-4


def test_one_polyak_step_lowers_the_objective():
    base, ft = tiny_qwen3(0), tiny_qwen3(1)
    seqs, select = sequences(12, 2), sequences(12, 3)
    targets = rlms.log_odds(base, seqs, **ARGS)
    select_targets = rlms.log_odds(base, select, **ARGS)
    start = rlms.cpu_copy(ft)
    kept, kept_step, rows = rlms.polyak_descent(ft, (seqs, targets), (select, select_targets), PAD, LETTERS,
                                                steps=1, micro_batch=3, device="cpu", autocast=False,
                                                log=lambda r: None)
    assert rows[0]["L"] > 0 and len(rows) == 2
    assert rows[1]["L"] < rows[0]["L"]
    assert rows[1]["distance_from_start"] > 0
    # The kept iterate is the one with the lower selection loss.
    best = min(rows, key=lambda r: r["L_select"])
    assert kept_step == best["step"]
    if kept_step == 0:
        assert all(torch.equal(kept[n], start[n]) for n in start)


def test_starting_at_the_base_gives_zero_and_no_movement():
    base = tiny_qwen3(0)
    seqs, select = sequences(6, 4), sequences(6, 5)
    targets = rlms.log_odds(base, seqs, **ARGS)
    select_targets = rlms.log_odds(base, select, **ARGS)
    start = rlms.cpu_copy(base)
    kept, kept_step, rows = rlms.polyak_descent(base, (seqs, targets), (select, select_targets), PAD, LETTERS,
                                                steps=5, micro_batch=3, device="cpu", autocast=False,
                                                log=lambda r: None)
    assert rows[0]["L"] == 0 and rows[0]["L_select"] == 0 and len(rows) == 1 and kept_step == 0
    assert all(torch.equal(p.detach(), start[n]) for n, p in base.named_parameters())


def test_description_of_the_removed_part():
    base, ft = rlms.cpu_copy(tiny_qwen3(0)), rlms.cpu_copy(tiny_qwen3(1))
    kept = {n: base[n] + 0.5 * (ft[n] - base[n]) for n in base}  # c = delta / 2
    report = rlms.describe_removed(base, ft, kept, top_matrices=3)
    assert abs(report["c_over_delta"] - 0.5) < 1e-6 and abs(report["cosine_c_delta"] - 1) < 1e-6
    assert abs(sum(report["share_by_layer"].values()) - 1) < 1e-9
    assert abs(sum(report["share_by_module_type"].values()) - 1) < 1e-9
    assert len(report["largest_matrices"]) == 3 and all(m["stable_rank"] >= 1 - 1e-6
                                                         for m in report["largest_matrices"])
