"""Compare a graft's multiple-choice recovery with its knowledge-probe recovery.

For each graft, with one paired bootstrap over items (score.resample_indices:
10,000 resamples, seed 5300, the same item draws for all six prediction files):

    gap   = MC recovery - probe recovery
    share = (probe acc - probe base) / (MC acc - MC base)

share is the part of the graft's multiple-choice gain, in points, that also
shows on the probe. The same share is given for the full fine-tune. Resamples
whose denominator is zero are left out and counted.

Writes runs/2026-12-09-graft-probe/recovery_gap.json and prints a table.

Usage, from the repo root:
    uv run --no-sync python research/minimal-weight-subset/experiments/2026-12-09-graft-knowledge-probe/recovery_gap.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code"))
import score  # noqa: E402

GRAFT_MC = "runs/2026-11-18-graft-magnitude/{split}.mc.graft-{budget}.jsonl"
BASE_MC = "runs/2026-11-18-base-model/{split}.mc.jsonl"
FT_MC = "runs/2026-11-18-finetuned/{split}.mc.jsonl"
PROBE_FILE = {"medmcqa_dev": "medmcqa_dev.probe-plain.jsonl",
              "medmcqa_test": "medmcqa_test.probe-plain.from-medmcqa_dev.jsonl"}
GRAFT_PROBE = "runs/2026-12-09-graft-probe/graft-{budget}/{probe}"
REF_PROBE = "runs/2026-12-09-knowledge-probe/{model}/{probe}"
OUT = "runs/2026-12-09-graft-probe/recovery_gap.json"
GRAFTS = [("medmcqa_dev", "1e-3"), ("medmcqa_dev", "1e-2"), ("medmcqa_dev", "1e-1"), ("medmcqa_test", "1e-1")]


def correct(gold: dict[str, int], path: str) -> np.ndarray:
    return score.correct_vector(gold, score.load_pred(ROOT / path, gold))


def ratio(num: np.ndarray, den: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    """num / den per resample, leaving out resamples whose den is zero (compared as item counts)."""
    keep = np.rint(den * n) != 0
    return num[keep] / den[keep], int((~keep).sum())


def stat(value: float, samples: np.ndarray, skipped: int) -> dict:
    return {"value": value, "ci95": list(score.percentile_ci(samples)), "skipped_resamples": skipped}


def main() -> None:
    result: dict[str, dict] = {}
    splits = sorted({split for split, _ in GRAFTS})
    for split in splits:
        gold = score.load_gold(ROOT / f"data/splits/{split}.jsonl")
        n = len(gold)
        idx = score.resample_indices(n)
        probe = PROBE_FILE[split]
        vectors = {
            "mc_base": correct(gold, BASE_MC.format(split=split)),
            "mc_ft": correct(gold, FT_MC.format(split=split)),
            "probe_base": correct(gold, REF_PROBE.format(model="base", probe=probe)),
            "probe_ft": correct(gold, REF_PROBE.format(model="finetuned", probe=probe)),
        }
        acc = {key: v.mean() for key, v in vectors.items()}
        boot = {key: v[idx].mean(axis=1) for key, v in vectors.items()}
        mc_gain, probe_gain = boot["mc_ft"] - boot["mc_base"], boot["probe_ft"] - boot["probe_base"]
        samples, skipped = ratio(probe_gain, mc_gain, n)
        result[f"{split}/fine-tuned"] = {
            "split": split, "n": n,
            "share": stat(float((acc["probe_ft"] - acc["probe_base"]) / (acc["mc_ft"] - acc["mc_base"])),
                          samples, skipped),
        }
        for graft_split, budget in GRAFTS:
            if graft_split != split:
                continue
            mc_g = correct(gold, GRAFT_MC.format(split=split, budget=budget))
            probe_g = correct(gold, GRAFT_PROBE.format(budget=budget, probe=probe))
            a_mc, a_probe = mc_g.mean(), probe_g.mean()
            b_mc, b_probe = mc_g[idx].mean(axis=1), probe_g[idx].mean(axis=1)
            mc_rec, s1 = ratio(b_mc - boot["mc_base"], mc_gain, n)
            probe_rec, s2 = ratio(b_probe - boot["probe_base"], probe_gain, n)
            keep = (np.rint(mc_gain * n) != 0) & (np.rint(probe_gain * n) != 0)
            gap = ((b_mc - boot["mc_base"]) / mc_gain - (b_probe - boot["probe_base"]) / probe_gain)[keep]
            share, s3 = ratio(b_probe - boot["probe_base"], b_mc - boot["mc_base"], n)
            mc_rec_value = (a_mc - acc["mc_base"]) / (acc["mc_ft"] - acc["mc_base"])
            probe_rec_value = (a_probe - acc["probe_base"]) / (acc["probe_ft"] - acc["probe_base"])
            result[f"{split}/graft-{budget}"] = {
                "split": split, "budget": budget, "n": n,
                "mc_recovery": stat(float(mc_rec_value), mc_rec, s1),
                "probe_recovery": stat(float(probe_rec_value), probe_rec, s2),
                "gap": stat(float(mc_rec_value - probe_rec_value), gap, int((~keep).sum())),
                "share": stat(float((a_probe - acc["probe_base"]) / (a_mc - acc["mc_base"])), share, s3),
            }

    (ROOT / OUT).write_text(json.dumps(result, indent=2) + "\n")

    def fmt(s: dict) -> str:
        return f"{s['value']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"

    print(f"{'system':<26} {'MC recovery':<24} {'probe recovery':<24} {'gap (MC - probe)':<24} share")
    for key, row in result.items():
        if "budget" in row:
            print(f"{key:<26} {fmt(row['mc_recovery']):<24} {fmt(row['probe_recovery']):<24} "
                  f"{fmt(row['gap']):<24} {fmt(row['share'])}")
        else:
            print(f"{key:<26} {'':<24} {'':<24} {'':<24} {fmt(row['share'])}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
