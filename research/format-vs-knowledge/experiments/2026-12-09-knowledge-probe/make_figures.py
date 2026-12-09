"""Collect the knowledge-probe trajectory and draw the experiment's two figures.

Reads the MC and probe results of every model along the MedMCQA fine-tune
(step 0 is the base model, step 2103 the final model) and writes
runs/2026-12-09-knowledge-probe/trajectory.json, then draws:

    trajectory.png  MedMCQA dev MC and probe accuracy against the optimizer
                    step (symlog axis), with 95% CI bands; below it the
                    probability mass on the letters A-D.
    per_layer.png   out-of-fold probe accuracy at each fixed layer, base vs
                    fine-tuned, MedMCQA dev.

Run from the repo root:
    uv run --no-sync --with matplotlib python \\
        research/format-vs-knowledge/experiments/2026-12-09-knowledge-probe/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROBE = ROOT / "runs/2026-12-09-knowledge-probe"
STEPS = [0, 10, 20, 40, 80, 160, 320, 640, 1000, 1500, 2103]
SPLITS = ["medmcqa_dev", "mmlu_nonmed_dev"]

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2, colour-blind safe
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def sources(step: int) -> tuple[Path, Path]:
    """(directory of MC predictions, directory of probe predictions) for one step."""
    if step == 0:
        return ROOT / "runs/2026-11-18-base-model", PROBE / "base"
    if step == STEPS[-1]:
        return ROOT / "runs/2026-11-18-finetuned", PROBE / "finetuned"
    tag = PROBE / f"step-{step:04d}"
    return tag, tag


def collect() -> list[dict]:
    rows = []
    for step in STEPS:
        mc_dir, probe_dir = sources(step)
        row = {"step": step, "mc": {}}
        for split in SPLITS:
            meta = read(mc_dir / f"{split}.mc.meta.json")
            row["mc"][split] = {"accuracy": meta["accuracy"], "ci95": meta["ci95"],
                                "letter_mass_mean": meta["letter_mass_mean"],
                                "letter_mass_median": meta["letter_mass_median"]}
        probe = read(probe_dir / "medmcqa_dev.probe-plain.meta.json")
        row["probe_medmcqa_dev"] = {
            "accuracy": probe["accuracy"], "ci95": probe["ci95"],
            "chosen": [{"layer": c["layer"], "lambda": c["lambda"]} for c in probe["chosen"]],
            "per_layer_accuracy": probe["per_layer_accuracy"],
        }
        rows.append(row)
    return rows


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def trajectory_figure(rows: list[dict]) -> None:
    steps = [r["step"] for r in rows]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.08})
    series = [
        ("Multiple choice (letter)", BLUE, [r["mc"]["medmcqa_dev"] for r in rows]),
        ("Linear probe (plain text)", ORANGE, [r["probe_medmcqa_dev"] for r in rows]),
    ]
    for label, colour, values in series:
        acc = [100 * v["accuracy"] for v in values]
        low = [100 * v["ci95"][0] for v in values]
        high = [100 * v["ci95"][1] for v in values]
        top.fill_between(steps, low, high, color=colour, alpha=0.2, linewidth=0)
        top.plot(steps, acc, color=colour, linewidth=2, marker="o", markersize=4, label=label)
        top.annotate(f"{acc[-1]:.1f}", (steps[-1], acc[-1]), xytext=(6, 0), textcoords="offset points",
                     va="center", color=INK, fontsize=9)
    top.axhline(25, color=MUTED, linewidth=0.8, linestyle=":")
    top.text(2500, 25.5, "chance", ha="right", va="bottom", color=MUTED, fontsize=9)
    top.set_ylabel("MedMCQA dev accuracy (%)")
    top.legend(frameon=False, loc="upper left")
    style(top)

    mass = [r["mc"]["medmcqa_dev"]["letter_mass_mean"] for r in rows]
    bottom.plot(steps, mass, color=MUTED, linewidth=2, marker="o", markersize=4)
    bottom.set_ylim(0, 1.05)
    bottom.set_ylabel("Mass on A–D")
    bottom.set_xscale("symlog", linthresh=10, linscale=0.5)
    bottom.set_xlim(0, 2500)
    ticks = [s for s in steps if s != 1500]  # 1500 would collide with 1000 and 2103
    bottom.set_xticks(ticks)
    bottom.set_xticklabels([str(s) for s in ticks])
    bottom.minorticks_off()
    bottom.set_xlabel("Optimizer step (symlog scale)")
    style(bottom)
    fig.savefig(HERE / "trajectory.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def per_layer_figure(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for row, label, colour in [(rows[0], "Base", BLUE), (rows[-1], "Fine-tuned", ORANGE)]:
        curve = row["probe_medmcqa_dev"]["per_layer_accuracy"]
        layers = [int(k) for k in curve]
        ax.plot(layers, [100 * curve[str(k)] for k in layers], color=colour, linewidth=2,
                marker="o", markersize=4, label=label)
    ax.axhline(25, color=MUTED, linewidth=0.8, linestyle=":")
    ax.text(len(layers), 25.3, "chance", ha="right", va="bottom", color=MUTED, fontsize=9)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe accuracy, MedMCQA dev (%)")
    ax.set_xticks(range(1, len(layers) + 1, 3))
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    fig.savefig(HERE / "per_layer.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = collect()
    (PROBE / "trajectory.json").write_text(json.dumps(rows, indent=2) + "\n")
    trajectory_figure(rows)
    per_layer_figure(rows)
    for r in rows:
        print(r["step"], *(f"{100 * r['mc'][s]['accuracy']:.2f}" for s in SPLITS),
              f"{r['mc']['medmcqa_dev']['letter_mass_mean']:.3f}",
              f"{100 * r['probe_medmcqa_dev']['accuracy']:.2f}",
              [c["layer"] for c in r["probe_medmcqa_dev"]["chosen"]])


if __name__ == "__main__":
    main()
