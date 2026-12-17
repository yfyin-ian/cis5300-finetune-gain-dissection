"""Draw the three plots of the final report at the width of one ACL column.

Run from the repo root:

    uv run --no-sync --with matplotlib python deliverables/final/make_figures.py

The graft plots read the dev results in runs/; the fine-tuning steps are the table in
research/format-vs-knowledge/experiments/2026-12-09-knowledge-probe/README.md.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "images"
RUNS = Path(__file__).resolve().parents[2] / "runs"
WIDTH = 3.03
BLUE, ORANGE, RED = "#045EA7", "#E0701E", "#990000"
TEXT, MUTED, GRID = "#191919", "#595959", "#E6E6E6"
SMALL_OFF = 3.2  # no graft lies between 3.16 and 4.90 times the size of the update
plt.rcParams.update({
    "font.family": ["Liberation Sans", "Nimbus Sans", "Arial", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 3,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def along_finetune():
    steps = [0, 10, 20, 40, 80, 160, 320, 640, 1000, 1500, 2103]
    mc = [46.72, 47.06, 43.87, 48.74, 51.47, 53.20, 55.39, 57.86, 61.55, 64.66, 66.08]
    probe = [41.97, 42.03, 42.20, 42.85, 44.30, 45.26, 47.87, 49.48, 53.01, 54.54, 55.07]
    mass = [0.837, 0.993, 0.999, 1.000, 0.998, 0.999, 0.999, 1.000, 1.000, 1.000, 1.000]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH, 2.7), sharex=True, height_ratios=[2.4, 1],
                                      layout="constrained")
    for ax in (top, bottom):
        ax.set_xscale("symlog", linthresh=10)
        ax.axvspan(0, 20, color="#EFEFEF", lw=0, zorder=0)
        ax.grid(axis="x", visible=False)
        ax.minorticks_off()
    style = dict(lw=1.5, marker="o", ms=3.2)
    top.plot(steps, mc, color=BLUE, **style)
    top.plot(steps, probe, color=ORANGE, **style)
    top.text(150, 57.5, "Multiple choice", color=BLUE, ha="right")
    top.text(300, 43.2, "Probe", color=ORANGE, ha="left")
    top.set_ylabel("Accuracy (%)")
    top.set_ylim(39, 69)
    bottom.plot(steps, mass, color=RED, **style)
    bottom.set_ylabel("Prob. A–D")
    bottom.set_ylim(0.8, 1.03)
    bottom.set_yticks([0.8, 0.9, 1.0])
    ticks = [0, 10, 20, 80, 320, 2103]
    bottom.set_xticks(ticks, [f"{t:,}" for t in ticks])
    bottom.set_xlim(-0.6, 2600)
    bottom.set_xlabel("Fine-tuning step")
    save(fig, "along_finetune")


def by_share_kept(grafts):
    shares = [1e-3, 1e-2, 1e-1]

    def best(mask, share, scaled=True):
        return max((g for g in grafts if g["mask"] == mask and g["fraction"] == share and (g["factor"] != 1) == scaled),
                   key=lambda g: g["mc"])

    fig, ax = plt.subplots(figsize=(WIDTH, 2.15), layout="constrained")
    lines = [("Largest, scaled", "magnitude", True, BLUE, "-", "o"),
             ("Random, scaled", "random", True, ORANGE, "-", "s"),
             ("Largest, unscaled", "magnitude", False, BLUE, (0, (3, 2)), "o")]
    for name, mask, scaled, color, style, marker in lines:
        rows = [best(mask, s, scaled) for s in shares]
        ax.plot(shares, [r["mc"] for r in rows], color=color, ls=style, lw=1.5, marker=marker, ms=5,
                mfc=color if scaled else "white", mec=color, label=name, zorder=3)
        if scaled:
            for s, r in zip(shares, rows):
                offset = (0, 6) if mask == "magnitude" else (13, -2) if s == 1e-1 else (0, -12)
                ax.annotate(f"×{r['factor']:.0f}", (s, r["mc"]), xytext=offset, textcoords="offset points",
                            ha="center", color=color, fontsize=7.5)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(shares, ["0.1%", "1%", "10%"])
    ax.set_xlim(6.5e-4, 2.2e-1)
    ax.set_ylim(0, 1.17)
    ax.set_xlabel("Entries of the update kept")
    ax.set_ylabel("Recovery")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), handlelength=2.2)
    save(fig, "recovery_by_share_kept")


def along_update(grafts):
    summary = json.loads((RUNS / "2026-12-13-graft-parts/summary.json").read_text())
    curve = [(float(r["label"].removeprefix("scale-")), r["mc"]["medmcqa_dev"]["recovery"])
             for r in summary if r["label"].startswith("scale-")]
    curve = sorted(p for p in curve + [(0.0, 0.0), (1.0, 1.0)] if p[0] <= 1.5)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained")
    ax.plot(*zip(*curve), color=MUTED, lw=1.5, label="Whole update, scaled", zorder=2)
    for mask, color, marker, name in (("magnitude", BLUE, "o", "Largest"), ("random", ORANGE, "s", "Random")):
        for small in (True, False):
            rows = [g for g in grafts if g["mask"] == mask and (g["off"] <= SMALL_OFF) == small]
            ax.scatter([g["along"] for g in rows], [g["mc"] for g in rows], s=20, marker=marker, zorder=3,
                       facecolor=color if small else "white", edgecolor=color, linewidth=1.1,
                       label=f"{name}, {'small' if small else 'large'} part off")
    ax.set_xlim(-0.04, 1.8)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Movement along the update (whole update = 1)")
    ax.set_ylabel("Recovery")
    ax.legend(loc="lower right", handletextpad=0.5, labelspacing=0.3, borderaxespad=0.1)
    save(fig, "recovery_along_update")


def main():
    grafts = json.loads((RUNS / "2026-12-16-rescaled-grafts/along_off.json").read_text())
    along_finetune()
    by_share_kept(grafts)
    along_update(grafts)


if __name__ == "__main__":
    main()
