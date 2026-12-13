"""Draw the round 2 figures from runs/2026-12-13-graft-parts/summary.json.

Every figure has gain recovery on the y axis, (acc - acc_base) / (acc_ft -
acc_base), for three measures: multiple choice on medmcqa_dev, multiple choice
on the 10,000-item non-medical sample (aux_mc_sample_10000) and the knowledge
probe on medmcqa_dev. Writes, next to this script:

    scale.png             base + alpha * update against alpha (log axis); below it
                          the mean probability on A-D on medmcqa_dev
    rank.png              rank-r parts against their stored numbers as a share of
                          N, with the rescaled random 1% and 10%; beside it the
                          update without its top r directions
    depth.png             the update of layers 0..b against b, and of layers a..27
                          against a
    mc-against-probe.png  every part of rounds 1 and 2: medmcqa_dev MC recovery and
                          non-medical MC recovery against probe recovery

Run from the repo root:
    uv run --no-sync --with matplotlib python \\
        research/minimal-weight-subset/experiments/2026-12-13-scale-depth-and-subtracting-upper-layers/make_figures.py
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SUMMARY = ROOT / "runs/2026-12-13-graft-parts/summary.json"

# Reference palette, light mode: the first three categorical slots (they validate all-pairs).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [  # (key, name, color, marker)
    ("medmcqa", "MedMCQA MC", BLUE, "o"),
    ("nonmed", "Non-medical MC", ORANGE, "s"),
    ("probe", "Probe (MedMCQA)", AQUA, "D"),
]
EXCLUDED = ["layers-0-15-minus-3x-layers-19-27"]  # recovery far outside the frame (non-medical -10.6)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 160,
})


def load() -> dict[str, dict]:
    rows = {}
    for row in json.loads(SUMMARY.read_text()):
        mc = row["mc"]
        rows[row["label"]] = {
            "kind": row["kind"], "share": row["share"],
            "medmcqa": mc["medmcqa_dev"]["recovery"],
            "nonmed": mc["aux_mc_sample_10000"]["recovery"] if mc.get("aux_mc_sample_10000") else None,
            "probe": row["probe"]["recovery"] if row["probe"] else None,
            "mass": mc["medmcqa_dev"]["letter_mass_mean"],
        }
    return rows


def references(ax, y=(0, 1)):
    for value in y:
        ax.axhline(value, color=TEXT_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)


def series(ax, xs, rows, labels, legend=True):
    for key, name, color, marker in SERIES:
        ax.plot(xs, [rows[label][key] for label in labels], color=color, marker=marker, markersize=6,
                linewidth=2, markeredgecolor="white", markeredgewidth=1, label=name if legend else None, zorder=3)


def save(fig, name):
    fig.savefig(HERE / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", HERE / name)


def scale_figure(rows):
    alphas = ["0.01", "0.02", "0.05", "0.1", "0.2", "0.35", "0.5", "0.75", "1", "1.5", "2"]
    labels = ["finetuned" if a == "1" else f"scale-{a}" for a in alphas]
    xs = [float(a) for a in alphas]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    references(top)
    series(top, xs, rows, labels)
    top.set_ylabel("Gain recovery")
    top.legend(loc="upper left")
    top.set_title("θ_base + α·Δ", loc="left", color=TEXT)
    bottom.axhline(rows["base"]["mass"], color=TEXT_2, linewidth=0.8, linestyle=(0, (4, 3)))
    bottom.text(2, rows["base"]["mass"] + 0.008, "base model", color=TEXT_2, fontsize=9, va="bottom", ha="right")
    bottom.plot(xs, [rows[label]["mass"] for label in labels], color=TEXT, marker="o", markersize=5, linewidth=2,
                markeredgecolor="white", markeredgewidth=1)
    bottom.set_ylabel("Mass on A-D\n(MedMCQA dev)")
    bottom.set_ylim(0.8, 1.02)
    bottom.set_xscale("log")
    bottom.set_xticks(xs)
    bottom.set_xticklabels(alphas)
    bottom.minorticks_off()
    bottom.set_xlabel("α (α = 1 is the fine-tuned model)")
    save(fig, "scale.png")


def rank_figure(rows):
    ranks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    labels = [f"rank-{r}" for r in ranks]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    references(left)
    xs = [100 * rows[label]["share"] for label in labels]
    series(left, xs, rows, labels)
    for r, x in zip(ranks, xs):
        left.annotate(f"r={r}", (x, -0.12), ha="center", color=TEXT_2, fontsize=8, annotation_clip=False)
    for label, text in (("random-1e-2-rescaled", "random 1%\n×100"), ("random-1e-1-rescaled", "random 10%\n×10")):
        x = 100 * rows[label]["share"]
        for key, _, color, _ in SERIES:
            left.scatter([x], [rows[label][key]], s=70, marker="X", color=color, edgecolor="white", linewidth=1,
                         zorder=4)
        top = max(rows[label][key] for key, *_ in SERIES)
        if label == "random-1e-1-rescaled":  # above the non-medical line, with a leader to the markers
            left.annotate(text, (x, top + 0.02), xytext=(x, 1.27), ha="center", va="bottom", color=TEXT_2,
                          fontsize=8, arrowprops={"arrowstyle": "-", "color": TEXT_2, "linewidth": 0.8})
        else:
            left.annotate(text, (x, top), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                          color=TEXT_2, fontsize=8)
    left.scatter([], [], marker="X", s=70, color=TEXT_2, label="random entries, rescaled")
    left.set_xscale("log")
    left.set_xlabel("Stored numbers, % of N")
    left.set_ylabel("Gain recovery")
    left.set_ylim(-0.2, 1.45)
    left.set_title("Rank r of every block matrix's update", loc="left", color=TEXT)
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))

    rest = [1, 4, 16, 64]
    labels = ["blocks"] + [f"rank-rest-{r}" for r in rest]
    references(right)
    series(right, [0] + rest, rows, labels, legend=False)
    right.set_xscale("symlog", linthresh=1)
    right.set_xticks([0] + rest)
    right.set_xticklabels(["0"] + [str(r) for r in rest])
    right.minorticks_off()
    right.set_xlabel("Top directions removed per matrix")
    right.set_title("The update without its top r directions", loc="left", color=TEXT)
    save(fig, "rank.png")


def depth_figure(rows):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    prefix = {-1: "base", 3: "layers-0-3", 7: "layers-0-7", 11: "layers-0-11", 15: "layers-0-15",
              18: "layers-0-18", 21: "layers-0-21", 24: "layers-0-24", 27: "blocks"}
    suffix = {0: "blocks", 4: "layers-4-27", 8: "layers-8-27", 12: "layers-12-27", 16: "layers-16-27",
              19: "layers-19-27", 22: "layers-22-27", 25: "layers-25-27", 27: "layers-27-27"}
    for ax, table, title, xlabel in (
            (left, prefix, "Update of layers 0 to b", "Last layer b (−1: base model)"),
            (right, suffix, "Update of layers a to 27", "First layer a")):
        table = {b: label for b, label in table.items() if label in rows}
        references(ax)
        series(ax, list(table), rows, list(table.values()), legend=ax is left)
        ax.set_title(title, loc="left", color=TEXT)
        ax.set_xlabel(xlabel)
        ax.set_xticks(list(table))
    left.set_ylabel("Gain recovery")
    left.legend(loc="lower right")
    save(fig, "depth.png")


GROUPS = [  # three groups, so the scatter stays within the three hues that validate all-pairs
    ("Whole update, thinned or scaled", BLUE, "o", {"random", "scale", "rank", "rank-rest", "minus", "checkpoint"}),
    ("Layer parts", ORANGE, "s", {"blocks", "embedding", "layers", "layers-union", "layers-module", "layers-rank"}),
    ("Layers 0-b minus β × layers 19-27", AQUA, "D", {"layers-minus"}),
]


def scatter_figure(rows):
    parts = {label: row for label, row in rows.items()
             if row["kind"] != "reference" and label not in EXCLUDED and row["probe"] is not None}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True)
    for ax, key, ylabel in ((axes[0], "medmcqa", "MedMCQA MC recovery"),
                            (axes[1], "nonmed", "Non-medical MC recovery")):
        ax.plot([-0.1, 1.1], [-0.1, 1.1], color=TEXT_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        for name, color, marker, kinds in GROUPS:
            pts = [(r["probe"], r[key]) for r in parts.values() if r["kind"] in kinds and r[key] is not None]
            ax.scatter(*zip(*pts), s=42, color=color, marker=marker, edgecolor="white", linewidth=1, label=name,
                       zorder=3)
        ax.set_xlabel("Probe recovery (MedMCQA dev)")
        ax.set_ylabel(ylabel)
    axes[0].legend(loc="upper left")
    for label, text in (("layers-0-15-minus-1x-layers-19-27", "layers 0-15 − layers 19-27"),
                        ("scale-0.5", "α = 0.5"), ("scale-2", "α = 2"), ("rank-2", "rank 2"),
                        ("layers-19-27-rank-1", "layers 19-27, rank 1")):
        r = parts[label]
        axes[1].annotate(text, (r["probe"], r["nonmed"]), xytext=(6, 4), textcoords="offset points", fontsize=8,
                         color=TEXT_2)
    save(fig, "mc-against-probe.png")


def main():
    rows = load()
    scale_figure(rows)
    rank_figure(rows)
    depth_figure(rows)
    scatter_figure(rows)


if __name__ == "__main__":
    main()
