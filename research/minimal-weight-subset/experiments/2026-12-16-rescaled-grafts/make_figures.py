"""Draw the figures of this experiment and print the table that splits each graft along and off the update.

For a graft g = c * m * delta, "along" is <g, delta> / ||delta||^2 = c * (share of ||delta||^2 kept) and
"off" is the norm of the rest of g over ||delta||. theta_base + alpha * delta (round 2 of grafting) has
along = alpha and off = 0, so its recovery at the same "along" is the reference.

Writes budget.png and along-off.png next to this script and
runs/2026-12-16-rescaled-grafts/along_off.json. Run from the repo root:

    uv run --no-sync --with matplotlib python \\
        research/minimal-weight-subset/experiments/2026-12-16-rescaled-grafts/make_figures.py
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PARTS = ROOT / "runs/2026-12-13-graft-parts"
RUN = ROOT / "runs/2026-12-16-rescaled-grafts"
MAGNITUDE = ROOT / "runs/2026-11-18-graft-magnitude"
MAGNITUDE_PROBE = ROOT / "runs/2026-12-09-graft-probe"

# The palette of the 2026-12-13 grafting figures.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SMALL_OFF = 3.2  # in units of ||delta||; no graft lies between 3.16 and 4.90
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 200,
})


def read(path):
    return json.loads(Path(path).read_text())


def summary(path):
    return {r["label"]: (r["mc"]["medmcqa_dev"]["recovery"], r["probe"]["recovery"]) for r in read(path)}


def grafts():
    """(mask, fraction, factor, share of ||delta||^2 kept, MC recovery, probe recovery) of every 2-way graft on dev."""
    rows = []
    for directory in ("dev", "dev-followup"):
        for label, (mc, probe) in summary(RUN / directory / "summary.json").items():
            record = RUN / directory / label / "rescale.json"
            if record.exists():
                r = read(record)
                mask = "random" if "random" in label else "magnitude"
                rows.append((mask, r["fraction"], r["c"], r["share_sq_kept"], mc, probe))
    first = summary(PARTS / "summary.json")
    small = summary(RUN / "dev" / "summary.json")
    for f, name in ((1e-1, "1e-1"), (1e-2, "1e-2")):
        rows.append(("random", f, 1.0, f, *first[f"random-{name}"]))
        rows.append(("random", f, 1 / f, f, *first[f"random-{name}-rescaled"]))
    for f, name in ((1e-3, "1e-3"), (1e-4, "1e-4")):
        rows.append(("random", f, 1 / f, f, *small[f"random-{name}-rescaled"]))
    kept = {f: sq for mask, f, _, sq, _, _ in rows if mask == "magnitude"}
    for f, name in ((1e-1, "1e-1"), (1e-2, "1e-2"), (1e-3, "1e-3")):
        mc = read(MAGNITUDE / f"medmcqa_dev.mc.graft-{name}.score.json")["recovery"]["value"]
        probe_file, = (MAGNITUDE_PROBE / f"graft-{name}").glob("medmcqa_dev.probe-plain.score.json")
        rows.append(("magnitude", f, 1.0, kept[f], mc, read(probe_file)["recovery"]["value"]))
    return rows


def scaling_curve():
    parts = summary(PARTS / "summary.json")
    points = [(float(k.removeprefix("scale-")), *v) for k, v in parts.items() if k.startswith("scale-")]
    return sorted(points + [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)])


def on_curve(curve, along, column):
    for left, right in zip(curve, curve[1:]):
        if left[0] <= along <= right[0]:
            return left[column] + (along - left[0]) / (right[0] - left[0]) * (right[column] - left[column])
    return None  # beyond alpha = 2, the largest scale that was run


def main():
    curve, table = scaling_curve(), []
    for mask, f, c, sq, mc, probe in grafts():
        along = c * sq
        off = math.sqrt(max(0.0, c * c * sq - along * along))
        table.append({"mask": mask, "fraction": f, "factor": c, "along": along, "off": off, "mc": mc, "probe": probe,
                      "scaled_update_mc": on_curve(curve, along, 1), "scaled_update_probe": on_curve(curve, along, 2)})
    table.sort(key=lambda r: r["off"])
    (RUN / "along_off.json").write_text(json.dumps(table, indent=2) + "\n")
    print("| Mask | Kept | Factor | Along | Off | MC recovery | Scaled update | Probe recovery | Scaled update |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in table:
        cell = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"| {r['mask']} | {100 * r['fraction']:g}% | {r['factor']:.4g} | {r['along']:.2f} | {r['off']:.2f} | "
              f"{r['mc']:.2f} | {cell(r['scaled_update_mc'])} | {r['probe']:.2f} | {cell(r['scaled_update_probe'])} |")

    # 1. Best recovery by share of entries kept.
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    shares = [1e-3, 1e-2, 1e-1]

    def best(mask, f, rescaled=True):
        pool = [r for r in table if r["mask"] == mask and r["fraction"] == f and (r["factor"] != 1) == rescaled]
        return max(pool, key=lambda r: r["mc"])

    lines = [("Largest entries, scaled", [best("magnitude", f) for f in shares], BLUE, "-", "o"),
             ("Random entries, scaled", [best("random", f) for f in shares], ORANGE, "-", "s"),
             ("Largest entries, unscaled", [best("magnitude", f, False) for f in shares], BLUE, (0, (3, 2)), "o")]
    for name, rows, color, style, marker in lines:
        ax.plot(shares, [r["mc"] for r in rows], color=color, linestyle=style, linewidth=2, marker=marker, markersize=8,
                markeredgecolor=color if style != "-" else "white", markerfacecolor="white" if style != "-" else color,
                markeredgewidth=1.2, label=name, zorder=3)
        if style == "-":
            for f, r in zip(shares, rows):
                above = color == BLUE
                offset = (0, 9) if above else (18, -5) if f == 1e-1 else (0, -17)
                ax.annotate(f"×{r['factor']:.0f}", (f, r["mc"]), xytext=offset, textcoords="offset points",
                            ha="center", color=TEXT, fontsize=9)
    ax.axhline(1, color=TEXT_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.set_xscale("log")
    ax.set_xticks(shares, ["0.1%", "1%", "10%"])
    ax.minorticks_off()
    ax.set_xlim(7e-4, 1.6e-1)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Share of the update's entries kept")
    ax.set_ylabel("Share of the multiple-choice gain")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "budget.png")

    # 2. Recovery against the size of the part along the update; filled marks have a small part off it.
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    xs = [p for p in curve if p[0] <= 1.5]
    ax.plot([p[0] for p in xs], [p[1] for p in xs], color=TEXT_2, linewidth=2, zorder=2, label="Whole update, scaled")
    for mask, color, marker, name in (("magnitude", BLUE, "o", "Largest entries"), ("random", ORANGE, "s", "Random entries")):
        for small in (True, False):
            rows = [r for r in table if r["mask"] == mask and (r["off"] <= SMALL_OFF) == small]
            ax.scatter([r["along"] for r in rows], [r["mc"] for r in rows], s=56, marker=marker, zorder=3,
                       color=color if small else "white", edgecolor="white" if small else color,
                       linewidth=1.0 if small else 1.8, label=name + (", small part off" if small else ", large part off"))
    ax.set_xlim(-0.03, 1.8)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Part of the graft along the update (whole update = 1)")
    ax.set_ylabel("Share of the multiple-choice gain")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "along-off.png")


if __name__ == "__main__":
    main()
