"""Draw the figures that the final presentation adds to the Milestone 3 deck.

Run from the repo root:

    uv run --no-sync --with matplotlib python deliverables/final/slides/make_figures.py

Style and helpers come from deliverables/milestone-3/slides/make_figures.py, whose other figures the
final deck keeps. Each PNG is saved at its slide size (figsize x 300 dpi). The numbers are the test and
dev results in research/*/experiments/.
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("milestone_3_figures", HERE.parents[1] / "milestone-3/slides/make_figures.py")
m3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m3)
m3.OUT = HERE / "figures"
plt = m3.plt
NAVY, RED, BLUE, GRAY, MUTED, LABEL, SMALL = m3.NAVY, m3.RED, m3.BLUE, m3.GRAY, m3.MUTED, m3.LABEL, m3.SMALL


def open_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(left=False, bottom=False)


def format_practice():
    """Multiple-choice gain on test after fine-tuning on medical or non-medical questions."""
    groups = [("MedMCQA", (19.87, 19.00, 20.75), (3.13, 2.36, 3.90)),
              ("MedQA", (8.56, 5.50, 11.63), (3.30, 0.55, 6.13)),
              ("Non-medical MMLU", (6.748, 5.86, 7.61), (7.28, 6.35, 8.21))]
    fig = plt.figure(figsize=(8.2, 4.5))
    left = 0.25
    ax = fig.add_axes([left, 0.13, 0.98 - left, 0.85])
    y = 0.0
    for name, medical, other in groups:
        ax.text(0.02, y, name, transform=m3.blended_transform_factory(fig.transFigure, ax.transData),
                fontsize=LABEL, fontweight="bold", va="center")
        for label, color, (v, lo, hi) in (("MedMCQA", NAVY, medical), ("non-medical", RED, other)):
            y += 1.0
            ax.barh(y, v, height=0.62, color=color)
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=MUTED, elinewidth=1.1, capsize=4)
            ax.text(hi + 0.6, y, m3.signed(v), fontsize=LABEL, fontweight="bold", va="center")
            ax.text(-0.02, y, "trained on " + label, transform=ax.get_yaxis_transform(), fontsize=SMALL,
                    color=color, ha="right", va="center")
        y += 1.45
    ax.axvline(0, color=GRAY, lw=1.0, zorder=0)
    ax.set_xlim(0, 26)
    ax.set_ylim(y - 0.9, -0.5)
    ax.set_yticks([])
    m3.bar_axes(ax)
    fig.text(left, 0.03, "Multiple-choice gain on test, points (paired 95% CI)", fontsize=SMALL, color=MUTED)
    m3.save(fig, "format_practice")


def recovery_by_budget():
    shares, values = ["0.001%", "0.01%", "0.1%", "1%", "10%"], [0, 0, 6, 31, 91]
    fig = plt.figure(figsize=(6.8, 4.5))
    ax = fig.add_axes([0.04, 0.17, 0.92, 0.72])
    ax.bar(range(5), values, width=0.62, color=[GRAY] * 4 + [NAVY])
    for x, v in enumerate(values):
        ax.text(x, v + 2, f"{v}%", fontsize=LABEL, fontweight="bold", ha="center", va="bottom")
    ax.set_ylim(0, 104)
    ax.set_xticks(range(5), shares, fontsize=LABEL)
    ax.set_yticks([])
    open_axes(ax)
    ax.set_xlabel("Share of the update grafted, largest entries first", fontsize=LABEL, labelpad=8)
    fig.text(0.04, 0.97, "Accuracy gain recovered, MedMCQA dev", fontsize=SMALL, color=MUTED, va="top")
    m3.save(fig, "recovery_by_budget")


def recovery_by_share_kept():
    x = [0, 1, 2]
    lines = [("largest, scaled", [80, 96, 99], ["×32", "×8", "×2"], NAVY, "-", 9),
             ("random, scaled", [53, 87, 98], ["×300", "×100", "×10"], BLUE, "-", -11),
             ("largest, unscaled", [6, 31, 91], None, MUTED, (0, (4, 3)), 0)]
    fig = plt.figure(figsize=(8.2, 4.5))
    ax = fig.add_axes([0.08, 0.17, 0.66, 0.72])
    for name, values, factors, color, style, dy in lines:
        ax.plot(x, values, color=color, ls=style, lw=2.4, marker="o", ms=8, mfc=color if factors else "white",
                mec=color, mew=1.8, zorder=3)
        if factors:
            for xi, v, f in zip(x[:2], values, factors):
                ax.annotate(f"{f}: {v}%", (xi, v), xytext=(0, dy), textcoords="offset points", fontsize=SMALL,
                            fontweight="bold", color=color, ha="center", va="bottom" if dy > 0 else "top")
        else:
            for xi, v in zip(x[:2], values):
                ax.annotate(f"{v}%", (xi, v), xytext=(0, 9), textcoords="offset points", fontsize=SMALL,
                            color=color, ha="center", va="bottom")
    for label, yy, color in (("Largest ×2: 99%", 105, NAVY), ("Random ×10: 98%", 97, BLUE), ("Unscaled: 91%", 88, MUTED)):
        ax.text(2.09, yy, label, fontsize=LABEL, fontweight="bold", color=color, va="center")
    ax.set_ylim(0, 112)
    ax.set_xlim(-0.25, 2.06)
    ax.set_xticks(x, ["0.1%", "1%", "10%"], fontsize=LABEL)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"], fontsize=SMALL)
    ax.yaxis.grid(True, color="#E6E6E6", lw=0.8)
    ax.set_axisbelow(True)
    open_axes(ax)
    ax.set_xlabel("Share of the update kept", fontsize=LABEL, labelpad=8)
    fig.text(0.02, 0.97, "Accuracy gain recovered, MedMCQA dev", fontsize=SMALL, color=MUTED, va="top")
    m3.save(fig, "recovery_by_share_kept")


def recovery_by_factor():
    factors = ["×1", "×2", "×4", "×8", "×16", "×20"]
    values = [31, 56, 83, 96, 60, 26]
    fig = plt.figure(figsize=(8.2, 4.5))
    ax = fig.add_axes([0.21, 0.25, 0.77, 0.65])
    ax.bar(range(6), values, width=0.62, color=[NAVY if f == "×8" else GRAY for f in factors])
    for x, v in enumerate(values):
        ax.text(x, v + 2, f"{v}%", fontsize=LABEL, fontweight="bold", ha="center", va="bottom")
    ax.set_ylim(0, 108)
    ax.set_xlim(-0.5, 5.5)
    ax.set_xticks([])
    ax.set_yticks([])
    open_axes(ax)
    for row, (name, cells) in enumerate((("Factor", factors), ("Distance moved", ["13%", "25%", "51%", "102%", "203%", "255%"]))):
        yy = 0.17 - 0.085 * row
        fig.text(0.02, yy, name, fontsize=SMALL, color=NAVY if row == 0 else BLUE, va="center")
        for x, cell in enumerate(cells):
            fig.text(0.21 + 0.77 * (x + 0.5) / 6, yy, cell, fontsize=LABEL, ha="center", va="center",
                     fontweight="bold" if cells[3] == cell else "normal", color=NAVY if row == 0 else BLUE)
    fig.text(0.02, 0.97, "Accuracy gain recovered by the largest 1%, MedMCQA dev", fontsize=SMALL, color=MUTED, va="top")
    fig.text(0.02, 0.02, "Distance moved along the full update; 100% is the fine-tuned model", fontsize=SMALL,
             color=MUTED)
    m3.save(fig, "recovery_by_factor")


def split_by_depth():
    rows = [("Base model", 0.84, 0, 0), ("Layers 19–27 only", 1.00, -2, 0),
            ("Layers 0–18 minus 19–27", 0.79, 94, 100)]
    heads = [("Probability on A–D", RED), ("Accuracy gain recovered", GRAY), ("Probe gain recovered", BLUE)]
    fig = plt.figure(figsize=(11.4, 3.3))
    for column, (head, color) in enumerate(heads):
        ax = fig.add_axes([0.245 + 0.255 * column, 0.10, 0.225, 0.72])
        for y, row in enumerate(rows):
            v = row[column + 1]
            width = v if column == 0 else max(v, 0) / 100
            ax.barh(y, 1.0, height=0.56, color="#F2F2F2")
            ax.barh(y, width, height=0.56, color=color)
            text = f"{v:.2f}" if column == 0 else f"{v}%".replace("-", m3.MINUS)
            inside = width > 0.5
            ax.text(width - 0.03 if inside else 0.03, y, text, fontsize=LABEL, fontweight="bold",
                    ha="right" if inside else "left", va="center",
                    color="white" if inside and color != GRAY else NAVY)
            if column == 0:
                ax.text(-0.07, y, row[0], fontsize=LABEL, fontweight="bold" if y else "normal", ha="right", va="center")
        ax.set_xlim(0, 1)
        ax.set_ylim(2.5, -0.5)
        ax.set_yticks([])
        m3.bar_axes(ax)
        ax.set_title(head, fontsize=LABEL, color=MUTED, loc="left", pad=8)
    fig.text(0.245, 0.02, "MedMCQA test; the update of the named layers is added to the base model", fontsize=SMALL,
             color=MUTED)
    m3.save(fig, "split_by_depth")


def main():
    format_practice()
    recovery_by_budget()
    recovery_by_share_kept()
    recovery_by_factor()
    split_by_depth()


if __name__ == "__main__":
    main()
