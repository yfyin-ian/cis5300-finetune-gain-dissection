"""Regenerate the Milestone 3 slide figures.

Run from the repo root:
    uv run --with matplotlib python deliverables/milestone-3/slides/make_figures.py

Each PNG is saved at its slide size (figsize x 300 dpi) so it can be placed
into Google Slides at 1:1 scale. All numbers are final project results.
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
DPI = 300

NAVY = "#011F5B"
RED = "#990000"
BLUE = "#045EA7"
GRAY = "#BFBFBF"
MUTED = "#595959"
TINT = "#EEF1F6"
MINUS = "−"
EN = "–"

FONTS = ["Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update(
    {
        "font.family": FONTS,
        "mathtext.fontset": "dejavusans",
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.edgecolor": GRAY,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "axes.unicode_minus": True,
    }
)

LABEL = 14
SMALL = 12


def font_in_use():
    return font_manager.FontProperties(family=FONTS).get_name()


def signed(x, digits=1):
    s = f"{abs(x):.{digits}f}"
    return (MINUS if x < 0 else "+") + s


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=DPI)
    plt.close(fig)


def inch_canvas(w, h):
    """A figure whose single axes uses inch coordinates, for schematics."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def bar_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False, bottom=False, labelbottom=False)


def grid(ax, x0, y0, rows, cols, cell, colors, gap_frac=0.12):
    """Draw a rows x cols grid of square cells; (x0, y0) is the bottom-left."""
    gap = cell * gap_frac
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(
                Rectangle(
                    (x0 + c * cell + gap / 2, y0 + (rows - 1 - r) * cell + gap / 2),
                    cell - gap,
                    cell - gap,
                    facecolor=colors[r][c],
                    edgecolor="none",
                )
            )


# 1 ---------------------------------------------------------------------------
def question_gain():
    fig = plt.figure(figsize=(5.6, 2.6))
    ax = fig.add_axes([0.26, 0.22, 0.70, 0.7])
    h = 0.5
    base, ft = 46.1, 66.0
    mid = (base + ft) / 2
    ax.barh(1, base, height=h, color=GRAY)
    ax.barh(0, base, height=h, color=GRAY)
    ax.barh(0, mid - base, left=base, height=h, color=RED)
    ax.barh(0, ft - mid, left=mid, height=h, color=BLUE)
    for x in ((base + mid) / 2, (mid + ft) / 2):
        ax.text(x, 0, "?", color="white", fontsize=LABEL, fontweight="bold",
                ha="center", va="center")
    ax.text(base + 1.2, 1, "46.1%", fontsize=LABEL, fontweight="bold", va="center")
    ax.text(ft + 1.2, 0, "66.0%", fontsize=LABEL, fontweight="bold", va="center")
    # bracket over the gain segment
    yb = 0.38
    ax.plot([base, base, ft, ft], [yb - 0.06, yb, yb, yb - 0.06], color=NAVY, lw=1.2)
    ax.text(mid, yb + 0.05, "+19.9 points", fontsize=LABEL, fontweight="bold",
            ha="center", va="bottom")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.4, 1.4)
    ax.set_yticks([1, 0], ["Base model", "Fine-tuned"], fontsize=LABEL)
    bar_axes(ax)
    ax.axvline(0, color=GRAY, lw=0.8)
    fig.text(0.26, 0.05, "MedMCQA test accuracy, Qwen3-1.7B", fontsize=SMALL,
             color=MUTED, ha="left", va="bottom")
    save(fig, "question_gain")


# 2 ---------------------------------------------------------------------------
def benchmark_vs_weights():
    W, H = 6.2, 2.9
    fig, ax = inch_canvas(W, H)
    # left panel
    bx, by, bw, bh = 0.12, 0.3, 1.95, 2.3
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor=TINT, edgecolor="none"))
    cx = bx + bw / 2
    ax.text(cx, by + bh - 0.22, "Benchmark", fontsize=SMALL, color=MUTED, ha="center", va="top")
    ax.text(cx, by + bh / 2, "66.0%", fontsize=36, fontweight="bold", ha="center", va="center")
    ax.text(cx, by + 0.22, "one number", fontsize=SMALL, color=MUTED, ha="center", va="bottom")
    # right panel
    rows, cols = 8, 18
    gx0 = 2.35
    cell = (W - 0.1 - gx0) / cols
    gy0 = 0.55
    rng = np.random.default_rng(7)
    light = rng.uniform(0.86, 0.95, size=(rows, cols))
    colors = [[(v, v, v + 0.01 if v < 0.99 else v) for v in row] for row in light]
    picks = rng.choice(rows * cols, size=14, replace=False)
    for i, p in enumerate(picks):
        colors[p // cols][p % cols] = RED if i < 7 else BLUE
    grid(ax, gx0, gy0, rows, cols, cell, colors)
    gtop = gy0 + rows * cell
    ax.text(gx0 + cols * cell / 2, gtop + 0.08, "Weight update", fontsize=SMALL,
            color=MUTED, ha="center", va="bottom")
    # legend
    ly = 0.25
    lx = gx0 + cols * cell / 2 - 1.45
    sq = 0.16
    for color, text in ((RED, "format?"), (BLUE, "knowledge?")):
        ax.add_patch(Rectangle((lx, ly - sq / 2), sq, sq, facecolor=color, edgecolor="none"))
        t = ax.text(lx + sq + 0.08, ly, text, fontsize=SMALL, ha="left", va="center")
        lx += 1.45
    save(fig, "benchmark_vs_weights")


# 3 ---------------------------------------------------------------------------
def grafting():
    W, H = 11.4, 2.5
    fig, ax = inch_canvas(W, H)
    rows, cols = 6, 12
    cell = 0.2
    gw, gh = cols * cell, rows * cell
    op_w = 0.9
    total = 3 * gw + 2 * op_w
    x0 = (W - total) / 2
    gy0 = 0.42
    rng = np.random.default_rng(3)
    picks = rng.choice(rows * cols, size=8, replace=False)
    hot = {(p // cols, p % cols) for p in picks}

    def colors(bg):
        return [[NAVY if (r, c) in hot else bg for c in range(cols)] for r in range(rows)]

    specs = [
        ([[GRAY] * cols for _ in range(rows)], "Base model", r"$\theta_{\mathrm{pre}}$"),
        (colors(TINT), "Masked update",
         r"$m \odot (\theta_{\mathrm{ft}} - \theta_{\mathrm{pre}})$"),
        (colors(GRAY), "Grafted model", r"$\theta_{\mathrm{graft}}$"),
    ]
    xs = [x0 + i * (gw + op_w) for i in range(3)]
    for x, (cols_, name, formula) in zip(xs, specs):
        grid(ax, x, gy0, rows, cols, cell, cols_)
        cx = x + gw / 2
        ax.text(cx, gy0 + gh + 0.42, name, fontsize=LABEL, fontweight="bold",
                ha="center", va="bottom")
        ax.text(cx, gy0 + gh + 0.1, formula, fontsize=16, ha="center", va="bottom")
    for i, op in enumerate(("+", "=")):
        ax.text(xs[i] + gw + op_w / 2, gy0 + gh / 2, op, fontsize=32,
                ha="center", va="center")
    ax.text(xs[1] + gw / 2, gy0 - 0.12,
            "the mask m keeps a few entries of the update; nothing is retrained",
            fontsize=SMALL, color=MUTED, ha="center", va="top")
    save(fig, "grafting")


# 4 ---------------------------------------------------------------------------
def gain_recovery():
    W, H = 7.6, 2.3
    fig, ax = inch_canvas(W, H)
    lo, hi, graft = 46.1, 66.0, 64.2
    x_lo, x_hi = 0.85, 6.75
    y = 1.02

    def X(v):
        return x_lo + (v - lo) / (hi - lo) * (x_hi - x_lo)

    lw = 10
    ax.plot([X(lo), X(hi)], [y, y], color=GRAY, lw=lw, solid_capstyle="round")
    ax.plot([X(lo), X(graft)], [y, y], color=NAVY, lw=lw, solid_capstyle="round")
    ax.plot([X(graft)], [y], marker="o", ms=17, mfc="white", mec=NAVY, mew=3)
    ax.text(X(lo), y - 0.2, "Base model\n46.1%", fontsize=LABEL, ha="center", va="top",
            linespacing=1.25)
    ax.text(X(hi), y - 0.2, "Fine-tuned\n66.0%", fontsize=LABEL, ha="center", va="top",
            linespacing=1.25)
    ax.text(X(graft), y + 0.2, "10% graft\n64.2%", fontsize=LABEL, ha="center",
            va="bottom", linespacing=1.25)
    ax.text((X(lo) + X(graft)) / 2, y + 0.82,
            f"recovery = (64.2 {MINUS} 46.1) / (66.0 {MINUS} 46.1) = 91%",
            fontsize=LABEL, fontweight="bold", ha="center", va="bottom")
    ax.text(0.12, 0.1, "MedMCQA test, multiple choice", fontsize=SMALL, color=MUTED,
            ha="left", va="bottom")
    save(fig, "gain_recovery")


# 5 ---------------------------------------------------------------------------
def gain_by_cell():
    groups = [
        ("Multiple choice", [
            ("MedMCQA", 19.9, 19.0, 20.7, GRAY),
            ("MedQA", 8.6, 5.5, 11.6, GRAY),
            ("Non-medical MMLU", 6.7, 5.9, 7.6, RED),
        ]),
        ("Cloze", [
            ("MedMCQA", 0.3, -0.4, 0.9, BLUE),
            ("MedQA", -1.0, -3.3, 1.3, BLUE),
            ("Non-medical MMLU", 2.0, 1.4, 2.6, GRAY),
        ]),
    ]
    fig = plt.figure(figsize=(8.2, 4.5))
    left = 0.25
    ax = fig.add_axes([left, 0.13, 0.98 - left, 0.85])
    y = 0.0
    heads, rows = [], []
    for g, items in groups:
        heads.append((g, y))
        y += 1.0
        for it in items:
            rows.append((y, *it))
            y += 1.0
        y += 0.45
    ymax = y - 0.45
    for yy, name, v, lo, hi, color in rows:
        ax.barh(yy, v, height=0.62, color=color)
        ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=NAVY,
                    elinewidth=1.1, capsize=4, capthick=1.1)
        t = ax.text(max(hi, v) + 0.6, yy, signed(v), fontsize=LABEL, fontweight="bold",
                    va="center", ha="left")
        ax.annotate(f"[{signed(lo)}, {signed(hi)}]", xy=(1, 0.5), xycoords=t,
                    xytext=(5, 0), textcoords="offset points", fontsize=SMALL,
                    color=MUTED, va="center", ha="left")
        ax.text(-0.02, yy, name, transform=ax.get_yaxis_transform(), fontsize=LABEL,
                ha="right", va="center")
    for g, yy in heads:
        ax.text(0.02, yy, g,
                transform=blended_transform_factory(fig.transFigure, ax.transData),
                fontsize=LABEL, fontweight="bold", ha="left", va="center")
    ax.axvline(0, color=GRAY, lw=1.0, zorder=0)
    ax.set_xlim(-4, 33)
    ax.set_ylim(ymax - 0.4, -0.5)
    ax.set_yticks([])
    bar_axes(ax)
    fig.text(left, 0.03, "Accuracy gain from fine-tuning on test, points (paired 95% CI)",
             fontsize=SMALL, color=MUTED, ha="left", va="bottom")
    save(fig, "gain_by_cell")


# 6 ---------------------------------------------------------------------------
def recovery_by_budget():
    cats = ["0.001%", "0.01%", "0.1%", "1%", "10%"]
    vals = [0, 0, 6, 31, 91]
    fig = plt.figure(figsize=(6.8, 4.5))
    ax = fig.add_axes([0.04, 0.17, 0.92, 0.72])
    x = np.arange(len(cats))
    colors = [GRAY] * 4 + [NAVY]
    ax.bar(x, vals, width=0.62, color=colors)
    ax.axhline(95, color=MUTED, lw=1.0, ls=(0, (5, 4)), zorder=0)
    for xi, v in zip(x, vals):
        if v > 80:  # label inside the bar, clear of the dashed reference line
            ax.text(xi, v - 3, f"{v}%", fontsize=LABEL, fontweight="bold", ha="center",
                    va="top", color="white")
        else:
            ax.text(xi, v + 2, f"{v}%", fontsize=LABEL, fontweight="bold", ha="center",
                    va="bottom")
    ax.plot([1], [95], marker="o", ms=9, mfc="white", mec=NAVY, mew=1.8, zorder=3)
    ax.annotate("Panigrahi et al. (2023): over 95% at 0.01%,\non RoBERTa-base",
                xy=(1, 95), xytext=(10, 6), textcoords="offset points",
                fontsize=SMALL, color=MUTED, ha="left", va="bottom")
    ax.set_ylim(0, 108)
    ax.set_xlim(-0.55, len(cats) - 0.45)
    ax.set_xticks(x, cats, fontsize=LABEL)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(left=False, labelleft=False, bottom=False)
    ax.set_xlabel("Share of parameters grafted, largest updates first", fontsize=LABEL,
                  labelpad=8)
    fig.text(0.04, 0.97, "MC gain recovered, MedMCQA dev", fontsize=SMALL, color=MUTED,
             ha="left", va="top")
    save(fig, "recovery_by_budget")


# 7 ---------------------------------------------------------------------------
def letter_probability():
    fig = plt.figure(figsize=(6.6, 2.9))
    ax = fig.add_axes([0.2, 0.2, 0.76, 0.62])
    h = 0.5
    data = [(1, "Base model", 0.84), (0, "0.1% graft", 0.99)]
    for y, _, p in data:
        ax.barh(y, p, height=h, color=NAVY)
        ax.barh(y, 1 - p, left=p, height=h, color=GRAY)
        ax.text(p / 2, y, f"{p:.2f}", color="white", fontsize=LABEL, fontweight="bold",
                ha="center", va="center")
    ax.text(0.84 + 0.08, 1, "0.16", fontsize=LABEL, ha="center", va="center")
    ax.text(0.42, 1 + h / 2 + 0.06, f"letters A{EN}D", fontsize=SMALL, ha="center",
            va="bottom")
    ax.text(1.0, 1 + h / 2 + 0.06, "other tokens", fontsize=SMALL, color=MUTED,
            ha="right", va="bottom")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.4, 1.5)
    ax.set_yticks([d[0] for d in data], [d[1] for d in data], fontsize=LABEL)
    bar_axes(ax)
    fig.text(0.2, 0.05, "Next-token probability at the answer position, MedMCQA dev",
             fontsize=SMALL, color=MUTED, ha="left", va="bottom")
    save(fig, "letter_probability")


# 8 ---------------------------------------------------------------------------
def panigrahi_setting():
    rows = [
        ("Fine-tuned model (SGD)", 62.9, GRAY),
        ("Magnitude graft, 10% of block weights", 53.5, GRAY),
        ("Learned mask, letters-only loss, 0.01%", 49.1, NAVY),
        ("Base model", 46.7, GRAY),
        ("Magnitude graft, 0.01%", 45.4, NAVY),
        ("Learned mask, our loss, 0.0033%", 39.5, NAVY),
    ]
    fig = plt.figure(figsize=(11.4, 3.6))
    left = 0.37
    ax = fig.add_axes([left, 0.14, 0.97 - left, 0.74])
    ys = np.arange(len(rows))
    for y, (name, v, color) in zip(ys, rows):
        ax.barh(y, v, height=0.62, color=color)
        if v < 46.7:  # label inside the bar, clear of the base-model line
            ax.text(v - 0.8, y, f"{v:.1f}%", fontsize=LABEL, fontweight="bold", va="center",
                    ha="right", color="white", zorder=3)
        else:
            ax.text(v + 1.0, y, f"{v:.1f}%", fontsize=LABEL, fontweight="bold", va="center",
                    zorder=3)
    ax.axvline(46.7, color=MUTED, lw=1.0, ls=(0, (5, 4)), ymin=0, ymax=1, zorder=2)
    ax.text(46.7, -0.62, "base model", fontsize=SMALL, color=MUTED, ha="center",
            va="bottom")
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlim(0, 72)
    ax.set_ylim(len(rows) - 0.5, -0.55)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=LABEL)
    bar_axes(ax)
    fig.text(left, 0.03, "MC accuracy on MedMCQA dev, %", fontsize=SMALL, color=MUTED,
             ha="left", va="bottom")
    save(fig, "panigrahi_setting")


def main():
    question_gain()
    benchmark_vs_weights()
    grafting()
    gain_recovery()
    gain_by_cell()
    recovery_by_budget()
    letter_probability()
    panigrahi_setting()
    print(f"font: {font_in_use()}")
    for p in sorted(OUT.glob("*.png")):
        print(p.name)


if __name__ == "__main__":
    main()
