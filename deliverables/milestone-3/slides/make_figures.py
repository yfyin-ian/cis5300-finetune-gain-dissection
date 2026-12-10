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


# 6 ---------------------------------------------------------------------------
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


# 7 ---------------------------------------------------------------------------
def probe_setup():
    W, H = 11.4, 4.2
    fig, ax = inch_canvas(W, H)
    cands = ["Wrist joint", "Radio-ulnar joints", "Elbow joint", "Midcarpal joint"]
    scores = [0.42, 1.0, 0.55, 0.30]
    correct = 1
    card_h, card_gap = 0.66, 0.12
    top = H - 0.55
    ys = [top - card_h / 2 - i * (card_h + card_gap) for i in range(4)]  # row centres
    y_lo, y_hi = ys[-1] - card_h / 2, ys[0] + card_h / 2
    y_mid = (y_lo + y_hi) / 2
    head_y = y_hi + 0.12

    def arrows(x0, x1):
        for y in ys:
            ax.annotate("", xy=(x1, y), xytext=(x0, y),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2,
                                        mutation_scale=12, shrinkA=0, shrinkB=0))

    def box(x, w, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y_lo), w, y_hi - y_lo,
                                    boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=color, edgecolor="none"))
        cx = x + w / 2
        if sub:
            ax.text(cx, y_mid + 0.06, title, fontsize=LABEL, fontweight="bold",
                    color="white", ha="center", va="bottom")
            ax.text(cx, y_mid - 0.06, sub, fontsize=SMALL, color="white",
                    ha="center", va="top")
        else:
            ax.text(cx, y_mid, title, fontsize=LABEL, fontweight="bold", color="white",
                    ha="center", va="center", linespacing=1.2)

    # cards
    cx0, cw = 0.12, 3.72
    for y, cand in zip(ys, cands):
        ax.add_patch(FancyBboxPatch((cx0, y - card_h / 2), cw, card_h,
                                    boxstyle="round,pad=0,rounding_size=0.1",
                                    facecolor=TINT, edgecolor="none"))
        ax.text(cx0 + 0.12, y + 0.05, "Question: Supination and Pronation occurs at-",
                fontsize=SMALL, color=MUTED, ha="left", va="bottom")
        ax.text(cx0 + 0.12, y - 0.05, f"Answer: {cand}", fontsize=13,
                fontweight="semibold", color=NAVY, ha="left", va="top")
    ax.text(cx0, head_y, "one candidate answer at a time", fontsize=SMALL, color=MUTED,
            ha="left", va="bottom")

    gap = 0.42
    # model
    mx, mw = cx0 + cw + gap, 1.3
    arrows(cx0 + cw + 0.05, mx - 0.05)
    box(mx, mw, "Qwen3-1.7B", "frozen", NAVY)
    # hidden states
    sx, cols, cell = mx + mw + gap, 8, 0.16
    arrows(mx + mw + 0.05, sx - 0.05)
    rng = np.random.default_rng(11)
    for y in ys:
        shades = rng.uniform(0.72, 0.93, size=cols)
        grid(ax, sx, y - cell / 2, 1, cols, cell, [[(v, v, v) for v in shades]])
    sw = cols * cell
    ax.text(sx + sw / 2, head_y, "hidden state at the last token", fontsize=SMALL,
            color=MUTED, ha="center", va="bottom")
    # probe
    px, pw = sx + sw + gap, 1.15
    arrows(sx + sw + 0.05, px - 0.05)
    box(px, pw, "linear\nprobe", None, BLUE)
    # scores
    bx = px + pw + gap
    arrows(px + pw + 0.05, bx - 0.05)
    bmax = W - 0.6 - bx
    bh = 0.3
    for i, (y, s) in enumerate(zip(ys, scores)):
        color = BLUE if i == correct else GRAY
        ax.add_patch(Rectangle((bx, y - bh / 2), s * bmax, bh, facecolor=color,
                               edgecolor="none"))
        if i == correct:
            x0c, yc = bx + s * bmax + 0.1, y
            ax.plot([x0c, x0c + 0.08, x0c + 0.24], [yc, yc - 0.1, yc + 0.13],
                    color=BLUE, lw=2.4, solid_capstyle="round", solid_joinstyle="round")
    ax.text(bx + bmax / 2, head_y, "picks one of the four", fontsize=SMALL, color=MUTED,
            ha="center", va="bottom")
    ax.text(W / 2, 0.14, "no option list, no letters; each model gets its own probe",
            fontsize=SMALL, color=MUTED, ha="center", va="bottom")
    save(fig, "probe_setup")


# 8 ---------------------------------------------------------------------------
def gain_by_measure():
    groups = [
        ("MedMCQA", [(19.87, 19.00, 20.75), (13.61, 12.78, 14.47)]),
        ("MedQA", [(8.56, 5.50, 11.63), (4.71, 1.81, 7.78)]),
        ("Non-medical MMLU", [(6.748, 5.86, 7.61), (3.81, 3.03, 4.60)]),
    ]
    kinds = [("Multiple choice", GRAY), ("Probe", BLUE)]
    fig = plt.figure(figsize=(8.2, 4.5))
    left = 0.25
    ax = fig.add_axes([left, 0.13, 0.98 - left, 0.85])
    y = 0.0
    heads, rows = [], []
    for g, items in groups:
        heads.append((g, y))
        y += 1.0
        for (name, color), it in zip(kinds, items):
            rows.append((y, name, color, *it))
            y += 1.0
        y += 0.45
    ymax = y - 0.45
    for yy, name, color, v, lo, hi in rows:
        ax.barh(yy, v, height=0.62, color=color)
        ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=NAVY,
                    elinewidth=1.1, capsize=4, capthick=1.1)
        t = ax.text(hi + 0.6, yy, signed(v), fontsize=LABEL, fontweight="bold",
                    va="center", ha="left")
        ax.annotate(f"[{signed(lo)}, {signed(hi)}]", xy=(1, 0.5), xycoords=t,
                    xytext=(5, 0), textcoords="offset points", fontsize=SMALL,
                    color=MUTED, va="center", ha="left")
        ax.text(-0.02, yy, name, transform=ax.get_yaxis_transform(), fontsize=LABEL,
                color=BLUE if color == BLUE else NAVY, ha="right", va="center")
    for g, yy in heads:
        ax.text(0.02, yy, g,
                transform=blended_transform_factory(fig.transFigure, ax.transData),
                fontsize=LABEL, fontweight="bold", ha="left", va="center")
    ax.axvline(0, color=GRAY, lw=1.0, zorder=0)
    ax.set_xlim(0, 33)
    ax.set_ylim(ymax - 0.4, -0.5)
    ax.set_yticks([])
    bar_axes(ax)
    fig.text(left, 0.03, "Accuracy gain from fine-tuning on test, points (paired 95% CI)",
             fontsize=SMALL, color=MUTED, ha="left", va="bottom")
    save(fig, "gain_by_measure")


# 9 ---------------------------------------------------------------------------
def gap_by_question_type():
    rows = [
        ("Self-contained stem", "9,576 items", 14.3, 18.8, 4.4),
        ("Stem points at the list", "“which of the following”, 2,530 items",
         13.4, 18.6, 5.2),
        ("Negated stem", "“except”, “not”, “false”, 3,403 items",
         12.5, 22.0, 9.5),
        ("An option refers to the others", "“all of the above”, 1,438 items",
         5.7, 18.4, 12.7),
    ]
    fig = plt.figure(figsize=(8.2, 4.5))
    left = 0.39
    ax = fig.add_axes([left, 0.17, 0.97 - left, 0.71])
    for y, (name, sub, probe, mc, gap) in enumerate(rows):
        ax.plot([probe, mc], [y, y], color=NAVY, lw=4, solid_capstyle="butt", zorder=1)
        ax.plot([probe], [y], marker="o", ms=12, mfc=BLUE, mec=BLUE, zorder=3)
        ax.plot([mc], [y], marker="o", ms=12, mfc=GRAY, mec=NAVY, mew=1.5, zorder=3)
        ax.text(probe - 0.6, y, signed(probe), fontsize=SMALL, color=BLUE,
                ha="right", va="center")
        ax.text(mc + 0.6, y, signed(mc), fontsize=SMALL, color=NAVY,
                ha="left", va="center")
        ax.text((probe + mc) / 2, y - 0.2, f"gap {gap:.1f}", fontsize=LABEL,
                fontweight="bold", ha="center", va="bottom")
        ax.annotate(name, xy=(-0.02, y), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, 1), textcoords="offset points", fontsize=LABEL,
                    ha="right", va="bottom")
        ax.annotate(sub, xy=(-0.02, y), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, -1), textcoords="offset points", fontsize=SMALL,
                    color=MUTED, ha="right", va="top")
    probe0, mc0 = rows[0][2], rows[0][3]
    ax.text(probe0, -0.68, "Probe", fontsize=SMALL, fontweight="bold", color=BLUE,
            ha="right", va="bottom")
    ax.text(mc0, -0.68, "Multiple choice", fontsize=SMALL, fontweight="bold", color=MUTED,
            ha="left", va="bottom")
    ax.set_xlim(0, 26)
    ax.set_ylim(len(rows) - 0.5, -0.8)
    ax.set_yticks([])
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.tick_params(axis="x", labelsize=SMALL, colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    fig.text(left, 0.03, "Gain from fine-tuning on MedMCQA dev, points", fontsize=SMALL,
             color=MUTED, ha="left", va="bottom")
    save(fig, "gap_by_question_type")


# 10 --------------------------------------------------------------------------
def probe_along_finetune():
    steps = [0, 10, 20, 40, 80, 160, 320, 640, 1000, 1500, 2103]
    mc = [46.72, 47.06, 43.87, 48.74, 51.47, 53.20, 55.39, 57.86, 61.55, 64.66, 66.08]
    probe = [41.97, 42.03, 42.20, 42.85, 44.30, 45.26, 47.87, 49.48, 53.01, 54.54, 55.07]
    mass = [0.837, 0.993, 0.999, 1.000, 0.998, 0.999, 0.999, 1.000, 1.000, 1.000, 1.000]
    ticks = [0, 10, 20, 40, 80, 160, 320, 640, 2103]
    fig = plt.figure(figsize=(8.2, 4.5))
    l, w = 0.08, 0.63
    ax1 = fig.add_axes([l, 0.40, w, 0.51])
    ax2 = fig.add_axes([l, 0.15, w, 0.20], sharex=ax1)
    for ax in (ax1, ax2):
        ax.set_xscale("symlog", linthresh=10)
        ax.axvspan(0, 20, color="#F2F2F2", lw=0, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(GRAY)
        ax.spines["bottom"].set_color(GRAY)
        ax.tick_params(labelsize=SMALL, colors=NAVY, length=3, color=GRAY)
        ax.minorticks_off()
    kw = dict(lw=2, marker="o", ms=5, zorder=3)
    ax1.plot(steps, mc, color=NAVY, **kw)
    ax1.plot(steps, probe, color=BLUE, **kw)
    ax1.text(steps[-1] * 1.12, mc[-1], f"Multiple choice {mc[-1]:.1f}%", fontsize=LABEL,
             fontweight="bold", color=NAVY, ha="left", va="center")
    ax1.text(steps[-1] * 1.12, probe[-1], f"Probe {probe[-1]:.1f}%", fontsize=LABEL,
             fontweight="bold", color=BLUE, ha="left", va="center")
    ax1.text(6.5, 69.5, "first 20 steps", fontsize=SMALL, color=MUTED, ha="center",
             va="top")
    ax1.set_ylim(38, 70)
    ax1.set_yticks([40, 50, 60])
    ax1.yaxis.grid(True, color="#E6E6E6", lw=0.8, zorder=0)
    ax1.set_axisbelow(True)
    ax1.tick_params(labelbottom=False)
    ax2.plot(steps, mass, color=RED, **kw)
    ax2.text(40, 0.86, f"Probability on the letters A{EN}D", fontsize=SMALL,
             color=RED, ha="left", va="center")
    ax2.set_ylim(0.8, 1.02)
    ax2.set_yticks([0.8, 0.9, 1.0], ["0.8", "0.9", "1.0"])
    ax2.set_xlim(-0.8, steps[-1] * 1.08)
    ax2.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax2.set_xlabel("Fine-tuning step", fontsize=LABEL, labelpad=6)
    fig.text(l, 0.97, "MedMCQA dev accuracy, %", fontsize=SMALL, color=MUTED,
             ha="left", va="top")
    save(fig, "probe_along_finetune")


def main():
    question_gain()
    benchmark_vs_weights()
    grafting()
    gain_recovery()
    recovery_by_budget()
    letter_probability()
    probe_setup()
    gain_by_measure()
    gap_by_question_type()
    probe_along_finetune()
    print(f"font: {font_in_use()}")
    for p in sorted(OUT.glob("*.png")):
        print(p.name)


if __name__ == "__main__":
    main()
