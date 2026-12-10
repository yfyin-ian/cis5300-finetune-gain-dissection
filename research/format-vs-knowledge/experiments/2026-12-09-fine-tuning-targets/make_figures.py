"""Collect the fine-tuning-targets results and draw the trajectory figure.

Four fine-tunes of Qwen3-1.7B on medmcqa_train with the same data, model and
optimizer and a different training target each:

    nov18               letter + <|im_end|> (the Nov 18 run; its snapshots come
                        from the identical Dec 9 rerun, scored in the
                        knowledge-probe experiment)
    letters-only        the letter alone, loss over A-D
    answer-text         the gold option's text after the cloze prompt
    letter-explanation  the letter, then MedMCQA's explanation

Writes, under runs/2026-12-09-fine-tuning-targets/:
    trajectory.json  per run and step (0 = base, 2103 = final): MC on medmcqa_dev
                     and mmlu_nonmed_dev with the mass on A-D, cloze and the
                     probe on medmcqa_dev
    finals.json      every final model on every split and measure (MC, cloze,
                     probe; on MedMCQA also the options-only cloze from
                     options_only_cloze.sh and the options-only probe), with paired
                     differences against the base model and the Nov 18 model
                     (code/score.py: score, the same as score.py --base)
    tables.md        the final-model and along-the-run tables of the README
and trajectory.png next to this script: MC, cloze and probe on medmcqa_dev and
the mass on A-D against the optimizer step, one line per run.

Run from the repo root:
    uv run --no-sync --with matplotlib python \\
        research/format-vs-knowledge/experiments/2026-12-09-fine-tuning-targets/make_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "code"))
import score  # noqa: E402

OUT = ROOT / "runs/2026-12-09-fine-tuning-targets"
PROBE = ROOT / "runs/2026-12-09-knowledge-probe"
BASE_MC = ROOT / "runs/2026-11-18-base-model"
NOV18_MC = ROOT / "runs/2026-11-18-finetuned"
SPLITS = ROOT / "data/splits"
STEPS = [0, 10, 20, 40, 80, 160, 320, 640, 1000, 1500, 2103]
RUNS = ["nov18", "letters-only", "answer-text", "letter-explanation"]
MODELS = ["base"] + RUNS
LABELS = {"base": "Base", "nov18": "Nov 18 (letter + <|im_end|>)", "letters-only": "Letters only",
          "answer-text": "Answer text", "letter-explanation": "Letter + explanation"}
COLOURS = {"nov18": "#257de0", "letters-only": "#f47230", "answer-text": "#2a9d55",
           "letter-explanation": "#8a5cd8"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

DEV = ["medmcqa_dev", "medqa_dev", "mmlu_nonmed_dev"]
TEST = ["medmcqa_test", "medqa_test", "mmlu_nonmed_test"]
SPLIT_NAMES = {"medmcqa_dev": "MedMCQA dev", "medqa_dev": "MedQA dev", "mmlu_nonmed_dev": "MMLU non-medical dev",
               "medmcqa_test": "MedMCQA test", "medqa_test": "MedQA test",
               "mmlu_nonmed_test": "MMLU non-medical test"}


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------------------
# Where each model's predictions are
# ---------------------------------------------------------------------------


def mc_dir(model: str, step: int | None = None) -> Path:
    """Directory of MC and cloze predictions; step None means the final model."""
    if model == "base" or step == 0:
        return BASE_MC
    if model == "nov18":
        return NOV18_MC if step in (None, 2103) else PROBE / f"step-{step:04d}"
    return OUT / model / ("final" if step in (None, 2103) else f"step-{step:04d}")


def probe_dir(model: str, step: int | None = None) -> Path:
    if model == "base" or step == 0:
        return PROBE / "base"
    if model == "nov18":
        return PROBE / ("finetuned" if step in (None, 2103) else f"step-{step:04d}")
    return OUT / model / ("final" if step in (None, 2103) else f"step-{step:04d}")


def prediction(model: str, split: str, measure: str) -> Path:
    """The final model's prediction file for one split and measure."""
    dev = split.replace("_test", "_dev")
    files = {
        "mc": (mc_dir, f"{split}.mc.jsonl"),
        "cloze": (mc_dir, f"{split}.cloze.jsonl"),
        "probe": (probe_dir, f"{split}.probe-plain.jsonl" if split.endswith("_dev")
                  else f"{split}.probe-plain.from-{dev}.jsonl"),
        "options-only": (probe_dir, f"{split}.probe-plain-no-question.jsonl" if split.endswith("_dev")
                         else f"{split}.probe-plain-no-question.from-{dev}.jsonl"),
    }
    if measure == "cloze-options-only":  # options_only_cloze.sh, every model under OUT
        return OUT / model / "final" / f"{split}.cloze-no-question.jsonl"
    where, name = files[measure]
    return where(model) / name


def measures(split: str) -> list[str]:
    extra = ["cloze-options-only", "options-only"] if split.startswith("medmcqa") else []
    return ["mc", "cloze", "probe"] + extra


# ---------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------


def summary(meta: dict | None, mass: bool = False) -> dict | None:
    if meta is None:
        return None
    row = {"accuracy": meta["accuracy"], "ci95": meta["ci95"]}
    if mass:
        row["letter_mass_mean"] = meta["letter_mass_mean"]
    if "chosen" in meta:
        row["layers"] = [c["layer"] for c in meta["chosen"]]
    return row


def collect_trajectory() -> dict:
    runs = {}
    for run in RUNS:
        rows = []
        for step in STEPS:
            d = mc_dir(run, step)
            rows.append({
                "step": step,
                "mc_medmcqa_dev": summary(read(d / "medmcqa_dev.mc.meta.json"), mass=True),
                "mc_mmlu_nonmed_dev": summary(read(d / "mmlu_nonmed_dev.mc.meta.json"), mass=True),
                "cloze_medmcqa_dev": summary(read(d / "medmcqa_dev.cloze.meta.json")),
                "probe_medmcqa_dev": summary(read(probe_dir(run, step) / "medmcqa_dev.probe-plain.meta.json")),
            })
        runs[run] = rows
    return runs


def compare(split: str, pred: Path, base: Path) -> dict | None:
    if not (pred.exists() and base.exists()):
        return None
    result = score.score(str(SPLITS / f"{split}.jsonl"), str(pred), str(base))
    return result["diff_vs_base"]


def collect_finals() -> dict:
    finals = {}
    for split in DEV + TEST:
        finals[split] = {}
        for measure in measures(split):
            cell = {}
            for model in MODELS:
                path = prediction(model, split, measure)
                if not path.exists():
                    cell[model] = None
                    continue
                result = score.score(str(SPLITS / f"{split}.jsonl"), str(path))
                entry = {"accuracy": result["accuracy"], "ci95": result["ci95"], "pred": str(path.relative_to(ROOT))}
                if model != "base":
                    entry["vs_base"] = compare(split, path, prediction("base", split, measure))
                if model not in ("base", "nov18"):
                    entry["vs_nov18"] = compare(split, path, prediction("nov18", split, measure))
                cell[model] = entry
            finals[split][measure] = cell
    return finals


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def pct(value: float) -> str:
    return f"{100 * value:.2f}".replace("-", "−")


def acc_ci(entry: dict | None) -> str:
    if entry is None:
        return "–"
    low, high = entry["ci95"]
    return f"{pct(entry['accuracy'])} [{pct(low)}, {pct(high)}]"


def diff_ci(diff: dict | None) -> str:
    if diff is None:
        return "–"
    low, high = diff["ci95"]
    return f"{pct(diff['value'])} [{pct(low)}, {pct(high)}]"


MEASURE_NAMES = {"mc": "Multiple choice", "cloze": "Cloze", "probe": "Probe",
                 "cloze-options-only": "Cloze, options only", "options-only": "Probe, options only"}


def finals_table(finals: dict, splits: list[str]) -> str:
    lines = ["| Split | Measure | Model | Accuracy | − base | − Nov 18 |", "| --- | --- | --- | --- | --- | --- |"]
    for split in splits:
        for measure in measures(split):
            for model in MODELS:
                entry = finals[split][measure][model]
                lines.append(" | ".join([
                    "", SPLIT_NAMES[split], MEASURE_NAMES[measure], LABELS[model], acc_ci(entry),
                    diff_ci(entry and entry.get("vs_base")), diff_ci(entry and entry.get("vs_nov18")), ""]).strip())
    return "\n".join(lines)


def compact_table(finals: dict, splits: list[str]) -> str:
    """Accuracy and gain over base per model, one column pair per measure."""
    lines = []
    for split in splits:
        cols = measures(split)
        lines.append(f"**{SPLIT_NAMES[split]}**\n")
        lines.append("| Model | " + " | ".join(f"{MEASURE_NAMES[m]} | − base" for m in cols) + " |")
        lines.append("| --- |" + " --- | --- |" * len(cols))
        for model in MODELS:
            cells = []
            for m in cols:
                entry = finals[split][m][model]
                cells += [acc_ci(entry), diff_ci(entry and entry.get("vs_base")) if model != "base" else ""]
            lines.append(f"| {LABELS[model]} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def trajectory_table(rows: list[dict]) -> str:
    lines = ["| Step | MC, MedMCQA dev | MC, MMLU non-medical dev | Mass on A-D | Cloze, MedMCQA dev | Probe, MedMCQA dev | Layers chosen |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        mass = r["mc_medmcqa_dev"]["letter_mass_mean"] if r["mc_medmcqa_dev"] else None
        probe = r["probe_medmcqa_dev"]
        lines.append(" | ".join([
            "", f"{r['step']:,}", acc_ci(r["mc_medmcqa_dev"]), acc_ci(r["mc_mmlu_nonmed_dev"]),
            "–" if mass is None else f"{mass:.3f}", acc_ci(r["cloze_medmcqa_dev"]), acc_ci(probe),
            ", ".join(str(x) for x in probe["layers"]) if probe and "layers" in probe else "–", ""]).strip())
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def trajectory_figure(runs: dict) -> None:
    panels = [("mc_medmcqa_dev", "Multiple choice (%)"), ("cloze_medmcqa_dev", "Cloze (%)"),
              ("probe_medmcqa_dev", "Probe (%)"), ("mass", "Mass on A–D")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 10), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 3, 1.4], "hspace": 0.12})
    for ax, (key, ylabel) in zip(axes, panels):
        for run in RUNS:
            points = []
            for r in runs[run]:
                value = r["mc_medmcqa_dev"] if key == "mass" else r[key]
                if value is None:
                    continue
                if key == "mass":
                    points.append((r["step"], value["letter_mass_mean"], None, None))
                else:
                    points.append((r["step"], 100 * value["accuracy"], 100 * value["ci95"][0], 100 * value["ci95"][1]))
            if not points:
                continue
            steps, ys = [p[0] for p in points], [p[1] for p in points]
            if key != "mass":
                ax.fill_between(steps, [p[2] for p in points], [p[3] for p in points],
                                color=COLOURS[run], alpha=0.15, linewidth=0)
            ax.plot(steps, ys, color=COLOURS[run], linewidth=2, marker="o", markersize=3.5,
                    label=LABELS[run], linestyle="--" if run == "nov18" and key == "cloze_medmcqa_dev" else "-")
        if key == "mass":
            ax.set_ylim(0, 1.05)
        else:
            ax.axhline(25, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_ylabel(ylabel)
        style(ax)
    axes[0].set_title("MedMCQA dev, along each fine-tune", loc="left", color=INK, fontsize=11)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    bottom = axes[-1]
    bottom.set_xscale("symlog", linthresh=10, linscale=0.5)
    bottom.set_xlim(0, 2500)
    ticks = [s for s in STEPS if s != 1500]
    bottom.set_xticks(ticks)
    bottom.set_xticklabels([str(s) for s in ticks])
    bottom.minorticks_off()
    bottom.set_xlabel("Optimizer step (symlog scale)")
    fig.savefig(HERE / "trajectory.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    runs = collect_trajectory()
    finals = collect_finals()
    (OUT / "trajectory.json").write_text(json.dumps(runs, indent=2) + "\n")
    (OUT / "finals.json").write_text(json.dumps(finals, indent=2) + "\n")
    parts = ["## Final models, dev\n", compact_table(finals, DEV), "## Final models, test\n", compact_table(finals, TEST),
             "## Final models, all comparisons\n", finals_table(finals, DEV + TEST), ""]
    for run in RUNS:
        parts += [f"## Along the run: {LABELS[run]}\n", trajectory_table(runs[run]), ""]
    (OUT / "tables.md").write_text("\n".join(parts))
    trajectory_figure(runs)
    print((OUT / "tables.md").read_text())


if __name__ == "__main__":
    main()
