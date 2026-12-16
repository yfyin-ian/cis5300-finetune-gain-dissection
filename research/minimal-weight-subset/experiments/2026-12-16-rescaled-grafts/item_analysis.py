"""Item-level comparison and error analysis of the 1% grafts on medmcqa_dev (multiple choice), CPU only.

    python research/minimal-weight-subset/experiments/2026-12-16-rescaled-grafts/item_analysis.py

Reads saved predictions; writes runs/2026-12-16-rescaled-grafts/item_analysis.json and prints it as tables.
"""

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "runs/2026-12-16-rescaled-grafts"
SPLIT = ROOT / "data/splits/medmcqa_dev.jsonl"
SYSTEMS = {
    "base": "runs/2026-11-18-base-model/medmcqa_dev.mc.jsonl",
    "fine-tuned": "runs/2026-11-18-finetuned/medmcqa_dev.mc.jsonl",
    "magnitude 1%": "runs/2026-11-18-graft-magnitude/medmcqa_dev.mc.graft-1e-2.jsonl",
    "magnitude 1% x8": "runs/2026-12-16-rescaled-grafts/dev/checkpoint-magnitude-1e-2-x8/medmcqa_dev.mc.jsonl",
    "random 1% x100": "runs/2026-12-13-graft-parts/random-1e-2-rescaled/medmcqa_dev.mc.jsonl",
    "random 1% x100, seed 5301": "runs/2026-12-16-rescaled-grafts/dev-seed-5301/random-1e-2-rescaled/medmcqa_dev.mc.jsonl",
    "random 1% x100, seed 5302": "runs/2026-12-16-rescaled-grafts/dev-seed-5302/random-1e-2-rescaled/medmcqa_dev.mc.jsonl",
}
BEST, BASELINE = "magnitude 1% x8", "magnitude 1%"
REFERS = re.compile(r"^\W*(all|none|both|any|either|neither)\b|\b(all|none|any|both|either|neither)\b.{0,12}\b(above|these|them)\b", re.I)
NEGATED = re.compile(r"\b(except|not|false|incorrect|untrue|wrong|least)\b", re.I)
LIST = re.compile(r"\b(which|what|one|all|any) (one )?(of|among) (the )?(following|these|below)|\bfollowing (is|are|statements?)\b|\btrue (about|regarding|for|is|statements?)\b", re.I)


def question_type(item):
    if any(REFERS.search(o) for o in item["options"]):
        return "an option refers to the others"
    if NEGATED.search(item["question"]):
        return "negated stem"
    if LIST.search(item["question"]):
        return "stem points at the list"
    return "self-contained stem"


def load(path):
    return {r["id"]: r for r in map(json.loads, open(ROOT / path))}


items = load(SPLIT)
ids = list(items)
pred = {name: {i: r["pred"] for i, r in load(path).items()} for name, path in SYSTEMS.items()}
gold = {i: items[i]["answer"] for i in ids}
kind = {i: question_type(items[i]) for i in ids}
right = {name: {i for i in ids if p[i] == gold[i]} for name, p in pred.items()}


def pct(a, b):
    return round(100 * len(a) / len(b), 1) if b else None


out = {"n": len(ids)}
gains = right["fine-tuned"] - right["base"]
losses = right["base"] - right["fine-tuned"]
out["agreement"] = {
    name: {"accuracy": pct(right[name], ids),
           "same answer as fine-tuned": pct([i for i in ids if p[i] == pred["fine-tuned"][i]], ids),
           "fine-tuning's newly correct items kept": pct(gains & right[name], gains),
           "fine-tuning's newly wrong items also wrong": pct(losses - right[name], losses)}
    for name, p in pred.items()}
out["agreement between random seeds"] = pct(
    [i for i in ids if pred["random 1% x100, seed 5301"][i] == pred["random 1% x100, seed 5302"][i]], ids)

wrong = set(ids) - right[BEST]
out["errors of the best graft"] = {
    "count": len(wrong),
    "fine-tuned model gives the same wrong answer": pct([i for i in wrong if pred["fine-tuned"][i] == pred[BEST][i]], wrong),
    "fine-tuned model gives another wrong answer": pct([i for i in wrong if i not in right["fine-tuned"] and pred["fine-tuned"][i] != pred[BEST][i]], wrong),
    "fine-tuned model is right": pct(wrong & right["fine-tuned"], wrong),
    "base model is right": pct(wrong & right["base"], wrong)}
fixed, broken = right[BEST] - right[BASELINE], right[BASELINE] - right[BEST]
out["best graft against the unrescaled baseline"] = {"fixed": len(fixed), "broken": len(broken)}


def by(key):
    groups = {}
    for i in ids:
        groups.setdefault(key(i), []).append(i)
    return {g: {"items": len(m), "share of errors": pct(wrong & set(m), wrong),
                **{name: pct(right[name] & set(m), m) for name in ["base", BASELINE, "random 1% x100", BEST, "fine-tuned"]}}
            for g, m in sorted(groups.items(), key=lambda kv: -len(kv[1]))}


out["by question type"] = by(kind.get)
out["by subject"] = by(lambda i: items[i]["subject"])
rng = random.Random(5300)
out["examples"] = {
    label: [{"id": i, "type": kind[i], "subject": items[i]["subject"], "question": items[i]["question"], "options": items[i]["options"],
             "gold": gold[i], **{n: pred[n][i] for n in ["base", BASELINE, BEST, "fine-tuned"]}}
            for i in rng.sample(sorted(pool), 12)]
    for label, pool in {"fixed": fixed, "broken": broken, "shared error": wrong - right["fine-tuned"]}.items()}

(R / "item_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
for key, value in out.items():
    if key != "examples":
        print(f"\n## {key}")
        print(json.dumps(value, indent=1, ensure_ascii=False) if not isinstance(value, dict) else
              "\n".join(f"{k}: {v}" for k, v in value.items()))
