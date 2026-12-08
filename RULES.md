# Project rules: for the people and agents on this project

Only project-specific rules live here. The general way of working is in AGENTS.md.

## Project in one sentence

CIS 5300 (Fall 2026) term project: fine-tune Qwen3-1.7B on MedMCQA, then graft subsets of the weight update back onto the base model to measure how much of the gain is answer format and how much is medical knowledge.

## Language

Everything in this repo is written in English: code, comments, docs, commit messages and course deliverables. The only Chinese text is the workflow-managed `AGENTS.md` and the section headings that the `hw` tool parses (`## 文档地图`, the map table header, and the fixed headings in requirement files).

## Course deadlines

| Deliverable | Due | Weight |
| --- | --- | --- |
| Proposal | Oct 14, 2026 | 2.5% |
| Milestone 1: literature review, data splits | Nov 4, 2026 | 2.5% |
| Milestone 2: scoring script, simple and strong baselines | Nov 18, 2026 | 5% |
| Milestone 3: one extension, draft slides | Dec 7, 2026 | 5% |
| Final report, slides, 7-minute video | Dec 17, 2026 | 15% |

The full requirements are in `sources/course/term-project.html`.

## Build and test

```bash
uv sync                                   # create .venv from uv.lock
uv run python code/prepare_data.py        # download sources, write data/splits/
uv run pytest                             # unit tests; split checks run when data/splits/ exists
```

`hw` (Hypo-Workflow 3.2) is installed for the user, but its interpreter link points to a mount this node does not have. Run it through the system Python without reinstalling:

```bash
PYTHONPATH=$(echo ~/.local/share/uv/tools/hypo-workflow/lib/*/site-packages) /usr/bin/python3 -m hw check
```

## 文档地图

| 放什么 | 在哪 | 怎么写 |
| --- | --- | --- |
| How to install and run | `README.md` | What the project is, setup, commands |
| Where the project stands, deadlines in play | `STATUS.md` | Current state only; link to research lines |
| Decisions the user made | `docs/decisions.md` | Grouped by topic; rewrite when overturned and note the date |
| What each piece of code does now | `docs/requirements/<feature>.md` | See `docs/requirements/AGENTS.md` |
| Research lines | `research/<line>/` | See `research/AGENTS.md` |
| Paper notes | `papers/` | See `papers/AGENTS.md` |
| Data description and split samples | `data/` | See `data/AGENTS.md` |
| Code | `code/` | Scripts named for what they do |
| Tests | `tests/` | `test_<script>.py` |
| Course submissions | `deliverables/<milestone>/` | See `deliverables/AGENTS.md` |
| Course originals: proposal, project page | `sources/course/` | 原样保存, not in git |

## 分工

The user does all the work for now; agents help where asked.

The main agent (Fable) plans and an Opus subagent implements. The main agent reads the sources, decides what changes and writes the plan as the subagent's brief: what to do, what counts as done and what not to touch. The Opus subagent writes the code, runs the experiments and edits the documents; mechanical runs go to Sonnet. The main agent spot-checks what comes back against the sources and reports to the user.

## Report format

Lead with the conclusion, explain it in the conversation, and do not reply with only a file path.

## Off limits

- Never edit files in `sources/`.
- Never put generated splits, model weights or checkpoints in git.
- Never evaluate on a test split while choosing hyperparameters, prompts or grafting budgets; use the dev splits.

## 不需要描述

- `tests/`
- `deliverables/`
