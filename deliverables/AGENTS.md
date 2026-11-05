# Course deliverables: for agents preparing submissions

- One directory per milestone: `proposal/`, `milestone-1/`, `milestone-2/`, `milestone-3/`, `final/`.
- Write the source (Markdown or LaTeX) here; the compiled PDF sits next to it.
- Once a milestone is submitted, its directory is frozen. Fix mistakes in the next milestone, not in the old files.
- Facts come from the code, `data/data.md` and `papers/`. Do not state a result that is not in the repo.
- Build a Markdown report to PDF from its directory (needs pandoc and network for `uvx`):
  `pandoc report.md -s --columns=300 -c report.css --embed-resources -o /tmp/report.html && uvx --from weasyprint weasyprint /tmp/report.html report.pdf`
- Large submission files (`*.tar.gz`) are built here but not tracked.
