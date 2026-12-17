# Course deliverables: for agents preparing submissions

- One directory per milestone: `proposal/`, `milestone-1/`, `milestone-2/`, `milestone-3/`, `final/`.
- Write the LaTeX source here; the compiled PDF sits next to it.
- Once a milestone is submitted, its directory is frozen. Fix mistakes in the next milestone, not in the old files.
- Facts come from the code, `data/data.md` and `papers/`. Do not state a result that is not in the repo.
- Reports are LaTeX in the style of `proposal/proposal.tex`: `report.tex` plus `references.bib`, citing with the keys already in the bib. The user compiles them.
- The final report in `final/` uses the ACL template instead: `acl.sty` with the `preprint` option, which prints the authors and page numbers, and figures in `final/images/`. The main body stays under 8 pages, not counting references, acknowledgements and appendix; within that limit the course page's word counts may be exceeded (instructor on Ed, Dec 12 and 14, 2026). The agent compiles it with Tectonic.
- Large submission files (`*.tar.gz`) are built here but not tracked.
- A course file that also lives elsewhere in the repo (such as `data/data.md`) is copied into the milestone directory when that milestone is submitted; the copy is the version that was turned in.
