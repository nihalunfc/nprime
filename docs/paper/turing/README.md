# Paper: How sharply does a Turing pattern switch on?

Nihal Vellaramkallingal Sulaiman (Independent Researcher, ORCID 0009-0006-6065-5369). Draft v1.0, 7 December 2026.

- `main.tex` – the arXiv source (plain `article` class, references inline; `pdflatex main.tex` twice).
- `figs/` – figures, copied from `nprime turing --out DIR` (study T2, `docs/research/TURING.md`).
- `main.pdf` – reading copy, typeset from the same `main.tex` by `python make_pdf.py` (pandoc with MathML, printed by Chromium through Node Playwright), because the build machine had no TeX installation. Compile `main.tex` with pdflatex for the arXiv version.
- Numbers: `docs/results/T2_turing.json`; regenerate with `nprime turing --out DIR` (about 25 minutes on 4 cores).

arXiv bundle: `tar czf turing-onset-arxiv.tar.gz main.tex figs/*.png`.
Suggested categories: primary nlin.PS (pattern formation); cross-lists q-bio.TO, cond-mat.stat-mech.
