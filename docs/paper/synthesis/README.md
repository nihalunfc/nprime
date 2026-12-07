# Paper: Where formulas for the primes fail (N Prime synthesis)

Nihal Vellaramkallingal Sulaiman (Independent Researcher). Source for the arXiv submission.

- `main.tex` – the paper (plain `article` class, references inline, compiles with `pdflatex main.tex` twice).
- `figs/` – vector figures, redrawn from the committed results by `python docs/paper/synthesis/make_figs.py` (run from the repository root; needs matplotlib and numpy).
- `main.pdf` – compiled copy.
- Every number in the text comes from `docs/results/` (see the paper's "Code and data availability" for the command behind each section).

arXiv bundle: `tar czf nprime-synthesis-arxiv.tar.gz main.tex figs/*.pdf`.
Suggested categories: primary math.NT; cross-list math.HO (history and overview). Optional further cross-list: cs.CC (Section 7).
