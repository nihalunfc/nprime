# Paper: Riemann zeros and real nuclear spectra — a calibrated test of the Montgomery–Dyson correspondence

Nihal Vellaramkallingal Sulaiman (Independent Researcher). Study Z1 of N Prime.

- `main.tex` – the paper (plain `article`, references inline; `pdflatex main.tex` twice).
- `figs/` – vector figures, written by `python make_figs.py ../../results/Z1_zeta_nuclear.json` (same figures as `nprime zetanuclear`, light style).
- `main.pdf` – compiled copy.
- All numbers: `nprime zetanuclear --out DIR` (about 13 minutes on 4 cores; downloads public data to a git-ignored cache).

arXiv bundle: `tar czf zeta-nuclear-arxiv.tar.gz main.tex figs/*.pdf`.
Suggested categories: primary nucl-th; cross-lists math.NT, math-ph.
