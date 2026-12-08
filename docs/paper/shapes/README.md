# Paper: What unusual shapes do physically

Nihal Vellaramkallingal Sulaiman (Independent Researcher, ORCID 0009-0006-6065-5369). Draft v1.2, 7 December 2026.

- `main.tex`: the paper (plain `article`, references inline, `pdflatex main.tex` twice).
- `figs/`: vector figures, redrawn from `docs/results/shapes/*.json` by `python docs/paper/shapes/make_figs.py` (run from the repository root, about 30 s).
- `main.pdf`: compiled copy.

All numbers: `nprime shapes --out shapes/` (about 13 minutes on 4 cores). Write-up: `docs/research/SHAPES.md`.

arXiv bundle: `tar czf shapes-arxiv.tar.gz main.tex figs/*.pdf`. Suggested categories: cond-mat.stat-mech (primary); math-ph, math.MG, cond-mat.dis-nn.

> **Superseded (8 Dec 2026).** Merged into `docs/paper/meaning/` ("Mathematics without a known use, put to physical tests", v2.0). Kept for the record.
