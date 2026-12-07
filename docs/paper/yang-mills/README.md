# Paper: The Yang–Mills mass gap on small lattices (SU(2))

Nihal Vellaramkallingal Sulaiman (Independent Researcher). Study Y1 of N Prime. Numerical study only; no claim about the Clay existence proof.

- `main.tex` – the paper (plain `article`, references inline; `pdflatex main.tex` twice).
- `numbers.tex`, `table.tex`, `figs/` – generated from `docs/results/yangmills/results.json` by `nprime.yangmills_analysis.paper_tables` and `figures`.
- `main.pdf` – compiled copy.
- Data: `nprime yangmills --cache ym_cache --out yangmills` (about 1.5 h on 4 cores; raw files are not stored).

arXiv bundle: `tar czf yang-mills-arxiv.tar.gz main.tex numbers.tex table.tex figs/*.pdf`.
Suggested categories: primary hep-lat; cross-list math-ph.
