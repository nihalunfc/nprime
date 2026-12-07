# Paper: Why the chakravala is fast

Nihal Vellaramkallingal Sulaiman (Independent Researcher). Draft v1.0, 7 December 2026.

- `main.tex` – the paper (plain `article`, references inline).
- `numbers.tex`, `pooled.tex`, `variants.tex` – written by `python make_numbers.py <out>/chakravala.json` from `nprime chakravala --upto 5e7 --out <out>`.
- `figs/` – the four PNG figures from the same run.
- Build: `pdflatex main.tex` twice.

arXiv bundle: `tar czf chakravala-arxiv.tar.gz main.tex numbers.tex pooled.tex variants.tex figs/*.png`. Suggested category: math.NT (cross-list math.HO).
