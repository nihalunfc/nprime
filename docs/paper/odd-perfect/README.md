# Paper: Odd perfect numbers through their near misses

Nihal Vellaramkallingal Sulaiman (Independent Researcher, ORCID 0009-0006-6065-5369). Draft, December 2026.

- `main.tex` – the paper (plain `article` class, references inline; `pdflatex main.tex` twice).
- `numbers.tex`, `table_*.tex` – written by `make_numbers.py RESULTS.json` from the output of `nprime opn`.
- `figs/` – figures from `NPRIME_ACADEMIC=1 nprime opn --out DIR` (no watermark).
- `main.pdf` – compiled copy.

arXiv bundle: `tar czf odd-perfect-arxiv.tar.gz main.tex numbers.tex table_*.tex figs/*.png`.
Suggested category: math.NT.
