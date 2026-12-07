# Paper: Integers with many prime factors are a Bose–Einstein condensate

Nihal Vellaramkallingal Sulaiman (Independent Researcher, ORCID 0009-0006-6065-5369). Study B1 of N Prime.

- `main.tex` – the paper (plain `article` class, references inline; `pdflatex main.tex` twice).
- `numbers.tex`, `table.tex`, `figs/` – generated from `nprime bosesaha` output by `python -c "from nprime.paper_bosesaha import run; run('DIR')"`.
- `main.pdf` – compiled copy.
- Data: `nprime bosesaha --out DIR` factors every integer to 10¹⁰ (about 20 minutes on 4 cores for the whole chain of x; `--quick` for a check to 10⁷). Nothing is stored in the repository beyond small JSON summaries.

arXiv bundle: `tar czf bose-saha-arxiv.tar.gz main.tex numbers.tex table.tex figs/*.png`.
Suggested categories: primary math.NT; cross-list math-ph and cond-mat.stat-mech.
