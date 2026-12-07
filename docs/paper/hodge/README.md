# Paper: Hodge classes on Fermat varieties, diagonal K3 surfaces and cyclotomic CM abelian varieties

Nihal Vellaramkallingal Sulaiman (Independent Researcher, ORCID 0009-0006-6065-5369). Draft v1.0, December 2026.

- `main.tex`: the paper (plain `article`, references inline; `pdflatex main.tex` twice). `atom_table.tex` and `figs/` are generated from `docs/results/H1_hodge.json` by `nprime.hodge_figs`.
- `main.pdf`: compiled copy.
- Computations: `nprime hodge --out DIR --figs FIGS` (about 4 minutes on 4 cores; `pip install PyNormaliz` for the atom table). Larger A(d) values were computed with `nprime.hodge.hodge_monoid_hilbert(d)` one degree at a time.

arXiv bundle: `tar czf hodge-arxiv.tar.gz main.tex atom_table.tex figs/*.png`. Suggested categories: math.AG primary, math.NT, hep-th cross-list.
This paper does not prove or disprove the Hodge conjecture.
