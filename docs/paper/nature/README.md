# Paper: Primes in nature are a sieve or a resonance

Nihal Vellaramkallingal Sulaiman (Independent Researcher, ORCID 0009-0006-6065-5369). Source for the arXiv submission.

- `main.tex` – the paper (plain `article` class, references inline, compiles with `pdflatex main.tex` twice).
- `figs/` – vector figures, redrawn from the committed results by `python docs/paper/nature/make_figs.py` (run from the repository root; needs matplotlib and numpy). `fig3_two_mechanisms.pdf` is shared with the synthesis paper.
- `clock_plateau.py` – the clock-sieve decorrelation test (Section 4, Observation 1); pure NumPy, about two minutes; writes `plateau.json` (committed as `docs/results/P7_clock_plateau.json`).
- `main.pdf` – compiled copy.

Other numbers: `nprime nature`, `nprime primeuses`, `nprime practical` (results in `docs/results/P7_nature.json`, `P7_uses.json`; write-ups `docs/research/NATURE.md`, `PRACTICAL.md`).

arXiv bundle: `tar czf nprime-nature-arxiv.tar.gz main.tex figs/*.pdf`.
Suggested categories: primary math.NT; cross-lists nlin.CD (quantum chaos, Sections 5–6) and eess.SP (Section 7). Optional: q-bio.PE (Sections 3–4).

Prior work: the surrogate-spectrum test (X5) and the ranking bandwidth law (X6) were reported first by Ebrahem, Research Square rs-11849960 (25 Nov 2026); they are labelled as replications in the paper.
