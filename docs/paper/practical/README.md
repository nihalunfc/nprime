# Paper: Prime sizes in real signal-processing systems (N6 at work)

Nihal Vellaramkallingal Sulaiman (Independent Researcher). Source for the arXiv submission of phase 7D of N Prime.

- `main.tex` – the paper (plain `article` class, references inline; `pdflatex main.tex` twice).
- `figs/` – vector figures, redrawn by `python docs/paper/practical/make_figs.py` (run from the repository root; reads only `docs/results/P7D_practical.json`).
- `main.pdf` – compiled copy.
- The numbers: `nprime practical --out DIR` (21 s on 4 cores once 5,000 zeta zeros are cached in `data/zeta_zeros.npy`) writes `practical.json`, committed as `docs/results/P7D_practical.json`. Plain-language write-up: `docs/research/PRACTICAL.md` and https://nihalsulaiman.com/n-prime/practical/.

arXiv bundle: `tar czf n6-practical-arxiv.tar.gz main.tex figs/*.pdf`.
Suggested categories: primary eess.SP; cross-list cs.IT (math.IT) and math.NT.
