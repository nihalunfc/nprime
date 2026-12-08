# Lehmer's totient problem paper (draft v1.0)

Build: `nprime lehmer --out out/` (bounds + Carmichael to 1e12, ~35 min on 4 cores), the long runs in
`nprime/lehmer/extended.py` (k >= 3 with Q = 5..101, case 3 | n to y = 3.98e11), then
`python -m nprime.lehmer.paper` (numbers.tex, tables) and `python -c "from nprime.lehmer import figs; figs.run('docs/paper/lehmer/figs','docs/results/lehmer.json')"`,
then `pdflatex main.tex` twice. All numbers come from `docs/results/lehmer.json`.
