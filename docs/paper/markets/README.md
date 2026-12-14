# Central control and local rules in real markets (study MK1), Draft v1.0

Currency pegs, stablecoins and proof-of-work difficulty as natural experiments, with a pre-registered scorecard (6 of 16 passed).

Build: `pdflatex main.tex` twice.
Run: `python -m nprime.markets --cache DIR --out DIR` (downloads Fed H.10 FX and Coin Metrics daily data from GitHub; ~5 s).
Figures: `python -m nprime.markets_figs --cache DIR --res DIR/MK1_markets.json --out figs`.
Results: `docs/results/MK1_markets.json`. Pre-registration: `docs/research/MARKETS_PREREG.md` (committed before any analysis). Write-up: `docs/research/MARKETS.md`.
