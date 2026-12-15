# Local rules against central control: the DEAD model (study DM), Draft v1.3

v1.3 (15 Dec 2026) changes the title only: it now names what the four toy models are. The text is v1.2.

Decentralised, Evolving, Adaptive, self-Determining dynamics: local rules against central control in agents, cellular automata and an inhomogeneous universe, with retrodiction and open versus closed boundaries.

Build: `pdflatex main.tex` twice (`litreview.tex` is included).
Figures: `python -m nprime.dead_model_figs --a <A json> --bcd <BCD json> --out figs`.
Run: `python -m nprime.dead_model --out DIR` (all models, ~13 min on 4 cores; `--only BCD` ~40 s; `--quick` for a smoke test).
Results: `docs/results/DM_dead_model.json`. Pre-registration: `docs/research/DEAD_MODEL_PREREG.md` (committed before any run). Write-up: `docs/research/DEAD_MODEL.md`.
