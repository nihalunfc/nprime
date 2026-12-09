# Paper: When is something emergent? (studies G1, G2, G3)

Nihal Vellaramkallingal Sulaiman (Independent Researcher, ORCID 0009-0006-6065-5369). Draft v2.3, December 2026 (v2.0 published as 10.5281/zenodo.24982327; v2.1 after the independent review docs/reviews/2026-12-08-emergence-theory.md; v2.2 adds study G4, the pre-registered anaesthesia test, docs/research/BRAIN_ONSET.md; v2.3 adds study G5, sleep and the brain's time count, docs/research/SLEEP_TIME.md). Companion to the flagship paper "How much time is there?" (docs/paper/quantity-of-time).

- `main.tex` – the paper (`pdflatex main.tex` twice); `main.pdf` – compiled copy.
- Sections 2-6 and 12: study G1. `numbers.tex`, `figs/g1_*` from `nprime emergence-theory-paper --results docs/results/G1_emergence_theory.json` (numbers: `nprime emergence-theory --out DIR`, ~6 min).
- Sections 7-11 (`hierarchy.tex`): study G3, the hierarchy theorem, oscillator threshold, level budget, mouse brain. `numbers_h.tex`, `table_blocks.tex`, `table_osc.tex`, `figs/g3_*` from `nprime emergence-hierarchy-paper` (numbers: `nprime emergence-hierarchy --cache DIR`, ~10 min, downloads 0.8 GB from DANDI:000017, needs h5py).
- Sec. 10 test under anaesthesia: study G4, `figs/g4_*` from `nprime brain-onset-figs` (numbers: `nprime brain-onset --cache DIR`, ~25 min, DANDI:000458).
- Sec. 10 sleep and time count: study G5, `figs/g5_*` from `nprime sleep-time-figs` (numbers: `nprime sleep-time --cache DIR --g4cache DIR`, ~45 min).
- Section 13 (`gravity.tex`): study G2, gravity under the test. `gravity_numbers.tex`, `figs/grav_*` from `nprime emergent-gravity-paper`.

Suggested categories: primary cond-mat.stat-mech; cross-list nlin.AO, cs.IT, q-bio.NC, gr-qc (Sec. 13).
