# Independent checks: "When is something emergent?" v2.0 (review of 8 December 2026)

Scripts written for the review record [`../2026-12-08-emergence-theory.md`](../2026-12-08-emergence-theory.md). None imports `nprime`. Each `check_*.py` writes the matching `out_*.txt`.

| Script | What it recomputes | Runtime |
|---|---|---|
| `check_g1_grades_ledger.py` | Curie-Weiss grades, precursor window, shuffle and twin onsets, constant 0.8417, 4x4 Ising nat ledger | seconds |
| `check_g3_theorem.py` | Table 2 block laws, GHS sanity, Blume-Capel crossing, two-level Curie-Weiss thresholds, level-2 onset constants (exact 1-D Hubbard-Stratonovich integral, not a convolution) | ~15 min |
| `check_levels.py` | nested hierarchical magnets: recursion validated against brute force, 228-model grid, ledger, budgets, full-hierarchy corollary, ordered cap | ~1.5 min |
| `check_oscillators.py` | Table 3 thresholds and Ott-Antonsen growth rates (own RK4, 8000 clusters) | ~20 min on 3 cores |
| `check_percolation.py` | block percolation, 6 realisations per point | ~3 min |
| `check_gravity.py` | Onsager tension (own transfer matrix), one-loop SM forgetting numbers with prior variations, causal-set twin tests | ~1 min |
| `check_causal_2d.py` | 2D sprinkling vs transitive percolation with 1000 orders per side | ~10 min |
| `check_syk.py` | large-N SYK Schwinger-Dyson: s0, c, E0 | ~2 min |
| `check_brain.py FILE...` | Steinmetz et al. 2019 sessions (DANDI:000017 S3 blobs 1dd338ee, 0f97428b, 4ce199c1; about 0.8 GB): full reanalysis | ~3 min |

Run with `python3 -I check_x.py` (numpy, scipy, h5py).
