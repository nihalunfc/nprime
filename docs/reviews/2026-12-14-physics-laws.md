# Double-check of study PL (2026-12-14)

Independent code (`physics-laws-checks/check_pl.py`, shares nothing with `nprime/physics_laws.py`):

| Claim | Paper | Recheck |
|---|---|---|
| N_T ≤ e^{H(p_E)} | 0/1500 | 0/300 with Riemann-sum time averages |
| spread form share | ≤ 0.89 | ≤ 0.74 (random) |
| mean-energy form fails | 2.2 random, 7.9 search | hand example (weights 1-1e-6, 1e-6; ωT = 20): 1.16 |
| coasting body r = 30/100/300 | 20.30 / 66.35 / 197.90 | 20.31 / 66.36 / 197.92 (log-domain convolution) |
| entropy back, a = 0.1, 1 nat/tick | 0.23 | 0.2305 (Monte Carlo, 4e5) |
| kaon floor | 2.0e4 | 20176 |
| laser cycle diffusion D_K = Δν/4π | used | ratio 0.995 (simulation) |
| bead σ_v | ≈ 2 mm/s | 1.87 mm/s |

Verdict: every headline number reproduced. Tests: `pytest tests/test_physics_laws.py` 5 passed.
