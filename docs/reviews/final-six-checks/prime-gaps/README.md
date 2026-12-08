# Independent checks: Prime gaps from the typical to the record (v2.0 → v2.1)

Scripts written for the 8 December 2026 review. None imports `nprime` for the quantity it checks (plain numpy/scipy/gmpy2, and one C program). Run with `OMP_NUM_THREADS=1`.

| Script | Checks | Output (paper / JSON in brackets) |
|---|---|---|
| `singular_series_k2k3.py` | A, k2 = M2 − A²/2, k3 = M3 − A·M2 + A³/3 from the HL singular series (products over p ≤ g, exact tail for p > g) | k2(100) = −274.04104 (−274.04112), k3(100) = 1223.5697 (1223.5708); g − A(100) = 7.645 |
| `k2_ms_check.py` | exact k2 at g = 100, 400; decomposition 2k2 = Σ_{a≠b}(r_ab − r_a r_b) − Σ r_a²; Montgomery–Soundararajan sum | k2(400) = −1444.912 (−1444.914). Diagonal Σ r_a² ≈ 3g (omitted in the v2.0 heuristic). Σ_{h even<g}(g−h)(𝔖(0,h)−2)/g + ½ ln g = 0.293 for g = 10³…10⁵ (constant, so the −½ g ln g leading term holds) |
| `A_k2_large.py`, `A_fit_all.py` | g − A(g) over all even g in [200, 2400]; exact k2(600), k2(1000) | g − A = 0.996 ln g + 2.44 (paper 1.004 ln g + 2.38); k2(1000) = −4113.126 (−4113.140); 4-point fit k2/g = −0.509 ln g − 0.65 + 1.7 g^{−1/2} (paper −0.49 ln g − 0.84 + O(g^{−1/2})) |
| `blockmax.c` | own odd-only segmented sieve; per-1e8-block prime count and largest gap | window 2·10¹²: all 100 blocks identical to the study's `window_maxima` (353,034,663 primes, top 490 at 2,003,957,954,497); blocks 0–9 at 2·10¹⁴ identical to the study's rerun of that window (303,687,705 primes, top 568, as in the JSON) |
| `bpsw_block_scan.py` | successive gmpy2 `next_prime` over one block | block [5·10¹⁸ + 2.1·10⁹, +10⁸): 2,322,921 primes, largest gap 786 at 5,000,000,002,122,122,273 (paper: window top 786 at the same prime) |
| `records_and_tops.py` | BPSW re-verification of all 85 record gaps (start prime, next prime, increasing) and of the 14 window top gaps; record ratios | all 85 verified (match the Wikipedia/OEIS list, records 81–85 = 1552, 1572, 1676, 1724, 1854); max g/ln²p = 0.9206 (record 64, gap 1132); ratios of records 75–85: 0.779–0.874; 14 window tops verified; total 3,990,625,423 primes |
| `h1_h2_cramer_evt.py` | H1 and H2 for Cramér and for the extreme-value tail law, by direct quadrature of N_G(x) | Cramér: mean ln U = 2.767, z = 20.53, u = 1.46·10⁻¹⁹ (identical); EVT: −0.402, z = 1.07, u = 0.283 (identical) |
| `forecast_evt_cramer.py` | forecast quantiles from Lemma 1 for EVT and Cramér, x₀ = p₈₅ + 1854 | EVT, gap ≥ 1856: 1.77 / 4.00 / 7.41·10²⁰ (JSON 1.78 / 4.01 / 7.45); ≥ 2000: median 2.28·10²¹; P(≥1856 below 1.5·10²⁰) = 0.060, P(none below 8·10²⁰) = 0.070 |
| `gev_se_sim.py` | standard error of the GEV shape for 100 Gumbel maxima | true s.e. ≈ 0.07; scipy's raw `genextreme.fit` fails in ~9% of samples, so the study's 60-refit bootstrap s.e. comes out ≈ 0.8. The JSON per-window `xi_se` (0.10–1.26) are inflated; the mean of the 14 window ξ is −0.043 ± 0.019 |
| `gev_refit.py`, `gev_profile.py` | Gumbel refit and profile-likelihood GEV shape on recomputed windows | Gumbel β, μ match JSON (25.83/371.2 at 2·10¹²); profile MLE ξ = −0.05, 95% [−0.17, +0.10] at 2·10¹² (JSON −0.053) and +0.08, [−0.07, +0.27] at 5·10¹² (JSON +0.080), so the JSON point estimates are right and only their s.e. are inflated; Gumbel β = 30.33 at 2·10¹⁴ (JSON 30.29) |

Not redone: the full fourteen windows (only 2·10¹², 5·10¹², 2·10¹³, 2·10¹⁴ were rerun with the study code, 2·10¹² also with `blockmax.c`), the sieved-model histograms for y ≤ 23, the k3 table to g = 640, and the HL order-2/3 grids.
