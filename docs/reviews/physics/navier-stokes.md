# When does viscosity stop a model blow-up? (v1.1 → v1.2): fixed

**Pass 1.** A separate pseudo-spectral gCLM solver written for this pass (`../physics-checks/navier_gclm_solver.py`, integrating-factor RK4, 2/3 dealiasing) reproduces the paper's runs: a = 0, ν = 10^−3 passes W = 10^4 at t = 2.0458 (paper 2.0457); a = 0, ν = 10^−2 at 2.3623 (2.3623); a = 0.25, ν = 10^−2 at 2.5803 (2.5803); a = −0.1, ν = 3×10^−3 stops at W = 234.9 (234.9); a = −0.5, ν = 10^−2 stops at 5.55 (5.6). The CLM exact solution blows up at T = 2 for ω₀ = −sin x (checked by hand). Hou–Luo: q = ln(8.12/2.74)/ln(10^−2/3×10^−5) = 0.187; 1/(2γ−1) = 0.143 (γ = 4) and 0.207 (γ = 2.92); a tenfold drop in ν buys 10^0.187 = 1.54. Arrest-table ratios 1.27–1.43 and the Taylor–Green δ_min ∝ Re^−0.73 slope recomputed from the tables.

**Errors found and fixed.**
1. *Sign.* The Definition said the viscous-to-stretching ratio scales like ν(T−t)^m; it is ν(T−t)^−m (the abstract had it right). The turnover condition is T − t ~ ν^{1/m}, which is what equation (q) actually uses, so no number changes.
2. *Decades.* ν runs from 10^−2 to 3×10^−5, 2.5 decades, not 3 (rounding in `ns_paper.py` fixed).
3. *Missing literature.* Viscous blow-up of gCLM is proved for a near 1/2 (J. Chen, Nonlinearity 2020), and small data relative to ν exist globally on the circle for every a (Ambrose, Lushnikov, Siegel, Silantyev 2022). Both are now cited; "blows up for every ν tested" now says it depends on the data size relative to ν.
4. *Softened.* "The switch sits where γ crosses 1": γ is 1.12 at a = −0.05 and 1.04 at a = 0 with ±0.1 fit uncertainty, so "close to 1". "Quantitatively right" for Hou–Luo → consistent within a wide bracket from pre-asymptotic exponents.

**Pass 2.** The Taylor–Green δ_min fit mixes 64³ and 128³ grids across its four points; the Re^−3/4 match is suggestive, not a measurement. Constantin–Ignatova–Vicol (2026) and the Tao/Alpöge–Buckmaster forced blow-up are cited from preprints and a blog post; a referee will want journal versions when they exist.
