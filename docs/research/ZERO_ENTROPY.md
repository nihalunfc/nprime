# Study Z2: entropy and fine statistics of Riemann zero spacings, 10^4 to 10^13

**Question.** How much information (Shannon entropy) does one normalised gap between consecutive Riemann zeros carry at height *T*, how far is it from the GUE limit, and does Bogomolny et al.'s effective-size random-matrix model predict the shortfall?

**Command.** `nprime rzeros --out rzeros/ [--cache DIR]` (about 45 min on 4 cores; `--quick` about 1 min, run in CI) writes `rzeros.json`. `nprime rzeros-paper` rebuilds `docs/paper/zero-entropy/{numbers.tex,table.tex,figs/}`. Results copy: [`docs/results/Z2_zero_entropy.json`](../results/Z2_zero_entropy.json); predictions stored before analysing 10^8..10^12: [`docs/results/Z2_preregistration.json`](../results/Z2_preregistration.json). Web page: nihalsulaiman.com/n-prime/zero-entropy/. No zero lists are committed (they are recomputed).

## Method

- **Zeros.** Windows of consecutive zeros from index n0 = 10^4 … 10^13 (1,701,855 spacings in all). n0 ≤ 10^5: Arb's certified zeros (python-flint `acb.zeta_zeros`, Platt's method). Otherwise `nprime/rzeros/rs.py`: Riemann–Siegel Z(t) with the first remainder term, base phases t0·log k in 40-digit mpmath, exact theta via log1p, grid at 1/6 mean spacing, Illinois refinement, hidden-pair search at every sign-preserving local minimum of |Z|. Checks: agrees with Arb to 1e-5 at n = 10^6 (3000 zeros) and to double-precision resolution (3e-5) for 99 Arb zeros at n = 10^12; spacing mean 1.00000 in every window; max spacing < 3.4 (no missing zeros).
- **Theory.** `nprime/rzeros/theory.py`: GUE and CUE(N) spacing densities as second derivatives of Fredholm determinants (Gauss–Legendre m = 40, Chebyshev degree 120). r2 = O(N^-2) correction by Richardson from N = 60, 120.
- **Estimator.** Binned entropy (bins 0.02 on [0, 4]) with Miller–Madow; theory binned identically; block bootstrap (blocks of 100). On 1.2e6 simulated CUE(60) spacings it returns H_GUE within 1e-4.

## Results (2026-12-07T18:16:00-05:00)

| quantity | value |
|---|---|
| H_GUE (Gaudin) | 0.53303100 nats |
| κ = −lim N²(H_CUE(N) − H_GUE) | 0.41007 (in log variable: 7.741/log²(T/2π)) |
| deficit detected vs GUE | 3–29 s.e. per window (N_eff ≥ 2.5) |
| observed / model A (κ/N²) | 58%–91%, rising with height |
| χ² model A / model B / pure GUE | 778 / 273 / 2081 for 11 windows |
| fit −κ/N² + c3/N³ | c3 = 0.47 ± 0.02, χ² = 2.0 (10 dof) |
| fit with c3 and c4 | c3 = 0.52 ± 0.13, c4 = -0.16 ± 0.36 |

- **Close pairs.** P(s < 0.2)/P_GUE follows 1 − 1/N_eff² in every window (exact small-s CUE factor).
- **Gap ratio.** ⟨min(r, 1/r)⟩ − 0.59975 follows Nishigaki's (2025) 0.1896 N_eff^-3.081 (replication).
- **Neighbour mutual information (unexpected).** Zeros 0.067 → 0.057 nats (shuffle-bias corrected); large CUE 0.0511. Excess over the limit ≈ 0.043 N_eff^-1.02 for the zeros vs ≈ 1.06 N^-2.4 for CUE(N = 4…20). The two-point function has no 1/N term, so if real this comes from three-point correlations.
- **Out-of-sample window 10^13** (predictions stored first): measured −0.0084 ± 0.0030 nats, fit −0.0091, model A −0.0112.
- **Stress tests (v1.2):** new windows 3e9/3e10/3e11 predicted first (fit −0.0168/−0.0139/−0.0117, measured −0.0162/−0.0137/−0.0135); Arb vs ours on 30,000 zeros at 1e6 one-to-one (max diff 9e-6); leave-one-window-out c3 0.466–0.486; block size 20/100/500, local unfolding, bin width: no material change.
- **Prediction for 10^23 (Odlyzko's data, N_eff ≈ 11.3).** H − H_GUE ≈ −0.0029 (fit) vs −0.0032 (model A).

## Labels

Proven: none new. Numerical: κ, H_GUE, all measurements. Fit: c3. Open: derive c3 from the Hardy–Littlewood pair/triple conjectures; test on Odlyzko's 10^23 data. Nothing here bears on the Riemann Hypothesis.

## Sources

Montgomery 1973; Odlyzko 1987, 2001; Bogomolny, Bohigas, Leboeuf, Monastra 2006 (arXiv:math/0602270); Forrester & Mays 2015 (arXiv:1506.06531); Bornemann, Forrester & Mays 2017 (arXiv:1608.04638); Nishigaki 2025 (arXiv:2507.10193); Bornemann 2010; Johansson (Arb); Platt 2017.
