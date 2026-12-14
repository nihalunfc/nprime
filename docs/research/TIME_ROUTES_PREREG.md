# Study NR: new routes to test the entropy–time theory (pre-registration)

Author: Nihal Vellaramkallingal Sulaiman. Registered 2026-12-14 before any NR code was run.
Ledger: `docs/research/TIME_THEORY.md`. Roadmap of all routes: `docs/research/TIME_ROUTES.md`.

This file registers the first two routes of the roadmap (NR1, NR2). Hypotheses, bars and the
analysis are fixed here; results go in `docs/research/TIME_ROUTES.md` whatever they are.

## NR1 Timing error as a measurement of the time count

**Claim (proof in TIME_ROUTES.md).** Let `t` be uniform on `M` grid points of `[0, T]`
(spacing `Δ = T/M`) and let `t̂(X_t)` be *any* estimator of `t` from the state. Then

    N_T ≥ T / sqrt(2πe (MSE + Δ²/12)),      MSE = E[(t̂ − t)²].

The proof is the max-entropy bound for integer-valued variables (Cover–Thomas), applied to
`H(t | X) ≤ H(t − t̂)`. Consequences, if the ceilings of the ledger hold:

* relaxation (C1, Lean): `RMSE ≥ sqrt(T² e^{−2 D(p0‖π)}/(2πe) − Δ²/12)` for any bounded Markov readout;
* counting (C2′, conjectural): `RMSE ≥ T/(sqrt(2πe)(F0 + sqrt(Σ/4π)))` in the continuum.

So any decoder applied to any data gives a certified lower bound on `N_T`, without estimating
a mutual information, and every ceiling becomes a floor on timing error.

Hypotheses (exact computation; posterior-mean decoder = best MSE):

* **NR1-H1** (theorem check). 0 violations of the bound in all cases.
* **NR1-H2** (tightness, counters). For drift counters with exact `N_T ≥ 3` (2-state rings,
  affinity 1–8, T = 20–320), the certified bound recovers at least 0.80 of the exact `N_T`
  (median over cases).
* **NR1-H3** (tightness, relaxation). For random relaxations with exact `N_T ≥ 2`, the median
  recovery is lower than for counters (posteriors are not Gaussian), but above 0.5.
* **NR1-H4** (simple decoders). For counters, the naive decoder `t̂ = K/J` certifies at least
  0.70 of the exact `N_T` (median, same cases as H2).

## NR2 Do hotter bodies hold fewer instants? (Mpemba test of C1)

Setting: Arrhenius networks (random energies `E_i`, barriers `B_ij ≥ max(E_i, E_j)`, rates
`exp(−(B_ij − E_i)/T_b)`), started in Boltzmann states at `T_hot > T_warm > T_b` and relaxed in a
bath at `T_b`. Readout = full state, `t` uniform on 240 points of `[0, 5/λ₂]`.
A pair is **Mpemba** if `D(p_hot(t)‖π) < D(p_warm(t)‖π)` at some grid time although
`D(p_hot(0)‖π) > D(p_warm(0)‖π)`. A **time inversion** is `N_T(hot) < N_T(warm)`.

C1 says `ln N_T ≤ mean_t D(p_t‖π)`. It does not by itself order two starts, so NR2 asks
whether the count follows the *mean* distance (what is still to be relaxed, averaged over the
history) rather than the starting distance.

* **NR2-H1** (theorem check). 0 violations of `ln N_T ≤ mean_t D(p_t‖π)`.
* **NR2-H2.** Time inversions occur in at least 30 % of Mpemba pairs and in at most 5 % of
  non-Mpemba pairs.
* **NR2-H3.** Over all pairs, the sign of `ln N_T(hot) − ln N_T(warm)` agrees with the sign of
  `mean D(hot) − mean D(warm)` in at least 85 % of pairs, and with the sign of
  `D(p_hot(0)) − D(p_warm(0))` in fewer.

Sample: 2,000 random networks with 3–6 states (seed 20261214), temperature triples drawn
from `T_b ∈ [0.3, 1]`, `T_warm/T_b ∈ [1.2, 3]`, `T_hot/T_warm ∈ [1.2, 5]`.
Failures are reported as failures.
