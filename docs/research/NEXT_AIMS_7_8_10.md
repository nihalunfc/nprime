# Roadmap aims 7, 8 and 10: why one nat, the arrow floor without a model, and inertial clocks

Author: Nihal Vellaramkallingal Sulaiman, 14 December 2026.

| Study | Code | Results |
|---|---|---|
| W1 | `nprime/why_one_nat.py` | `docs/results/W1_why_one_nat.json` |
| AF | `nprime/arrow_modelfree.py` | `docs/results/AF_arrow_modelfree.json` |
| IC | `nprime/inertial_ceiling.py` | `docs/results/IC_inertial_ceiling.json` |

Tests are in `tests/test_why_one_nat.py`; the workflow is `next-aims.yml`.

## Aim 8 (study W1): why one nat?

**W1a. The threshold sets only the prefactor (exact, Curie–Weiss twins).** Under finite-size
scaling, `D_N(ε) → F(N ε^{2β+γ})`, so any fixed threshold `c` gives the same onset law
`N* ∝ ε^{−(2β+γ)}`. Only the constant `F^{−1}(c)²` depends on `c`. Exact onsets for
`ε = 0.2 … 0.0125`:

| c (nats) | x_c | local slope (last three ε) | N*ε² at ε = 0.0125 | x_c² |
|---|---|---|---|---|
| 0.1 | 0.330 | −1.87 | 0.115 | 0.109 |
| 0.25 | 0.503 | −1.91 | 0.264 | 0.253 |
| 0.5 | 0.684 | −1.93 | 0.484 | 0.468 |
| 1 | 0.917 | −1.94 | 0.866 | 0.842 |
| 2 | 1.214 | −1.95 | 1.511 | 1.473 |
| 4 | 1.590 | −1.95 | 2.590 | 2.528 |

Every slope tends to −2. The laws of the emergence theory therefore do not depend on choosing one nat.

**W1b. One nat is not singled out by the curve (negative).** The local exponent `d ln D/d ln x` of
the limit curve runs from 2.02 to 2.04 across `x = 0.05…6`, and is 2.42 at one nat. The sharpest
bend sits at `D = 11.8` nats. There is no intrinsic crossover at 1 nat.

**What one nat means operationally.** The best single-snapshot test between the twins is right
72.7 % of the time at one nat. The other thresholds give 58.2 % (0.1), 62.5 % (0.25), 67.0 % (0.5),
79.6 % (2) and 87.3 % (4). One nat is a convention for "a single look tells the two sides apart
about three times in four", and nothing more.

**W1c. Benchmark against Ψ (Rosas et al.), exact for N = 16…256 on Curie–Weiss Glauber
dynamics.** The time step is one sweep, and the lumped chain is on `(s_i, M)`.
- Ψ = I(M_t; M_t+1) − Σ_i I(s_i,t; M_t+1) is negative at every N and every K in 0.5–1.8. Its
  largest value falls from −0.10 at N = 16 to −0.14 at N = 256. Ψ never switches on, because the N
  parts double-count their shared information, which is the redundancy problem large systems are
  known to have.
- The redundancy-corrected form (MMI, adding back N − 1 copies of the shared part) is positive
  everywhere (at least 0.18 nats), so it switches on everywhere.
- Neither locates the transition. The one-nat twin criterion does: N*ε² → 0.84.
- The one-nat-beyond-shuffled-parts criterion `C(N, K) = 1` fires at K = 0.958, 0.867, 0.822,
  0.801, 0.788 for N = 16…256. Its large-N limit is the Gaussian value K = 1 − 1/r with
  r − ln r = 3 (K ≈ 0.78), where the susceptibility is 4.5 times the independent value. That
  criterion grades order; it does not place the critical point.
- Causal Emergence 2.0 (Hoel 2025) needs the micro transition matrix, so it was not computed
  beyond tiny N.

## Aim 10 (study AF): the arrow floor on the colloid with no fitted model

Data: the rotating optical trap and two equilibrium double-well traces (Argun et al. 2020), as in
study PC1.

- **Tests.** The sign of the net winding over L steps, and a held-out 8-sector Markov log-ratio.
- **Accuracy.** A one-sided 95 % Wilson lower bound is used for every accuracy.
- **Model-free lower bounds on Σ.** The TUR on the winding current, and the KL rate of sector
  transitions. Both can only lie below the true Σ.

**Nulls.** The double-well traces give accuracies of 0.50–0.57 and a floor of 0 at every L. No false arrow.

**The floor read backwards is the best model-free entropy bound at short windows.**

| L | floor | TUR bound | sector bound | AR(1) model Σ |
|---|---|---|---|---|
| 1 | 0.035 | 0.013 | 0.019 | 0.073 |
| 4 | 0.095 | 0.039 | 0.077 | 0.292 |
| 8 | 0.128 | 0.073 | 0.154 | 0.584 |
| 512 | 2.20 | 4.63 | 9.86 | 37.4 |

Up to L = 4 the floor beats both standard model-free bounds. Beyond that the sector bound is tighter.

**Consistency.** Every floor lies below the model Σ of study PC1 (0.0730 nats per step), so there is
no contradiction. In 8 of 12 windows, the model-free bounds alone already exceed the floor, so the
floor is verified there with no model. In the other 4 windows the bounds are too loose to decide,
which is not a violation.

**90 % accuracy** comes at L = 512 (winding test 94.4 %). The model-free bound there is 9.9 nats,
far above the 1.758-nat floor. Real colloid data pay far more than the minimum.

## Aim 7 (study IC): does inertia let a clock beat the counting ceiling?

**Setup.** A Brownian particle with mass m in a tilted washboard, `V = −3 cos x − F x`, with
γ = k_BT = 1. The grid is m = 0–32 and F = 0.5–9 (100 cases, 2,000 particles each). Inputs:
σ = F J, and `R = J²/(Dσ)`. With R defined this way, `N_T → sqrt(R Σ/4π)`, and the overdamped
TUR says R ≤ 1.

- **Overdamped (m = 0).** R ≤ 0.80 in every case, as the TUR requires.
- **Inertial, running state.** R rises above 1 in 6 cases by more than 2 standard errors. The
  largest is 1.18 ± 0.03 at m = 32, F = 4.5, so `N_T` is at most about 9 % above the overdamped
  ceiling. The excess orders weakly with the running memory `m J/γ` (Spearman 0.47) and not with
  the well quality `sqrt(m V0)/γ` (0.12).
- **Locked state and near the depinning transition.** R ≪ 1, because diffusion is giant there.

**Reading.** Inertia alone buys little time. The 2Q gain of row C2″ needs a sharp resonance, not
just mass. A single ceiling for all clocks must carry a resonance factor; mass in a running state
adds at most about 18 % to R in this family.

**Caveat.** Euler–Maruyama with dt = 0.002–0.005 and finite T; a biased D at the percent level
cannot be excluded.
