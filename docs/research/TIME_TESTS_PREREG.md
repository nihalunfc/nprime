# Study TT: thirteen tests of the entropy–time theory (pre-registration)

Registered 2026-12-14 (UTC, see the commit time of this file) before any computation or data
for the tests below was run or opened. Author: Nihal Vellaramkallingal Sulaiman, Independent Researcher.

The theory under test is the one stated in `docs/research/TIME_THEORY.md` (axioms A1–A4, laws C1–C4,
R1–R3, S-A–S-E, P-1–P-3, Q-1) and in the paper *How much time is there?* (Zenodo 10.5281/zenodo.24982418).
Notation: `N_T = exp I(t; X_t)` with `t` uniform over the history (Monti and ten Wolde 2016; Monti,
Lubensky and ten Wolde 2018 use the same quantity for biochemical clocks); `Σ` = total entropy production
in nats; `F0 = 1.14218`.

Every test ends in one of four verdicts: **works** (all registered criteria met), **fails** (a registered
criterion is missed), **partial** (some met, some missed), **limit** (could not be run as registered, with
the reason). Results that were not registered here are labelled *post hoc*. Every failure is published.

---

## TT1. The sharp counting ceiling `N_T ≤ F0 + sqrt(Σ/4π)` (conjecture C2′)

Setting: current `K_t` of a finite Markov jump process started in its steady state, readout `K` or
`(state, K)`, exact (not sampled) distributions.

Search: (a) every 2-, 3- and 4-state ring and every complete 3-state graph with rates on the grid
{0.1, 0.3, 1, 3, 10}, current counted on one edge or on all edges, lengths T ∈ {0.5, 1, 2, 5, 10, 20, 50};
(b) at least 200 adversarial climbs (Nelder–Mead on log-rates, 3–5 states, random graphs) maximising
`N_T − F0 − sqrt(Σ/4π)` and, separately, the share `4π (N_T − F0)² / Σ`;
(c) boundary probe outside the conjecture's stated scope: non-steady starts, with Σ counted in full
(housekeeping + non-adiabatic).

* **H1a.** No steady-start case violates the ceiling. One violation, confirmed at doubled time resolution and
  doubled K truncation, refutes C2′.
* **H1b.** The largest share `4π (N_T − F0)² / Σ` found stays below 1 (the earlier search reached 0.68).
* **H1c** (boundary, low confidence). With a non-steady start and Σ counted in full the ceiling still holds.

## TT2. Quantum relaxation price

Setting: Lindblad (GKSL) dynamics with a unique fixed state σ; history ensemble `{ρ_t}` with t uniform;
the time count is the Holevo bound `e^χ` (every measured readout is at most this).
Theorem expected (monotonicity of relative entropy + Ohya–Petz radius): `χ ≤ mean_t D(ρ_t‖σ) ≤ D(ρ_0‖σ)`.

Ensembles: 1000 random qubit and qutrit Lindbladians; spin chains (XXZ, N = 3–5) with dephasing and
boundary amplitude damping; matched classical controls (detailed-balance and driven rate matrices of the
same dimension, with p_0 drawn the same way).

* **H2a.** Zero violations of the quantum relaxation price.
* **H2b.** Coherence buys instants only the way a classical probability current does: binned by
  `D(ρ_0‖σ)`, the largest `χ / D(ρ_0‖σ)` reached by quantum dynamics exceeds the best classical
  detailed-balance value, and is within 10 % of the best classical driven (non-detailed-balance) value of
  the same dimension. A quantum excess above 10 % in any bin fails H2b.

## TT3. Non-Markov and hidden memory

* **H3a.** For a hidden readout `Y = f(X)` of a finite Markov chain, the full-state price
  `ln N_T(Y) ≤ D(p_0‖π)` holds in every case (data processing). Zero violations in 600 random cases.
* **H3b.** The *visible-only* price `ln N_T(Y) ≤ D(q_0‖fπ)` (computed from the readout alone) fails in at
  least one of the same 600 cases. (A prediction that a naive form of the law fails.)
* **H3c.** For a visible counter driven through hidden states (a ring of k hidden states per visible
  step, k = 1–6), the ceiling holds with the true Σ, and fails in at least one case when Σ is replaced by
  the Markov estimate from visible steps only, `Σ_vis = (n₊ − n₋) ln(n₊/n₋)`.
* **H3d.** Heavy-tailed renewal counter (Pareto waiting times, tail index α, steps ±1 with bias):
  the growth exponent of `N_T` in T is 0 for α < 1 (the count saturates), `1 − 1/α` for 1 < α < 2, and
  1/2 for α > 2. Measured on T = 10²…10⁵ with ≥ 2 × 10⁵ paths for α ∈ {0.5, 0.8, 1.3, 1.6, 3};
  each fitted exponent within ±0.07 of the prediction.

## TT4. Relativity: is `N_T` the same for every observer?

* **H4a.** Constant relative velocity (a linear map between times): the count is identical (difference
  below 1e-12 in the computation).
* **H4b.** Clocks with varying rate (Galileo E14/E18 eccentric orbits, e = 0.16; GPS, e ≈ 0.01; the
  Hulse–Taylor pulsar, e = 0.617): the coordinate-time count lies inside the sandwich
  `ln N^p ≤ sup(p/q) ln N^q` of study R1, and the relative difference is below 1e-5 for every case.
* **H4c.** A clock falling into a Schwarzschild black hole, seen by a distant observer over coordinate
  time `[0, T_far]`: as `T_far → ∞`, the distant count tends to 1 while the clock's own count is finite
  and fixed. (Uniform coordinate time piles up at the frozen image.)
* **H4d.** Event counts read at a meeting (twin paradox) are invariant; the twins' own counts differ by the
  ratio of their proper times in the counter law.

## TT5. Atomic and optical clocks

Published stability `σ_y(τ)`, line quality factor Q and power for at least eight clocks
(caesium fountain, hydrogen maser, rubidium, chip-scale atomic, Sr and Yb optical lattice, Al⁺ ion,
quartz). `N_T` over one day from the timing error (`N_T ≈ T / (sqrt(2πe) σ_x(T))`, white-FM
extrapolation where needed); Σ = P·T / k_B T_room.

* **H5a.** Every clock with Q > 10⁴ exceeds the overdamped counting ceiling (`η = N_T / sqrt(Σ/4π) > 1`),
  as the resonator law (C2″) allows.
* **H5b.** No clock exceeds the resonator ceiling `N_T ≤ sqrt(2Q · Σ / 4π)`.
* **H5c.** Across clock types, `η` rises with Q (Spearman ρ > 0.6).

## TT6. Molecular motors

Published mean velocity, step size, randomness parameter r and free energy per step Δμ for at least five
motors (kinesin-1, myosin V, F1-ATPase, dynein, a polymerase where available). Counter law:
`N_T² / (Σ/4π) = 2 / (r Δμ)` per step (TUR form).

* **H6a.** Every motor obeys the ceiling (`r Δμ ≥ 2`).
* **H6b.** The median share of the ceiling used lies between 0.05 and 0.6.
* **H6c.** The ATP needed for `N_T = 2` (making price, ≥ 29.1 nats) is between 2 and 100 ATP for every motor.

## TT7. Chemical oscillators running down

Stochastic chemical master equation (Gillespie) for the Brusselator and a three-variable Oregonator in a
closed vessel with a finite fuel reservoir (volume Ω = 100–1000), glycolysis (Sel'kov) the same way.

* **H7a.** The fixed-window count (window = 5 mean periods, readout = full molecule state without fuel)
  falls as the fuel runs down: Spearman ρ(window count, window index) < −0.8 in each model.
* **H7b.** Whole-run count obeys the relaxation price with the full state (fuel included): zero
  violations of `ln N_T ≤ D(p_0‖π)` across 50 runs per model, where computable.
* **H7c.** The coherence of the oscillation (ratio of oscillation frequency to decay rate of the
  dominant correlation mode, measured from the run) obeys the Barato–Seifert bound
  `|Im λ| / |Re λ| ≤ cot(π/M) tanh(A / 2M)` (Barato and Seifert, PRE 95, 062409, 2017) for a
  unicyclic M-state reduction of the cycle with affinity A, in every run. Expected to be loose.
* **H7d.** Public experimental traces (BZ or glycolytic NADH oscillations) reachable from this sandbox
  show the same decline. If none is reachable: **limit** for the data part.

## TT8. Brain, registered within-session test

Run by the companion study TC (`docs/research/TIME_CURRENCIES_PREREG.md`, fresh DANDI:000939 and
DANDI:000166), registered there before the data are opened. This log reports its verdict unchanged.

## TT9. Tree rings as natural records (linear law)

Data: ring-width series bundled with the dplR package (CRAN mirror on GitHub: `cran/dplR`), at least
three sites with ≥ 10 trees each.

Readout A (stamped records): a segment of w consecutive rings from one tree, dated against the master
chronology of the other trees (leave-one-tree-out, correlation of detrended indices). Lower bound on the
count from dating accuracy a: `ln N_T ≥ ln N − h(a) − (1 − a) ln(N − 1)` (Fano), N = possible years.
Readout B (counter): the ring count alone, with a missing/false-ring error rate ε = 0.01 per ring.

* **H9a.** With w = 50 the median dating accuracy is ≥ 80 % and `N_T / N ≥ 0.5`: the count is linear in N.
* **H9b.** The counter readout gives `N_T / sqrt(N)` constant within 20 % for N = 100…1000 (square-root law).
* **H9c.** The segment length at which `N_T / N` first passes 0.5 lies between 20 and 80 rings.

## TT10. Computers: the cost of an instant and of a reset

Published power and stability for a quartz watch crystal, a CPU time-stamp counter with its crystal, a
real-time-clock chip, and the Landauer erasure experiments (Bérut et al. 2012; Jun, Gavrilov, Bechhoefer
2014; Hong et al. 2016).

* **H10a.** No device or experiment goes below the floors: reset ≥ `k_B T ln N_T`; one bit erased
  ≥ `k_B T ln 2`; the first instant of a steady overdamped counter ≥ 29.1 `k_B T` (divided by 2Q for
  resonators).
* **H10b.** Erasure experiments sit within a factor 3 of `k_B T ln 2`; everyday devices pay more than
  10⁶ times the floor per instant.

## TT11. Black holes and cosmology

* **H11a.** The cosmology remark P10, "Planck times per Hubble time = sqrt(S_dS/π)", is an algebraic
  identity of the de Sitter entropy and so not a test. (Expected verdict: fails as a prediction.)
* **H11b.** For GW150914 and GW250114, the ringdown read as a clock (published f, τ, ringdown SNR) has
  `N_T` far below `F0 + sqrt(ΔS_area/4π)` with ΔS the published horizon-area increase. Expected margin
  more than 60 orders of magnitude, so the test cannot constrain the theory (registered as weak).
* **H11c.** A black hole read as a Hawking-quantum counter obeys the counting ceiling with a share
  between 0.2 and 1.

## TT12. Equilibrium and stationary nulls

* **H12a.** Any stationary process read at the present instant only has `N_T = 1` exactly, reversible or
  not (exact chains, 500 random).
* **H12b.** Estimated on finite equilibrium samples (Ising Monte Carlo, harmonic-trap Langevin) with the
  shuffle bias correction, `N_T` lies in [0.99, 1.01].
* **H12c.** Real equilibrium trap data (DeepCalib harmonic-trap series, GitHub `softmatterlab/DeepCalib`),
  readout = position: corrected `N_T ≤ 1.01`, including the trap flagged irreversible in study PC1.
* **H12d.** Readout with history (displacement from the start): free diffusion gives ≤ 1.142 (P1); a trap
  gives a smaller saturating value.

## TT13. The prime clock above 10¹⁴

Forecasts registered on 8 December 2026 (`PRIMECLOCK_1E13_PREREG.md`, part 2), unchanged:
10¹⁵: 0.70073 ± 0.00010; 10¹⁶: 0.69832 ± 0.00020; 10¹⁸: 0.69422 ± 0.00040; P9 bands 10¹⁵: 0.7000 ± 0.0014,
10¹⁸: 0.6934 ± 0.0019.

Route: an exact sieve to 10¹⁵ takes about 65 hours here and is not run. Instead, published complete
prime-gap histograms at these heights (Oliveira e Silva, Herzog and Pardi, Math. Comp. 2014, and the
tables on the author's site) give `N_T` exactly through `ln N_T = ln(N−2) − (1/(N−2)) Σ g ln g`
summed over gaps with their counts. The value at 10¹⁴ (0.703472) must be reproduced from the same tables
first. If complete histograms are not reachable: **limit**.

* **H13a.** Each computed height falls inside its part-2 band.
* **H13b.** Each computed height falls inside its P9 band where P9 named it.

---

## Decision rule

Every criterion above is reported, pass or fail. Changes to a test before its data are opened go in a
dated amendment below; anything decided after is post hoc.

## Amendment 1 (2026-12-14, before any TT1 output was seen)

TT1 grid: 4-state rings use rates {0.1, 1, 10} (the five-value grid is 390,625 rate sets). Because `N_T`
and Σ depend on the rates only through `W·T`, cases with `max rate × T > 100` are skipped (they repeat a
slower-rate case at a shorter length). Screening uses 120 time points; cases with margin below 0.005 are
recomputed at 480 points with a doubled K window, and only the recomputed value decides H1a. A first
quick run was stopped for speed before it printed any result.

## Amendment 2 (2026-12-14, TT13, before the prime-clock value at 4 × 10¹⁸ was computed)

The published per-gap histograms at 10¹⁵, 10¹⁶ and 10¹⁸ are not reachable from this sandbox (the
author's site sweet.ua.pt is outside the allowed network). The one complete histogram that is reachable
is Oliveira e Silva's table of N(g), the number of gaps of each size g among all primes below
4 × 10¹⁸ (last update 7 April 2012), mirrored on GitHub (`mckoss/prime-scanner`,
`oeis/sources/oliveira-silva-gaps.txt`). Its counts were downloaded; `N_T` has not been computed.
The registered heights 10¹⁵, 10¹⁶, 10¹⁸ stay open. Forecasts for N = 4 × 10¹⁸, fixed now:

| forecast | value at 4 × 10¹⁸ | refuted if outside |
|---|---|---|
| A. frozen P9 code (`quantity_predictions.prime_forecast`, inputs to 4 × 10⁹) | 0.69237 ± 0.00198 | 0.69039 .. 0.69435 |
| B′. the registered method-B points 10¹⁴ .. 10¹⁸ continued linearly in 1/ln N (derived, not itself registered) | 0.69319 ± 0.00040 | 0.69279 .. 0.69359 |

Statistic: `ln N_T = ln(N − 2) − (1/(N − 2)) Σ_g N(g) g ln g`, `π(N) = 1 + Σ_g N(g)`; the table's
gap count must reproduce π(4 × 10¹⁸) = 95,676,260,903,887,607 (published).

## Amendment 3 (2026-12-14, TT7, after a quick run with a small volume, before the full run)

The registration did not fix the estimator for the window count. A quick run (Ω = 100, 3 runs) used a
single-history estimator with circular-shift surrogates; it cancels any periodic structure and returned
counts near 1 for every window, so it cannot measure an oscillator. The full run uses the ensemble count
the theory defines: 200 runs from the same start (Ω = 300), windows of 5 mean periods, 40 moments per
window, readout = 12 quantile bins of X, I(moment; bin) minus a label-permutation surrogate. A second
quick run with this estimator (Ω = 100, 40 runs) was seen: the count drops to about 1 after the first
window in both models. H7a is unchanged. The Oregonator is not run.

## Amendment 4 (2026-12-14, TT1, before any TT1 result was seen)

The registered TT1 grid has 304,964 cases; a timing sample showed more than 2 s per case on this machine,
over 50 hours in all. The run was stopped before it wrote any result (it reports only at the end). The
grid is replaced by a seeded uniform random sample of 20,000 of its cases (numpy seed 2026), and the
adversarial part by 60 Nelder–Mead climbs of at most 150 evaluations each (two objectives alternating);
300 non-steady starts for H1c. H1a–H1c are unchanged.

## Amendment 5 (2026-12-14, TT1)

The slowness behind amendment 4 was thread oversubscription (each worker's linear algebra spawned threads on
four cores), not the cases: single-threaded, the 20,000-case sample ran in 56 s. The sampled run finished
(no violation; `TT1_ceiling_sample.json`). The originally registered specification is now run as well:
the whole grid of 304,964 cases, 200 climbs of up to 400 evaluations, 400 non-steady starts. Its result,
pass or fail, decides H1a–H1c.
