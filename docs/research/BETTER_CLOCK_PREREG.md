# Study BC1: can the time-count theory design a better clock? (pre-registration)

Author: Nihal Vellaramkallingal Sulaiman, Independent Researcher. Registered 14 December 2026,
before any of the computations below were run. Results will go in `BETTER_CLOCK.md` and
`docs/results/BC1_better_clock.json`; every hypothesis is reported, failures included.

## Question

The theory (`TIME_THEORY.md`) measures a clock by its quantity of time `N_T = exp I(t; X_t)`, the
number of instants of a run that the clock's own state can tell apart. For overdamped (classical
jump) clocks the registered ceiling is `N_T ≤ F0 + sqrt(Σ/4π)` (C2′, F0 = 1.14218, Σ the total
entropy produced, nats). "Better" here means **more instants per nat of entropy**, i.e. a larger
ceiling share `s = 4π (N_T − F0)² / Σ` (s ≤ 1 for every classical clock tested so far; largest 0.68).

## Prior art (credited, not claimed)

* Barato and Seifert, PRX 6, 041053 (2016): classical (Brownian) clocks, precision `R ≤ Σ_tick/2`.
* Erker et al., PRX 7, 031022 (2017); Pearson et al., PRX 11, 021029 (2021): accuracy grows linearly with
  entropy per tick, measured in a membrane clock.
* Pietzonka, PRL 128, 130606 (2022): pendulum (inertial) clocks break the TUR.
* Woods, Silva, Pütz, Stupar and Renner, PRX Quantum 3, 010319 (2022); Dost and Woods (2023): quantum
  clocks reach `R ~ d²` against `~d` classically.
* **Meier, Minoguchi, Sundelin, Apollaro, Erker, Gasparinetti and Huber, Nature Physics (2025),
  "Precision is not limited by the second law of thermodynamics"**: a ring of spins with coherent
  transport and a single dissipative link; precision grows exponentially with entropy per tick. The
  coherent-escapement design below is of this type. It is not new.
* Prech, Johansson, Nyholm, Landi, Verdozzi, Samuelsson and Potts, PRX (2025): clock uncertainty
  relation; the optimal time estimate sums the expected waiting times of the observed states
  (full-state reading).

What this study adds: the clocks are scored with the theory's own count and its registered ceiling,
with total entropy (not entropy per tick), and the theory's laws are turned into four design rules whose
predictions are tested here.

## The design (from the theory)

The theory says (C1, C2, C3, C4): steady dissipation buys instants only through a counter (square root),
bounded memory buys them only by relaxing, and stamped records give a linear law. The design rules:

1. **Pay only at the escapement.** Keep the motion between ticks free of dissipation (coherent), and
   spend entropy only on the irreversible tick, so the counter's noise per tick is not set by the
   entropy per tick.
2. **Spend the right amount per tick.** For a fixed total budget Σ, the count is
   `N_T² ≈ n R / 2π` with `n = Σ/σ` ticks of cost `σ`. Classical clocks gain from cheaper ticks
   (R ≤ σ/2), so their best σ is as small as possible. A coherent clock's `R(σ, d)` saturates at a
   size limit, so the best σ is finite: just enough to make backward ticks rare.
3. **Read the whole state (vernier).** Between ticks the excitation's position tells the time inside the
   tick, so the count first grows linearly (record-like, law L2) and turns to the square-root law (L1)
   once the accumulated jitter passes one tick.
4. **Combine currencies.** A clock that holds two independent parts (one good at short times, one at long
   times) holds at least the better part's count (S-E), and the optimal combination predicts its count
   from the parts' noise alone.

## Models (simulation)

Units: hopping scale λ = 1 (quantum), forward rate 1 (classical). Exact computation, no sampling: the
clock restarts in a pure state after every tick (site 1 after a forward tick, site d after a backward one),
so the process is semi-Markov with two reset types. The joint law of (tick count K, site j) at time t is
obtained exactly by a Fourier transform over the counting field and time (damped FFT, errors < 1e-8,
checked by doubling grids). Readouts: counter `K`, and full `(K, j)` with the site read in the site basis.

* **Q (coherent escapement)**: single excitation on a chain of d sites, `H = Σ_k J_k (|k⟩⟨k+1| + h.c.)`,
  closed into a ring only by the dissipative link: forward tick `L+ = sqrt(γ) |1⟩⟨d| ⊗ (K → K+1)`,
  backward `L− = sqrt(γ e^{−σ}) |d⟩⟨1| ⊗ (K → K−1)` (local detailed balance, σ nats per net tick).
  Couplings: Krawtchouk `J_k = sqrt(k(d−k))/2` (perfect state transfer) and uniform `J_k = 1/2`.
  Optional dephasing rate κ on every site. γ is chosen per (d, σ, couplings) to maximise the single-tick
  precision R by a scan (this uses tick statistics only, not N_T).
* **C (classical ring)**: d states, all links forward rate 1, backward `e^{−σ/d}` (the optimal way to
  spend σ per cycle in a uniform ring), tick on the link d → 1.

Entropy: `Σ(T) = σ E[K_T] + ΔS`, ΔS the Shannon entropy change of `(K, site)` (conservative: it raises the
ceiling). Dephasing is counted as zero entropy (it favours the quantum clock; κ results are degradation
tests only, never ceiling tests). Classical: Σ is the exact Schnakenberg production.
Runs: n ≈ 200 ticks unless stated. R = J/(2D) from the exact counter law at long times.

## Hypotheses (simulation)

* **H1 (the coherent clock beats the counting ceiling).** Q, Krawtchouk, κ = 0, d = 16, σ = 6 nats,
  n ≥ 150 ticks, counter readout: share `s ≥ 2`. The classical ring with the same d and σ: `s ≤ 0.7`.
  Fails if s < 2 for Q, or s > 1 for C.
* **H2 (size buys precision).** At σ = 12 (backward ticks negligible), R of Q-Krawtchouk grows as `d^a`
  over d = 8, 16, 32, 64 with `0.7 ≤ a ≤ 1.6`. Classical ring at the same σ: `R ≤ σ/2` for every d
  (Barato–Seifert, a check).
* **H3 (finite best tick cost).** At fixed total budget Σ = 2000 nats and d = 8, 16, 32, the count of Q is
  largest at an interior σ* in (1, 20) nats, and σ* does not decrease with d. Classical ring: the count at
  fixed Σ is largest at the smallest σ tried (0.25 nats) for every d.
* **H4 (coherence is the resource).** Q, d = 16, σ = 6: the share falls monotonically as κ rises over
  κ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1, 3}, and is below 1 at κ = 3.
* **H5 (vernier).** Q, d = 16, σ = 8: full readout over the first 5 ticks holds at least 3× the instants of
  the counter readout; the ratio falls below 1.3 once the run is long enough that the counter's
  accumulated jitter `sqrt(n/R)` exceeds 2 ticks.
* **H6 (two laws, one crossover).** For the counter readout of Q (d = 16, σ = 8), `N_T(n)` grows with
  local exponent ≥ 0.8 while `n < R/10` and with exponent in [0.4, 0.6] once `n > 3R`, and
  `N_T / (F0 + sqrt(nR/2π))` lies in [0.85, 1.15] at the largest n computed with n > 3R.
* **H7 (uniform couplings are worse).** At d = 32, σ = 12, uniform couplings give smaller R than
  Krawtchouk couplings.

## Hypotheses (public clock data)

Data: AllanTools test records (Wallin et al., github.com/aewallin/allantools, commit cb1db07): HP 5071A
caesium beam 1 PPS vs H-maser (6.4 d), GPS receiver 1 PPS vs H-maser (2.8 d), 10 MHz OCXO frequency vs
H-maser (5.6 h). Already used by study Q1 (same loader). N_T from the time-error structure function as in
`clockdata.py` (Gaussian readout). Records are not simultaneous; the noise records are independent, so a
steered clock is built exactly as a linear filter of the two measured error records: `x_c = h_lo * x_long +
(1 − h_lo) * x_short` (complementary first-order filters, time constant τ_c).

* **D1 (design rule 4 with real noise).** τ_c is fixed in advance as the crossing of the two clocks'
  Allan deviations, computed on the first half of each record. On the second half, over a horizon
  T = 5 h, the steered OCXO+caesium clock holds more instants than either clock alone (by any margin),
  and its count is within ±25 % of the count forecast from power-law noise models fitted to the first
  halves.
* **D2 (same with GPS as the long-term part):** the steered OCXO+GPS clock beats both parts at T = 5 h.
* **D3 (laws in real clocks).** For each clock, the local growth exponent of `N_T(T)` lies in [0.8, 1.1]
  where white phase noise dominates (Allan slope ≈ −1) and in [0.35, 0.65] where white frequency noise
  dominates (slope ≈ −1/2): the linear and square-root laws of the theory, read from real noise.
* **D4 (price per instant).** Instants per nat: steered OCXO+caesium against caesium alone at wall power
  (Σ = P T / k_B T_room). Prediction: the steered clock's share is *higher* than the caesium's alone
  (the OCXO's extra 2 W buys more than it costs) at T = 5 h.

## What would count against the theory's design rules

H1 or H3 failing would mean the theory's ceiling and rule 2 do not separate coherent from classical
clocks as claimed. H6 failing would mean the two laws (linear records, square-root counters) do not
describe one clock. D1 failing would mean the combination rule cannot be used for design with real noise.

## Amendment A1 (14 December 2026, 20:11 UTC (commit time), before any N_T computation)

Design step finding, from exact tick moments only (mean and variance of the first tick time, no N_T):
both registered coupling families make poor clocks. At σ = 12 and the best γ, Krawtchouk couplings give
single-tick precision R0 = 0.59 (d = 8), 0.057 (d = 16), 5e−6 (d = 32): the perfect-transfer chain has
eigenstates with exponentially small weight on the sink site (binomial end amplitudes), so part of the
excitation stays dark for a very long time. Uniform couplings give R0 = 0.49, 0.21, 0.10 (reflection at
the sink). Both are below even the classical ring. H1, H2, H5, H6 and H7 are therefore expected to fail as
registered; they will be run and reported as registered.

Added (secondary, post hoc design): family **opt**, couplings optimised for R0 at σ = 12 (Meier et al.
also optimised their couplings numerically). Parametrisation: the first three and last four links free,
the bulk interpolated through five knots, plus γ; Nelder–Mead then L-BFGS, each size warm-started from
the previous one. Optimisation uses tick moments only. A first check gives R0 = 35 (d = 8) and 91
(d = 16). The opt family is tested on H1, H3, H4, H5 and H6 with the thresholds unchanged. H2 for opt is
**not** a blind test (R0 is the optimisation target) and is reported as descriptive only. For every σ
other than 12 the couplings stay fixed and only γ is rescanned.
Classical R is the exact ring value `d tanh(σ/2d)` (the first-tick R0 used in the code for the classical
ring counts backward ticks as ticks and is not the counter precision).

## Amendment A2 (14 December 2026, before any clock data were loaded in this study)

The OCXO record is 19,985 s long, so its second half is 9,992 s (2.8 h), shorter than the registered
5 h horizon. Study Q1's rule (horizons at most a quarter of the record, because detrending biases long
lags) allows at most 2,500 s. D1, D2 and D4 therefore use horizon **T = 2,400 s** on the second halves.
Nothing else changes. The forecast in D1 uses power-law noise models (white PM, flicker PM, white FM,
flicker FM, random-walk FM; non-negative least squares on the first-half Allan variances, bandwidth
0.5 Hz), propagated through the same first-order steering filter.
