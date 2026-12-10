# Study PC1: the time count in physical systems with known dissipation — pre-registration

Written and committed **before any statistic was computed on the data sets below** (2026-12-10, about 2:40 AM ET / 07:40 UTC). Read so far: file names, array shapes and header lines (which satellites and stations a clock file holds, how many epochs), and the example notebooks that come with the colloid data (to learn the units and the published stiffness values). The AllanTools caesium, GPS and OCXO records were analysed in the earlier real-clock study (`nprime clocks`, results `Q1_real_clocks.json`); they are re-used here only as a reference and are marked as already seen. Results go in [PHYSICAL_CLOCKS.md](PHYSICAL_CLOCKS.md); nothing here is edited after the run except dated amendments.

## Question

The paper *How much time is there?* counts the quantity of time held by a system as N_T = exp I(t; X_t), with t uniform over a history of length T: the number of instants its state can tell apart. It makes quantitative claims that involve the entropy the system produces:

- the counter ceiling N_T ≲ sqrt(Σ / 4π k_B) for a counter (an overdamped current), from the thermodynamic uncertainty relation (TUR);
- the instant-price frontier: a steady counter needs at least 29.1 nats of entropy to reach N_T = 2;
- the arrow of time is learned before the time: 90 % confidence about the direction of a weakly driven trajectory at 2Φ⁻¹(0.9)² = 3.285 nats, half a bit about direction at about 2.1 nats but half a bit about the time only at about 8.0 nats;
- a system at equilibrium holds no time beyond its initial transient (law L0), and a freely diffusing particle read from its displacement holds exactly 1.142 instants;
- a resonator clock is not bound by the counter ceiling; it can beat it by up to 2Q.

This study tests these claims on open data from physical systems whose dissipation is known: a colloidal particle in optical force fields (equilibrium and non-equilibrium), satellite and ground atomic clocks, and laboratory oscillators.

## Data (fixed now)

**D1. Colloid in optical force fields.** A. Argun, T. Thalheim, S. Bo, F. Cichos, G. Volpe, "Enhanced force-field calibration via machine learning", *Applied Physics Reviews* 7, 041404 (2020); experimental trajectories in github.com/softmatterlab/DeepCalib, commit `bea01cc09413d9a19c5e23aad9e594fe879fea61`:
- `Data_Example1b.mat`: harmonic trap, 1D, 50,000 samples (equilibrium);
- `Data_Example2b.mat`: double-well potential, 2 traces × 99,000 samples (equilibrium);
- `Data_Example3b.mat`: rotational force field, 2D, 100,000 samples (non-equilibrium steady state with a circulating current);
- `Data_Example4b.mat`: trap switched between two stiffnesses (`x`, 99,218 samples) and the two fixed-stiffness controls `x_klow` (100,093) and `x_khigh` (39,000).
Positions in µm. All quantities below are computed per sample step, so the sampling interval and the friction coefficient are not needed: entropy production is computed in units of k_B from the fitted drift and diffusion.

**D2. Satellite atomic clocks** (final multi-GNSS clock products, 30 s, one day each):
- CODE `COD0MGXFIN_20241280000_01D_30S_CLK` (2024-05-07; GPS, GLONASS, Galileo, BeiDou, QZSS; station clocks at 300 s), via github.com/nav-solutions/data commit `ac313e643ca24e8f06bd6c280198b28c14d467a9`;
- CNES/CLS `GRG0MGXFIN_20201770000_01D_30S_CLK` (2020-06-25; GPS, GLONASS, Galileo), same commit;
- CNES/CLS `GRG0OPSFIN_20231790000_01D_30S_CLK` (2023-06-28), via github.com/FrancescoEC/Integrity_PPP_2024 commit `4a188675752002b1affea36f0905e2d81734c8d4`.

Clock type per satellite: Galileo active clock (PHM or RAFS) from the European GNSS Service Centre constellation page as read on 2026-12-10 (the active clock on the data days may differ; see faults); GPS block from the IGS satellite metadata SINEX (all GPS IIR, IIR-M, IIF and III satellites are counted as rubidium); GLONASS-M/K as caesium; BeiDou-3 and QZSS reported but not given a type. Steady power (wall power for the ceiling): Galileo PHM ≤ 60–70 W (Leonardo datasheet), Galileo RAFS < 35 W (Safran datasheet), GPS rubidium ≤ 39 W with its baseplate controller (Excelitas catalogue), GLONASS caesium 50–80 W (not published; assumed range). Environment 293 K.

**D3. Laboratory oscillators** (AllanTools test data, github.com/aewallin/allantools commit `cb1db078ba54c716edc30d7aae78c3e0164accb1`): caesium 5071A, GPS 1 PPS, OCXO (already seen), and the Keysight 53230A time-interval noise floor (new: the instrument floor).

## Estimators (fixed now)

**Colloid, model.** Overdamped linear Langevin dynamics in each force field: Δr = A r Δt + noise with covariance 2D Δt. For the rotational trap A is a 2×2 matrix (symmetric part = trap, antisymmetric part = rotation), D a 2×2 matrix; both fitted by least squares on the increments (Itô), after subtracting the mean position. Entropy production per step σ = Tr(A_aᵀ D⁻¹ A_a C), with A_a the part of A that is odd under time reversal (the part that does not satisfy A C = (A C)ᵀ) and C the stationary covariance; equivalently the mean log-ratio of forward and time-reversed path probabilities. **Cross-fitting:** parameters are fitted on one half of the trajectory and used on the other, and the two halves are swapped; reported values are averages over the two.

**Colloid, time count of the winding angle (the counter).** θ_t = unwrapped polar angle around the trap centre. Counter reading X_t = θ_t − θ_s within a window starting at s, t ∈ [0, T]. N_T(T) = exp I(t; X_t) computed exactly for a Gaussian conditional law X_t | t ~ N(J t, S(t)), with J the mean angular velocity and S(t) the measured variance of θ_{s+t} − θ_s over all window starts s (the mixture entropy computed numerically). The same estimator applied to free diffusion gives 1.142.

**Colloid, time count of the position (the null).** X_t = r_{s+t} − r_s with the same Gaussian-mixture estimator (1D or per axis); for an equilibrium trap this is the count held by a stationary system read relative to its start.

**Colloid, arrow of time.** Segments of L steps (L = 2^k). Statistic: path log-likelihood ratio Λ = ln P[forward]/P[reversed] under the cross-fitted model. Decision "forward" if Λ > 0. Accuracy a(L) over all non-overlapping segments of the held-out half; mean entropy Σ_L = σ L. Direction information I_dir = ln 2 − h(1 − a) nats.

**Clocks.** As in `nprime clocks`: X_t = t + x(t); per satellite and day, remove a quadratic (offset, rate, drift: standard for rubidium and maser clocks); structure function S(τ) of the residual; ln N_T = ln T − ⟨ln sqrt(2πe S(t))⟩_t. The record includes the orbit-and-clock estimation noise and the reference clock, so N_T is a lower bound for the satellite clock. **Screening (fixed now):** a satellite-day is used if ≥ 95 % of epochs are present and no step > 1 µs occurs; epochs whose residual is > 8 robust SDs (MAD) from a 2-hour running median are dropped. Counter ceiling ratio η_wall = N_T / sqrt(P T / (4π k_B T_env)) at T = 1 day.

## Predictions

- **H1 — counter ceiling (rotational trap).** η(T) = N_T(T) / sqrt(σ T / 4π) ≤ 1 for every T in the analysed range (upper end of the 95 % interval below 1.05). *Refuted* if the winding counter of a driven colloid holds more instants than its entropy production allows.
- **H2 — price of an instant.** The colloid counter reaches N_T = 2 only after Σ = σ T ≥ 26 nats (frontier 29.1 nats less 10 % for estimation error). *Refuted* below 26 nats.
- **H3 — arrow threshold.** The entropy Σ_L at which accuracy a(L) crosses 90 % lies in [2.8, 3.8] nats (prediction 3.285).
- **H4 — direction before duration.** Σ at which I_dir reaches half a bit (0.347 nats) is smaller than Σ at which ln N_T reaches half a bit, by a factor in [3, 6] (prediction about 4). Pass if the ratio is ≥ 3; the upper end is reported.
- **H5 — equilibrium holds no time.** For the harmonic trap, the double well and both fixed-stiffness controls: (a) arrow accuracy within 50 ± 3 % at every L with ≥ 50 segments; (b) σ consistent with 0 (|σ| < 2 standard errors from the two halves and a block bootstrap); (c) position count N_T(T) ≤ 1.142 + 0.03 for every T, and ≤ 1.05 for T ≥ 100 relaxation times (relaxation time = 1/|A| fitted).
- **H6 — resonators beat the counter ceiling.** Every atomic satellite clock type (Galileo PHM, Galileo RAFS, GPS Rb, GLONASS Cs) has median η_wall(1 day) > 1 at its upper nameplate power, and every clock has η_wall < 2 × 10⁷ (2Q with the lowest atomic-line Q, about 10⁷).
- **H7 — ordering.** Median N_T(1 day): Galileo PHM > Galileo RAFS, and GLONASS Cs lowest of the four typed groups.

## Exploratory (no pass/fail)

- E1 the switching trap (`x` in D1/4b): count the instants of the switching cycle the position tells apart, with the work done by the switching (½ Δk x² per switch) as the price.
- E2 local growth exponent d ln N_T / d ln T against minus the Allan slope (a property of the estimator for power-law noise; reported as a check).
- E3 station clocks in the CODE file (300 s), without clock types.
- E4 the Keysight counter noise floor: the largest N_T the measuring instrument could certify.

## Verdict rule

The counter-ceiling claims (H1, H2) are **supported** if both pass and **contradicted** if either is refuted. The arrow claims (H3, H4) and the equilibrium null (H5) and the resonator claims (H6, H7) are reported pass/fail each. All failures, gaps and estimator problems are reported in the results file under "Faults and dead ends".

## Amendment A1 (2026-12-10, 07:45 UTC, before any statistic)

While writing the code, before running it on any data: the ratio in H1 cannot be required to stay below 1 at every T. The exact count of any counter is at least 1 (1.142 for pure diffusion, and the counter law carries an additive excess of about 0.37), while sqrt(Σ/4π) falls below 1 when Σ < 4π ≈ 12.6 nats; the flagship paper's review (v1.1) already states that the TUR bounds the *growth law*, not the small-T count. H1 is therefore tested in the form the theory actually implies:

- **H1 (amended).** (a) the TUR itself for the winding counter, q(T) = J² T / D_θ ≤ Σ(T) = σ T (pass if q/Σ < 1.05 at its 95 % upper limit, for every T); (b) the count never exceeds the count of an ideal Gaussian counter with the TUR-saturating precision, N_T(T) ≤ F(Σ(T)), with F(q) the exact Gaussian-counter count (`clockdata.nt_counter_q`), again with 5 % allowance; (c) the original ratio η = N_T / sqrt(Σ/4π) is reported for Σ ≥ 4π, where it is meaningful, with the same pass rule η ≤ 1.05.

H2–H7 are unchanged. Note on notation: the earlier real-clock study reported the squared ratio η² = 4π N_T² / Σ; this study reports η itself and gives η² where it compares with that study.

## Note on times (added with the results, 2026-12-10)

The header above says "about 07:40 UTC" and Amendment A1 says "07:45 UTC"; both were written from the wall clock before committing. The git commit times are authoritative: pre-registration `2ea5ef6` at 07:35:40 UTC and Amendment A1 `48bf095` at 07:36:04 UTC, both before the first analysis run (about 07:38 UTC).
