# Study PC1: the time count in physical systems with known dissipation — results

Pre-registration: [PHYSICAL_CLOCKS_PREREG.md](PHYSICAL_CLOCKS_PREREG.md) (commit `2ea5ef6`, 07:35 UTC 2026-12-10, and Amendment A1 `48bf095`, 07:36 UTC, both before any statistic). Code: `nprime/physclocks.py`, figures `nprime/physclocks_figs.py`, tests `tests/test_physclocks.py`, CI `.github/workflows/physclocks.yml`. Reproduce: `nprime physclocks --out pc1 --figs pc1/figs` (about 15 s after a 25 MB download from GitHub). Results: [`docs/results/PC1_physical_clocks.json`](../results/PC1_physical_clocks.json). Figures: [physical-clocks/](physical-clocks/).

## Summary

| | Claim tested | Result | Verdict |
|---|---|---|---|
| H1a | TUR for a driven colloid's winding counter, q = J²T/D ≤ Σ | q/Σ = 0.11–0.13 at every T (95 % upper limit ≤ 0.51); also ≤ 0.70 against a model-free lower bound on Σ | **pass** |
| H1b | Count never exceeds an ideal counter at the TUR limit | N_T / F(Σ) ≤ 0.954 (≤ 0.98 against the model-free Σ) | **pass** |
| H1c | η = N_T / sqrt(Σ/4π) ≤ 1.05 for Σ ≥ 4π | 1.098 at Σ = 15 nats, ≤ 0.93 from Σ = 22 nats on | **fail** (at one point; see faults) |
| H2 | N_T = 2 costs ≥ 26 nats (frontier 29.1) | 252 nats (235 with the sampled-path rate) | **pass** |
| H3 | 90 % sure of the direction at 2.8–3.8 nats (prediction 3.285) | 8.0 nats | **fail** |
| H4 | Direction learned ≥ 3× more cheaply than the time | half a bit about direction at 6.7 nats, about the time at 71 nats: ratio 10.6 (band 3–6 missed high) | **pass** (≥ 3) |
| H5 | Equilibrium records hold no time and no arrow | count: pass on all 5 records (max 1.123, ≤ 1.009 after 100 relaxation times); arrow: the "fixed high stiffness" record is clearly irreversible | **fail** (a, b); **pass** (c) |
| H6 | Atomic clocks beat the counter ceiling at nameplate power; all below 2Q | median η at the upper power: Galileo PHM 17.6, Galileo RAFS 18.9, GPS Rb 9.1, GLONASS Cs 2.2; max η 74 ≪ 2×10⁷ | **pass** |
| H7 | Galileo PHM > RAFS; GLONASS Cs lowest | pooled: PHM 1.9×10¹⁴ > RAFS 1.5×10¹⁴ > GPS Rb 7.4×10¹³ > GLONASS 2.6×10¹³ instants per day | **pass** (2024 file only; reversed in 2020, see faults) |

Verdict by the pre-registered rule: the counter-ceiling claims are **contradicted on criterion H1c only**, at the smallest entropy where that criterion applies; the TUR form (H1a), the exact frontier (H1b) and the price of two instants (H2) hold with a wide margin. The arrow-of-time number (H3) **fails** on these data, and the verification below shows why. The equilibrium null **fails** on one record because that record is not at equilibrium. The resonator claims (H6, H7) **pass**.

## D1. A colloid in optical force fields

Data: Argun, Thalheim, Bo, Cichos, Volpe, *Appl. Phys. Rev.* 7, 041404 (2020), trajectories in the DeepCalib repository. All rates per sample step.

**Rotating trap (non-equilibrium steady state).** The fitted linear model gives a relaxation time of 14.6 steps, a rotation of 0.051 rad per step and an entropy production of σ = 0.0783 k_B per step (0.0730 for the sampled path, cross-fitted between halves; the two halves give 0.0754 and 0.0812). A model-free estimate from transitions between eight angular sectors gives 0.0191 per step, a lower bound. The winding angle advances J = 0.051 rad per step; its precision q = J²T/D stays at 11–13 % of the TUR limit at every history length, so the particle's angle is an inefficient counter. Its count reaches N_T = 2 after 3,200 steps, when the trap has produced 252 nats: nine times the 29.1-nat frontier (Fig. `pc1_counter`).

**Arrow of time.** Using the exact log-ratio of forward and reversed path probabilities under the cross-fitted model, the sign test is right 75 % of the time at 2.3 nats, 84 % at 4.7 nats and 92 % at 9.3 nats; it crosses 90 % at 8.0 nats, against the predicted 3.285 (Fig. `pc1_arrow`). Half a bit about the direction costs 6.7 nats; half a bit about the time (N_T = √2) costs 71 nats. The ordering "direction before duration" holds, with a ratio of 10.6 rather than about 4.

**Equilibrium records.** Harmonic trap, double well (two traces) and the two fixed-stiffness controls: the count read from the displacement rises to 1.10–1.12 around a quarter of a relaxation time (below the free-diffusion value 1.142, because the trap bends the spreading) and falls to ≤ 1.009 after 100 relaxation times (Fig. `pc1_equilibrium`): a trapped particle forgets where in its history it is, as law L0 says. The arrow test stays at chance (≤ 3 % off at all lengths with ≥ 50 segments) for the harmonic trap, double-well trace 2 and (within two standard errors) double-well trace 1 and the low-stiffness record. The **high-stiffness record is irreversible**: the pair and triplet estimators give 0.0066 ± 0.0005 and 0.0139 ± 0.0016 nats per step, and the sign test reaches 87 % at 512 steps. Its autocorrelation (0.79, 0.42, 0.09, −0.13 at lags 1–4) is not that of an overdamped particle in a fixed trap, which decays as one exponential and is never negative.

**Switching trap (exploratory E1).** 47 cycles of about 1,800 steps; the position variance across the cycle ranges over a factor 10.3 (12.7 expected from the stiffness ratio). A single position reading tells apart N_T = 1.087 phases of the cycle (0.083 nats). The work done by the switches, 0.24 ± 0.28 k_BT per cycle, is too noisy to test the free-energy price ln N_T ≤ β⟨W_diss⟩.

## D2. Satellite atomic clocks

Two full days were usable: CODE MGEX 2024-05-07 (121 satellites, 129 receivers) and CNES/CLS MGEX 2020-06-25 (75 satellites). After the pre-registered screening, 197 satellite-days remain (one BeiDou satellite was dropped for a clock jump). One day of each clock tells apart (median):

| Clock | n | N_T (1 day) | timing residual rms | η at upper power (W) | η at lower power |
|---|---|---|---|---|---|
| Galileo passive H maser | 34 | 1.9 × 10¹⁴ | 0.09 ns | 17.6 (70 W) | 19.0 (60 W) |
| Galileo rubidium | 13 | 1.5 × 10¹⁴ | 0.12 ns | 18.9 (35 W) | 22.3 (25 W) |
| GPS rubidium | 62 | 7.4 × 10¹³ | 0.23 ns | 9.1 (39 W) | 15.2 (14 W) |
| GLONASS caesium | 44 | 2.6 × 10¹³ | 0.63 ns | 2.2 (80 W) | 2.8 (50 W) |
| BeiDou (type not public) | 37 | 1.1 × 10¹⁴ | 0.14 ns | – | – |
| Lab caesium 5071A (earlier study) | 1 | 1.2 × 10¹³ | – | 1.27 (50 W) | – |

Every clock type beats the classical counter ceiling sqrt(Σ/4π k_B), with Σ the whole power it draws dissipated at 293 K for a day (Fig. `pc1_clocks`). Three of 44 GLONASS clocks fall below it individually. No clock comes near the resonator bound 2Q (the largest η is 74; 2Q ≥ 2 × 10⁷). GPS by block (medians): IIR 5.2–7.1 × 10¹³, IIF 8.6 × 10¹³, III 1.9 × 10¹⁴. The values are lower bounds for the clocks: the residuals include orbit and clock estimation noise (tens of picoseconds) and the reference.

**Station clocks (exploratory E3).** 112 receiver clocks in the CODE file at 300 s (the analysis reference WAB2 excluded): N_T per day from 2.0 × 10¹² (10th percentile) to 1.3 × 10¹⁴ (90th); the best are BRUX (1.1 × 10¹⁵), MGUE, STJ3, STJO, OPMT and BOR1, several of them at timing laboratories. Station clock types were not looked up, so this is descriptive.

**Instrument floor (E4).** The Keysight 53230A counter measuring a common signal: 11 ps rms, N_T = 8.6 × 10¹⁴ over 15.5 hours. The laboratory instrument could certify more instants than any clock above produced.

## Verification

1. **Is the arrow failure in the data or in the prediction?** The fitted model was simulated at the same length and run through the identical pipeline: it crosses 90 % at 3.96 nats and gains half a bit about direction at 2.36 nats, close to the predicted 3.285 and 2.1. Turning the rotation down (×0.3, ×0.1) brings these to 3.62 / 2.17 and 2.45 / 1.82 nats. So the prediction is right for a system that obeys the model, and the trap's entropy per relaxation time (σ τ = 1.15 nats) is near the edge of the weak-drive regime but not the cause.
2. **The cause is the model.** If the model's log-ratio were the true path log-ratio, the fluctuation theorem would give E[e^{−Λ}] = 1 and variance = 2 × mean. On the data, E[e^{−Λ}] = 1.00 for single steps but 3.7 for 16-step segments and 49 for 64-step segments; the variance-to-mean ratio grows from 2.1 to 6.1; the per-step log-ratio has autocorrelation 0.35 at lag 1. The real particle has memory the linear Markov model does not capture (detector filtering, a delayed or nonlinear force field, or noise in the position). The sign test then uses a mis-specified statistic, and the "Σ" on its axis is the model's, not the system's. The prediction was not refuted; it could not be tested cleanly because the true path entropy of this system is not known.
3. **Is H1 safe from the same problem?** Yes in the direction that matters: the model-free sector estimate (0.019 per step) is a lower bound on the true entropy production, and the counter's precision stays below it (q/Σ ≤ 0.70; N_T ≤ 0.98 F(Σ)). So whatever the true Σ, the counter does not beat the TUR.
4. **Clock sensitivity.** Linear instead of quadratic detrending lowers ln N_T by 0.1–0.2 (all η still > 1 at group level); over 6 hours the ordering PHM > RAFS > GPS Rb > GLONASS is unchanged.
5. **Estimator checks** (unit tests): the Gaussian-mixture count gives 1.142 for free diffusion and < 1.02 for a trap after 500 relaxation times; the AR(1) entropy production equals 2w²/k for a rotating linear trap to 10⁻⁹; for data generated by the model, E[e^{−Λ}] = 1 within 0.1.

## Faults and dead ends

- **H1c was mis-specified.** Amendment A1 already noted that the ratio N_T / sqrt(Σ/4π) cannot stay below 1 at small Σ, because every count is at least 1 and the counter law carries an additive excess. The cut-off Σ ≥ 4π was too low: at Σ = 15 nats the ratio is 1.10 because N_T = 1.20 is still mostly the excess. The criteria that test the TUR itself (H1a, H1b) pass with a wide margin. By the letter of the rule the counter-ceiling claim is contradicted at that one point.
- **H3 could not be tested cleanly** (verification 1–2): the arrow statistic needs the true path probabilities, and the linear model fails the fluctuation-theorem check on these data. A model-free path-entropy estimator (for example from higher-order or neural estimators) would be needed; the sector estimator is too coarse to drive a sign test.
- **The "fixed high stiffness" control is not an equilibrium record.** Its negative autocorrelation and clear irreversibility suggest active feedback or filtering in the setup; the record cannot serve as a null. The other four equilibrium records pass.
- **The H5 arrow tolerance (± 3 %) did not scale with the number of segments.** At 96 segments one double-well trace reads 57.8 % (1.5 standard errors from 50 %); within two standard errors all four true-equilibrium records pass.
- **Pair statistics are blind in one dimension.** For a continuous 1D path every upward crossing of a bin edge is followed by a downward one, so the pair estimator gives almost exactly 0 for oversampled records (the harmonic trap: 0.0 to 10⁻⁷). A triplet estimator was added; it agrees.
- **Galileo clock types are dated.** The active clock (maser or rubidium) per satellite was taken from the service-centre page as read on 2026-12-10. In the 2020 file the satellites listed as rubidium E04, E09, E14 and E19 show maser-like stability (Allan deviation 0.6–1.0 × 10⁻¹⁴ at 10⁴ s), so on that day several of them were probably running on their maser. This is why the 2020 file alone reverses H7. A per-day clock history would fix it.
- **One clock file was truncated.** The CNES/CLS 2023-06-28 file in the GitHub copy holds only a few epochs; all 77 satellites fail the 95 % rule and the day is lost.
- **Power is nameplate, not measured.** Satellite clock powers are datasheet maxima (GLONASS is an assumed range); η scales as P^(−1/2), so a factor two in power moves η by 1.4. All group conclusions hold over the stated ranges.
- **Clocks are measured against other clocks.** Each satellite residual includes the orbit/clock estimation noise and the reference; the counts are lower bounds for the clock itself.
- **Not done:** E2 (growth exponent against the Allan slope) was skipped as a property of the estimator; station clock types were not looked up.

## What this adds to the flagship paper

- The thermodynamic price of a counter's instants holds on a real driven colloid, by a wide margin and even against a model-free entropy bound.
- A real colloidal counter is an inefficient clock: 252 nats for two instants, nine times the frontier.
- Atomic clocks in orbit tell apart 10¹³–10¹⁴ instants a day, 2–19 times the counter ceiling at their full power draw, with masers best and caesium worst, consistent with the resonator law (no counter ceiling, bounded by 2Q).
- The arrow-of-time threshold (3.3 nats) is confirmed only in simulation of the fitted model; on the data the test is limited by not knowing the true path entropy. This is a limit of the measurement, stated as such.
