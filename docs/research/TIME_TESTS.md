# Study TT: thirteen tests of the entropy–time theory (results)

Author: Nihal Vellaramkallingal Sulaiman, Independent Researcher. 14 December 2026.
Pre-registration: `TIME_TESTS_PREREG.md` (commit c0eea40, 06:13 UTC, before any computation; amendments 1–4
dated in the same file). Results: `docs/results/TT*_*.json`. Code: `nprime/tt*.py`
(`python -m nprime.<module> --out DIR`). Figures: `docs/figures/time-tests/`.

Verdicts: **works** (every registered criterion met), **partial**, **fails**, **limit** (not runnable as
registered). Anything not registered is marked *post hoc*.

## Summary

| Test | Question | Verdict | One line |
|---|---|---|---|
| TT1 | Sharp counting ceiling `N_T ≤ F0 + sqrt(Σ/4π)` | works | No violation in the whole registered grid (304,964 cases), 200 adversarial climbs or 400 non-steady starts; largest share of the ceiling used 0.60; the bound is tight only as Σ → 0 |
| TT2 | Quantum relaxation price | partial | Price holds in all 1,108 open quantum systems; coherence buys up to 7× more instants per nat of excess entropy than any classical chain of the same size (H2b failed) |
| TT3 | Hidden and long memory | works | Full-state price holds (0/600); visible-only price fails 9/600; ceiling with visible entropy fails 15/90; heavy-tail exponents 0.03, 0.21, 0.33, 0.49 vs 0, 0.23, 0.38, 0.50 |
| TT4 | Relativity of the count | works | Linear maps exact; orbit clocks differ by ≤ 4 × 10⁻⁸; a falling clock's count seen from afar tends to 1 (consistency checks, low risk) |
| TT5 | Atomic and optical clocks | partial | All within the resonator bound; η rises with Q (ρ = 0.93); quartz, OCXO and chip-scale clocks sit *below* the counter ceiling at wall power (H5a failed) |
| TT6 | Molecular motors | works | Five motors use 10–23 % of the ceiling; 3–10 ATP for two instants (literature values, not raw traces) |
| TT7 | Chemical oscillators running down | fails | The count falls, but within the first window, by phase diffusion, not with the fuel; Spearman −0.09 and −0.71 (needed < −0.8); price and coherence bound vacuous for irreversible kinetics; no experimental traces reachable |
| TT8 | Brain, within-session test | elsewhere (inconclusive) | Run by study TC (TIME_CURRENCIES.md): in 49 fresh sessions steady irreversibility never moved with the count, slow drift did; registered verdict inconclusive, no contradiction |
| TT9 | Tree rings, linear records law | partial | Dating reaches 83 % at 50 rings and 100 % at 90–100 rings in all 7 sites (linear law holds for long segments); Fano bound N_T/N = 0.19 at 50 rings (H9a failed); onset 20–90 rings (H9c failed at one site); counter readout gives the square-root law (H9b) |
| TT10 | Computers and erasure | works | No device below a floor; erasure experiments within 1.05–1.5× kT ln 2; a watch pays 10¹⁴ kT per instant, a CPU 10¹² |
| TT11 | Black holes and cosmology | partial | P10 is an identity, not a prediction; ringdowns sit 76 orders of magnitude inside the area ceiling (no constraint); the Hawking counter share is 0.67–1.33 (inconclusive) |
| TT12 | Equilibrium and stationary nulls | partial | Exact null holds; simulations 0.9997 and 1.00002; five of six trap records ≤ 1.01, one double-well record 1.016 (not significant, p = 0.13) |
| TT13 | Prime clock above 10¹⁴ | works (4 × 10¹⁸); limit (10¹⁵–10¹⁸) | Exact N_T/π(4 × 10¹⁸) = 0.693158 from the complete published gap histogram; both fixed forecasts hit (0.69237 ± 0.00198, 0.69319 ± 0.00040) |

## TT1. The sharp counting ceiling

Exact counts (tilted generator, inverse Fourier transform over the counter) for every case of the registered
grid: 3-state rings (equivalently complete 3-state graphs) with six rates on {0.1, 0.3, 1, 3, 10}, current on
all edges or one, 4-state rings on {0.1, 1, 10}, seven lengths, readouts K and (state, K): 304,964 cases.
None violated the ceiling at screening; the 39 cases with margin below 0.005 were recomputed at four times the
time resolution and a doubled K window, and all stayed below (smallest margin 0.0007, an unbiased 4-state
counter, Σ = 0, approaching F0 from below). The smallest margin grows with the entropy: 0.27 for Σ ≥ 1,
0.48 for Σ ≥ 5, 0.68 for Σ ≥ 20, 1.04 for Σ ≥ 100. Largest share `4π(N_T − F0)²/Σ`: 0.45 in the grid,
0.60 in 200 Nelder–Mead climbs on random 3–5-state graphs (smallest climb margin 0.0055). Non-steady starts,
Σ counted in full: 0/400 violations (smallest margin 0.15). An independent dense-generator computation
(expm_multiply, no Fourier step) reproduces the closest cases to 1 × 10⁻³ or better. H1a, H1b and H1c work.
The ceiling stays a conjecture: a search cannot prove it, but it is now tested on every small ring the grid
allows. A sampled first run (20,000 cases, 60 climbs; amendment 4) gave the same verdict.

## TT2. Quantum relaxation price

1,000 random qubit/qutrit GKSL generators plus 108 XXZ chain histories (N = 3, 4, 5, dephasing and
boundary damping). The Holevo count obeys `χ ≤ mean D(ρ_t‖σ) ≤ D(ρ_0‖σ)` in every case (H2a: 0 violations;
the theorem follows from the Ohya–Petz radius and monotonicity of relative entropy). The largest share used,
`χ / D(ρ_0‖σ)`, is 0.53.

H2b failed. Binned by `D(ρ_0‖σ)`, the best quantum share is 0.39–0.53 in six of ten bins, against at most
0.08 for classical chains of the same dimension, reversible or driven (including strongly driven rings with
affinity up to 60). Quantum beats reversible classical in 9/10 bins and stays within 10 % of driven classical
in only 1/10. Reading: a classical chain of 2–3 states cannot rotate its probability for long (its coherence
is capped by the Barato–Seifert bound `cot(π/M)`, and a 2-state chain cannot rotate at all), while a weakly
damped quantum state precesses through many distinguishable directions at the same excess entropy. The
relaxation price still holds; what fails is the claim that coherence has no advantage beyond a classical
current. The quantum advantage is per nat of excess entropy at fixed dimension, not a violation.

## TT3. Hidden and long memory

* H3a works: the full-state price `ln N_T(Y) ≤ D(p_0‖π)` holds in 600/600 hidden readouts.
* H3b works (a predicted failure): the visible-only price fails in 9/600, by at most 0.022 nats.
* H3c works: a counter driven through k hidden states obeys the ceiling with the true Σ (0/90) and breaks it
  with the visible Markov estimate in 15/90 (k = 3–8), by up to 2.6× the ceiling share.
* H3d works: N_T exponents for Pareto renewal counters (2 × 10⁵ paths, T = 10³–10⁵, KSG estimator on ranks):
  α = 0.5: 0.006; 0.8: 0.034 (predicted 0); 1.3: 0.211 (0.231); 1.6: 0.334 (0.375); 3: 0.493 (0.5).
  For α < 1 the count saturates: renewals with infinite mean waiting time are scale-free, so later moments
  look like stretched copies of earlier ones. *Post hoc:* at α = 0.5 the count approaches 1.14, the
  unbiased-counter constant F0, within 0.002 at T = 10⁵.

Lesson for the theory: every law must be stated with the entropy of the **full** state. Estimates from
visible transitions undercount Σ and can make a correct law look broken.

## TT4. Relativity

Consistency checks, low risk. Linear time maps leave N_T unchanged (difference 0). Periodic rate modulation:
the relative change of N_T is linear in the modulation (power 1.01), extrapolating to 6 × 10⁻¹³ (Galileo
E14/E18), 4 × 10⁻¹⁴ (GPS) and 3.5 × 10⁻⁸ (Hulse–Taylor), all inside the R1 sandwich. A clock falling from
10 r_s holds N_T = 2.76 in its own time; a distant observer sampling uniform coordinate time sees at most 2.55,
then 1.13 at T = 1000 r_s/c, 1.002 at 10⁵: the frozen image holds no time. Twins: own counts scale as
`sqrt(τ)` (ratio 1.29 for proper times 10 and 6 years); counts read at the meeting are invariant.

## TT5. Atomic and optical clocks

Published stability, power and line Q for nine clock types (several powers assumed, marked in the JSON).
N_T over one day ranges from 2 × 10⁵ (quartz watch) to 2.4 × 10¹⁷ (Sr lattice). H5b works: every clock is
10⁻⁴–10⁻⁷ of the resonator bound `sqrt(2Q)`. H5c works: η rises with Q (Spearman 0.93). H5a failed for three
clocks with Q > 10⁴: a watch crystal (η = 1.6 × 10⁻⁴), an oven quartz (1.3 × 10⁻³) and a chip-scale atomic
clock (0.036) tell apart fewer instants than an ideal overdamped counter would with their power. Reading: the
resonator law allows η > 1 but nothing forces it; these clocks spend most of their power on electronics and
ovens, not on the oscillation. Caesium beam 1.3, masers 19, fountains 8, optical clocks 4,000–6,000.
Conclusions do not change if any assumed power is off by 10×.

## TT6. Molecular motors

Literature randomness parameters and free energy per step (kinesin-1, myosin V, dynein, F1-ATPase,
RNA polymerase II). Share of the counting ceiling `2/(r Δμ)`: 0.10–0.23 (median 0.20); 3–10 ATP per two
instants. All three criteria met. Caveat: inputs are typical literature values, not refits of raw stepping
traces (the arXiv tables of Hwang and Hyeon 2018 were not reachable from the sandbox); kinesin raw traces were
analysed earlier (flagship real-clock section: 11–76 ATP from MINFLUX data, a stricter value).

## TT7. Chemical oscillators running down

Closed-vessel stochastic Brusselator and Sel'kov models (Ω = 300, 200 runs each, fuel reservoirs consumed).
Ensemble window counts: Brusselator 1.14 in the first window, then 1.00–1.006; Sel'kov 1.46, 1.10, 1.02,
then about 1.00. The count does fall, but almost all of it in the first five periods: noise dephases the
runs long before the fuel runs out, so later windows hold no shared time. H7a failed (Spearman −0.09 and
−0.71). H7b and H7c are vacuous for irreversible mass-action kinetics (infinite D(p_0‖π) and infinite cycle
affinity). H7d limit: no experimental BZ or glycolytic traces were found on reachable hosts. The Oregonator
was not run. The registered estimator was unspecified; amendment 3 records the switch from a single-history
estimator, which cancels periodic structure, to the ensemble count.

## TT8. Brain

Not run here; the registered within-session test is study TC (`TIME_CURRENCIES.md`): 49 fresh sessions (DANDI:000939, DANDI:000166), steady irreversibility never moved with the count, slow drift moved with it in every design, registered verdict inconclusive (one primary bar missed by 0.002), no contradiction of the theory.

## TT9. Tree rings

Seven ring-width sites from dplR (34–61 series each). Leave-one-tree-out dating of w-ring segments: median
accuracy at w = 50 is 0.83 (meets 0.8), and reaches 1.0 at every site by w = 100. The Fano lower bound on the
count is conservative: N_T/N = 0.19 at w = 50 (H9a needed 0.5, failed). The first w with N_T/N ≥ 0.5 is 20–90
rings (H9c failed at me044, 90). H9b works: a ring count with 1 % missed or doubled rings gives
N_T/sqrt(N) = 3.89–4.00 for N = 100–1000. So stamped records (pattern-matched rings) give a count that grows
with N, and an unstamped tally gives the square root, as the records law says.

## TT10. Computers and erasure

No device or experiment below its floor. Erasure experiments: 1.05× (feedback trap), 1.1× (colloid),
1.46× (nanomagnet) of kT ln 2. Everyday devices: a quartz watch spends about 10¹⁴ kT per instant, a CPU cycle
counter about 10¹² kT per stamped cycle, 10¹²–10¹⁸ times their floors. Literature values.

## TT11. Black holes and cosmology

H11a: P10's "Planck times per Hubble time = sqrt(S_dS/π)" is an identity (S_dS = π (t_H/t_P)²), so it was
never a test; it is withdrawn as a prediction. H11b: ringdowns of GW150914 and GW250114 hold N_T ≈ 13 and 62;
the horizon-area entropy gain allows 10³⁸ times more (76 orders in Σ). The area ceiling holds and says
nothing. H11c inconclusive: a Hawking-quantum counter uses 0.67–1.33 of the ceiling depending on the mean
energy per quantum (3–6 T_H), with Poisson statistics assumed.

## TT12. Nulls

H12a exact (max ln N_T 2 × 10⁻¹⁵ over 500 chains). H12b: Ising magnetisation 0.9997, Langevin 1.00002.
H12c: five records ≤ 1.0084 (harmonic trap 0.996, fixed traps 1.0008 and 1.0005, rotational NESS 0.9998,
double well 1.0084), one double-well trace 1.0156 (surrogate p = 0.13): fails the registered 1.01 by sampling
noise of a slow two-state hopper, not by a significant signal. The trap that study PC1 found irreversible
gives 1.0005: stationarity, not reversibility, is what sets N_T = 1. H12d: free diffusion 1.14213 (F0), a trap
1.12 → 1.0005 as it relaxes.

## TT13. Prime clock

Complete gap histogram below 4 × 10¹⁸ (Oliveira e Silva, Herzog, Pardi; mirrored on GitHub): π reproduced
exactly (95,676,260,903,887,607). N_T/π(4 × 10¹⁸) = **0.693158**. Frozen P9 code 0.69237 ± 0.00198: hit
(+0.00079). Method B continued 0.69319 ± 0.00040: hit (−0.00003). The limit e^{γ−1} = 0.655220 is still
0.038 away at 4 × 10¹⁸. The registered heights 10¹⁵, 10¹⁶, 10¹⁸ remain open: their histograms are on a host
this sandbox cannot reach.

## Double checks (independent code paths, `nprime/tt_check.py`, `TT_checks.json`)

* TT1: dense generator agrees with the Fourier method to 1 × 10⁻³ on the four closest cases; all margins positive.
* TT2: 200 fresh generators by Liouvillian eigendecomposition: largest χ − D(ρ_0‖σ) = −0.059, no violation.
* TT13: 40-digit arithmetic gives 0.69315816358242, same as double precision.
* TT12: with block-shuffle surrogates (blocks of 2,000 samples) instead of circular shifts, the harmonic trap
  gives 1.003 (p = 0.34), double-well trace 2 gives 1.015 (p = 0.13) and double-well trace 1 gives 1.024
  (p = 0.035). The second surrogate finds a weak but significant signal in one double-well record, so the
  null for slow two-state hoppers is not cleanly confirmed: either the recording drifts slowly or the
  estimator's bias is underestimated for rare hops. Reported as a fault of TT12, not hidden.
* TT3: fresh seeds give exponents 0.488 (α = 3) and 0.005 (α = 0.5).
* TT11: sqrt(S_dS/π) and t_H/t_P agree to 2 × 10⁻¹⁶ with CODATA constants: an identity.

## Faults and changes, in order

1. TT1 grid seemed too slow (amendment 4); the cause was thread oversubscription; after the fix the full registered grid ran (amendment 5).
2. TT3 first KSG estimator used raw scales and broke at large T; switched to ranks before the full run
   (no full-run result was seen).
3. TT4 first infall integration was inaccurate near the horizon; fixed before results were used.
4. TT7 estimator switched after a quick run (amendment 3).
5. TT13 used the 4 × 10¹⁸ table instead of the registered heights (amendment 2).
6. Several clock powers and motor randomness values are assumptions or typical values (marked).
