# The entropy–time theory: axioms, theorems, status and falsifiers

Author: Nihal Vellaramkallingal Sulaiman. Companion to the paper *How much time is there?*
(docs/paper/quantity-of-time, Zenodo 10.5281/zenodo.24982418). This file is the single
place where every claim of the theory is stated once, with its status. Numbers come from
`docs/results/TS_time_stress.json` (stress tests), `docs/results/TR_time_rerun.json`
(independent reruns) and the results files named in each row.

Status labels: **Lean** (machine-checked, `lean/NPrimeProofs/`), **proven** (written proof),
**conditional** (proof assumes a named conjecture), **numerical** (exact computation or
simulation, no proof), **measured** (real data), **conjectural**, **refuted** (and kept).

## 1. Axioms

* **A1 Count of instants.** For a reference time `t`, uniform over a history, `N_T = exp I(t; X_t)`
  is the number of instants the system's state can tell apart. It is information about a reference
  time, not a definition of time, and the uniform weight is a convention: every data-processing bound
  below holds for any weight, and the counter constant rises by `sqrt(4/e)` for the capacity form
  (`docs/paper/time-count`, Sec. 8). With `t` uniform, `I(t; X_t)` is the generalised Jensen–Shannon
  divergence of the family `p_t` (Lin 1991). The same quantity, read as the number of time points a clock can tell apart, is used
  for biochemical clocks by Monti and ten Wolde (Phys. Biol. 2016) and Monti, Lubensky and ten
  Wolde (PRL 121, 078101, 2018); related: Nicholson et al., Nat. Phys. 16, 1211 (2020). New here:
  its use as a general quantity of time and the laws below. (Quantum: Page–Wootters history state, count `e^E`, and `N_T ≤ e^E` by Holevo.)
* **A2 Only what is held counts.** `X_t` is what the system physically holds at `t`; the readout
  contains no copy of the reference time.
* **A3 Classical dynamics.** Classical systems are Markov jump processes obeying local detailed
  balance, with entropy production defined by Schnakenberg/Seifert (`k_B = 1`, nats).
* **A4 Records.** A record is a degree of freedom that, once written, later dynamics does not
  change.

Everything below is derived from A1–A4 plus standard mathematics, except where a row says
otherwise.

## 2. Structure of the count

| # | Statement | Status |
|---|---|---|
| T1 | `1 ≤ N_T ≤ min(#instants, #states)` | Lean (`TimeCount`) |
| T2 | Coarse-graining the readout never raises `N_T` (data processing) | Lean, deterministic case (`TimeCount.NT_comp_le`); proven in general |
| T3 | `ln N_T = mean_t D(p_t ‖ p̄)`, the mean novelty of an instant | identity (mutual information written out) |
| T4 | **Reversal invariance**: a history and its time-reverse have the same `N_T` (the map `t ↦ T − t` preserves the uniform moment) | immediate (mutual information does not change when `t` is relabelled) |

T4 is why `N_T` measures duration and not direction: the count cannot tell which way the film
runs. Direction is measured by entropy production, and the two are linked only through the
inequalities of Section 3. A "more entropy production, more instants" law cannot hold in
general, and none is claimed.

## 3. Two currencies: what entropy buys

Time is paid for in two different kinds of entropy production.

| # | Statement | Status |
|---|---|---|
| C1 | **Relaxation price** (corollary of known facts: `I = min_q mean D(p_t‖q)`, the H-theorem, and the non-adiabatic entropy of Esposito–Van den Broeck 2010; the reading is new). For a bounded Markov readout, `ln N_T ≤ mean_t D(p_t ‖ π) ≤ D(p_0 ‖ π)`, which is the non-adiabatic (excess) entropy still to be produced. Under detailed balance it is `(F − F_eq)/k_B T`. Housekeeping entropy production (cycles, rhythms, steady currents) does not enter. | **Lean** (`EntropyTime.lnNT_le_initial`, discrete time); 0 violations in 600 random relaxations (S3) |
| C2 | **Counting price.** For a current `K_t` of a Markov jump process, `N_T = sqrt(J²T/4πD)(1+o(1)) ≤ sqrt(Σ/4π)` | proven (asymptotic; TUR, KUR) |
| C2′ | **Sharp form at every length**: `N_T ≤ F0 + sqrt(Σ/4π)` with `F0 = 1.14218`, steady start | **REFUTED for both readouts** (study CP, 14 Dec 2026). One equilibrium network (4 states, detailed balance, Σ = 0, rates 0.0016–148) gives `N_T ≥ 1.14968` with readout (state, K) at T = 1 and `N_T ≥ 1.14685` with K alone at T = 2 (rigorous cell-index lower bounds; dense expm; challenge checker; reproduced independently in the referee pass). Best known excess (rates up to e^8): (state, K) ≥ 1.1996, K ≥ 1.1815; the excess grows with the spread of time scales. Cause: intermittency (non-Gaussian law); a Gaussian with the same variance profile gives 1.1398 < F0. The earlier searches (S1, TT grid of 304,964 cases) did not reach such heterogeneous rates at short times. **Survives:** C2 (asymptotic, TUR); the sharp form for Gaussian drift–diffusion counters, `F0 + sqrt(Pe/4π)` with `Pe ≤ Σ`; a frozen-speed (scale-mixture) counter never beats F0; no violation in a certified sweep of 8,750 two-state two-channel networks. **Proven at every length instead:** the event ceiling `N_T ≤ N_Poi(Γ_max T)` (study AX). **Open:** a universal `F*` with `N_T ≤ F* + sqrt(Σ/4π)`; whether any universal `F*` exists is open (C2*), `F* ≥ 1.1996` |
| C2″ | The ceiling covers overdamped jump processes only. A resonator with quality factor `Q` beats it by `2Q` (`2Q/√F` with amplifier noise) | proven (P6, identity Lean); caesium and GNSS clocks above the ceiling, as P6 says (measured) |
| C2‴ | The laws need **full-state** entropy production. Visible-only readouts gave 9 violations in 600; for a hidden counter, visible `Σ` gave 15/90 violations (share up to 2.6) and true `Σ` gave 0/90. Memory exponents 0.211/0.334/0.493 against predicted 0.231/0.375/0.5 | numerical (TT) |
| C2q | **Coherence buys more instants per nat.** Quantum coherence reaches a ceiling share of 0.39–0.53 per nat, against at most 0.08 classically (registered H2b failed) | numerical, new (TT) |
| C3 | **Records.** `N_T − 1 = S/(k ln x)` in the cavity; `N_T/(N+1) → e^{−h(p)/p}` for records written with probability `p` | Lean (`TimeCount`, `RecordLimit`); rerun R2 |
| C3′ | The linear law needs *time-stamped* records, not permanent ones: stamped records erased at 10 % per tick keep 211 of 251 instants at N = 1000; identical marks give 13 (square root, a counter); marks that fade give 1.0–1.7 (law L0) | numerical, exact (S4) |
| C4 | **Making price.** A steady classical clock pays at least `≈ 4π N_T²` nats (29.1 nats for `N_T = 2`); resetting costs only `ln N_T` | asymptotic only (large `N_T`, Gaussian regime, TKUR); Landauer. The small-count values (29.1 nats for `N_T = 2`) are **withdrawn**: study CP shows non-Gaussian counters do better at small counts |

C1 is a short corollary of known results; what is new is its reading. With C2 it says where instants come from: **a system with
bounded memory gets its instants from relaxing (excess entropy). Steady dissipation, however
large, buys instants only if a counter integrates it (square root) or records are stamped
(linear).**

## 4. The arrow of time

| # | Statement | Status |
|---|---|---|
| R1 | **Arrow floor** (Roldán, Neri, Dörpinghaus, Meyr and Jülicher, PRL 115, 250602 (2015); here only machine-checked). Any test that tells forward from reversed films with accuracy `a` needs `Σ ≥ (2a − 1) ln(a/(1−a))`; for 90 % this is `0.8 ln 9 = 1.758` nats, for every process | **Lean** (`EntropyTime.arrow_floor`); 0 violations on 400 random chains (S2). The bound is reached only by a process whose log-ratio takes two values; the best 3-state chain found needs 1.86 nats |
| R2 | 3.285 nats for 90 % is the weak-drive (Gaussian) value, not a universal number | numerical; a fitted colloid model needs 3.96, and the colloid data 8.0 (PC1) |
| R3 | Direction before duration: half a bit about the direction comes before half a bit about the time | numerical (weak drive, ratio about 4); measured ratio 10.6 (colloid) |

## 5. A second law for time

| # | Statement | Status |
|---|---|---|
| S-A | Accumulated time information `(N+1) ln N_T` never decreases | proven; verified |
| S-B | A stretch of fixed length loses instants as it moves later (time-homogeneous Markov, full state) | proven; **fails for hidden-Markov readouts**: rises in 58 of 600 random cases, the largest by 0.0044 (S5) |
| S-B′ | **Hidden ledger** (study PR): for any fixed readout `Y`, read count plus hidden time information `H = I(τ; X ∣ Y)` never rises; a rise of the read count is paid by draining `H`, and the read count never exceeds an earlier value by more than the `H` held then | proven; 0 violations in 1,500 cases (`PARTIAL_READOUT.md`) |
| S-B″ | **Visible witness** (study PR): the read count of a stretch rises by at most `V = I(τ; Y_{next} ∣ Y)`, computed from the readout alone; `V = 0` for a Markov readout, so any rise witnesses hidden memory | proven (post hoc); largest share of `V` used 0.47; adversarial single-step rises reach 0.2 nats (registered guess < 0.1 failed) |
| S-C | Each lost instant is paid for in entropy production (mismatch cost) | proven; verified |
| S-D | Coarse-graining lowers the count; the coarse count can recur (cat map) | proven; exact |
| S-E | `max_i N_T(X_i) ≤ N_T(X) ≤ Π N_T(X_i)` for parts independent given `t` | proven |

**Timing-error floor** (study NR1, `TIME_ROUTES.md`): for `t` uniform on `M` grid points and any
estimator of the moment, `N_T ≥ T/sqrt(2πe(MSE + Δ²/12))` (proven). With C1 this gives a proven floor
on timing error for any relaxing system, `RMSE ≳ T e^{−D(p₀‖π)}/sqrt(2πe)`; for counters the long-run form follows from C2 (C2′, the every-length form, is refuted).
Any decoder on data certifies a lower bound on `N_T` (counters: 0.855 of the exact count).

## 6. Primes, quantum clocks, emergence

| # | Statement | Status |
|---|---|---|
| P-1 | Primes read as a clock: `N_T ≤ π(N)` exactly | proven |
| P-2 | `N_T/π(N) → e^{γ−1}` | conditional (Hardy–Littlewood); exact to 1e14, registered forecasts hit at 1e10–1e14 |
| P-3 | Every maximum-entropy clock has `e^{γ−1}`; the primes' order buys no time | proven (model); conditional (primes) |
| Q-1 | Quantum ceiling `e^{C_r}`; ideal `d`-level clock `e^{2(H_d−1)}/d` | proven; optimality over all measurements checked `d ≤ 4`, conjectured beyond |
| E-1 | One-nat onset `N* ∝ ε^{−(2β+γ)}` | the standard finite-size-scaling window (`2β+γ = dν` by hyperscaling; Curie–Weiss window `N^(−1/2)`, Ellis–Newman 1978); proven for Curie–Weiss with explicit constants, twin identity Lean; numerical in five systems; fails for first-order Potts |

## 6b. Physics laws in time-count form (study PL, `PHYSICS_LAWS.md`)

| # | Statement | Status |
|---|---|---|
| PL-1 | Conserved quantities hold no time | identity |
| PL-2 | Closed quantum system: `N_T ≤ e^{H(p_E)}` (energy-population entropy) | proven; 0/1500 |
| PL-3 | `N_T ≤ 1 + 2ΔE T/πħ` (spread form) | conjectural, share ≤ 0.89; mean-energy form **refuted** (7.9) |
| PL-4 | Coasting body `N_T → √(e/2π) v0/σ_v`; forced `aT/(σ_v√(2πe))` | proven (asymptotic), exact numerics |
| PL-5 | `ln N_T ≤ D(p0‖π) − D(pT‖π)` (entropy spent) | numerical, 0/400 |
| PL-6 | Entropy cannot replace t: stalls at equilibrium/reversible, runs back along one history (23 % of ticks at 1 nat) | numerical + proven |
| PL-7 | No measurable deviation from any standard law | verdict |

## 7. The brain result, read with the theory

The time-dissipation study (TD, `docs/research/TIME_DISSIPATION.md`) found that within a
recording session, states with more irreversibility hold *fewer* instants, while slower firing
changes move with the count. This pattern is compatible with T4 and C1, but the registered prediction (G5) had the opposite sign, so this is a reading after the fact and not a passed test. Irreversibility measured from
short windows is mostly housekeeping (fast cycles and rhythms). Housekeeping buys no instants
for a bounded readout, and it speeds up mixing, which shrinks `D(p_t ‖ π)`. In 600 random
relaxations the time count correlates with total entropy production at Spearman −0.70, with
the housekeeping part at −0.72, and with the non-adiabatic part at +0.71 (S3). A
controlled sweep on one chain raises housekeeping 10⁴-fold and drives `N_T` from 1.022 to 1.000.

**Registered test (study TC, `TIME_CURRENCIES.md`).** It used 49 fresh sessions (DANDI:000939
postsubiculum, DANDI:000166 visual cortex) and two registered designs: between states (TC) and
between windows inside one state (TC2). Steady irreversibility never moved with the count; every
coefficient is negative, from −0.05 to −0.19, and no interval lies above 0. Slow drift moved with
the count: 42 of 43 state pairs, with positive within-state coefficients. The formal verdict is
**inconclusive**. TC2's primary bar was passed in postsubiculum and missed by 0.002 in visual
cortex, and TC's bar was blocked by the wake/NREM confound. Firing rate is the strongest
correlate of the count (within-state rank correlation +0.60 and +0.31).

**Graded states (study TG, `TIME_GRADED.md`).** Registered before any statistic on 162 fresh
subjects with many graded states each: OpenNeuro ds003380 (11 pigs: isoflurane, fentanyl,
propofol at two depths, gradual ischemia, recovery) and PhysioNet HMC sleep (151 people, W to N3
and REM), 3,313 windows. The guard passed (drift and steady irreversibility nearly uncorrelated,
r = −0.16 and −0.09), so TC's confound is gone. The primary steady coefficient passed in sleep
(−0.003 [−0.030, +0.025]) and failed in pigs (too wide, [−0.20, +0.18]): **inconclusive**, no
contradiction. Drift: +0.57 and +0.50 (positive in 149 of 151 sleepers). A check after scoring
showed the registered 0.5 s steady estimator is unreliable on EEG (split-half r ≈ 0); the
reliable fast (64 Hz) estimator moves **against** the count, −0.077 [−0.112, −0.043] in sleep.

## 8. What would break the theory

| Falsifier | Status |
|---|---|
| A bounded classical readout with `ln N_T > D(p_0 ‖ π)` | impossible (Lean C1); a violation in data means the readout was not bounded or Markov |
| An overdamped jump-process counter with `N_T > F0 + sqrt(Σ/4π)` | **found** (study CP, 14 Dec 2026): equilibrium 4-state network, `N_T = 1.1497` at Σ = 0; C2′ refuted, universal `F*` open |
| 90 % arrow accuracy with less than 1.758 nats | impossible (Roldán et al. 2015; Lean R1) |
| A thermally limited linear resonator off `2Q/√F` | passed (PC1 H6, H7) |
| Prime clock outside registered band at 1e15, 1e16, 1e18 | both forecasts hit at 4e18 (0.693158, Oliveira e Silva table); 1e15–1e18 gap histograms a limit (source host blocked) |
| Free diffusion read from displacement above 1.142 | passed (PC1 H5c: max 1.123) |
| An overdamped counter above the ceiling in the TT grid | none in 304,964 cases + 1,108 quantum cases (TT) |
| N_T rising with entropy production in chemical oscillators | **failed** (TT7: Spearman −0.09 and −0.71); bounded oscillators follow C1, not a more-dissipation-more-time law |
| Within-session brain count rising with housekeeping EP | not seen in 49 + 162 fresh subjects; registered verdicts inconclusive (TC, TC2, TG); reliable fast-scale irreversibility moves against the count (TG) |

## 9. Status of the ten published predictions (paper Sec. 11)

| | Prediction | Test so far | Verdict |
|---|---|---|---|
| P1 | Free diffusion holds 1.142 | colloid equilibrium records 1.10–1.12 (PC1) | pass |
| P2 | 90 % arrow: 3.285 (fixed sample), 1.758 (sequential) | colloid 8.0 nats | 1.758 floor holds (now Lean); 3.285 is a weak-drive value and failed on data |
| P3 | Direction/time ratio ≈ 4 | colloid 10.6 | order holds, ratio fails |
| P4 | Kinesin 7.5, ceiling 14 | MINFLUX data 7–70× below ceiling | consistent |
| P5 | Phase-only clock forgets days | flies: partly supported (LC1); people: no power | partial |
| P6 | Resonator beats ceiling by 2Q | colloid/GNSS H6, H7; TT: cheap clocks (quartz watch, OCXO, CSAC) fall below the counter ceiling (H5a fail), H5b pass, H5c Spearman 0.93 | pass for good resonators; cheap clocks below ceiling |
| P7 | Page–Wootters `1 + Np` | proven | — |
| P8 | One-nat exponent `2β+γ` | Curie–Weiss proof; brain partly supported (G4) | partial |
| P9 | Prime clock forecasts | hits at 1e10, 1e11, 1e12, 1e13, 1e14, and at 4e18 (0.693158) | pass |
| P10 | Planck times per Hubble time | an identity, checked to 2e−16 (TT) | withdrawn as a prediction |

## 10. Independent reruns (R)

All with code that shares nothing with the original modules (`nprime/time_rerun.py`):
`F0 = 1.142178` by quadrature (paper 1.14218); record law ratios at N = 3000 approach
`e^{−h(p)/p}` (0.25018 vs 0.25 at p = ½); `E[S ln S] = 1 − γ` to 1e−15, so `e^{γ−1} = 0.655220`;
prime clock `N_T/π` = 0.741876, 0.732927, 0.725441 at 1e7, 1e8, 1e9 with an independent sieve
(paper 0.74188, 0.73293, 0.72544); counter excess `N_T − sqrt(J²T/4πD)` falls to 0.374 at T = 800
(paper ≈ 0.36 in the limit).

## 11. Study TT: thirteen further tests

Full write-up `docs/research/TIME_TESTS.md`, verdicts `docs/results/TT_verdicts.json`. Beyond the rows
above: one equilibrium double-well trace gave 1.024 (p = 0.035) under the block-shuffle check, while
the exact null holds and simulated nulls sit at about 1.000 (a fault of the block-shuffle estimator,
not of L0). Tree rings: `N_T/N = 0.19`, partly supported (H9b passes). Molecular motors use 0.10–0.23
of the ceiling at 3–10 ATP. Landauer devices consistent; relativity a consistency check only;
black-hole ringdowns sit 76 orders of magnitude inside the ceiling. The brain test (TT8) is study TC
above (inconclusive).


## 12. Why this count, and the clock accuracy–resolution law (study AX)

Full write-up `docs/research/TIME_AXIOMS.md`, results `docs/results/AX_time_axioms.json`.

| # | Statement | Status |
|---|---|---|
| AX1 | Uniqueness. Five axioms leave exactly `N_T = exp I(t; X_t)`: exact blocks, grouping, independent clocks multiply, data processing, stage rule. Without the stage rule the power-pooled family `r ≤ 0` survives; data processing fails for every `r > 0`. | proposition **within the family of power-pooled counts**; it restates the classical chain-rule characterisation of Shannon information (Faddeev, Rényi, Aczél–Daróczy) and does not exclude counts outside the family (capacity, Fisher information, minimum-error counts); exact checks |
| AX1′ | The record law constant and the square-root exponent do not depend on the pooling; the counter constant and 1.142 do | numerical, exact |
| AX2 | Event ceiling: a clockwork driven by memoryless events at rate `Γ` has `N_T ≤ N_Poi(ΓT)` at every length; `N_Poi(λ) = sqrt(λ/2π) + 0.361 + o(1)`. At leading order this agrees with `N R ≤ Γ` (Meier et al. 2023); a consistency check through the asymptotic counter law, not a new proof of their theorem. Every Markov jump process obeys it with `Γ_max` (uniformisation) | proven (data processing); 0 violations in 117 random networks and 24 ladder clocks |
| AX3 | Activity form `N_T ≤ N_Poi(A T)` (sharp KUR ceiling) | conjectural; 0 violations in 117 networks, largest share 0.983 |

## 13. Threshold, model-free arrow, inertial clocks (studies W1, AF, IC)

Write-up `docs/research/NEXT_AIMS_7_8_10.md`.

| # | Statement | Status |
|---|---|---|
| W1 | Any fixed threshold c gives the same onset exponent; one nat only sets the prefactor (x_c² = 0.109…2.53 for c = 0.1…4) | proven under finite-size scaling; exact on Curie–Weiss (slopes → −2) |
| W1′ | One nat is not an intrinsic scale of the onset curve; operationally, a single look tells the twins apart 72.7 % of the time | numerical (negative) |
| W1″ | Rosas' Ψ is negative at every N, K on Curie–Weiss (never switches on); the MMI-corrected form is positive everywhere; only the twin criterion locates K_c | exact, N ≤ 256 |
| AF | Arrow floor on colloid data with no model: nulls give 0; floor below model Σ everywhere; model-free bounds verify it in 8 of 12 windows; the floor itself is the tightest model-free Σ bound for L ≤ 4 | measured |
| IC | Inertia (tilted washboard, m ≤ 32) lifts R = J²/(Dσ) to at most 1.18 ± 0.03 (N_T ≈ 9 % above the overdamped ceiling); a unified ceiling needs a resonance factor | numerical |
