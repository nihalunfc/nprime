# Study CP: the sharp counting ceiling (C2′)

Thread "Prove the sharp counting ceiling", 14 December 2026. Goal: prove
`N_T ≤ F0 + sqrt(Σ/4π)` (F0 = 1.14218) for every current of a Markov jump process started in its steady
state, at every length T, with t uniform on [0, T] and K_0 = 0. If a full proof failed, the fallback was a
proof in limits or special classes. **Outcome: the conjecture is false. The counterexample is at
equilibrium.** The results that survive are listed below.

## Verdict

| Item | Status | Numbers |
|---|---|---|
| C2′, readout (state, K) | **refuted** | 4-state detailed-balance network, Σ = 0, T = 1: N_T ≥ 1.14968 > 1.14218 |
| C2′, readout K alone | **refuted** | same network, T = 2: N_T ≥ 1.14685 > 1.14218 |
| Rigorous bracket on N_T (continuous t) | proven (Prop. 1) | lower I(c;X), upper I(c;X) + Λh(ln2/2 − 1/4) |
| Mechanism | numerical | intermittency: kurtosis 43 → 3; same-variance Gaussian 1.1398 < F0; Var K_t / t falls monotonically |
| Gaussian (drift–diffusion) class | holds at every length (one-parameter numerics) | margin ≥ 0.0028 for Pe ≥ 1e-4; N − F0 ≈ 0.035 Pe near 0; N − sqrt(Pe/4π) → 0.366 |
| Frozen-speed counter `sqrt(S) B_t` | proven (data processing) | never beats F0; 12 random mixtures ≤ 1.1420 |
| Long histories | theorem (local limit theorem cited) | N_T ≃ sqrt(J²T/4πD) ≤ sqrt(Σ/4π); N_T → F0 at J = 0 |
| Certified sweep, 2-state two-channel family | 0 violations | 8,750 cases; 8,663 certified below the ceiling; 87 long equilibrium cases too tight to certify, lower bounds ≤ 1.14206 |
| Relaxation price, Arb ball arithmetic | 0 failures | 35,046 cases (every 2- and 3-state network, rates {0.1, 1, 10}), largest share 0.074 |
| Lean (CountingCeiling.lean) | machine-checked | TUR edge inequality 2(a−b)²/(a+b) ≤ (a−b) ln(a/b); TUR glue; near-equilibrium lemma; long-history lemma |
| Open | — | is there a universal F* with N_T ≤ F* + sqrt(Σ/4π)? Rates ≤ e^5: (state, K) 1.1572, K 1.1470. Rates ≤ e^8: (state, K) ≥ 1.1996 (cell bound), K 1.1815 (Fourier route), `CP_record_cap8.json`. The excess grows with rate spread |

## Rigorous bracket (Proposition 1)

Cut [0, T] into M cells, let c be the cell of t, and let Λ ≥ the largest escape rate. Then

    I(c; X_t) ≤ I(t; X_t) ≤ I(c; X_t) + Λ h (ln2/2 − 1/4),   h = T/M.

The lower bound holds because c is a function of t. For the upper bound: inside a cell the start
X_{t_c} is independent of the offset ξ. After uniformisation, the (state, K) process moves by an embedded
jump sequence that is independent of the Poisson clock, so I(ξ; X | X_{t_c}) ≤ I(ξ; N_ξ) ≤ E D(Poi(Λξ) ‖ Poi(Λh/2)). The cell-averaged laws are exact:
uniformisation weights P(Poi(μ) ≥ n+1)/μ, summed from the top. All arithmetic is on non-negative
numbers, and an a-priori floating-point budget is added. Code: `nprime/cp_cert.py`.

## The counterexample

`docs/results/CP_counterexample_net.json`: W_ij = exp(E_i − B_ij) with B symmetric, so detailed balance
holds exactly. Rates run from 0.0016 to 148. The current counts +1 on 0→3 and 1→2, and −1 on 1→3 and
2→3. π = (0.100, 0.048, 0.812, 0.040). Three independent routes agree to 1e-5: the cell bracket
(`cp_cert`), a dense matrix exponential (`cp_run.dense_NT`), and the Fourier/tilted-generator checker
of the challenge page (`ceiling_check.py`, nprime PR #148). The registered TT grid (rates within ×100)
could not reach it, because it needs about five decades between the waiting and moving time scales.

**Why it works.** The busy state (81 % of the time) has slow counted edges, so the counter waits and
then moves in bursts. Its law changes shape with time as well as scale, and the shape carries timing
information that the variance does not. Decomposition at T = 2: the endpoints (x_0, x_t) alone carry
e^I = 1.001; the count given the endpoints carries 1.163.

## What survives, and the open question

* Long histories obey the ceiling. Every equilibrium count tends to F0, and the sharp form fails only at
  intermediate T.
* A counter whose speed is frozen (switching slower than T), or one that switches fast (which is
  Gaussian), cannot beat F0. The excess needs switching on the scale of T.
* Open: a universal F*. With t read uniformly on a linear scale, stacked time scales are diluted, which
  suggests F* is finite. A proof would need a bound on the shape information of intermittent counters.

## Files

`nprime/cp_cert.py` (bracket), `cp_run.py` (headline numbers → `docs/results/CP_ceiling.json`),
`cp_sweep.py` (certified sweep → `CP_sweep_uni2.json.gz`), `cp_climb.py` (equilibrium climbs →
`CP_climbs.json`), `cp_relax_arb.py` (Arb audit → `CP_relax_arb.json`), `cp_figs.py`. Paper:
`docs/paper/counting-ceiling/`. Lean: `lean/NPrimeProofs/CountingCeiling.lean`.

## Double-check (rerun after publishing)

* The registered study-TT exact Fourier code (`nprime.tt_common.counter_NT`, the TT1 machinery), run on the
  counterexample network, gives (state, K) T = 1: 1.149674 (M = 800); K at T = 2: 1.146831; K at T = 2.6:
  1.147056. It agrees with the cell bracket and the dense route to 2e-5. The TT grid simply did not contain this
  network.
* `pytest tests/test_counting_ceiling.py`: 4 passed. `python -m nprime.cp_run --quick` reproduces every
  headline number. The Lean file is rebuilt with `lake build NPrimeProofs.CountingCeiling`, and `#print axioms` lists only
  propext, Classical.choice and Quot.sound for all 5 theorems.

## Rate-spread record (v1.1)

The rate cap was raised from e^5 to e^8 (rates up to 2981), and the climb restarted from the best
(state, K) seed. The new network is 4 states with detailed balance (Σ = 0) and rates 0.051 to 2981. It gives
(state, K) N_T ≥ 1.19962 (cell lower bound, M = 1024), 1.19957 by the TT Fourier route (M = 400), and K alone
1.18152 (Fourier, M = 400). The excess over F0 grows with the spread of time scales (1.157 → 1.200), which
is evidence against a small universal F*. File: `docs/results/CP_record_cap8.json`.
