# The time-count ceiling challenge

Find a clock that tells apart more moments than its entropy production allows. The first version of this bound was refuted on the day the challenge opened; the question now is whether any version with a universal constant holds.

Web page: https://nihalsulaiman.com/n-prime/ceiling-challenge/ · Checker: [`nprime/ceiling_check.py`](../../nprime/ceiling_check.py) (numpy + scipy only) · Background: [`docs/research/TIME_THEORY.md`](../research/TIME_THEORY.md), rows C1 and C2′.

## The quantity

A system runs for a time `T`. Pick a moment `t` uniformly at random in `[0, T]` and look only at what the system itself holds at that moment, its readout `X_t`. The **time count** is

    N_T = exp I(t; X_t)

the number of moments that the readout can tell apart (Monti and ten Wolde 2016 and Monti, Lubensky and ten Wolde 2018 use the same quantity for biochemical clocks). A stopped clock has `N_T = 1`; a perfect clock with `n` distinguishable states can reach `n`.

## Challenge A (open): how many moments for no entropy?

**Setting.** A continuous-time Markov jump process on finitely many states with rates `W[i][j]` (jump `i → j`). Local detailed balance: `W[i][j] > 0` exactly when `W[j][i] > 0`. The process starts in its stationary law. An integer current `K_t` starts at `K_0 = 0` and adds `C[i][j]` on every jump `i → j`, with `C[j][i] = −C[i][j]`. The readout is the counter `K_t` alone (readout `"K"`) or the pair `(state, K_t)` (readout `"xK"`). `t` is uniform on `[0, T]`.

`Σ` is the full-state (Schnakenberg) entropy production over `[0, T]`, in nats (`k_B = 1`):
`Σ = T · ½ Σ_ij (π_i W_ij − π_j W_ji) ln(π_i W_ij / π_j W_ji)`.

**What was conjectured, and what is now known.** The sharp ceiling

    N_T ≤ F0 + sqrt(Σ / 4π),     F0 = 1.14218

(conjecture C2′, `F0` = the time count of an unbiased counter as `T → ∞`) survived 304,964 exact ring cases and 200 adversarial searches. **It is false.** On 14 December 2026 the proof study found equilibrium counterexamples (`Σ = 0`) for both readouts: a 4-state complete graph with detailed balance and rates spread between 0.0016 and 148. Read through `(state, K)` at `T = 1` it holds `N_T = 1.14967` moments, and read through `K` alone at `T = 2` it holds 1.14683, both above `F0`. This checker confirms both by every exact route and resolution (`examples/counterexample-xK.json`, `examples/counterexample-K.json`). The excess comes from rates on very different scales, which make the counter's spread grow unevenly in time.

For long runs the leading term `sqrt(Σ/4π)` still follows from the thermodynamic and kinetic uncertainty relations (row C2). What failed is the constant.

**The open question.** Is there a universal constant `F*` such that

    N_T ≤ F* + sqrt(Σ / 4π)

for every such process and every length `T`? Equivalently: is the **excess** `E = N_T − sqrt(Σ/4π)` bounded?

**How to take part.**

* **Raise the record.** The checker reports `E` for every submission. A submission that beats the current record for its readout by more than `10⁻⁴`, by every route and resolution, is a new record (exit code 2). Records: **1.18315** for the counter readout `K`, **1.20000** for `(state, K)`.
* **Settle it.** A family of processes whose excess grows without bound would show that no universal `F*` exists, and that the ceiling needs a term that depends on the network (for example its size or the spread of its rates). A proof of a bound `E ≤ F*` would settle it the other way.

### Hints

* The excess found so far needs rates on very different scales, a complete graph and a short run (`T` of order the slowest relaxation time). Rings with comparable rates stay below `F0`.
* **The excess grows with the spread of time scales.** With rates capped at e^5 ≈ 148 the best counts were 1.147 (K) and 1.160 (state, K); with the cap raised to e^8 ≈ 2981 they are 1.183 and 1.200. Whether it keeps growing without bound is exactly the open question. A family whose excess grows like the logarithm of the rate spread, for example, would show that no universal `F*` exists.
* What is known to limit it: a counter with a random but frozen speed provably never beats `F0`, and fast switching averages to a Gaussian, so the excess needs switching on the scale of `T`. With `t` uniform on a linear scale, very different time scales dilute each other.
* At a fixed rate cap the excess is rare: 5 of 24 fresh adversarial climbs beat `F0` with `(state, K)`, and none of 24 with `K` alone (best 1.1410, cap e^5).
* Proof work and the climbs: https://nihalsulaiman.com/n-prime/counting-ceiling/ and `docs/results/CP_climbs.json`.
* Smooth drift–diffusion stays far inside: at Péclet number 8 it gives `N_T = 1.42` against `F0 + sqrt(Pe/4π) = 1.94`, and at large Péclet number `N_T − sqrt(Pe/4π)` tends to about 0.41.
* `N_T` depends on the rates only through `rate × T`, so time can be rescaled freely.

## Challenge B (proven): the relaxation price C1

**Setting.** A discrete-time Markov chain with row-stochastic matrix `P`, stationary law `π` with full support, start law `p0`, read at steps `s, …, s+m−1` (uniform), with the full state as readout.

**Theorem** (machine-checked in Lean, `lean/NPrimeProofs/EntropyTime.lean`, `lnNT_le_initial`; a short corollary of the H-theorem and the non-adiabatic entropy of Esposito and Van den Broeck 2010):

    ln N_T ≤ mean_t D(p_t ‖ π) ≤ D(p0 ‖ π)

This cannot be beaten under its conditions, and a deterministic cycle meets it with equality. Submissions that appear to beat it are still welcome: the checker then shows which condition failed (a readout that is not the full state, a chain that is not Markov, a wrong stationary law). That is how the known exceptions below were found.

## Known exceptions (outside the conditions, not counterexamples)

| Case | What happens | Source |
|---|---|---|
| Entropy production measured on the visible part only | A counter driven through hidden states breaks the ceiling with the visible estimate of `Σ` in 15 of 90 cases (share up to 2.6) and obeys it with the true `Σ` in 90 of 90 | TT3, `docs/research/TIME_TESTS.md` |
| Underdamped motion (resonators) | A resonator with quality factor `Q` beats the overdamped ceiling by a factor `2Q`; caesium and GNSS clocks sit above it, as predicted | C2″, `TIME_THEORY.md` |
| Quantum coherence | Coherent quantum relaxations (qubits, qutrits) use 0.39–0.53 of the relaxation price in six of ten bins of excess entropy, against at most 0.08 for continuous-time classical chains of the same size. No bound was broken in 1,108 open quantum systems, but the classical statement does not cover them, so quantum entries are listed separately | TT2, C2q |
| Non-steady starts | Tested (400 random starts, entropy counted in full, no violation), but not part of the conjecture | TT1(c) |

## Current records

All numbers are from `python nprime/ceiling_check.py docs/challenge/examples/<file>` (finest resolution, 800 time points).

| Record | Process | Readout | `Σ` (nats) | `N_T` | Excess `E` | File |
|---|---|---|---|---|---|---|
| Largest excess | 4-state equilibrium network with rates from 0.05 to 2981 (proof study), `T = 1.3` | K | 0 | 1.18315 | 1.18315 | `record-equilibrium-K.json` |
| Largest excess | the same network, `T = 1.1` | (state, K) | 0 | 1.20000 | 1.20000 | `record-equilibrium-xK.json` |
| Earlier records (rates ≤ 148) | first network at `T = 2.6`; second network (climb seed 22) at `T = 1.5` | K; (state, K) | 0 | 1.14706; 1.15981 | the same | – |
| First counterexamples | first network (rates 0.0016–148), `T = 2` and `T = 1` | K, (state, K) | 0 | 1.14683, 1.14967 | same | `counterexample-K.json`, `counterexample-xK.json` |
| Reference | unbiased 4-state ring counter, all rates 10, `T = 10` | K | 0 | 1.14159 | 1.14159 | `record-margin-equilibrium.json` |
| Largest share of `sqrt(Σ/4π)` (driven) | 3-state ring, forward 10, backward 3, `T = 10` | K | 84.28 | 2.8728 | 0.283 | `record-share-grid.json` |
| Largest share of `sqrt(Σ/4π)` (driven) | 3-state graph from an adversarial climb, `T ≈ 32` | (state, K) | 491.3 | 5.9916 | −0.261 | `record-share-climb.json` |

The share of the ceiling, `4π (N_T − F0)² / Σ`, was the second record before the refutation (0.45 for K, 0.60 for (state, K)); the checker still reports it.

Searched before the counterexamples, with no case above `F0`: the full registered grid of 304,964 ring cases (3 and 4 states, 7 lengths, two readouts), 200 adversarial climbs on random 3–5-state graphs, 400 non-steady starts (study TT, `docs/results/TT1_ceiling.json`), plus 24 rings, 160 random networks and 12 climbs in the earlier stress test S1. None of them combined a complete graph, equilibrium, short `T` and rates on very different scales.

## How to take part

1. Get the checker: copy [`nprime/ceiling_check.py`](../../nprime/ceiling_check.py) (needs Python 3.10+, numpy, scipy), or install the package and run `nprime ceiling-check`.
2. Start from a template: `python ceiling_check.py --example counter > mine.json` (or `--example relaxation`).
3. Edit the rates `W[i][j]`, the current increments `C[i][j]`, the length `T` and the readout, then run `python ceiling_check.py mine.json`. Use `--quick` while searching and the full run before submitting. Limits: up to 12 states and (largest exit rate × `T`) ≤ 8000.
4. Submit through a GitHub issue with the **Time-count ceiling challenge submission** form: https://github.com/nihalunfc/nprime/issues/new?template=ceiling-challenge.yml. Paste the JSON and the `--json` output. You can also open a pull request that adds your file to `docs/challenge/submissions/`; the `ceiling-challenge` workflow checks every file there.

Every valid submission is rechecked and listed on the page with credit, including near misses. New records are recorded on the page, in `TIME_THEORY.md` and in the papers that use the ceiling.

## Submission format

Counter (Challenge A):

```json
{
  "kind": "counter",
  "name": "short description",
  "author": "name to credit",
  "rates":    [[0, 10, 3], [3, 0, 10], [10, 3, 0]],
  "currents": [[0, 1, -1], [-1, 0, 1], [1, -1, 0]],
  "T": 10,
  "readout": "K"
}
```

Relaxation (Challenge B):

```json
{
  "kind": "relaxation",
  "name": "short description",
  "transition": [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
  "p0": [1, 0, 0],
  "steps": 20,
  "start": 0
}
```

## How the checker computes

The joint law of `(state, K_t)` is computed exactly, without simulation, by two independent routes: Fourier inversion of the tilted generator, and direct integration of the truncated `(state, K)` chain with `scipy.sparse.linalg.expm_multiply`. The uniform moment `t` is sampled at `M` midpoints, and the result is recomputed at `2M` and `4M` points and with a doubled `K` window. In every case checked so far, `N_T` rises towards its continuous value as `M` grows. The reported `N_T` is the finest Fourier run, and a new record is declared only when every run beats the record by more than `10⁻⁴`.
