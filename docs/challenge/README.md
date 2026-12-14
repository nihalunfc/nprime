# The time-count ceiling challenge

Find a clock that tells apart more moments than its entropy production allows.

Web page: https://nihalsulaiman.com/n-prime/ceiling-challenge/ · Checker: [`nprime/ceiling_check.py`](../../nprime/ceiling_check.py) (numpy + scipy only) · Background: [`docs/research/TIME_THEORY.md`](../research/TIME_THEORY.md), rows C1 and C2′.

## The quantity

A system runs for a time `T`. Pick a moment `t` uniformly at random in `[0, T]` and look only at what the system itself holds at that moment, its readout `X_t`. The **time count** is

    N_T = exp I(t; X_t)

the number of moments that the readout can tell apart (Monti and ten Wolde 2016 and Monti, Lubensky and ten Wolde 2018 use the same quantity for biochemical clocks). A stopped clock has `N_T = 1`; a perfect clock with `n` distinguishable states can reach `n`.

## Challenge A (open): the counting ceiling C2′

**Setting.** A continuous-time Markov jump process on finitely many states with rates `W[i][j]` (jump `i → j`). Local detailed balance: `W[i][j] > 0` exactly when `W[j][i] > 0`. The process starts in its stationary law. An integer current `K_t` starts at `K_0 = 0` and adds `C[i][j]` on every jump `i → j`, with `C[j][i] = −C[i][j]`. The readout is the counter `K_t` alone (readout `"K"`). `t` is uniform on `[0, T]`.

`Σ` is the full-state (Schnakenberg) entropy production over `[0, T]`, in nats (`k_B = 1`):
`Σ = T · ½ Σ_ij (π_i W_ij − π_j W_ji) ln(π_i W_ij / π_j W_ji)`.

**Conjecture (counter readout).** For every such process and every length `T`,

    N_T ≤ F0 + sqrt(Σ / 4π),     F0 = 1.14218

where `F0` is the time count of an unbiased counter (a symmetric random walk) as `T → ∞`.

**Status.** Open for the readout `K`; proofs in limits and special classes are in progress. For large `T` the bound `N_T ≲ sqrt(Σ/4π)` follows from the thermodynamic and kinetic uncertainty relations (row C2). The sharp form at every length is tested, not proven.

**The (state, K) version is false.** On 14 December 2026 an equilibrium counterexample was found for the readout `(state, K)` (detailed balance, `Σ = 0`, steady start, `T = 1`): a 4-state complete graph with rates between 0.0016 and 148 holds `N_T = 1.14968` moments against the ceiling `F0 = 1.14218`. This checker confirms it by both exact routes at every resolution (1.14957 at 200 time points, 1.14967 at 800; file `examples/counterexample-xK.json`). The same network read through `K` alone gives 1.13968, below `F0`. The state adds information about time that the counter alone does not carry, even at equilibrium. The checker still accepts readout `"xK"` and reports it, but it is no longer part of the open challenge.

**To win:** a valid submission that the checker reports as `VIOLATION` (exit code 2): every numerical route and resolution must agree that `N_T` exceeds the ceiling by more than `10⁻⁴`.

**Second prize, the record share.** Even without a violation, the largest share of the ceiling, `4π (N_T − F0)² / Σ`, is a record worth holding. The current best for the readout `K` is 0.45.

### Hints

* For the readout `K` the bound is tight only as `Σ → 0`, where an unbiased counter approaches `F0` from below. The (state, K) counterexample shows that at equilibrium and short `T`, networks with very uneven rates can beat `F0`; whether the counter alone can do the same is the open question.
* The Gaussian drift–diffusion family stays far inside: at Péclet number 8, `N_T = 1.42` against a ceiling of 1.94, and at large Péclet number `N_T − sqrt(Pe/4π)` tends to about 0.41. A counterexample, if one exists, should come from lattice or multi-state effects near equilibrium at intermediate `T`.
* `N_T` depends on the rates only through `rate × T`, so rescale time freely.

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

All numbers below are from `python nprime/ceiling_check.py docs/challenge/examples/<file>` (finest resolution, 800 time points).

Readout `K` (the open challenge):

| Record | Process | `Σ` (nats) | `N_T` | Ceiling | Margin | Share | File |
|---|---|---|---|---|---|---|---|
| Closest approach | Unbiased 4-state counter, all rates 10, `T = 10` | 0 | 1.14159 | 1.14218 | 0.00059 | – | `record-margin-equilibrium.json` |
| Largest share | 3-state ring, forward rates 10, backward 3, `T = 10` | 84.28 | 2.8728 | 3.7319 | 0.859 | 0.45 | `record-share-grid.json` |

Readout `(state, K)` (refuted):

| Case | Process | `Σ` (nats) | `N_T` | Ceiling | Margin | Share | File |
|---|---|---|---|---|---|---|---|
| Counterexample (14 Dec 2026) | 4-state complete graph at equilibrium, rates 0.0016–148, `T = 1` | 0 | 1.14967 | 1.14218 | −0.0075 | – | `counterexample-xK.json` |
| Largest share before the refutation | 3-state driven graph from an adversarial climb, `T ≈ 32` | 491.3 | 5.9916 | 7.3950 | 1.403 | 0.60 | `record-share-climb.json` |

Searched so far with no violation for either readout: the full registered grid of 304,964 ring cases (3 and 4 states, 7 lengths, two readouts), 200 adversarial climbs on random 3–5-state graphs, 400 non-steady starts (study TT, `docs/results/TT1_ceiling.json`), plus 24 rings, 160 random networks and 12 climbs in the earlier stress test S1.

## How to take part

1. Get the checker: copy [`nprime/ceiling_check.py`](../../nprime/ceiling_check.py) (needs Python 3.10+, numpy, scipy), or install the package and run `nprime ceiling-check`.
2. Start from a template: `python ceiling_check.py --example counter > mine.json` (or `--example relaxation`).
3. Edit the rates `W[i][j]`, the current increments `C[i][j]`, the length `T` and the readout, then run `python ceiling_check.py mine.json`. Use `--quick` while searching and the full run before submitting. Limits: up to 12 states and (largest exit rate × `T`) ≤ 3000.
4. Submit through a GitHub issue with the **Time-count ceiling challenge submission** form: https://github.com/nihalunfc/nprime/issues/new?template=ceiling-challenge.yml. Paste the JSON and the `--json` output. You can also open a pull request that adds your file to `docs/challenge/submissions/`; the `ceiling-challenge` workflow checks every file there.

Every valid submission is rechecked and listed on the page with credit, including near misses. A confirmed violation would refute conjecture C2′; it would be recorded on the page, in `TIME_THEORY.md` and in the papers that use the ceiling.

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

The joint law of `(state, K_t)` is computed exactly, without simulation, by two independent routes: Fourier inversion of the tilted generator, and direct integration of the truncated `(state, K)` chain with `scipy.sparse.linalg.expm_multiply`. The uniform moment `t` is sampled at `M` midpoints, and the result is recomputed at `2M` and `4M` points and with a doubled `K` window. In every case checked so far, `N_T` rises towards its continuous value as `M` grows. The reported `N_T` is the finest Fourier run, and a violation is declared only when every run is below the ceiling by more than `10⁻⁴`.
