# Study NR: new routes to test the entropy–time theory

Author: Nihal Vellaramkallingal Sulaiman. Registration: `TIME_ROUTES_PREREG.md` (commit f89d378,
pushed before any code ran). Code `nprime/time_routes.py`; results `docs/results/NR_time_routes.json`
(`python -m nprime.time_routes --out DIR`, about 2 minutes on one core).

## NR1 Timing error certifies instants

**Theorem.** Let `t` be uniform on `M` grid points of `[0, T]` (spacing `Δ`) and `t̂(X_t)` any
estimator of the moment from the state. Then

    N_T ≥ T / sqrt(2πe (MSE + Δ²/12)).

*Proof.* `ln N_T = ln M − H(m | X)` for the grid index `m`. For any function `m̂(X)`,
`H(m | X) ≤ H(m − m̂(X)) ≤ ½ ln(2πe (E(m − m̂)² + 1/12))` (maximum entropy of an integer-valued
variable with a given second moment, Cover and Thomas). Multiply by `Δ`. ∎

Combined with the ledger's ceilings, every ceiling on instants becomes a **floor on how well any
system can tell the time from its own state**:

* relaxation (C1, Lean): `RMSE² ≥ T² e^{−2D(p₀‖π)}/(2πe) − Δ²/12`, so a system that starts
  `D₀` nats from equilibrium cannot time an interval of length `T` better than about
  `T e^{−D₀}/4.13`;
* counting (C2′, conjecture): `RMSE ≥ T / (4.13 (F0 + sqrt(Σ/4π)))` in the continuum.

The bound also turns any decoder run on real data into a certified lower bound on `N_T`,
with no mutual-information estimate.

| | Hypothesis | Result | Verdict |
|---|---|---|---|
| NR1-H1 | 0 violations | 0 in 16 counters, 400 registered relaxations, 300 extra relaxations (both decoders) | pass |
| NR1-H2 | best decoder recovers ≥ 0.80 of `N_T` for counters with `N_T ≥ 3` | median 0.855 (range 0.851–0.856, 9 cases) | pass |
| NR1-H3 | relaxations: median recovery below counters but above 0.5 | not testable as registered: no relaxation reached `N_T ≥ 2` (largest 1.91). Post hoc, for `N_T ≥ 1.5` (51 cases) median 0.87, min 0.82 | not testable; post hoc above 0.5 |
| NR1-H4 | naive decoder `K/J` recovers ≥ 0.70 for counters | median 0.81 | pass |

Deviation: the counters are single-state counters (+1 at rate `a`, −1 at rate `b`, Skellam
law), not 2-state rings; they have the same drift and diffusion and the ring's long-time limit.
The recovery tends to 0.856 as the count grows: the loss is the cost of the posterior width
changing with `t`.

A further reading: relaxing systems hold few instants (the largest of 700 random relaxations,
including sharp starts on up to 8 states, was 1.91). This is C1 at work: `ln N_T ≤ D₀`, and
random `D₀` are small.

## NR2 Do hotter bodies hold fewer instants? (Mpemba)

1,900 Arrhenius networks (100 more were frozen by rate underflow and skipped), hot and warm
Boltzmann starts, relaxed in a cold bath; `t` uniform on 240 points of `[0, 5/λ₂]`.

| | Hypothesis | Result | Verdict |
|---|---|---|---|
| NR2-H1 | `ln N_T ≤ mean_t D(p_t‖π)` | 0 violations in 3,800 histories | pass |
| NR2-H2 | time inversions in ≥ 30 % of Mpemba pairs, ≤ 5 % of others | 4 of 57 Mpemba pairs (7 %), 0 of 1,843 others; all 4 at `ln N_T < 0.002` | **fail** (first part) |
| NR2-H3 | count follows mean distance in ≥ 85 % of pairs, starting distance less often | 100 % against 99.8 % | pass (weak contrast) |

What it says: the time count follows the distance still to relax, averaged over the history,
in every pair; but on a history window set by the slowest mode the Mpemba crossing happens in
the first few grid points and barely moves the count, so hot starts almost never hold fewer
instants. A sharper test needs a grid that resolves the fast transient (log-spaced moments),
which is a new registration, not a re-analysis.

## Roadmap of further routes (not yet started)

1. **Measurement and feedback.** A Maxwell demon should buy instants only up to the
   information it gains; expected form: the ceiling with `Σ` replaced by `Σ + I_meas`
   (Sagawa–Ueda). Exact feedback-controlled counters.
2. **Does emergence buy time?** Coupled noisy counters that synchronise past the one-nat onset:
   is the count per nat of `n` coupled counters above the `√n` of independent ones?
3. **Ageing as a clock.** In the trap model of glasses the state holds its age; prediction: a
   logarithmic count, bounded by C1 with `D₀` set by the quench depth.
4. **Stochastic resetting.** Resetting at rate `r` erases instants; count saturates at a value
   set by `rT`, paid at `ln N_T` per reset (Landauer).
5. **Clocks with memory.** Renewal clocks with non-exponential waiting times, against the
   2025 clock uncertainty relation (Prech et al., PRX 2025) and its non-Markov extensions.
6. **Mpemba, resolved.** NR2 with log-spaced moments and the published colloid Mpemba
   experiment (Kumar and Bechhoefer, Nature 2020) as the data test.
