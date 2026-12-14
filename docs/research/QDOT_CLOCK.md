# Study QD1: the time count of a published quantum-dot clock

Author: Nihal Vellaramkallingal Sulaiman. Registration: `QDOT_CLOCK_PREREG.md` (commit 040ef60,
pushed before any time count was computed). Code `nprime/qdot_clock.py` (run + `summarize`),
post-hoc control `nprime/qdot_null.py`; results `docs/results/QD1_qdot_clock.json`,
`docs/results/QD1_null_control.json`.

**Data (not ours).** Wadhia, Meier, Fedele, Silva, Nurgalieva, Craig, Jirovec, Saez-Mollejo,
Ballabio, Chrastina, Isella, Huber, Mitchison, Erker and Ares, *Entropic costs of extracting
classical ticks from a quantum clock*, PRL 135, 200407 (2025), arXiv:2502.00096. Public traces,
state assignments, tick lists and fitted rate matrices (MIT licence):
github.com/aspects-quantum/equilibrium-clock-public. 36 traces of 30 minutes (9 DQD biases × 4
readout settings), dc channel, sampled every 17.1 ms. Nothing from that repository is committed here.

**Why this experiment.** The authors showed that the entropy of *reading and recording* the
ticks dwarfs the entropy of the ticking itself, and that the recorded jump sequence keeps time
even when the dot is at equilibrium. Axiom A2 of the theory ("only what is held counts") and
ledger row C2‴ ("laws need full-state entropy") say exactly this, so the data can test them on
someone else's hardware.

## Verdicts

| | Hypothesis | Result | Verdict |
|---|---|---|---|
| QD-H1 | net counter `N_T` within 15 % of the fitted model where the model gives ≥ 1.5 | 14 of 20 (70 %, bar 75 %); all 72 ratios 0.79–1.16. At high bias the data sit 10–20 % below the model, as expected if short visits are missed at 17 ms sampling | **fail** (narrow) |
| QD-H2 | net counter below the clockwork ceiling `F0 + sqrt(Σ_clock T/4π)` | T = 60 s: no point estimate above (2 of 36 bootstrap upper ends above). T = 300 s: 4 of 36 point estimates above, all near equilibrium (largest 1.264 against 1.236) | **fail as registered**; see the control |
| QD-H3 | the jump record beats the clockwork-only ceiling; the full ceiling (recorder included) holds | jump record above the clockwork ceiling in **72 of 72** cases (zero bias: 4.3–9.6 instants at 60 s, 8.1–20.2 at 300 s, against ceilings 1.17–1.48); below the full ceiling with the paper's lowest recorder cost (10⁹ k_B per tick) in 72 of 72 (ceilings 1.5×10⁴–8.8×10⁴) | **pass** |
| QD-H4 | `N_T ≈ sqrt(S T/2π) + 0.37` within 15 % (T = 300 s, `N_T ≥ 2`) | 23 of 45. Net counter 6 of 8 (ratios 0.82–1.35); jump record 17 of 37, data above the Gaussian formula (ratios up to 1.94) | **fail** |
| QD-H5 | relaxation price `ln N_T ≤ −ln π₀` after the dot empties | 0 violations in 36; at most 1.8 % of the bound used; data within 1 % of the fitted model in every trace (0.997–1.009) | **pass** |

## The control that decides how to read QD-H2 (post hoc)

At 300 s, a 30-minute trace contains only about six independent windows, so the plug-in count
is biased and noisy. To size this, each trace's fitted Markov model was simulated 20 times at
the same sampling and length and run through the same estimator (7 traces). Near equilibrium the
exact model count at 300 s is 1.12–1.14, but the estimator returns 1.15–1.20 on simulated data,
with 97.5 % points 1.25–1.31. Four of the five near-equilibrium data values lie inside that
simulated range; trace 5197 (1.264) is 0.016 above it and 0.028 above its ceiling. At 60 s the
estimator is unbiased to within 0.02 and no point estimate exceeds its ceiling.

Reading: the QD-H2 failure is an estimator fault at long windows, not evidence against the
ceiling C2′, but one marginal trace is logged as open. A clean test of C2′ on this device needs
longer traces or a bias-corrected estimator, which the authors' public data cannot give.

## What the experiment adds to the theory

1. **Records are paid for by the recorder (A2, C2‴), measured.** At zero bias the dot's own
   dissipation allows at most 1.2–1.5 instants; the recorded jump sequence holds up to 20 in
   five minutes. The extra instants are paid for by the sensor: the full ceiling with its
   entropy holds by four orders of magnitude.
2. **The relaxation price holds on quantum hardware** to within 1 % of the model, with the
   count tiny (`ln N_T ≤ 0.027`) because the dot forgets its start in a fraction of a second.
3. **The precision–count dictionary works for the net counter** (`S = J²/2D`, so
   `N_T ≈ sqrt(ST/2π)`), and fails for the jump record, whose increments are wider than Gaussian
   over five minutes (slow drift of the rates, which the paper also reports).
4. **Cost per instant.** At zero bias the sensor spends at least 10⁹ k_B per tick, about
   9×10¹⁰ nats in five minutes, for about 20 instants; the counting ceiling would need only
   `4π(N_T − F0)² ≈ 4,500` nats. The factor of about 2×10⁷ measures how far charge sensing is
   from the thermodynamic limit of recording.

## Double-check (independent code, `nprime/time_routes_check.py`, `docs/results/RC_routes_check.json`)

- The net counter was recomputed from the authors' own tick lists instead of the link flux. At 60 s it agrees within 3 % in 34 of 36 traces. The tick-list count reads 2–3 % higher because it counts completed cycles. The two exceptions are low-SNR traces (5190, 5537, SNR ≈ 3), whose tick lists give no time at all (N_T = 1.00). No verdict changes.
- The relaxation-price check was recomputed: the largest ln N_T is 0.027, against the smallest bound of 0.44.
- The partial-readout laws were rechecked with brute-force joint tables in 300 new random cases (60 rising steps). No rise exceeded V or H.
- The timing-error bound was checked on 2,000 random channels with deliberately poor decoders. There were 0 violations.
