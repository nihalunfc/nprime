# Pre-registration: the two currencies of time inside single brains (study TC)

Author: Nihal Vellaramkallingal Sulaiman. Written and committed before any statistic was
computed on the data named below. The data have been opened only to read file structure
(group names, state labels, unit counts), not spike times.

## Theory being tested

`docs/research/TIME_THEORY.md`, Section 3 (C1, the relaxation price): for a system with
bounded memory, `ln N_T ≤ mean_t D(p_t ‖ π) ≤ D(p_0 ‖ π)`. Instants are paid for only by
non-stationary (relaxation, non-adiabatic) change. Steady (housekeeping) irreversibility, such
as fast cycles and rhythms, buys none and speeds up forgetting.

Applied to a brain state inside one session, the theory predicts:

1. **Steady irreversibility does not buy instants.** Fast-scale irreversibility does not move
   with the count once slow change is accounted for.
2. **Slow change does buy instants.** Slow non-stationary drift moves with the count.

## Data (fresh; never analysed in this project)

* **DANDI:000939**: mouse postsubiculum, wake and NREM sleep (Duszkiewicz, Peyrache et al.),
  31 sessions.
* **DANDI:000166**: mouse primary visual cortex, awake, NREM and REM (Senzai, Buzsáki et al.),
  19 sessions.

Only units and the sleep-state intervals are read (`intervals/sleep_states` in 000939;
`processing/Neural states/Sleep states` in 000166), streamed from the DANDI S3 bucket.

## Pipeline (frozen; same code as study TD)

* Unit selection `sleep_time.select_units`; time count `sleep_time.time_count_sleep`
  (60 s stretches, 12 blocks of 5 s, LDA decoder, permutation-corrected, ≤ 20 stretches per state).
* Irreversibility `time_dissipation.irrev_states`: `E1cv_k5_t0.25` (cross-validated Gaussian
  estimate, 5 principal components, 0.25 s bins) is the **steady irreversibility** measure.
* **Drift index `D30`**: the share of the variance of the top-5 principal components (1 s bins)
  carried by 30 s block means inside non-overlapping 300 s windows of one state, minus the same
  share after the 1 s bins are shuffled within the window (mean of 20 shuffles). The
  principal components are fitted once per session, on the 300 s windows of all states pooled. It is
  computed only from bouts of at least 300 s. Its time scale (30 s blocks over 300 s) is
  separate from the count's (5 s blocks over 60 s).
* Firing rate: mean rate of the selected units in the state.
* Sessions with fewer than 20 selected units, or without both wake and NREM count values, are
  dropped. States without a `D30` value are dropped from tests that need it.

The unit of analysis is a **within-session state pair**: every pair of states that both have
values in one session. Each test counts the pairs in which two quantities move in the same
direction (same sign of the difference).

## Hypotheses

* **H1 (replication of TD H8).** `ln N_T` and steady irreversibility move in opposite directions
  in more than half of the pairs (one-sided binomial test, p < 0.05), in each data set.
* **H2 (slow change buys instants).** `ln N_T` and `D30` move in the same direction in at least
  65 % of pairs (one-sided binomial test against 50 %, p < 0.05), in each data set.
* **H3 (primary: steady irreversibility buys none).** In each data set, take the
  within-session differences across all pairs, rank-transform them, and regress
  `Δ ln N_T` on `Δ D30` and `Δ steady irreversibility`. The coefficient on steady
  irreversibility must not be positive: the upper end of its 95 % bootstrap interval (2,000
  resamples of sessions) must be below +0.10.
* **H4 (energy, replication of TD H6).** Firing rate moves with `ln N_T` in more than half
  of the pairs (one-sided p < 0.05), in each data set.

## Verdict rules

* **Supported**: H3 passes in both data sets, and H2 passes in at least one.
* **Contradicted**: in either data set, the H3 coefficient is positive with its 95 % interval
  above 0. Steady irreversibility would then buy instants beyond slow change, against C1.
* Otherwise **inconclusive**, with each test reported.

Every failure, dropped session and estimator problem is reported in the results file under
"Faults and dead ends". Changes after this commit are recorded as dated amendments, made
before the affected statistic is computed.

## Amendment A1 (14 Dec 2026, after fetching, before any statistic)

One 000166 file (sub-YMV03) has no `brain_region` column in its units table. Every 000166
recording is from primary visual cortex, so its units are labelled `VISp`. This changes data
loading only. The 000166 files also contain a micro-arousal state (`ma`); it is not one of the
three analysed states and is ignored, as the frozen pipeline already does.

## Registration TC2: within-state windows (14 Dec 2026, after TC was scored, before any TC2 statistic)

TC could not separate the two currencies: every H3 pair was a wake–NREM pair, and drift and
steady irreversibility both differ between those states. TC2 compares windows **inside one
state**. It uses the same 49 cached sessions and the same frozen estimators.

* **Windows.** Every non-overlapping 300 s window that lies inside a single wake or NREM bout.
  For each window:
  * `ln N_T` is the mean of the decoder count (`decode_mi`, K = 12, 20 permutations) over its
    five 60 s stretches;
  * `D30` is as in TC, on the session's pooled basis;
  * steady irreversibility is `gauss_irrev` cv on the top-5 components at 0.25 s, using the
    session basis fitted on all windows pooled;
  * rate is the mean rate.
* **Unit of analysis.** A session × state cell with at least 8 windows. Inside each cell, the
  three quantities are rank-transformed and standardised.
* **H5 (primary).** Pool the cells of a data set and regress the standardised `ln N_T` ranks on
  the `D30` and steady-irreversibility ranks. The 95 % bootstrap interval (2,000 resamples of
  sessions) of the steady-irreversibility coefficient must have its upper end below +0.10.
* **H6.** The `D30` coefficient is positive, with the lower end of its 95 % interval above 0.
* **Verdict.** "Steady dissipation buys no instants" is **supported** if H5 passes in both data
  sets. It is **contradicted** if, in either data set, the steady-irreversibility coefficient has
  its 95 % interval above 0. Otherwise it is **inconclusive**.
