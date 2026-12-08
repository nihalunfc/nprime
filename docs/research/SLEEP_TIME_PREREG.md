# Study G5: brain-wide emergence in natural sleep, and the brain's time count — pre-registration

Written and committed **before any spike train from the sleep data sets was binned or any statistic computed** (2026-12-08, 3:55 PM ET). Read so far: dandiset descriptions, and for one file of each sleep data set the table names, unit area labels and state labels. For DANDI:000458 (isoflurane) the state-level results of study G4 are known; the time count has not been computed on it. Results go in [SLEEP_TIME.md](SLEEP_TIME.md); nothing here is edited after the run except dated amendments.

## Questions

1. **Sleep.** Do the six predictions of study G4 ([BRAIN_ONSET_PREREG.md](BRAIN_ONSET_PREREG.md)) hold for natural sleep (wake → NREM), which changes coupling without a drug?
2. **Time.** The flagship paper *How much time is there?* defines the quantity of time of a system as N_T = exp I(t; X_t), the number of instants its state can tell apart. Is N_T of a living brain higher awake than asleep or anaesthetised, and does it track entropy (nihal's hypothesis: time is caused by entropy)?

## Data (fixed now)

- **Sleep, primary:** DANDI:000061 (Girardeau et al. 2017; rats; units labelled `hpc`, `cen`, `cpu`, `ladl`; states Awake / Non-REM / REM in `processing/behavior/states`).
- **Sleep, secondary:** DANDI:001695 (mouse; CA1, CA3, RSC via `units/cell_area`; states WAKE / NREM / REM in `intervals/SleepStates`; rows labelled `Ripple` ignored).
- **Anaesthesia (time count only):** DANDI:000458, the 17 G4 sessions and unit selection.
- Units: all sorted units in the file (these sets carry no Allen quality metrics), rate ≥ 0.1 Hz in both wake and NREM; areas with ≥ 20 such units; a session is analysed if it has ≥ 3 areas (sleep predictions) or ≥ 20 units in total (time count). Bins 50 ms; state segments = scored bouts, bins inside a bout only.

## A. Sleep predictions (same estimators as G4)

- **S1** C_brain(NREM) > C_brain(wake) in ≥ 75 % of sessions.
- **S2** C_brain ≥ 1 nat in NREM in a majority of sessions, and < 1 nat in wake in a majority.
- **S3** where S2 holds in NREM, g₂ < 1 in a majority.
- **S4 (abrupt)** Every scored wake → NREM transition with ≥ 60 s of wake before and ≥ 120 s of NREM after: ln R(t) in 10 s windows, step 2.5 s, from −60 to +120 s; logistic fit. Eligible if b > 3 × the SD of ln R over wake windows of the session; abrupt if 10–90 % rise ≤ 30 s and ΔBIC ≥ 10 over a straight line. Pass if a majority of eligible transitions (pooled over sessions) are abrupt.
- **S5 (brain-wide)** for abrupt transitions, area onsets (same fit on ln R_b) within ± 30 s of the brain onset and IQR ≤ 15 s, in a majority.
- **S6** brain total bimodal (BC > 5/9 and dip p < 0.01) in NREM in a majority, not in wake in a majority.
- REM: reported, no pass/fail.

## B. Time count (new)

**Estimator (fixed now).** For each session and state, take state-pure stretches of 60 s (non-overlapping; at most 20 per state; the same number of stretches in every state of a session, the minimum available, at least 3). Cut each stretch into K = 12 instants of 5 s. Features: spike counts of all selected units in 50 ms bins (100 bins per instant), square-root transformed. Decoder: shrinkage linear discriminant (scikit-learn LDA, `solver="lsqr", shrinkage="auto"`) trained to name the instant from one bin, two-fold cross-validated by alternating 1 s blocks. From the pooled test confusion matrix, I = plug-in mutual information between true and decoded instant, minus the mean of the same quantity with instant labels permuted within the stretch (20 permutations). **ln N_T = mean over stretches of I** (nats; ceiling ln 12). This counts how many 5 s instants a single 50 ms glimpse of the population can tell apart within a minute: a decoding lower bound on exp I(t; X_t).

**Entropy measures (fixed now).** Per stretch: (i) *state entropy* H = plug-in entropy of the brain total S (counts of active units per bin); (ii) *entropy production* σ = KL between the joint law of (S_t, S_{t+1}) and of (S_{t+1}, S_t), with S cut into 8 quantile levels of the session (nats per bin; time-irreversibility estimate). Also mean firing rate.

- **T1** ln N_T(wake) > ln N_T(NREM) in ≥ 75 % of sleep sessions, and ln N_T(awake) > ln N_T(isoflurane) in ≥ 75 % of the 17 G4 sessions.
- **T2** median ordering wake ≥ REM > NREM (sleep sessions with ≥ 3 REM stretches).
- **T3 (time = entropy)** over all session × state points, Spearman ρ(ln N_T, σ) > 0 with p < 0.05, **and** it stays > 0 (p < 0.05) as a partial correlation controlling for firing rate. Reported alongside: ρ(ln N_T, H).
- **T4 (order costs time)** within sessions, the state with higher C_brain has lower ln N_T in ≥ 75 % of state pairs (wake/NREM, awake/isoflurane).

**Controls.** (1) Firing-rate matching: thin spikes of the higher-rate state to the lower state's per-unit rates, recompute ln N_T (5 repeats). (2) Unit count: with ≥ 40 units, recompute on a random half of the units. (3) Instant length: K = 6 instants of 10 s and K = 30 instants of 2 s.

## Verdicts

Sleep part: **supported** if S2, S4, S5 and S6 pass; **partly** if S4 or S6 passes; else **not supported**. Time part: the hypothesis "time tracks entropy in the brain" is **supported** if T3 passes, **contradicted** if ρ(ln N_T, σ) < 0 with p < 0.05, otherwise **undecided**. T1, T2, T4 reported with pass/fail.

## Amendment A1 (3:58 PM ET, after fetching the files and listing their contents, before any statistic)

Fetching showed three facts about the files that the plan did not anticipate. Decided before any spike train was binned:

1. **DANDI:000061 has two file layouts.** Rat11 files hold areas in `units/location` and states in `processing/behavior/states`; Rat08–Rat10 files hold areas in `units/region` and two scorings, `sleep_states` (sws/Rem/drowsy/wake) and `sleep_states_buzcode` (WAKE/NREM/REM). We use `sleep_states_buzcode`, the lab's standard scoring with the same three states as the other files. Units labelled `unknown` (and mixed labels such as `bla/blv`) are not an area; mixed labels are kept as their own label and simply rarely reach 20 units.
2. **Files without scored states** (four 001695 files and three others) are skipped. 39 sessions remain: 24 rat (000061) and 15 mouse (001695).
3. **Isoflurane time count.** DANDI:000458 has electrical pulses every ~4 s in both the awake and the anaesthetised blocks, so 60 s pulse-free stretches barely exist. For the time count there, stretches are 60 s of *pulse-free bins* (the G4 exclusion window, bins kept in time order and joined); instants are 100 consecutive kept bins. Awake and isoflurane are treated identically.

## Amendment A2 (4:00 PM ET, before the full run)

Runtime. One decoder fit takes about 0.2 s, so the plan as written needs roughly four hours on four cores. Main analysis unchanged (20 permutations per stretch). Controls reduced: firing-rate matching uses 2 repeats instead of 5, and every control uses 5 label permutations instead of 20. Before this note, a smoke test ran the decoder on two wake and two NREM stretches of one 001695 session (to time it and check it runs); those four numbers are not used.
