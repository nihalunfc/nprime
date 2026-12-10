# Study TD: does the brain's time count follow its entropy production? — pre-registration

Written and committed **before any new entropy-production estimate was computed on real data** (2026-12-10, 2:37 AM ET; commit c6a43ad). Results go in [TIME_DISSIPATION.md](TIME_DISSIPATION.md); nothing here is edited after the run except dated amendments.

## Why

Study G5 ([SLEEP_TIME.md](SLEEP_TIME.md)) tested the flagship prediction that the brain's quantity of time N_T = exp I(t; X_t) rises with entropy production. It found the opposite: Spearman ρ(ln N_T, σ) = −0.31 over 139 session × state points, and within sessions the two moved in opposite directions in 73 of 107 state pairs. σ there was a single estimator: the time-irreversibility of one variable (the population total, cut into 8 levels) at one lag (50 ms). This study asks whether that contradiction is real or an artifact of the estimator, and what law links the time count to irreversibility.

## Known before this note (synthetic only, no real data)

`python -m nprime.time_dissipation theory` (results `td_out/theory.json`, reported in full later) was run on simulated data while the estimators were written:

1. **Estimators recover known entropy production.** On a 2D rotating Ornstein–Uhlenbeck process with exact pair KL known, the held-out Donsker–Varadhan estimate (E1, below) is within 3 % of the exact value at all tested lags. The cross-validated quadratic estimate falls up to 30 % short when the KL is above about 0.4 nats.
2. **One variable can be blind.** When the same rotating latent drives 60 Poisson units, the population total (k = 1) shows zero irreversibility at every timescale. Five or ten principal components recover it.
3. **The within-history time count is unchanged when time is reversed.** Decoding a reversed stretch gives the same mutual information, to 3·10⁻¹⁶.
4. **At a fixed stationary law, the time count is not monotone in entropy production.** In the rotating OU with correlation time 10 s, adding circulation first raises ln N_T (0.44 → 0.57 at a 60 s period), then a fast rhythm (5 s or 1 s period) collapses it (0.08, 0.05), while entropy production rises by four orders of magnitude.

These shaped the hypotheses below. They are not tests.

## Outcome (fixed)

ln N_T is the G5 estimator, unchanged: K = 12 instants of 5 s in 60 s state-pure stretches, one 50 ms glimpse of all selected units, shrinkage LDA, two-fold CV by alternating 1 s blocks, minus the mean of 20 permutations; per session × state it is the mean over stretches. **For the G5 data the published values in `docs/results/G5_sleep_time.json` are used as they are** (frozen since 8 Dec). New data sets use the same code (`nprime.sleep_time.decode_mi`).

## Irreversibility estimators (fixed)

Per session × state, pooled over **all scored time of that state** (pairs never cross a bout boundary):

- **E0**: the G5 estimator (KL between the joint law of (S_t, S_t+1) and its reverse; S is the population total in 8 quantile levels of the session; lag 50 ms), pooled over all bouts.
- **E1 (primary)**: Gaussian time-irreversibility of y = the top k = 5 principal components of square-root spike counts in bins of width τ, lag one bin. The PCA is fitted per session on an equal-time sample of each state (up to 10 minutes each). Estimate = held-out Donsker–Varadhan lower bound: the Gaussian log-ratio is fitted on one half of the pairs (alternating blocks of 20 pairs) and evaluated on the other, averaged over both directions. τ ∈ {0.05, 0.25, 1, 5} s. A point needs ≥ 4k + 10 pairs.
- **Secondary**: the cross-validated quadratic estimate (E1cv) and k = 1 and k = 10 versions of E1.
- **Energy proxy**: mean firing rate (spikes dominate the brain's energy budget, Attwell & Laughlin 2001).

## Hypotheses

On the G5 points (39 sleep sessions: DANDI:000061 and 001695; 18 isoflurane sessions: DANDI:000458):

- **H0 (reproduction)**: ρ(ln N_T, E0) < 0 with p < 0.05.
- **H1 (timescale matching, primary)**: ρ(ln N_T, E1 at τ = 5 s) > 0 with p < 0.05, **and** within sessions, the two change in the same direction in more than half of the state pairs (one-sided binomial, p < 0.05).
- **H2 (fast irreversibility goes against the count)**: ρ(ln N_T, E1 at τ = 50 ms) < 0 with p < 0.05.
- **H3 (not a one-variable artifact)**: at τ = 50 ms, ρ is negative for both k = 5 and k = 10.
- **H4 (crossover)**: ρ(ln N_T, E1 at τ) rises strictly with τ over the four timescales.
- **H5 (energy)**: ρ(ln N_T, firing rate) > 0 with p < 0.05.

## Fresh data (nothing binned yet)

1. **Neocortex sleep, rats**: DANDI:000041 (Watson et al. 2016, frontal cortex, scored wake / NREM / REM). Session criteria and units as in G5 (rate ≥ 0.1 Hz in wake and NREM, ≥ 20 units).
2. **Arousal in awake mice**: Allen Brain Observatory Visual Coding Neuropixels, all 26 `functional_connectivity` sessions, the 30-minute spontaneous block (grey screen). Units: Allen quality filters (`quality == good`, ISI violations < 0.5, amplitude cutoff < 0.1, presence ratio > 0.9) and rate ≥ 0.1 Hz. One-minute stretches are split into three arousal groups by mean running speed (session terciles); each tercile is a "state". If a tercile has fewer than 3 stretches, the session is skipped.
3. **Human sleep EEG**: OpenNeuro ds005555 (Bitbrain open-access sleep data set, PSG, majority vote of three human scorers), subjects 1–40 in numeric order. Stages W, N1, N2, N3, REM (codes 0–4; other codes dropped). Six EEG channels (F3, F4, C3, C4, O1, O2). Features per 0.5 s window: log power in 0.5–4, 4–8, 8–12, 12–16, 16–30 Hz for each channel (30 features). N_T: same decoder with 0.5 s windows as the glimpse (10 per instant, 1 s CV blocks). Irreversibility: E1 on the top 5 PCs of the 30 features at τ = 0.5, 1 and 5 s; the fast scale is the raw six-channel EEG, downsampled to 64 Hz, lag one sample (E1, k = 5 PCs of the 6 channels).

For each fresh set, H1 and H2 are tested on its own points (pooled ρ, same thresholds; the within-session part of H1 uses its own state pairs).

## Verdicts

- **Artifact of the estimator / timescale**: H1 passes on the G5 points and in at least 2 of the 3 fresh sets.
- **Contradiction robust**: ρ(ln N_T, E1 at 5 s) < 0 with p < 0.05 on the G5 points and in at least 2 of the 3 fresh sets.
- Otherwise **mixed**.
- **Law "the time count follows slow irreversibility, not fast"**: supported if H1 and H2 both pass on the G5 points and in at least 2 fresh sets.

## Exploratory (reported, no pass/fail)

The fraction of the top-5-PC variance carried by the 5 s instant means (f_slow), as a descriptive predictor of ln N_T (close to what the decoder uses, so it is near-circular). The **ensemble time count**: how many 5 s instants of the first minute after an NREM onset a decoder trained on other bouts can tell apart. This is the count a system shares across repetitions, and the uncertainty relations bound it by dissipation.

## Amendment A1 (2:50 AM ET, 10 Dec 2026): after the G5 re-analysis, before any fresh data was fetched or binned

The G5 points were analysed as registered (results in TIME_DISSIPATION.md). Three facts came out that change what the fresh sets should be asked. The registered hypotheses H0–H5 and verdict rules stay in force for the fresh sets, unchanged. These are added:

1. **G5's σ was mostly estimator bias.** Per 60 s stretch, the plug-in KL on 64 cells gives about 0.034 nats even after the stretch is shuffled (which makes it exactly reversible), against 0.037 on the real data (7 sessions, 14 states). Pooled over all scored time, the same estimator is 10–100 times smaller.
2. **k = 1 cannot see irreversibility under a Gaussian estimator.** A scalar stationary Gaussian pair is always reversible, so the k = 1 version of E1 is identically zero and is dropped.
3. **The DV estimate at τ = 5 s is unstable when there are few pairs** (values far below zero in REM and isoflurane). For the fresh sets, E1cv is reported next to it at every τ.

**New hypotheses for the fresh sets** (within session, state pairs, one-sided binomial p < 0.05):

- **H6 (energy, not irreversibility)**: ln N_T and firing rate (for EEG: broadband 0.5–30 Hz power) change in the same direction in at least 75 % of state pairs.
- **H7 (sleep: irreversible but poor in instants)**: in sleep sets, NREM (EEG: N2 and N3) is more irreversible than wake by E1cv at τ = 0.25 s (EEG: 0.5 s), and has a lower ln N_T, in at least 75 % of sessions.
- **H8 (direction of the within-session link)**: within sessions, ln N_T and E1cv at τ = 0.25 s (EEG: 0.5 s) move in **opposite** directions in more than half of the state pairs.

## Amendment A2 (3:30 AM ET, 10 Dec 2026): Allen runtime, before any Allen statistic

Allen sessions have 500–1,000 units after the quality filters. One shrinkage-LDA fit on that many features takes about 5 s, so the registered plan would need about 1.7 hours per session (11 hours in all). So for the Allen set only, the time count and the PCA use the **150 units with the highest spontaneous firing rate** (all of them if fewer). This is the same order as the largest G5 sessions. Nothing else changes. No Allen time count or irreversibility value had been computed when this was written; the runs that had started were stopped and their partial output deleted. Two sessions whose download was cut by the network are retried.
