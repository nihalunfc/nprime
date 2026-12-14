# Pre-registration: which entropy pays for time, on graded brain states (study TG)

Author: Nihal Vellaramkallingal Sulaiman. Written and committed before any signal named below
was analysed. The data have been opened only to read file structure (channel labels, sampling
rates, state and stage labels, file lists).

## Why this study

`docs/research/TIME_THEORY.md`, claim C1 (the relaxation price): for a system with bounded
memory, `ln N_T ≤ mean_t D(p_t ‖ π) ≤ D(p_0 ‖ π)`. Instants are paid for by non-stationary
(relaxation, non-adiabatic) change only. Steady (housekeeping) irreversibility, such as fast
cycles and rhythms, buys none.

Study TC (`TIME_CURRENCIES.md`) could not separate the two currencies. With only wake and NREM,
slow drift and steady irreversibility changed together between states (collinear), so the
primary coefficient was too wide to decide. TG uses data with **many graded states per
subject**, so that the two predictors can vary independently, and it adds a registered
collinearity guard.

## Data (fresh; never analysed in this project)

1. **OpenNeuro ds003380** (Frasch, Walter, Herry, Bauer; Sci. Data 8, 4, 2021). Eleven juvenile
   pigs, nine ECoG channels plus two thalamic channels (reticular and laterodorsal nuclei),
   about 300 s per state at 2000 Hz. States: 1 isoflurane/N₂O baseline, 2 fentanyl, 3 propofol
   at burst suppression, 4 and 5 moderate propofol (10 and 60 min), 6 and 8 gradual ischemia,
   7 and 9–12 recovery. The fentanyl-only group has no states 3–5. `sub-12` is a duplicate
   placeholder (dataset README) and is not used. Channels used: 6–16 (all brain channels).
2. **PhysioNet HMC sleep staging 1.0.0** (Haaglanden Medisch Centrum), human
   polysomnography, all 154 records. EEG F4-M1, C4-M1, O2-M1, C3-M2 at 256 Hz, scored in 30 s
   epochs as W, N1, N2, N3, R. Sleep depth is graded: W, N1, N2, N3.

Both are streamed from S3 (openneuro.org and physionet-open buckets).

## Pipeline (frozen; estimators as in studies TD and TC2)

* Signals are resampled to 128 Hz. A **window** is 300 s of one state. Pigs: the first 300 s of
  each state file (files shorter than 300 s are dropped). Sleep: every non-overlapping 300 s
  window inside a run of consecutive epochs of one stage, at most 6 per stage per subject, chosen
  at random with a seed fixed by subject name.
* Features: log band power (0.5–4, 4–8, 8–12, 12–16, 16–30 Hz) per channel in 0.5 s windows
  (`time_dissipation_fresh.eeg_features`).
* **Time count `ln N_T`**: mean over the window's five 60 s stretches of the permutation-corrected
  decoder count (`decode_mi_feat`, K = 12 instants of 5 s, 20 permutations).
* **Slow drift `D30`** (relaxation proxy): on the top-5 principal components of the features
  (one basis per subject, all its windows pooled), averaged to 1 s bins: the share of variance
  carried by 30 s block means, minus the mean share after 20 shuffles of the 1 s bins.
* **Steady irreversibility `S`** (housekeeping proxy): cross-validated Gaussian
  time-irreversibility (`gauss_irrev`, `cv`) of the same 5 components at 0.5 s, lag 1.
* **Fast irreversibility `F`** (secondary): the same estimator on the raw signal at 64 Hz,
  projected on the subject's top-5 raw components.
* **Power** (energy proxy): log of mean broadband (0–30 Hz) power.

Inside each subject, every quantity is rank-transformed and standardised across that subject's
windows. Subjects with fewer than 4 complete windows are dropped. Regressions are pooled over
subjects, without intercept. Intervals are 95 % percentile intervals from **10,000** bootstrap
resamples of subjects (seed 20261214). The larger number answers TC's finding that a call on
the bar could flip with the seed.

## Hypotheses (each in each data set)

* **G0 (guard).** The pooled within-subject rank correlation of `D30` and `S` must satisfy
  |r| ≤ 0.7. If it does not, that data set is **undecidable** for G1, and G1 is not scored there.
* **G1 (primary: steady irreversibility buys no instants).** Regress `ln N_T` on `D30` and `S`.
  The upper end of the 95 % interval of the `S` coefficient must be below +0.10.
* **G2 (slow change buys instants).** In the same model, the lower end of the `D30` interval is
  above 0.
* **G3 (fast scale).** Regress `ln N_T` on `D30` and `F`: the upper end of the `F` interval is
  below +0.10.
* **G4 (energy, descriptive).** Coefficients of `ln N_T` on `D30`, `S` and power together.

## Verdict rules

* **Supported**: G0 and G1 pass in both data sets.
* **Contradicted**: in either data set, the `S` coefficient has its whole 95 % interval above 0
  (steady irreversibility buys instants beyond slow change, against C1).
* **Undecidable**: G0 fails in both data sets.
* Otherwise **inconclusive**, with every test reported.

Secondary (reported, not part of the verdict): the same scores on pig sedation states only
(1–5) and on sleep stages only (N1, N2, N3, R).

Every failure, dropped subject and estimator problem is reported in the results file under
"Faults and dead ends". Changes after this commit are dated amendments, made before the
affected statistic is computed.

## Dead ends found while choosing data (before registration)

* DANDI:001285 (Purdon et al. 2013, graded propofol, 64-channel EEG) holds one subject, with no
  sampling rate or concentration timeline in the file. DANDI:001286/001287 are empty.
* The Cambridge propofol sedation EEG (Chennu et al. 2016; baseline, mild, moderate, recovery)
  and the figshare copy of the pig metabolic data are on hosts this compute environment cannot
  reach.
* OpenNeuro ds005620 (propofol, Oslo) has wake and one sedation level, not a graded series.

## Amendment A1 (14 Dec 2026, after fetching, before any statistic)

Reading the pig file lists showed three things the registration did not cover.

* Five animals have an extra file `*_state6_full.edf` or `*_state8_full.edf` (15–32 min) next to
  the 300 s file of the same state. These are longer recordings of a state already present, so
  they are dropped; each state counts once.
* State labels also include `2.5`, `5.5`, `7a` and `7b` (intermediate measurements). They are
  kept as separate states. The sedation-only secondary set is states 1, 2, 2.5, 3, 4, 5, 5.5
  (everything before the first ischemia).
* `participants.tsv` names both `sub-07` and `sub-11` as animal P_794. The files in `sub-07` are
  named P_749 (the animal the dataset paper lists and the table omits), and the signals differ,
  so the two are treated as separate animals.

One pig run had started before this amendment. It was stopped and its two output files were
deleted unread.

## Amendment A2 (14 Dec 2026, after the runs, before any statistic)

In three sleep records (SN014, SN064, SN135) the irreversibility estimator stopped on a singular
covariance matrix, which happens when a channel is flat. A window whose estimator fails now gets
no value for that quantity and is dropped from the tests that need it, as the registration
already does for missing values. All three records keep fewer than 4 complete windows, so they
drop out. No statistic had been computed when this change was made.
