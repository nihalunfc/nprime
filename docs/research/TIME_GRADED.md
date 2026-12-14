# Study TG: which entropy pays for time, on graded brain states. Results

Pre-registration: [TIME_GRADED_PREREG.md](TIME_GRADED_PREREG.md), committed at 20:06 UTC on
14 Dec 2026 (commit d2f9321), before any signal was analysed. Amendments A1 (pig file layout,
20:08 UTC) and A2 (estimator failures on flat channels, 20:44 UTC) were made before any
statistic. Code: `nprime/time_graded.py`; checks `nprime/time_graded_check.py`,
`nprime/time_graded_reliability.py`; figure `nprime/time_graded_figs.py`. Results:
`docs/results/TG_time_graded.json`, `TG_check.json`, `TG_reliability*.json`; per-subject
values in `docs/results/time_graded/`. Author: Nihal Vellaramkallingal Sulaiman.

**Data.** Two sets never analysed in this project, each with many graded states per subject.
OpenNeuro ds003380: 11 juvenile pigs, nine ECoG and two thalamic channels, about 300 s in each of
up to 12 states (isoflurane, fentanyl, propofol burst suppression, moderate propofol, gradual
ischemia, recovery); 95 windows. PhysioNet HMC: 154 human sleep recordings, four EEG
derivations, stages W, N1, N2, N3, R; 151 usable, 3,218 windows of 300 s.

## Answer

| Test | Pigs (11, 95 windows) | Sleep (151, 3,218 windows) |
|---|---|---|
| G0 guard: drift and steady irreversibility not collinear (\|r\| ≤ 0.7) | **pass**, r = −0.16 | **pass**, r = −0.09 |
| G1 (primary) steady-irreversibility coefficient, upper 95 % end < 0.10 | **fail**: −0.009 [−0.196, +0.184] | **pass**: −0.003 [−0.030, +0.025] |
| G2 drift coefficient > 0 | **pass**: +0.50 [+0.27, +0.67] | **pass**: +0.57 [+0.54, +0.60] |
| G3 fast (64 Hz) irreversibility coefficient, upper end < 0.10 | **pass**: −0.094 [−0.282, +0.078] | **pass**: −0.077 [−0.112, −0.043] |
| G4 energy (power) coefficient, with drift and steady | −0.24 [−0.42, −0.07] | +0.08 [+0.06, +0.11] |

**Verdict by the registered rule: inconclusive.** The guard worked: with graded states, slow drift
and steady irreversibility are no longer collinear (|r| ≤ 0.16 in both sets, against wake–NREM
pairs in TC where they moved together). In 151 sleep recordings the primary test passes with a
narrow interval centred on zero. In 11 pigs the interval is too wide to pass. Nothing
contradicts the theory: no interval for any irreversibility measure lies above zero, in either
set, at either time scale. Slow drift is the strongest correlate of the count in both sets.

**Graded sleep depth (medians, ln N_T; D30; steady irreversibility; fast; log power).**
W 0.132, 0.155, 0.0042, 0.012, 12.24; N1 0.070, 0.077, 0.0077, 0.028, 11.26; N2 0.052, 0.032,
0.0095, 0.018, 11.55; N3 0.017, 0.014, 0.0067, 0.022, 12.06; R 0.052, 0.050, 0.0044, 0.017,
11.01. The count falls step by step with sleep depth, and drift falls with it in the same order.
Steady irreversibility peaks in N2 and does not follow the count.

**Pig states (medians, ln N_T; D30).** Isoflurane 0.064, 0.149; fentanyl 0.001, 0.003; propofol
burst suppression 0.032, 0.041; moderate propofol 10 min −0.008, −0.004; 60 min 0.006, 0.001;
ischemia (6) 0.094, 0.262; ischemia (8) 0.107, 0.231; recovery 7a–12 0.009–0.069. The deepest
steady states (fentanyl, moderate propofol) hold almost no instants. Ischemia, a state that is
changing (relaxing) by construction, holds the most, and it has the most drift.

## Double-check (after scoring)

* **Independent re-score.** Separate code (own ranks, normal equations, own resampler) gives
  the same coefficients and intervals to 12 digits (`TG_check.json`).
* **Seeds.** The G1 upper end under five other bootstrap seeds: sleep 0.024–0.025 (every seed
  passes); pigs 0.181–0.190 (every seed fails). The call is not Monte Carlo noise this time.
* **Leave one subject out.** The steady coefficient stays in −0.006 to 0.000 (sleep) and
  −0.066 to +0.048 (pigs).
* **Per subject.** The drift slope is positive in 149 of 151 sleepers and 9 of 11 pigs. The
  steady slope is negative in 75 of 151 and 6 of 11, a coin toss.
* **Estimator reliability (not registered, found in the check).** The split-half reliability
  of each irreversibility measure was computed by splitting every window into two 150 s halves
  (pigs, all 11; sleep, first 40 records). The registered steady measure (Gaussian estimate on
  0.5 s band-power components) is **not reliable**: median within-subject r = −0.05 in sleep
  (17/39 positive), 0.24 in pigs. The fast measure on the raw signal at 64 Hz is reliable:
  0.59 in sleep (38/39 positive), 0.64 in pigs. So the sleep G1 pass is weak evidence: a
  predictor that is mostly noise gets a coefficient near zero whatever the truth. The
  informative result is G3: steady irreversibility measured reliably, at the fast scale, has a
  negative coefficient in both sets, significantly so in sleep (151 people). More fast
  irreversibility goes with fewer instants, as the theory says it should (housekeeping speeds
  up forgetting).

## Faults and dead ends

1. **The primary estimator was a poor choice for EEG.** The 0.5 s band-power Gaussian estimate
   was carried over from spikes (where TC used 0.25 s bins). On band-power features it measures
   almost nothing reproducible inside a 300 s window. This was found after scoring; the
   registered verdict stands as computed, and the reliable fast-scale result is reported as a
   registered secondary.
2. **Eleven pigs are too few** for G1: the interval is ±0.19 wide. The fentanyl-only group has
   no propofol states, and one animal (P728) has only four states.
3. **Drift and the count both measure non-stationarity**, at different scales (30 s blocks over
   300 s, against 5 s blocks over 60 s). G2's strength is expected under the theory but is not
   independent evidence on its own.
4. **Ischemia is not anaesthesia.** Ischemic states are driven changes (falling perfusion),
   which is relaxation by construction; they raise both drift and the count. The sedation-only
   subset (6 pigs, 27 windows) is too small to decide anything (steady +0.12 [−0.25, +0.50]).
5. Three sleep records (SN014, SN064, SN135) had a flat channel and dropped out (amendment A2).
   Wake windows include the time before lights off.
6. **Data not reachable.** Graded propofol EEG in humans (Purdon 2013, only one subject on
   DANDI:001285, with no concentration timeline; Chennu 2016 on the Cambridge repository) and
   the pig metabolic measurements (CMRO₂, on figshare) could not be used from this compute
   environment. They would give a direct energy test.
7. Power, the energy proxy, moves in opposite directions in the two sets (negative in pigs,
   where burst suppression has high-power bursts and few instants; positive in sleep). EEG power
   is not metabolic energy.

## Overall

With graded states the two currencies of time can finally be separated: drift and steady
irreversibility are nearly uncorrelated across 3,313 windows. In 162 subjects of two species
under sedation, ischemia and every sleep stage, slow drift moved with the count in nearly every
subject, and no measure of steady irreversibility ever moved with it. The fast-scale measure,
the one that proved reliable, moved against it. The registered verdict is inconclusive, because
the primary bar was met in human sleep and missed in the small pig set, and because the
registered primary estimator turned out to be unreliable on EEG. The next test should register
the fast-scale estimator as primary and use a larger graded anaesthesia set.
