# Study TD: does the brain's time count follow its entropy production? Results

Pre-registration: [TIME_DISSIPATION_PREREG.md](TIME_DISSIPATION_PREREG.md). It was committed at 2:37 AM ET on 10 Dec 2026, before any new estimate on real data. Amendment A1 (2:50 AM) came after the G5 re-analysis and before any fresh data. Amendment A2 (3:30 AM) came before any Allen statistic. Code: `nprime/time_dissipation.py` (estimators, simulations, G5 re-analysis, ensemble count), `nprime/time_dissipation_fresh.py` (fresh data), `nprime/time_dissipation_bias.py`, `nprime/time_dissipation_score.py`, `nprime/time_dissipation_report.py`. Numbers: [TD_time_dissipation.json](../results/TD_time_dissipation.json). Figures: [docs/results/time_dissipation/](../results/time_dissipation/).

**Data.** 57 sessions re-analysed from study G5 (24 rat and 15 mouse sleep sessions, DANDI:000061 and 001695; 18 isoflurane sessions, DANDI:000458). Three fresh sets, none analysed before: 18 rat neocortex sleep sessions (DANDI:000041, Watson et al. 2016); 26 awake-mouse sessions with arousal measured by running (Allen Brain Observatory Visual Coding Neuropixels, the 30-minute spontaneous block); and 40 nights of human sleep EEG (OpenNeuro ds005555, Bitbrain open-access sleep data set, scored by three experts).

## The answer in four lines

1. **The G5 entropy number was about 90 % estimator bias.** On 60 s stretches, the plug-in irreversibility of the population total gives 0.0313 nats per bin after the stretch is shuffled (which makes it exactly reversible), against 0.0346 on the real data (103 session × state cells). Pooled over all scored time, the same estimator is about 30 times smaller. The G5 "contradicted" verdict rested on a number that was mostly noise.
2. **The finding behind it survives better estimators, inside one brain.** With a many-variable irreversibility estimator that is cross-validated and checked on simulations with a known answer, the state in which the brain's activity is more irreversible is the state in which it tells fewer instants apart. Inside the same session the two move in opposite directions in 40 of 48 state pairs in rat neocortex, 217 of 337 in human sleep EEG and 61 of 78 in awake mice. NREM sleep is the clearest case: more irreversible than waking and poorer in instants, in 16 of 18 neocortex sessions and 55 of 66 human stage pairs.
3. **What moves with the time count is energy use.** Firing rate, the main energy cost of brain tissue, moves in the same direction as ln N_T in 96 of 107 within-session pairs in the G5 data, 43 of 48 in rat neocortex and, more weakly, 49 of 78 in awake mice. Brain glucose use, measured by PET in people, is lower in slow-wave sleep and about the same in REM as awake, which is the order of the time count here.
4. **Theory explains the split.** The within-history count is unchanged when the history is played backwards, so it cannot see the arrow at all. In a simulated system with a fixed stationary law, adding circulation raises entropy production by four orders of magnitude while a fast rhythm cuts the count five-fold. A rhythm is strongly irreversible and repeats itself, so it has no new moments to offer.

So "time follows entropy production" is right or wrong depending on which entropy production is meant. **The heat the brain spends rises with its count of instants. The arrow visible in its activity, at least at timescales up to a few seconds, falls with it.**

## A. Pre-registered tests on the G5 points (139 session × state points)

| | Prediction | Result | Verdict |
|---|---|---|---|
| H0 | G5 estimator, pooled over all time, still negative | ρ = **+0.50** (p = 2·10⁻¹⁰) | **Fail**: the sign flips once the bias is gone |
| H1 | Slow (5 s) irreversibility rises with ln N_T, pooled and within sessions | DV: ρ = −0.27 (p = 0.002), within 26/104 same; CV: ρ = +0.21 (p = 0.01), within 43/104 same | **Fail** |
| H2 | Fast (50 ms) irreversibility falls with ln N_T, pooled | ρ = +0.24 (p = 0.005) | **Fail** (pooled; within sessions it is 50/107 same, chance) |
| H3 | Not a one-variable artifact: k = 5 and k = 10 both negative at 50 ms | +0.24, +0.26 | **Fail** |
| H4 | ρ rises strictly with timescale | DV: +0.24, +0.23, +0.23, −0.27 | **Fail** |
| H5 | Firing rate rises with ln N_T, pooled | ρ = +0.64 (p = 10⁻¹⁷) | **Pass** |

**Verdict rules.** The rule "contradiction robust" needs ρ(ln N_T, E1 at 5 s) < 0 on the G5 points and in at least 2 fresh sets. On the G5 points it holds for the registered DV estimate (−0.27) but not for the CV estimate (+0.21). In the fresh sets it holds in neocortex (−0.31), not in EEG (−0.04, p = 0.56), and not in Allen (DV +0.17, p = 0.13). Formal verdict: **mixed** (holds on the G5 points and in 1 of 3 fresh sets). The rule "artifact of the estimator / timescale" (H1 in G5 and 2 fresh sets) fails. The law "slow irreversibility with, fast against" is **not supported**.

**Why the pooled tests mislead.** Pooled over sessions, every estimator correlates positively with ln N_T. That correlation comes from differences between data sets. The mouse sets have more units, higher rates, larger ln N_T and larger irreversibility estimates than the rat set. Within a session, where units, animal and recording are fixed, the signs reverse (section B). The G5 pre-registration and this one both used the pooled correlation as the main test. That was a design mistake, and it is listed under faults below.

## B. Inside one brain: within-session state pairs (registered in amendment A1 for the fresh sets)

Share of state pairs in which ln N_T and each quantity move the **same** way (50 % = no link; below 50 % = opposite):

| Data | G5 estimator | Irreversibility, fast | Irreversibility, ~0.25 s | Irreversibility, 5 s | Firing rate (EEG: power) |
|---|---|---|---|---|---|
| Rat amygdala–hippocampus sleep (G5) | 28/72 | 30/72 | **21/72** | 30/72 | **61/72** |
| Mouse hippocampus sleep (G5) | 0/17 | 5/17 | 5/17 | 5/17 | **17/17** |
| Mouse isoflurane (G5) | 6/18 | 9/18 | 12/18 | 8/15 | **18/18** |
| Rat neocortex sleep (fresh) | — | 13/48 | **8/48** | 22/48 | **43/48** |
| Awake mouse arousal (fresh) | — | 35/78 | **17/78** | 52/78 | 49/78 |
| Human sleep EEG (fresh) | — | 124/337 | **120/337** | 185/337 | 194/337 |

Irreversibility here is the cross-validated estimate (E1cv, 5 principal components). Fast = 50 ms (EEG: raw signal at 64 Hz); ~0.25 s = 0.25 s (EEG: 0.5 s).

| Fresh-set test (amendment A1) | Neocortex | Awake mice | Human EEG |
|---|---|---|---|
| H6 energy moves with ln N_T in ≥ 75 % of pairs | **Pass** 43/48 | **Fail** 49/78 (63 %, p = 0.015) | **Fail** 194/337 (58 %) |
| H7 NREM more irreversible and poorer in instants than wake, ≥ 75 % of sessions | **Pass** 16/18 | n/a (no sleep) | **Pass** 55/66 |
| H8 ln N_T and irreversibility (0.25 s) move opposite, > half of pairs | **Pass** 40/48 | **Pass** 61/78 | **Pass** 217/337 |
| H1 (registered) | Fail | Fail (DV ρ = +0.17, p = 0.13) | Fail |
| H2 (registered) | **Pass** (ρ = −0.30) | Fail (ρ = +0.00) | Fail (DV −0.08; CV −0.26) |

**State medians.** Rat neocortex: ln N_T wake 0.088, NREM 0.039, REM 0.121; irreversibility (0.25 s) 0.0062, 0.0315, 0.0040 nats; rate 1.89, 1.46, 2.26 Hz. REM is again the richest in instants (as in the G5 rats) and the least irreversible. Human EEG: ln N_T W 0.154, N1 0.115, N2 0.069, N3 0.031, REM 0.075; raw-signal irreversibility rises from W 0.0010 to N3 0.0247. Awake mice (running terciles low / mid / high): ln N_T 0.387, 0.416, 0.600; rate 18.9, 20.4, 23.0 Hz; irreversibility at 0.25 s 0.359, 0.300, 0.191 nats, but at 5 s 0.402, 0.401, 0.527.

**A crossover with timescale, within sessions (seen, not pre-registered in this form).** In awake mice the slow (5 s) irreversibility moves *with* ln N_T in 52 of 78 pairs (p = 0.002), while at 0.25 s it moves against it in 61 of 78. Human EEG shows the same weak crossover (185/337 with at 5 s, p = 0.04; 120/337 with at 0.5 s). In the sleeping rodents it does not appear (5 s: 30/72, 5/17, 22/48). So the slow arrow may move with the count when the brain is awake. The pooled test that was registered for it (H1) fails, so this needs its own pre-registered test.

## C. Theory and simulation (no real data)

- **Reversal invariance (proved).** The decoder's count is built from one history, with cross-validation folds that map onto each other under time reversal. So the history played backwards gives exactly the same count (checked: equal to 3·10⁻¹⁶). This count cannot carry any information about the direction of time. Any link between it and the arrow has to come from somewhere else.
- **Rhythms (model).** A two-dimensional Ornstein–Uhlenbeck process with a fixed stationary law and adjustable circulation (rotation period P) drives 40 Poisson units. Entropy production is 2ω²/γ. With a 10 s correlation time: no rotation gives ln N_T = 0.44; P = 60 s gives 0.57; P = 20 s gives 0.33; P = 5 s gives 0.08; P = 1 s gives 0.05, while entropy production rises from 0 to 790 nats/s. A rhythm faster than the instant length adds irreversibility and only adds noise within an instant.
- **One variable is blind.** A scalar stationary Gaussian signal is always reversible. In the simulation the population total shows zero irreversibility while 5 principal components recover it. The G5 estimator used one variable.
- **Estimators checked.** On the simulated OU process the held-out Donsker–Varadhan (DV) estimate is within 3 % of the exact pair KL at every lag. The cross-validated quadratic estimate (CV) falls short by up to 30 % above about 0.4 nats, well above the brain values.

## D. The shared clock (exploratory)

How much does a 50 ms glimpse say about how long ago the brain changed state, using a decoder trained on other transitions? Almost nothing. Median ln N_T is 0.002 nats after wake → NREM (positive in 27 of 34 sessions), 0.004 after NREM → wake (18 of 23) and 0.004 after NREM → REM (10 of 16). In the middle of long NREM bouts, where no change is under way, it is −0.0002 (16 of 36). That is a real but tiny shared clock, 20 to 100 times smaller than the history-specific count. Almost all of the brain's measured time count is private to one history. The uncertainty relations of the flagship paper bound only the shared count by dissipation, so they say nothing about the measured count.

## Faults, dead ends and what cannot be measured

1. **G5's σ was bias.** The plug-in KL on 8 × 8 cells from about 1,200 pairs has a positive bias of about 0.03 nats, the same size as the signal. The G5 verdict "contradicted" should be read as "not testable with that estimator". The pooled sign was a pattern in the bias, and pooled over all time it flips to +0.50.
2. **Pooled tests were the wrong main test**, in G5 and in this pre-registration. Differences between data sets dominate them. The within-session pairs, added for the fresh sets in amendment A1, are the informative test. They are reported for all sets.
3. **The registered primary estimator (DV) is unstable at 5 s**, where a state has a few hundred pairs, and on raw EEG with artefacts. It gives large negative values that are impossible for a KL (for example −0.45 in rat REM, −78 in one EEG night). The verdicts that depend on it (H1, H4, "contradiction robust") disagree with the CV estimate. They are reported as registered, and flagged.
4. **The brain's true entropy production cannot be measured from spikes.** A human brain dissipates about 20 W at 310 K, about 5·10²¹ nats/s. Every irreversibility estimate here is a lower bound on a coarse-grained signal, smaller by more than 20 orders of magnitude. Firing rate stands in for energy use. It is also the decoder's signal, so it cannot fully separate "more energy" from "more signal". The G5 rate-matched control (wake > NREM survives thinning in 36/39) suggests rate is not the whole story.
5. **Scalp EEG has no energy measure.** Broadband power is dominated by muscle and movement artefacts in wake (median W power 10× sleep), so H6 cannot be tested there and fails as registered.
6. **Isoflurane breaks the pattern.** Under anaesthesia, irreversibility and ln N_T fall together (12/18 same at 0.25 s). Its 5 s estimates rest on few pairs because the stimulus pulses every ~4 s cut the record.
7. **The shared (ensemble) count is too small to test the uncertainty-relation bound** with these recordings.
8. **Access.** PhysioNet (Sleep-EDF) is blocked from the analysis machine, so the human set came from OpenNeuro. Two Allen downloads were cut by the network and retried. The Allen set was capped at the 150 most active units per session (amendment A2) to keep the decoder's run time to hours, not days.

## Data credit

Girardeau, Inema & Buzsáki 2017 (DANDI:000061); DANDI:001695; Claar, Rembado et al. 2023 (DANDI:000458); Watson, Levenstein, Greene, Gelinas & Buzsáki 2016, *Neuron* 90:839 (DANDI:000041); Siegle et al. 2021, *Nature* 592:86, Allen Brain Observatory Visual Coding Neuropixels; López-Larraz et al., Bitbrain open-access sleep data set (OpenNeuro ds005555). Prior work on brain irreversibility: Lynn et al. 2021 *PNAS* 118:e2109889118; Perl et al. 2021 *Phys. Rev. E* 104:014411; Gilson et al. 2023 *Phys. Rev. E* 108:064410; de la Fuente et al. 2023 *Cereb. Cortex* 33:1856. Brain glucose use in sleep: Maquet et al. 1990 *Brain Res.* 513:136.

**Disagreement with prior work.** Studies of fMRI and electrophysiology report more irreversibility awake than in deep sleep or anaesthesia (Lynn 2021; Sanz Perl 2021; Gilson 2023; de la Fuente 2023). Here NREM is more irreversible at 50 ms–0.5 s, in spikes and in EEG band-power features. Those studies use slow, region-level signals or features chosen to separate wake. The awake-mouse crossover at 5 s goes their way. Both can be true at their own scales.

## Second pass: checks run after the results

- **Rate from the G5 stretches themselves** (instead of rate pooled over all scored time): 97 of 107 pairs move with ln N_T (pooled-rate version 96/107).
- **Ten components instead of five**: irreversibility at 0.25 s moves with ln N_T in 33 of 107 G5 pairs, at 50 ms 37 of 107. Same direction as with five.
- **DV instead of CV within sessions**: 29 of 107 at 0.25 s. Same direction.
- **Reversal invariance** holds to machine precision in the test suite (`tests/test_time_dissipation.py`). The OU validation and the "one variable is blind" fact are also covered there.
- **Raw per-session outputs** are in `docs/results/time_dissipation/sessions/`, so every table above can be rebuilt with `python -m nprime.time_dissipation_report`.
