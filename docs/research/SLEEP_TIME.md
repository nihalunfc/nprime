# Study G5: emergence in natural sleep, and the brain's time count — results

Pre-registration: [SLEEP_TIME_PREREG.md](SLEEP_TIME_PREREG.md) (3:51 PM ET, 8 Dec 2026, before any sleep spike train was binned; amendments A1 on file layouts and A2 on lighter controls, both before the run). Code: `nprime sleep-time --cache DIR --g4cache DIR` (nprime/sleep_data.py, nprime/sleep_time.py; about 45 minutes on 4 cores) and `nprime sleep-time-figs`. Numbers: [G5_sleep_time.json](../results/G5_sleep_time.json); figures [docs/results/sleep_time/](../results/sleep_time/).

**Data.** 39 sleep sessions: 24 from rats (DANDI:000061, Girardeau et al. 2017; amygdala nuclei, piriform cortex, hippocampus, striatum) and 15 from mice (DANDI:001695; CA1, CA3, retrosplenial cortex), with the authors' wake / NREM / REM scoring. Plus the 18 isoflurane sessions of study G4 (DANDI:000458) for the time count. 29 sleep sessions have at least 3 areas of 20 units and enter the emergence tests; all 39 enter the time count.

## A. Brain-wide emergence in sleep: not supported

| | Prediction | Result | Verdict |
|---|---|---|---|
| S1 | More brain-level order in NREM than awake | 26 of 29 sessions | **Pass** |
| S2 | Brain level ≥ 1 nat in NREM | 0 of 29 (largest 0.14 nats) | **Fail** |
| S3 | g₂ < 1 where emergent | no emergent session | **Fail** (nothing to test) |
| S4 | Abrupt onset at wake → NREM | 0 of 7 eligible transitions (145 transitions in all) | **Fail** |
| S5 | Areas switch together | no abrupt transition | **Fail** |
| S6 | Brain total two-state in NREM | 3 of 29 | **Fail** |

**Verdict: not supported.** In natural sleep the brain level orders a little more than awake (median 0.015 → 0.047 nats; g₂ 0.24 → 0.37), but stays far below the one-nat line, and the mean of 145 scored wake → NREM transitions shows a slow drift of the variance ratio (+0.03 in ln R over two minutes), not a step. With the areas available in these recordings (amygdala and hippocampus in rats, hippocampus and retrosplenial cortex in mice), sleep does not reproduce what isoflurane does to cortex and thalamus in G4.

## B. The brain's time count N_T

N_T = exp I(t; X_t), estimated as how many 5 s instants within a minute a decoder can tell apart from one 50 ms glimpse of all recorded neurons (permutation-corrected; ceiling 12).

| | Prediction | Result | Verdict |
|---|---|---|---|
| T1 | N_T higher awake than NREM, and than isoflurane | sleep 36 of 39; isoflurane 18 of 18 | **Pass** |
| T2 | Ordering wake ≥ REM > NREM | rats: REM > wake in 24 of 24 (median ln N_T 0.34 vs 0.14); NREM lowest | **Fail** (REM highest) |
| T3 | ln N_T rises with entropy production σ (also with rate held fixed) | Spearman ρ = −0.31 (p = 2·10⁻⁴), partial −0.36 | **Contradicted** |
| T4 | More brain-level order ⇒ fewer instants | 42 of 46 state pairs | **Pass** |

**Medians (ln N_T, nats).** Awake 0.41 (rats 0.14, mice 0.51, isoflurane-set mice 0.55); NREM 0.08; REM 0.34; isoflurane 0.28.

**Controls.** Wake > NREM survives firing-rate matching (36/39), half the units (35/38), 6 instants of 10 s (38/39) and 30 instants of 2 s (38/39). REM > wake survives all four (23–25 of 24–25). **Awake > isoflurane does not survive rate matching** (10 of 18; it survives the other three at 17–18 of 18): most of the drop in N_T under isoflurane is the drop in firing.

**Entropy.** Pre-registered measure σ (time-irreversibility of the population total): the more irreversible the state, the *fewer* instants it tells apart (ρ = −0.31 pooled; within sessions, N_T and σ move in opposite directions in 73 of 107 state pairs). NREM is the most irreversible state here (median σ 0.036 vs 0.029 awake) and has the smallest N_T. State entropy H (reported, not pass/fail) correlates positively when all points are pooled (ρ = 0.58), but that comes from differences between data sets; within a session N_T and H move together in only 40 of 107 pairs, and REM in rats has the lowest H and a high N_T.

**What this says about "time = entropy" (interpretation).** In this test the brain's count of distinguishable instants does not follow its entropy production; it goes the other way. NREM sleep is dominated by a slow, strongly asymmetric up/down rhythm: plenty of irreversibility, but a rhythm repeats, so it cannot tell one moment of a minute from another. This is the flagship paper's distinction between direction and duration seen in a living system: entropy production gives time a direction; it does not by itself give it many instants. What tracks N_T is how rich and non-repeating the activity is, and REM sleep, which is not more entropic, is the richest by this measure.

## C. Order and time (the link between the two papers)

T4 is the cleanest result: when the brain level becomes more ordered (NREM, isoflurane), the number of instants it can tell apart falls, in 42 of 46 state pairs. For sleep this holds with rates matched. Emergent order and the quantity of time trade off: a more collective brain keeps fewer distinguishable moments.

## Limits

Few areas per animal (3–6), none of them neocortex-wide in the sleep sets; rat "wake" includes long quiet periods in the home cage, so rat awake N_T is low; REM stretches are few (the number of stretches per state is the minimum over states, often 3–10 in rats); σ is a coarse estimator (8 levels of one variable); N_T is a decoding lower bound with a 12-instant ceiling, and values are well below the ceiling. Before the run, a smoke test ran the decoder on four stretches of one session (A2); those numbers were not used.

## Data credit

Girardeau G., Inema I., Buzsáki G. (2017) Reactivations of emotional memory in the hippocampus–amygdala system during sleep. *Nat. Neurosci.* 20, 1634; DANDI:000061. DANDI:001695, high-density recordings of the hippocampal formation and retrosplenial cortex (open access). Claar L. D., Rembado I. et al. (2023) *eLife* 12:RP84630; DANDI:000458.
