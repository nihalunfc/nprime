# Study SE1: brain-wide order in sleep across thalamus and neocortex, and cells to tissue in developing cultures — results

Pre-registration: [SLEEP_EMERGENCE_PREREG.md](SLEEP_EMERGENCE_PREREG.md) (committed 14 Dec 2026 before any spike train was binned; no amendments). Code: `nprime sleep-emergence --cache DIR --g5cache DIR` (nprime/sleep_emergence_data.py, nprime/sleep_emergence.py; about 20 minutes on 4 cores after the download) and `nprime sleep-emergence-figs`. Numbers: [SE1_sleep_emergence.json](../results/SE1_sleep_emergence.json); figures [docs/results/sleep_emergence/](../results/sleep_emergence/).

## Headline

1. **Natural sleep does not switch on emergent brain-wide order, also with thalamus and neocortex in the recording.** NREM sleep is more collective than waking in every one of 36 sessions, but no session reaches one nat (largest 0.36 nats), only 12 of 55 clear wake → NREM changes are steps, and the brain total is never two-state. Sleep verdict: **not supported** (pooled), the same as study G5 with other brain areas.
2. **In frontal neocortex, NREM order is extensive.** The collective information in NREM grows in proportion to the number of neurons used (S7a, 33 of 36 sessions); extrapolated, one nat would be reached at a median of **590 neurons in neocortex** (12 of 15 sessions under 1,000: S7b passes there), against 3,300 in thalamus + post-subiculum and 4,800 in the G5 hippocampus/amygdala sets. So the one-nat test fails in sleep partly because recordings see too few neurons, and in neocortex a single modern recording should cross the line. This is a forecast, not a measurement.
3. **Cells to tissue: tissues build their order from the inside out, but most cultures never reach a whole-tissue nat.** Over 110 daily recordings of 7 developing cortical cultures, small patches (tiles) became internally emergent (≥ 1 nat) in 5 cultures, from day 8–17 on; the whole tissue crossed one nat in only 1 culture, 6 days after its tiles did. **No recording had an emergent tissue without emergent tiles (0 of 110).** Tissue order tracks the order inside the tiles (ρ = 0.80), and the renormalised coupling between tiles grows with the order inside them (B5: ρ = 0.50, p = 4·10⁻⁸), as the hierarchy theorem says. Tissue verdict: **not supported** (B1 fails: the tissue is emergent on the last day in 0 of 7 cultures).

## Part A. Sleep

**Data.** DANDI:000056 (Peyrache et al. 2015): 21 mouse sessions that pass the part rule, anterodorsal thalamus with post-subiculum, prelimbic cortex, CA1 or reticular thalamus (2–4 areas, 18–170 units). DANDI:000041 (Watson et al. 2016): 15 rat sessions of frontal neocortex, parts = probe shanks (3–8 shanks, 18–97 units). 244 scored wake → NREM transitions.

| | Prediction | 000056 thalamus + cortex | 000041 neocortex | Pooled | Verdict |
|---|---|---|---|---|---|
| S1 | C(NREM) > C(wake) | 21/21 | 15/15 | 36/36 | **Pass** |
| S2 | C ≥ 1 nat in NREM | 0/21 (max 0.09) | 0/15 (max 0.36) | 0/36 | **Fail** |
| S3 | g₂ < 1 where emergent | — | — | nothing to test | **Fail** |
| S4 | abrupt wake → NREM onset | 3 of 18 eligible | 9 of 37 eligible | 12 of 55 | **Fail** |
| S5 | areas switch together | 1 of 3 | 2 of 6 | 3 of 9 | **Fail** |
| S6 | brain total two-state in NREM | 0/21 | 0/15 | 0/36 | **Fail** |
| S7a | C grows faster with N in NREM than awake | 18/21 | 15/15 | 33/36 | **Pass** |
| S7b | projected one nat ≤ 1,000 units in NREM | 1/21 (median 3,294) | **12/15 (median 590)** | 13/36 (median 1,748) | Fail pooled, **pass in neocortex** |

Medians of C (nats): thalamus + cortex awake 0.001, NREM 0.010; neocortex awake 0.006, NREM 0.059. REM sits at the waking level in both sets (medians 0.001 and 0.003).

**S7 on the G5 sets (re-analysis, pre-registered).** DANDI:000061 and 001695 (hippocampus, amygdala, striatum, retrosplenial cortex; 29 sessions): S7a 22 of 29, S7b 0 of 29 (median projected 4,788 units).

**Sleep verdict: not supported** (pooled; S2, S4, S5, S6 fail). Per the pre-registered rule the neocortex set alone is "partly supported", through S7b only.

**Controls.** Rate matching (each unit's NREM spikes thinned to its wake rate) lowers NREM C by at most 11 % in the five neocortex sessions with the most order (e.g. 0.344 → 0.320); in sessions with little order it can halve it (0.015 → 0.007). The strong NREM order is not a firing-rate artefact. Bin width: NREM C at 100 ms is 1.2–2 times the 50 ms value in neocortex (largest 0.54 nats), at 20 ms a third to a half of it; no bin width reaches one nat.

## Part B. Cells to tissue

**Data.** DANDI:002020 (Nakamuta et al.): 7 dissociated rat cortical cultures, 129 daily recordings on high-density arrays; 110 recordings pass the rules (≥ 3 tiles of ≥ 10 active electrodes; tiles capped at 40 electrodes). Parts are 3 × 3 tiles of the array; units are electrodes (unsorted detections).

| | Prediction | Result | Verdict |
|---|---|---|---|
| B1 | tissue ≥ 1 nat on the last day, < 1 nat on the first | last day 0/7, first day 7/7 below | **Fail** |
| B2 | crossing in one daily step | 0 of 1 crossing culture (largest step 41 % of the rise) | **Fail** |
| B3 | tiles emergent no later than the tissue | 1 of 1 (tiles day 12, tissue day 18) | **Pass** (n = 1) |
| B4 | one-mode reduction pattern r ≥ 0.8 where emergent | 1 of 2 recordings (0.86, 0.61) | **Fail** |
| B5 | renormalised coupling grows with order inside tiles | ρ = 0.50, p = 4·10⁻⁸ (110 recordings) | **Pass** |
| B6 | emergent tissue total two-state | 2 of 2 | **Pass** |

**Tissue verdict: not supported** (B1 fails).

**Exploratory (no pass/fail).** Tiles reach one nat in 24 recordings, the tissue in 2, and both of those also have emergent tiles; tissue C follows the median tile C (Spearman 0.80, 110 recordings) at about 0.43 of it. In every culture where anything crosses one nat, the tiles cross first (5 of 5). g₂ stays below 1 in all 110 recordings (0.04–0.86); the renormalised coupling is 3.4 times the bare one at the median. Pattern r of the one-mode reduction across all recordings: median 0.80. Rate control: the last day's tissue C with electrodes thinned to their first-day rates is unchanged (e.g. 0.59 → 0.60). With a 2 × 2 grid the tissue C is lower (last-day values 0.002–0.34), as larger tiles absorb more of the order.

## What this says about the emergence theory

- The one-nat criterion is **not met by sleep** in any brain set tested so far (G5 + SE1: 65 sessions, 10+ areas). Sleep orders the brain only weakly at the level of the summed activity of a few dozen neurons per area; the abrupt, two-state switch seen under isoflurane in cortex and thalamus (G4) does not occur in natural sleep.
- The theory's distinction between bounded and extensive grades is **supported**: NREM order grows with the number of neurons in 55 of 65 sessions across all sets, and in neocortex steeply enough that the one-nat line is in reach of a 600-neuron recording. The clean next test is a high-count Neuropixels sleep recording in neocortex.
- The hierarchy theorem's **direction** is supported in a self-assembling tissue: higher-level order never appears without lower-level order, and the coupling between groups is amplified by the order inside them. Its **strength** claim fails here: emergent tiles do not, within 2–4 weeks in vitro, make an emergent tissue (one culture of seven).
- None of this bears on the time count N_T; this study measures only the emergence criterion.

## Double-check

- **Independent recount** (separate script, own binning, own shuffles and seeds; `/mnt/project-files/n-prime/sleep-emergence/check/`): brain-level C awake and in NREM for all 36 sleep sessions agrees with the main run to within 0.003 nats (largest NREM 0.3615 vs 0.3610). For 9 culture recordings (the 4 most ordered and 5 spread over the set), tissue C agrees to within 0.02 nats when the same electrodes are used. When a tile keeps a *different* random 40 of its electrodes, C moves by up to 0.1 nats (0.938 → 0.842). The two tissue crossings (1.01, 1.13) stay at or above one nat (1.002, 1.109). Counts recomputed from the JSON: 110 recordings, tissue ≥ 1 nat in 2, tiles ≥ 1 nat in 24, tissue without tiles 0.
- **Full rerun** of the whole pipeline from the cached extracts (14 Dec, about 3:55 PM ET): every verdict and count identical, NREM C identical to the last digit (the pipeline is seeded).

## Limits

Parts are few (2–8 per session) and small (5–76 units), lower than the G4/G5 bar of 20 units per area; the lower bars were set in the pre-registration from metadata. Shanks are not brain areas: the neocortex result is a within-cortex hierarchy. Culture units are electrodes, not sorted neurons (a neuron can appear on neighbouring electrodes, which inflates within-tile order); culture age in days in vitro is unknown, only the day order. S7 projections extrapolate a straight line beyond the data (up to 170 units measured).

## Data credit

Peyrache A., Lacroix M. M., Petersen P. C., Buzsáki G. (2015) Internally organized mechanisms of the head direction sense. *Nat. Neurosci.* 18, 569; DANDI:000056. Watson B. O., Levenstein D., Greene J. P., Gelinas J. N., Buzsáki G. (2016) Network homeostasis and state dynamics of neocortical sleep. *Neuron* 90, 839; DANDI:000041. Nakamuta A., Akita D., Zhang H., Kawahara Y., Takahashi H., Teramae J. (data set for "Self-organization of high-dimensional geometry of neural activity in culture"); DANDI:002020. G5 sets: DANDI:000061 (Girardeau et al. 2017), DANDI:001695.
