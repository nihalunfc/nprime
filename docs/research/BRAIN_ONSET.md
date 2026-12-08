# Study G4: does brain-wide order switch on abruptly under anaesthesia? — results

Pre-registration: [BRAIN_ONSET_PREREG.md](BRAIN_ONSET_PREREG.md) (committed 2:40 PM ET, 8 Dec 2026, before any spike train was binned; amendment A1 at 3:03 PM ET fixed two coding faults and records the first run's verdicts). Code: `nprime brain-onset --cache DIR` (nprime/brain_onset.py, about 25 minutes on 4 cores, fetches about 1.5 GB of units tables over HTTP range reads) and `nprime brain-onset-figs`. Numbers: [docs/results/G4_brain_onset.json](../results/G4_brain_onset.json); figures: [docs/results/brain_onset/](../results/brain_onset/).

## What was tested

The hierarchy theorem of *When is something emergent?* v2.0 (study G3) predicts that, because brain-area activity totals are skewed and not strictly sub-Gaussian, stronger coupling between areas should make **brain-wide order appear abruptly, and before the linear threshold g₂ = 1**. Test: DANDI:000458 (Claar, Rembado et al., eLife 2023), mouse Neuropixels recordings in cortex, thalamus and hippocampus, awake, through 5 % isoflurane induction, and under 1–1.5 % isoflurane. 17 of 18 sessions with a units table qualify (one has only one area with 20 units): 4–11 areas and 169–734 units per session. Stimulus-evoked activity (−0.05 to +1 s around every pulse) is excluded.

## Verdicts (pre-registered)

| | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | Brain-level collective information higher under isoflurane | 17 of 17 sessions; median 0.25 → 0.57 nats | **Pass** (expected from physiology) |
| P2 | Brain level emergent (≥ 1 nat) under isoflurane in most sessions, not awake | 3 of 17 reach 1 nat under isoflurane (1.03, 1.16, 1.55); 0 of 17 awake | **Fail** |
| P3 | Where emergent, g₂ < 1 (order before the linear rule) | 3 of 3 (g₂ = 0.67–0.72) | **Pass** (only 3 sessions) |
| P4 | Onset through induction is abrupt (rise ≤ 60 s, beats a ramp by ΔBIC ≥ 10) | 4 of 6 sessions with a clear rise; rise times 8–52 s | **Pass** |
| P5 | Onset is brain-wide (area onsets within ± 60 s, IQR ≤ 30 s) | 1 of 4 abrupt sessions | **Fail** |
| P6 | Brain total bimodal (two-state) under isoflurane, not awake | 2 of 17 bimodal by both tests; 17 of 17 unimodal awake | **Fail** |

**Overall (pre-registered rule): partly supported.** The brain level orders more under anaesthesia in every session, and where a clear rise can be timed it is a jump, not a ramp, at couplings below the linear rule. But it reaches the one-nat emergence line in only 3 of 17 sessions, it is not brain-wide in the strict sense, and the brain total does not become a clean two-state variable.

## Numbers

- **State level (50 ms bins).** Brain over shuffled areas: awake 0.06–0.62 nats (median 0.25), isoflurane 0.11–1.55 (median 0.57). Same direction at 20 ms (16/17) and 100 ms (17/17); at 100 ms five sessions pass one nat under isoflurane (none awake). The rise survives rate matching (spikes thinned to the lower state's rate: 17/17) and unit matching (every area cut to the same number of units: 17/17). Restricting the awake baseline to bins when the mouse sits still lowers it further (0.03–0.37 nats), so the gap to isoflurane only widens.
- **Renormalised coupling g₂ (G3 estimator).** Awake 0.29–0.60, isoflurane 0.50–0.78; up in 17/17, never near 1.
- **Bimodality.** The bimodality coefficient of the brain total rises in 17/17 sessions and passes 5/9 in 11/17 under isoflurane (0/17 awake); the dip test separately rejects unimodality in 8/17. Both together: 2/17. The brain total becomes skewed and heavy-tailed, not cleanly two-peaked.
- **Timing.** In the four abrupt sessions the jump comes 166–198 s after 5 % isoflurane starts; in 11 of 17 sessions the best-fitting step lies 74–198 s after it, 25–150 s (median about 1 minute) before the induction epoch ends: inside induction, not at a protocol boundary. Rise times 8–52 s at 20 s windows. With 30 s windows the same four sessions are abrupt; with 10 s windows two of them are (the other two fall below the amplitude rule in the noisier short windows).
- **P7 (exploratory).** The theorem places the jump at g₂ = s, the sub-Gaussian ratio of the area totals. Awake s = 0.72–0.99 (median 0.91). g₂ in the minute before the timed onset 0.09–0.50, in the minute after 0.15–0.69. The jump happens at couplings well below both s and 1, so the quantitative placement is **not supported**: g₂ jumps together with the order rather than crossing a fixed line.

## Unexpected (exploratory, not pre-registered)

**Order appears between areas before it appears inside them.** In the four abrupt sessions, 19 of the 21 areas whose own internal order changes clearly do so *after* the brain-level onset (median +46 s); across all sessions 63 of 83 rising areas come after the brain onset (median +26 s). Frontal cortex (MOs, ACA) follows within 19–48 s, sensory cortex (SSp, VIS) at 65–120 s, thalamus anywhere from −1 to +454 s. Under the hierarchy picture this is the top level ordering first and the areas following, not areas ordering first and then locking together. It needs a separate pre-registered test before it is a finding.

## What this means for the theory

- The **direction** of the prediction holds everywhere and the **abruptness** holds where it can be measured: under isoflurane the brain level jumps rather than ramps, at couplings below the linear rule.
- The **one-nat line** is not crossed in most sessions at 50 ms. The brain level under anaesthesia is strongly collective but mostly short of emergent by the paper's own definition; with 4–11 recorded areas per mouse this may also be a sampling limit (the brain total is built from few areas).
- The **mechanism** the theorem names, a first-order transition fed by skewed area totals, is only partly visible: no clean bimodality, and the jump is not placed at g₂ = s. Isoflurane changes the areas' internal laws as it couples them, which the theorem (fixed blocks, rising coupling) does not model.
- So: **supported in direction and abruptness, not in emergence level, brain-wide timing or the quantitative threshold.** The paper's conjecture should be restated with these limits.

## Limits

One drug (isoflurane), mice, 4–11 areas per session; electrical stimulation in the awake and anaesthetised blocks (excluded windows, but slow after-effects cannot be ruled out); the induction stretch is one transition per mouse, so abruptness rests on 4–6 sessions; recovery epochs exist in 9 sessions but only 3 have a long enough stimulus-free stretch, and those gave no stable fit, so hysteresis is untested. A sleep data set with several areas recorded at once (wake → NREM) is the natural next test of the same predictions.

## Data credit

Claar L. D., Rembado I., Kuyat J. R., Russo S., Marks L. C., Olsen S. R., Koch C. (2023). Cortico-thalamo-cortical interactions modulate electrically evoked EEG responses in mice. *eLife* 12:RP84630. Data: DANDI:000458 (open access).

## Independent check

The state-level numbers were recomputed with separately written code ([brain_onset_check/indep.py](brain_onset_check/indep.py), own binning, stimulus mask, unit filter and null; output [indep.json](brain_onset_check/indep.json)). Brain-level information rises under isoflurane in 17 of 17 sessions (P1 holds). Values agree within about 0.05 nats in most sessions; the differences come from a slightly different rate filter (spike counts over the whole segment rather than over stimulus-free bins), which keeps one more area in two sessions. One session sits exactly at the line: 569062 gives 1.03 nats in the main run and 0.995 here, so the count of emergent sessions under isoflurane is 2 or 3 of 17 depending on implementation. P2 fails either way.
