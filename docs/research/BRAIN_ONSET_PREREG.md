# Study G4: does brain-wide order switch on abruptly under anaesthesia? — pre-registration

Written and committed **before any spike train was binned or any statistic computed** (2026-12-08, 2:40 PM ET). Only file metadata has been read (epoch table, trial table, unit location labels of one session). Results go in [BRAIN_ONSET.md](BRAIN_ONSET.md); nothing in this file is edited after the run. Any change made later is added as a dated amendment below, marked as before or after which result it was written.

## The prediction under test

From *When is something emergent?* v2.0 (DOI 10.5281/zenodo.24982327), Sec. 9 (study G3). The hierarchy theorem says the brain level sees each area only through the law of its summed activity (its macro). Area macros measured in waking mouse cortex are skewed and not strictly sub-Gaussian (ratio s = inf_h σ²h²/2Λ(h) between 0.19 and 0.98). By Theorem (v), if the coupling between areas rises, **brain-wide order appears abruptly (a first-order jump) and before the linear rule g₂ = 1, not continuously at g₂ = 1**. The paper names synchronised sleep and anaesthesia as states to test.

## Data (fixed now)

DANDI:000458 (Claar, Rembado et al., eLife 2023; Allen Institute). Head-fixed mice with Neuropixels probes in cortex and thalamus (and hippocampus in some), recorded awake, through isoflurane induction (5 %), and under maintained isoflurane (1–1.5 %); some sessions also have a recovery epoch. Single-pulse electrical stimuli (and some visual stimuli) are delivered in the awake and anaesthetised blocks, every ~4 s; the induction epoch has no stimuli.

- **Sessions:** every NWB file of the dandiset that contains a `units` table. A session is analysed if, after the unit and area filters, it has at least 3 areas.
- **Units:** `isi_violations < 0.5`, `amplitude_cutoff < 0.1`, `presence_ratio > 0.9` (Allen defaults), and rate ≥ 0.1 Hz in both the awake and the anaesthetised stimulus-free segments.
- **Areas:** the `location` label as given; labels that start with a lower-case letter (fibre tracts) and `root`/`grey` dropped; an area is kept if it has ≥ 20 units.
- **Stimulus-free time:** a bin is excluded if it falls in [t_stim − 0.05 s, t_stim + 1.0 s) of any trial (electrical or visual). Awake segment = stimulus-free time before induction start; anaesthesia segment = stimulus-free time after induction end, before recovery (if any).
- **Variables (as G3):** 50 ms bins (20 and 100 ms as robustness). Part = neuron fired in bin (0/1). Area macro M_b = number of its neurons that fired. Brain macro S = Σ_b M_b.

## Quantities (fixed now)

- **C_brain (collective information of the brain level over shuffled areas).** Primary: plug-in KL of the law of S against its law under independent circular shifts of each area's macro (20 shifts pooled, +0.5 pseudocounts), minus the null floor (shift vs shift). Secondary: Gaussian grade ½(R − 1 − ln R), R = Var S / Σ_b Var M_b.
- **g₂ (renormalised inter-area coupling, G3 estimator).** One-mode reduction of the regularised precision matrix of all neurons (exactly `analyse_hierarchy` in `nprime/emergence_hierarchy.py`), computed per state segment.
- **s (sub-Gaussian ratio)** of each area macro, per state segment (`_subg_ratio`).
- **Bimodality of S:** Sarle's bimodality coefficient BC = (γ² + 1)/(κ + 3(n−1)²/((n−2)(n−3))) and Hartigan's dip test on S (per segment).
- **Time course through induction:** in the stimulus-free stretch from the last awake stimulus to the first anaesthesia stimulus, windows of 20 s, step 5 s: R(t) for the brain, and R_b(t) = Var M_b / Σ_{i∈b} Var x_i for each area.

## Predictions and pass/fail rules

- **P1 (direction).** C_brain(anaesthesia) > C_brain(awake) in ≥ 75 % of sessions. (Expected from known physiology; a weak test.)
- **P2 (emergence).** Brain level emergent under anaesthesia (C_brain ≥ 1 nat, primary estimator) in a majority of sessions, and not emergent awake (C_brain < 1 nat) in a majority of sessions.
- **P3 (before the rule).** In the sessions where P2 holds under anaesthesia, the G3 coupling under anaesthesia has g₂ < 1 in a majority. g₂ ≥ 1 in most of them would mean the linear (continuous) rule already accounts for the order, and P3 fails.
- **P4 (abrupt).** Fit a logistic a + b/(1 + e^{−(t−t₀)/w}) to ln R(t) through induction. Abrupt if, in a majority of sessions with a fit whose amplitude b exceeds 3 × the awake window-to-window SD, the 10–90 % rise time 4.39 w ≤ 60 s **and** the logistic beats a straight line from awake level to anaesthesia level (linear ramp between the first and last window) by ΔBIC ≥ 10.
- **P5 (brain-wide).** In sessions where P4 passes, fit the same logistic to each area's ln R_b(t); brain-wide if the interquartile range of the area onset times t₀,b is ≤ 30 s and every area with a valid fit lies within ± 60 s of the brain t₀.
- **P6 (first-order signature).** Under anaesthesia S is bimodal (BC > 5/9 and dip p < 0.01) in a majority of sessions, while awake it is not (fails at least one of the two) in a majority.
- **P7 (quantitative, exploratory, no pass/fail).** The theorem places the jump at g₂ = s rather than g₂ = 1. Report awake s (median over areas) beside the g₂ in a 60 s window just before t₀ and just after.

Overall verdict: the prediction is **supported** if P2, P4, P5 and P6 pass; **partly supported** if P4 or P6 passes but not both; **not supported** if neither P4 nor P6 passes. P1 and P3 are reported either way.

## Controls (fixed now)

1. **Firing-rate confound.** Isoflurane changes rates. Repeat P1/P2 after thinning each neuron's spikes in the higher-rate state at random to its rate in the other state (10 repeats).
2. **Unit count.** Repeat C_brain with every area subsampled to the same number of units (the minimum over the session's kept areas), 10 repeats.
3. **Running.** Awake segment split into running (`running_speed` > 1 cm/s) and still bins; report C_brain for both (still bins are the fairer wake baseline).
4. **Time-window length.** P4 repeated with 10 s and 30 s windows.

## Exploratory (no pass/fail)

Order of area onsets (cortex vs thalamus vs hippocampus); recovery epoch where present (hysteresis: does order fall at the same place it rose?).

Labels in the results: Pre-registered (pass/fail), Exploratory, Known (prior physiology), Unexpected.

## Amendment A1 (after the first full run, 3:23 PM ET): two implementation fixes, no change of rule

The first run showed two faults in the code, not in the plan. Both are fixed and every number in the results comes from the second run; the first run's verdict table is kept in the results file for comparison.

1. **Dead time.** The awake segment was coded as starting at t = 0, but spike sorting starts 4–57 s later, so the first bins of every session were empty in every neuron. Empty bins are perfectly "correlated" zeros and made some 20 s windows undefined (variance 0). The awake segment now starts 1 s after the first recorded spike, as "stimulus-free time before induction" intended.
2. **Eligibility for P4.** The code took |b| > 3 SD, and an undefined awake SD (from fault 1) made three sessions eligible by accident. The rule as written is "amplitude b exceeds 3 × the awake SD": a rise. The code now uses the signed b and ignores undefined windows. For P5, "every area with a valid fit" is read as every area whose fitted change, up or down, exceeds 3 awake SD.

Under the first run the overall verdict was "partly supported" (P1, P3, P4 pass; P2, P5, P6 fail).
