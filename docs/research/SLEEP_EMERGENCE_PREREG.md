# Study SE1: brain-wide order in sleep across thalamus and neocortex, and cells to tissue in developing cultures — pre-registration

Written and committed **before any spike train of the data sets below was binned and before any statistic was computed** (14 Dec 2026, about 3:20 PM ET). Read so far: dandiset descriptions; for every NWB file of DANDI:000056 and DANDI:000041, the unit counts per area label and the total scored duration per sleep state (metadata, no spike times); for one file of DANDI:002020, the table layout and session description. Results go in [SLEEP_EMERGENCE.md](SLEEP_EMERGENCE.md); nothing in this file is edited after the run except dated amendments.

## Why this study

The emergence paper (*When is something emergent?*, Draft v2.3) leaves two predictions open:

1. **Abrupt brain-wide order in sleep.** Study G5 found none in natural sleep (0 of 29 sessions reached one nat at the brain level; 0 of 7 eligible wake → NREM transitions were abrupt), but its sleep sets covered amygdala, hippocampus, striatum and retrosplenial cortex only. Under isoflurane, cortex and thalamus gave 4 of 6 abrupt onsets (G4). Sleep is a thalamocortical phenomenon, so the fair test needs thalamus and neocortex.
2. **Cells to tissue.** The hierarchy theorem (study G3) says a higher level sees each group only through the law of its summed activity; the renormalised coupling between groups is the bare coupling times the square of the order inside them. So order should build from the inside out, and the one-mode reduction should predict how groups correlate. G3 checked this on one level of mouse cortex (neurons → areas). It has not been checked on a tissue that assembles itself.

This study also adds one test that does not depend on how many neurons a recording happens to catch (S7).

## Part A. Sleep (natural, no drug)

### Data (fixed now)

- **A-thal: DANDI:000056** (Peyrache et al. 2015, *Nat. Neurosci.* 18, 569). Mice; units in the anterodorsal thalamic nucleus (ADn), post-subiculum (PoS), prelimbic cortex (PL), CA1 and the reticular thalamic nucleus, label in `units/region`. States from `processing/behavior/sleep_states_buzcode` (WAKEstate / NREMstate / REMstate → wake / nrem / rem).
- **A-ctx: DANDI:000041** (Watson et al. 2016, *Neuron* 90, 839). Rats; frontal neocortex, multi-shank silicon probes, one area label (`CTX`). States from `processing/behavior/sleep_states` (Awake / Non-REM / REM). The parts are the **probe shanks** (`units/shank`): neurons → shank group → local cortex. This is a within-cortex hierarchy, not brain-wide; it is reported as such.

### Units, parts, sessions (fixed now)

- All sorted units; rate ≥ 0.1 Hz in both wake and NREM (as G5).
- **000056:** a part is an area label (not `unknown`) with ≥ 8 such units; a session enters the emergence tests with ≥ 2 parts. (G5 used 20 units and 3 areas; these recordings have fewer units per area. The lower bar is set now, from the metadata counts, before any statistic.)
- **000041:** a part is a shank with ≥ 5 such units; a session enters with ≥ 3 parts.
- Bins 50 ms, binary (fired / not); state segments = scored bouts, bins inside a bout only; a state is analysed if it has ≥ 2,000 bins.

### Quantities

Exactly those of G5 (`analyse_sleep_session` in `nprime/sleep_time.py`, built on `analyse_hierarchy` of `nprime/emergence_hierarchy.py`): C_brain (plug-in KL of the brain total against independent circular shifts of the part macros, minus the shift-vs-shift floor), g₂ (one-mode reduction of the regularised precision matrix), Sarle's bimodality coefficient and Hartigan's dip test on the brain total, and the ln R(t) time course through scored wake → NREM transitions (10 s windows, step 2.5 s, −60 s to +120 s).

### Predictions and pass/fail (rules S1–S6 as G5, applied to each data set separately and pooled)

- **S1** C_brain(NREM) > C_brain(wake) in ≥ 75 % of sessions.
- **S2** C_brain ≥ 1 nat in NREM in a majority of sessions, and < 1 nat in wake in a majority.
- **S3** where S2 holds in NREM, g₂ < 1 in a majority.
- **S4 (abrupt)** every scored wake → NREM transition with ≥ 60 s of wake before and ≥ 120 s of NREM after; logistic fit to ln R(t). Eligible if the fitted rise b > 3 × the SD of ln R over 10 s wake windows of the session; abrupt if the 10–90 % rise ≤ 30 s and ΔBIC ≥ 10 over a straight line. Pass if a majority of eligible transitions (pooled) are abrupt.
- **S5 (brain-wide)** for abrupt transitions, part onsets within ± 30 s of the brain onset and IQR ≤ 15 s, in a majority.
- **S6** brain total bimodal (BC > 5/9 and dip p < 0.01) in NREM in a majority, and not in wake in a majority.
- **S7 (extensive grade; new).** The theory says an ordered (emergent) level has collective information that grows in proportion to the number of parts it is made of, while a disordered level's stays bounded. For each session and state (wake, NREM), subsample the units of every part to the same fractions f = 0.25, 0.5, 0.75 and 1 (5 random draws each, seeded), compute C_brain each time and fit C = a + k·N by least squares (N = number of units used). **S7a:** k(NREM) > k(wake) in ≥ 75 % of sessions. **S7b:** in NREM, the projected number of units for one nat, N₁ = (1 − a)/k (taken as infinite if k ≤ 0), is ≤ 1,000 in a majority of sessions, i.e. one nat would be visible in a single modern high-density recording. The same S7 is also run on the 29 G5 sleep sessions (DANDI:000061, 001695) as a re-analysis.

REM is reported, without pass/fail.

**Sleep verdict:** supported if S2, S4, S5 and S6 pass; partly supported if S4, S6 or S7b passes; else not supported.

## Part B. Cells to tissue: developing cortical cultures

### Data (fixed now)

**DANDI:002020** (Nakamuta, Akita, Zhang, Kawahara, Takahashi, Teramae; "Self-organization of high-dimensional geometry of neural activity in culture"). Seven dissociated E18 rat cortical cultures on MaxOne high-density arrays, recorded daily during development (≈ 30 min of spontaneous activity, up to 1,024 electrodes). Events are channel-level spike detections (`processing/ecephys/detected_spikes`), not sorted neurons; electrode positions in `general/extracellular_ephys/electrodes` (`source_x_um`, `source_y_um`). Days in vitro are not given; **day index = days since the culture's first recording date** (from the session id), so developmental order is known but absolute age is not.

### Units, parts, recordings (fixed now)

- **Unit** = electrode with ≥ 0.1 Hz of detected events over the recording. Bins 50 ms, binary.
- **Parts (tiles)** = a 3 × 3 grid of equal-size tiles over the bounding box of the culture's eligible electrodes in that recording. A tile is a part if it has ≥ 10 eligible electrodes; tiles with more than 40 keep 40 chosen at random (seed fixed) so that C is comparable across days and tiles. A recording is analysed if it has ≥ 3 tiles.
- Quantities per recording: C_tissue (= C_brain of Part A with tiles as parts), C_within of each tile (collective information of the tile macro over its shuffled electrodes, minus its floor, `C_area − C_area_floor`), g₂, g₂_bare and amplification g₂/g₂_bare, the one-mode-reduction pattern correlation r between measured and predicted tile–tile correlations, and bimodality of the tissue total.

### Predictions and pass/fail

- **B1 (tissue emerges).** C_tissue ≥ 1 nat on the culture's last analysable day in a majority of cultures, and < 1 nat on its first analysable day in a majority.
- **B2 (abrupt developmental onset).** In cultures that cross 1 nat, the largest day-to-day increase of C_tissue is ≥ 50 % of the total rise from the first analysable day to the culture's maximum, in a majority.
- **B3 (inside out).** In cultures that cross, the first day on which the median tile has C_within ≥ 1 nat is no later than the first day with C_tissue ≥ 1 nat, in a majority.
- **B4 (one-mode reduction).** Pattern r ≥ 0.8 in a majority of recordings with C_tissue ≥ 1 nat.
- **B5 (renormalised coupling).** Over all analysed recordings, Spearman ρ(amplification g₂/g₂_bare, median tile C_within) > 0 with p < 0.05.
- **B6 (first-order signature).** Tissue total bimodal (BC > 5/9 and dip p < 0.01) in a majority of recordings with C_tissue ≥ 1 nat.

**Tissue verdict:** supported if B1, B2 and B3 pass; partly supported if B1 passes with one of B2 and B3; else not supported. B4–B6 reported with pass/fail.

## Controls (fixed now)

1. **Rate.** Part A: S1 and S2 repeated after thinning each unit's NREM spikes to its wake rate (2 repeats). Part B: C_tissue on the last day repeated with every electrode thinned to its first-day rate where the first-day rate is lower (2 repeats).
2. **Bin width.** C_brain / C_tissue at 20 ms and 100 ms for the S2 / B1 states.
3. **Tile grid (B).** B1 and B3 repeated with a 2 × 2 grid.

## Exploratory (no pass/fail)

Order of area onsets at sleep transitions (thalamus vs cortex), REM, and in cultures the relation of C_tissue to burst rate.

Labels in the results: Pre-registered (pass/fail), Exploratory, Known (prior physiology), Unexpected. Failures are published with the same weight as passes.
