# Study LC1: the quantity of time held by living clocks — results

Pre-registration: [LIVING_CLOCKS_PREREG.md](LIVING_CLOCKS_PREREG.md) (commit d208c17, 2026-12-10 07:33 UTC, before any phase or time count; amendment A1 lists every later change). Code `nprime/living_clocks.py` (`nprime living-clocks --out DIR`, about 3 min, downloads ~65 MB of public files from GitHub at pinned commits). Results `docs/results/LC1_living_clocks.json`; figures in [living-clocks/](living-clocks/).

## One-paragraph answer

A living circadian clock read from its **phase alone does forget days**. In three populations of fruit flies free-running in darkness (86 rhythmic flies), the number of instants the population's phase tells apart stays at 2.1–3.0 whether the record is 1 day or 7, while the same phases read **with a cycle counter** climb from 2.2–3.1 to 6.1–7.7 (model-free, Fig. 1a). Fitted per animal, the counter-to-phase ratio follows the number of days (Fig. 1b). The individual flies are good oscillators (median coherence 15–30 cycles), and the thermodynamic floor their precision implies is tiny: about 600–1,200 k_B per cycle, the free energy of a few dozen ATP. Three of the four pre-registered tests could not be decided by these data: the mouse SCN slice is dominated by camera and baseline artefacts (H2, H3), and the test of entrained against free-running clocks (H4) used a threshold that pure diffusion could not reach in records this short. Those failures are reported below with their causes.

## Data actually used

| clock | source | individuals (rhythmic) | record |
|---|---|---|---|
| SCN neurons, one slice | per2py demo (Abel et al.; lab of Shan et al. 2020) | Pre 101, TTX 95, Wash 111 tracks (all passed the rhythm test; see F1) | 3.5 / 3.5 / 4.2 cycles of 190 frames |
| flies, darkness | VANESSA-DAM (Ghosh et al. 2022), Control, Long_1, Long_2 | 29/31, 29/29, 28/30 alive (6 dead) | 8 days |
| flies, photoperiod | VANESSA-DAM `SP1minCtM027` | LD 8:16: 16/28; then darkness: 8/8 (24 dead by then) | 13 d LD 8:16; 5.5 d DD |
| people | pyActigraphy test records | 5/5 | 12–21 days, natural light |
| kinesin-1 | Q1 results (Wolff et al. 2023 MINFLUX) | 13 conditions | runs of 3–21 ATP |

## Pre-registered tests

| test | outcome | why |
|---|---|---|
| **H1** phase forgets days, counter does not | **partly** | model per individual: passes in every group (SCN Pre 101/101, Wash 111/111, flies 86/86, people 4/5); model-free: passes for all 3 fly files, **fails for people** (5 people: counter 2.5 vs phase 1.8 at 11 days, needs 2×) |
| **H2** coupling raises single-cell coherence | **fail** | Pre/TTX t_c ratio 1.36 (p = 0.17), Wash/TTX 0.60. Not interpretable: see F1 |
| **H3** tissue is a better clock than its cells | **fail** | slice signal t_c 0.30 vs cells 0.96 cycles (Pre); R Pre 0.35 < TTX 0.62. Not interpretable: see F1 |
| **H4** entrained error bounded, free-running diffuses | **fail** | α people 0.06, flies LD 0.11, flies DD 0.02 (needed ≥ 0.7). The bar was unreachable: F3 |

Verdict on the core prediction ("phase forgets days"): **partly supported** under the pre-registered rule; **supported wherever the data could test it model-free with more than a handful of individuals** (all three fly populations).

**How much of H1 is the model.** The per-individual version is close to automatic: once a clock's noise is small within one cycle, a Gaussian model gives counter/phase ≈ number of cycles (Fig. 1b, dashed line). Its content is only that the fitted noise is small, which it is (fly median s₀ ≈ 0.0012 cycle², a phase scatter of ~0.8 h). The model-free population count (Fig. 1a) is the real test, and it uses nothing but the measured phases.

## Numbers

| group | period | coherence t_c (cycles), median [IQR] | TUR floor per cycle (k_B), median |
|---|---|---|---|
| flies Control DD | 24.3 h | 30 [17, 86] | 1,180 |
| flies Long_1 DD | 25.8 h | 21 [7, 128] | 830 |
| flies Long_2 DD | 25.2 h | 15 [10, 30] | 580 |
| flies LD 8:16 | 24.0 h | 14 [6, 213] | 560 |
| flies DD after photoperiod | 23.7 h | 11 [5, —] | 420 |
| people (natural light) | 23.5 h | 5 [3.6, 52] | 210 |

People: per person, 12–21 days of record give a counter reading of 9–38 instants against 1.0–2.7 for phase only. Activity is a noisy readout of a person's clock (work days, weekends), which is why the fitted "coherence" of an entrained person (5 cycles) comes out lower than a fly's in darkness; it is the readout, not the pacemaker, that is measured.

**Thermodynamic floor.** A cycle counter with phase diffusion D (cycles² per cycle) must produce at least Σ ≥ 1/D = 4π² t_c k_B per cycle (thermodynamic uncertainty relation; the same 2/r arrow per cycle used in study G5). For the flies this is 420–1,180 k_B per day, about 20–60 ATP at ~20 k_B each. Any cell turns over vastly more than that, so the circadian clocks measured here sit very far above their thermodynamic floor: their precision is limited by something other than free energy. Kinesin (from Q1, re-read): each run tells 1.2–2.2 instants against a ceiling of 2.1–5.8 at 20 k_B per ATP (efficiency 4πN_T²/Σ = 0.02–0.14).

## Faults, dead ends and what could not be done

- **F1. The SCN slice records the camera more than the clock.** The demo tracks are raw TrackMate mean intensities. The circadian swing is 0.07 % (Pre), 0.10 % (TTX) and 0.46 % (Wash) of the baseline; the Wash segment contains a step of 14 standard deviations (frames 200–300, all cells at once) and the TTX segment ends in a shared ramp (Fig. 2). The shared part of the detrended signal is 35 %, 79 % and 99 % of each cell's variance. So "R = 0.99 in Wash" is the step, not resynchronisation, and every cell passed the rhythm test because the Lomb–Scargle false-alarm test assumes white noise and the artefacts are not white. H2 and H3 are therefore failed as registered but **not testable on these files**. What would fix it: the lab's background-subtracted traces, or a recording with a background region, which are not in the public repository.
- **F2. Frame interval unknown.** per2py's code says 15 min per frame, which would give 47 h periods; the paper's methods say each exposure cycle was 15 min. All SCN numbers are in cycles of the clock itself (time counts do not depend on the unit), so this does not change any conclusion, but it is unresolved.
- **F3. H4 was unpassable by design.** Over 1–3.5 cycles, the structure function of a diffusing phase, measured after removing the calibration line and with white readout noise on top, grows with exponent ≈ 0.1, not ≈ 1: with each individual's own fitted noise and length, pure diffusion predicts α = 0.11 (flies DD), 0.16 (flies LD), 0.14 (people), while the data give 0.02, 0.11, 0.06 (Fig. 3b). The bar α ≥ 0.7 needed records of tens of cycles. (Exploratory: in the 4 flies rhythmic in both, α was larger in darkness than in LD 8:16 in 3, in the predicted direction; too few to count.)
- **F4. The coherence estimator is noisy and, for short records, biased.** On synthetic clocks analysed by the same pipeline (Fig. 3a), the median estimate of D is within a factor 2 of the truth for 8- and 20-cycle records, but the interquartile range spans about ×0.3–×2.3, and for 3-cycle records noisy clocks are underestimated by ×0.3–0.5. Per-individual t_c values are therefore only good to a factor of ~2; group medians are better. Before correction (amendment A1), the straight-line calibration had biased D low by ~6×.
- **F5. People: too few for the population test.** Five recordings, on different dates, aligned on local midnight; with five samples per instant the permutation-corrected population count never rose above 2.6, and different chronotypes add a fixed offset between people. The model-free failure is a power failure, not evidence against the prediction.
- **F6. Unreachable data.** Single-cell cyanobacterial KaiABC traces (Gan & O'Shea 2017, Mendeley Data/Dropbox), F1-ATPase rotation traces (Kobayashi et al. 2021, Dryad) and the kinesin MINFLUX files (Zenodo) could not be downloaded from the analysis environment; mouse fibroblast and U2OS single-cell circadian data (Granada lab 2025; Naef lab 2019) are not in their public repositories (Naef: "available on request"). The KaiABC test (the clock with known ATP use, the one that would make the thermodynamic floor a real comparison) remains open.
- **F7. Activity is not the clock.** Fly and human phases come from locomotor activity, a behavioural output. Its noise counts against the clock here; the pacemaker itself is likely more precise.

## Exploratory (not pre-registered)

- Photoperiod flies: in LD 8:16 only 16 of 28 flies pass the rhythm test, and their population phase tells 1.2–1.5 instants (counter 1.4–2.3); the short photoperiod blurs the behavioural rhythm.
- The fly lines labelled Long run at 25.2–25.8 h against 24.3 h for the controls; the pipeline recovers this from raw counts.

## Reproduce

```
pip install -e . pandas
nprime living-clocks --out /tmp/lc1          # ~3 min, results.json + figures
nprime living-clocks-figs --results docs/results/LC1_living_clocks.json --out /tmp/figs
pytest -q tests/test_living_clocks.py
```

Data licences: per2py GPL-3.0, VANESSA-DAM MIT, pyActigraphy GPL-3.0. Files are fetched at the commits listed in `SOURCES` and never stored in this repository.
