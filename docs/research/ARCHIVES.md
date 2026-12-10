# Study K2: the records law in ice cores — results

Pre-registration: [ARCHIVES_PREREG.md](ARCHIVES_PREREG.md) (committed 2:29 AM ET 2026-12-10, amendment A1 2:36 AM ET). Code: `nprime/archives.py`, `nprime/archives_theory.py`, `nprime/archives_figs.py`; run `nprime archives --cache DIR --out DIR` (about 30 s). Every number: [`docs/results/K2_archives.json`](../results/K2_archives.json). Second checks: [`docs/reviews/k2-checks/`](../reviews/k2-checks/).

## Question

The flagship paper *How much time is there?* counts time as N_T = exp I(t; X_t). Law L2: a clock that keeps **ordered records** gains instants linearly, (N+1)e^{−h(p)/p}; law L1: a clock that only **counts** gains them as a square root. Annual ice layers are the largest natural record clocks on Earth. Which law do they obey when they are read, and where does the record fail?

## Theory (new, checked to <1% against exact integer-year computation and a Monte Carlo estimate)

An archive reads an age t̂ = t + e(t) with error σ(t). With σ = c t^H the time count is

  **N_T = e^H T^{1−H} / (√(2πe) c)**

H = 0 is an indexed record (linear, law L2), **H = ½ is a layer count with independent miscounts** (σ² = qt, N_T = √(T/2πq), the counter law L1), H = 1 is a rate error (N_T → 0.658/c, a ceiling). Reading a layered archive by counting from the top turns a record clock into a counter: a missed layer shifts every older age. Absolute anchors (volcanic, tephra, radiometric) reset the error and restore linear growth: with q = 0.05 over 60 kyr, N_T is 437 without anchors, 2,324 with one every 2 kyr and 4,379 with one every 500 yr.

## Data

All via the public BICC repository (github.com/qmackay/BICC), which mirrors the PANGAEA files; NOAA/NCEI was not reachable from the analysis environment. GICC05 annual markers with MCE to 60.2 ka (PANGAEA 943193); WD2014 with 2σ layer-count uncertainty (PANGAEA 902577); WAIS Divide – Greenland volcanic tie tables (WD2014 vs GICC21, 31 ties 0.5–3.7 ka; vs GICC05, 67 ties 3.9–11.5 ka); NGRIP–WDC bipolar ties (Svensson et al. 2020 plus 2025 links), of which 82 lie in 11.7–30.5 ka where WD2014 is layer counted. SHA-256 of each file is in the JSON.

## Results against the pre-registered predictions

| | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | WD–GICC05 differences need a random-walk term beyond a constant drift (LR p < 0.05) | q = 0.105 yr²/yr [0.071, 0.151], LR = 43.0, p = 6e-11 (GICC21: q = 0.068, p = 4e-4) | **pass** |
| P1g | same, glacial NGRIP–WDC 11.7–30.5 ka | q = 3.0 yr²/yr [2.2, 4.1], LR = 56.4, p = 6e-14 | **pass** |
| P2 | N_T slope over 2–11.5 ka in [0.35, 0.65] | 0.500; N_T(11.5 ka) = 187 instants | **pass** |
| P3 | GICC05 MCE ~ linear (slope 0.8–1.2) and N_T saturating | MCE slope **2.22** (1 ka: 1 yr, 11.7 ka: 99, 30 ka: 971, 60 ka: 2,601); N_T peaks at 952 near 5 ka and then *falls* to 69 at 60 ka | **fail** (first half) |
| P4 | observed discrepancy (drift removed) smaller than reported σ | 11.4 yr vs 35.2 yr (Holocene); glacial 150 vs 288 yr. Raw, with drift: 49.5 vs 35.2 yr | **pass** |
| P5 | uncertain-layer rate rises as layers thin, ρ < −0.3 | ρ = −0.66 (p = 1.5e-8); Holocene −0.85, glacial −0.37; WD2014 −0.57 | **pass** |
| P6 | varves | NOAA not reachable | **not tested** |

Formal verdict (pre-registered rule, P1 and P2 pass): "natural layer archives are counters, not indexed records" is **supported**. The checks below weaken it.

## Second checks and faults found

1. **P1 cannot tell a random walk from a slowly varying rate error.** In surrogate data with a rate error that changes smoothly every 3 kyr and no random walk, P1 passes in 99 of 100 runs (`smooth_rate_error_passes_P1`). P1 only rules out a *single constant* rate error. Its false-positive rate on constant-drift surrogates is 1–1.5 %, and leaving out 10 % of ties never changes the verdict (q stable to ±10 %).
2. **The error exponent decides it (exploratory).** Fitting Var(ΔD) ∝ Δt^a: Holocene a = 1.47 [0.9, 2.3] (GICC21: 1.39 [0.6, 2.4]); the random walk a = 1 is inside the interval and AIC slightly prefers it. Glacial a = **1.97 [1.65, 2.3]**, AIC better by 23: glacial counting errors are **locally systematic** (rate errors persisting over centuries to millennia, H ≈ 1), not independent miscounts. The glacial plot shows it: WD2014 − GICC05 swings from −100 to +380 yr between 15.6 and 18.5 ka and back by 25 ka.
3. **So the honest reading:** in the Holocene the ice behaves like a counter or slightly worse (N_T(11.5 ka) between 84 with the fitted exponent and 187 with a pure random walk, out of 11,500 layers); in the glacial the error is a drifting rate and the time count from counting alone stops growing (regime S).
4. **The reported MCE is not a √t error.** It grows faster than linearly (slope 2.2) because the uncertain-layer rate rises with depth (P5). A time count computed from reported errors therefore *decreases* with record length beyond ~5 ka: this is a property of N_T (t uniform over the whole record, so badly dated old years dilute it), not an error.
5. **P5 has a confound.** GICC05 was counted mainly on DYE-3 with GRIP and NGRIP (0–7.9 ka), GRIP and NGRIP1 (7.9–14.7 ka) and NGRIP2 (14.7–60 ka); the step in error rate near 7.5 ka coincides with the change of core and method, and the Holocene/glacial contrast with the change of climate (dust-rich stadial ice). Within the glacial alone the correlation is weak (−0.37). Thinning is one driver, not shown to be the only one.
6. **Tie table caveats.** The glacial tie list includes links marked "unpublished 2025" in the BICC repository; they cannot be separated from the published Svensson et al. (2020) ties in that file. Tie-depth errors fitted to ≈ 0 yr in the increment model; a mis-matched volcano would appear as a single jump and none exceeds 3.6σ.
7. **Not done:** varves (NOAA blocked); absolute checks of GICC05 by ¹⁴C/¹⁰Be (Adolphi & Muscheler 2016) and by U/Th (Adolphi et al. 2018), both on NOAA; the anchored-count prediction on real anchors.

## What this says about time

A layered archive *stores* one record per year, but it *gives back* only what its reading can separate. Read by counting, 11,500 Holocene layers hold about 100–200 distinguishable instants, the square-root law of a counter, not the linear law of a record; deeper, where layers thin below ~3–5 cm of ice, errors become drifting rates and the count stops growing. The records law holds only for records that are *indexed*: anchors are what turn a stack of layers back into a clock.
