# Study GE1: emergence in the monsoon and in growing towns — pre-registration

Written and committed **before any rainfall value or night-light radiance was analysed** (2026-12-10, 2:35 AM ET). Read so far: file listings and metadata of the two data sets (variable names, units, grid, nodata codes), the lunar-illuminance band of one month of night-light granules over the study window (to fix the moon rule below), and administrative boundary file names. Results go in [MONSOON_CITY.md](MONSOON_CITY.md); nothing here is edited after the run except dated amendments.

## Questions

1. **Monsoon.** Is the Indian summer monsoon an emergent state of the rainfall field by the one-nat test of the emergence theory (study G1)? Is the onset over Kerala a new phase (twin test) and is it abrupt? Does the information-theoretic entropy production of a season, or its physical entropy proxy, go with a more predictable onset? Does the season carry a clock (time count N_T), and does N_T track entropy production (the flagship's T3 prediction, which failed in the brain, study G5)?
2. **Towns and cities.** As a settlement grows, does it cross a size where its lights behave as one coherent whole (collective information ≥ 1 nat)? Is the town-to-city change abrupt or smooth? Does the regional settlement network sit near a percolation point, and does that point move as the region grows?

## Data (fixed now)

The data sets first planned (GPM IMERG from NASA GES DISC, ISRO MOSDAC INSAT-3D, ISRO Bhuvan land use) are not reachable from the analysis machine: the hosts are refused by its network policy and all three need a personal login. They are replaced by open products with public cloud copies; the replacement is a limitation, recorded in the results.

- **Rainfall.** NOAA Climate Data Record PERSIANN-CDR v01r01, daily, 0.25° (public AWS bucket `noaa-cdr-precip-persiann-pds`). Years 1983–2025 (43 complete seasons; 2026 is incomplete and excluded), 1 March–31 October of each year. Box 6–37° N, 68–98° E.
- **Night lights.** VIIRS Day/Night Band nightly gridded granules (15″ grid), with the M15 thermal band and lunar illuminance, from the public AWS bucket `globalnightlight` (Earth Observation Group / World Bank "Light Every Night", 2012-04 to 2020-12). Window W = 8.0–13.0° N, 74.5–78.5° E (Kerala and the adjoining parts of Karnataka and Tamil Nadu). Granules starting 19:30–21:00 UTC (the local ~01:30 overpass). Dry-season nights only, 1 January–30 April, of 2013–2020.
- **Boundaries.** DataMeet `datameet/maps` (GitHub): country outline `Country/india-soi.geojson` (Survey of India outline) for the land mask, `States/Admin2` for the Kerala polygon and map overlays.

## Part M: the monsoon

**Fields.** Daily rain r (mm/day) on the 0.25° grid. Land cells: centre inside the India outline. 1° cells = mean of the 16 sub-cells; a 1° cell is kept if ≥ 8 sub-cells are land. Transform x = √r. Anomaly x′ = x minus that cell's day-of-year climatology over 1983–2025, smoothed by a 31-day running mean (removes the shared seasonal march, so coherence means shared weather, not the shared calendar). Kerala cells: 0.25° land cells with centre inside the Kerala polygon.

**Onset over Kerala (MOK), primary rule.** The first day d ≥ 10 May with (i) ≥ 60 % of Kerala cells at ≥ 2.5 mm on both d and d+1 (the gridded analogue of the India Meteorological Department's 14-station rule) and (ii) Kerala-mean rain over d…d+14 ≥ 6 mm/day (persistence; removes isolated pre-monsoon showers). Sensitivity: (i) alone. Exploratory check only: correlation with IMD's declared onset dates where they can be compiled from public sources.

**Estimators (same as G1/G4).** Parts = the kept 1° land cells of all India; macro S(t) = Σᵢ x′ᵢ(t). Primary C: plug-in KL of the law of S (12 equal-width bins over the pooled range, +0.5 pseudocounts) against its law under independent circular shifts of each cell's series (20 shifts pooled), minus the null floor (the same KL between two independent shift sets, mean of 10). Secondary: Gaussian grade G = ½(R − 1 − ln R), R = Var S / Σᵢ Var x′ᵢ. Seasons per year: pre-monsoon PM = 1 March–30 April; monsoon JJAS = 1 June–30 September.

- **M1 (the monsoon is emergent).** C(JJAS) ≥ 1 nat in ≥ 75 % of years, **and** C(PM) < C(JJAS) in ≥ 75 % of years.
- **M2 (onset is a new phase).** Twin KL = KL(post ‖ pre) of Gaussians fitted to the Kerala-mean x over the 15 days before d and the 15 days from d. Pass if ≥ 1 nat in ≥ 75 % of years **and** at 200 random dates per year in 15 April–31 August, more than 20 days from d, the share ≥ 1 nat is ≤ 25 % (mean over years). Caveat fixed now: rule (ii) makes the post-onset window rainy by construction, so M2 is partly built in; the random-date control and M2b carry the information.
- **M2b (abrupt).** Logistic a + b/(1 + e^{−(t−t₀)/w}) fitted to the 5-day running Kerala-mean x from d−40 to d+40. Abrupt if 10–90 % rise 4.39 w ≤ 10 days and the logistic beats a straight line by ΔBIC ≥ 10. Pass in ≥ 75 % of years.
- **M3 (entropy engine and onset predictability).** Onset predictability Π_y = −|d_y − median d| (days). Information entropy production σ = KL(P(s_t, s_{t+1}) ‖ P(s_{t+1}, s_t)) of the all-India mean x, cut into 4 quantile levels (levels from all years' days of the window), +0.5 pseudocounts, minus the mean over 50 random permutations of the same series. **M3a:** σ over JJAS. **M3b:** σ over 1 March–9 May (the season before any onset). Pass for each if Spearman ρ(σ, Π) > 0 with p < 0.025 (Holm for two). Reported alongside: the physical proxy E = L_v · (JJAS rain mass over India land) / 300 K (J/K), and ρ(E, Π).
- **M4 (the season's clock).** Instants: K = 12 blocks of 10 days from 1 June (to 28 September). Features: the 1° land field of x (not anomalies) on one day. Decoder: shrinkage LDA (`solver="lsqr", shrinkage="auto"`), trained on all other years, tested on year y (leave-one-year-out). I_y = plug-in mutual information of the 12×12 confusion matrix minus the mean of 20 within-year label permutations; ln N_T,y = I_y. **M4a:** ln N_T ≥ 0.1 nat in ≥ 75 % of years. **M4b (time = entropy):** Spearman ρ(ln N_T, σ_JJAS) > 0 with p < 0.05 **and** partial correlation controlling for JJAS all-India rain > 0 with p < 0.05.

Exploratory (no pass/fail): local onset map (per 1° cell, first day after 1 April when the 5-day mean exceeds the cell's March mean by 5 mm/day), map of JJAS-minus-PM neighbour coherence, emergent block size (median G of random k×k blocks of land cells, k = 1…8), trends with year.

## Part U: towns and cities

**Composites.** A pixel observation is valid if DNB radiance is not nodata, lunar illuminance ≤ 0.0005 lx (moon effectively absent) and the M15 brightness temperature (Planck inversion at 10.763 µm) ≥ 288 K (clear sky). Yearly composite = per-pixel median of valid observations, if ≥ 5. **Settlements** = 8-connected components of composite pixels ≥ r_c with ≥ 4 pixels; primary r_c = 10 nW cm⁻² sr⁻¹ (sensitivity 5 and 20). Area A (km², from latitude), total light L = Σ radiance × pixel area.

**Coherence of a settlement.** Primary year 2019, replication 2016. Parts = all pixels of the settlement. x_i(t) = ln(1 + radiance) on night t minus that night's regional reference, the median of ln(1 + radiance) over all lit pixels of W that night (removes shared atmosphere and viewing geometry). Nights used: ≥ 80 % of the settlement's pixels valid; missing pixels filled with their own median; ≥ 15 such nights required. G = ½(R − 1 − ln R), R = Var Σx_i / Σ Var x_i (primary); plug-in KL of S against independent per-pixel night permutations, minus floor (secondary).

- **U1a.** Spearman ρ(G, ln A) > 0, p < 0.01, over settlements.
- **U1b (one-nat size).** Logistic fit of 1[G ≥ 1 nat] against ln A; A* = 50 % point. Pass if A* lies inside the observed range of A and the logistic beats a constant by ΔBIC ≥ 10.
- **U1c (internal, not atmospheric).** For each settlement with ≥ 10 pixels, a spliced control: the same number of pixels drawn from other settlements whose centroids are ≥ 20 km away, same nights. Pass if G_real > G_splice in ≥ 75 %.
- **U1d (theory form).** Mean pairwise correlation ρ̄ inside settlements fitted as ρ̄ ∝ N^{−a} (N = pixels). The rule predicts an onset size only if a < 1 (then R − 1 = (N−1)ρ̄ grows without bound). Pass if the 95 % bootstrap interval of a lies below 1.
- **U2 (is town-to-city abrupt?).** ln L against ln A over 2019 settlements: a broken power law (one free break) against a single power law. Abrupt if ΔBIC ≥ 10 **and** the slopes differ by ≥ 0.15; otherwise smooth. Report the break A_b beside A*.
- **U3 (percolation).** For each year, r_c on 30 log-spaced values in 2–80: P_∞ = largest-cluster area / total lit area; r_c* = peak of the mean cluster area excluding the largest. **U3a:** the power-law exponent τ of settlement areas (continuous MLE, A ≥ 1 km²) at r_c* of 2019 lies in 2.05 ± 0.20 (2-D percolation, 187/91). **U3b:** r_c* rises with year, Spearman ρ(year, r_c*) > 0, p < 0.05 over 2013–2020.

Exploratory: growth of each 2019 settlement's light 2013–2020; merger events; maps.

## Verdicts

Each prediction is reported as passed, failed or not testable, with the number that decided it. Faults, things that could not be done and why, and data limits are listed in the results file whether or not any prediction passes.

## Amendments

- **A1 (2026-12-10, about 3 AM ET, before M2–M4 were run).** Data gaps: a year is left out of M2–M3 if more than 5 % of its 1 May–31 July days have fewer than half of the Kerala cells valid. Missing cell-days count as a zero anomaly (and as climatology for M4).
- **A2 (2026-12-10, about 3 AM ET, before part U was run on 2013–2018).** The 2016–2017 reprocessed granules have no lunar-illuminance band; for them "moon-free" is a computed lunar altitude below −1° at 10.5° N, 76.5° E or an illuminated fraction below 0.05. The 2013–2016 files sit under `YYYYMM/` rather than `npp_YYYYMM/`.
