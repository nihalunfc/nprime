# Study GE1: emergence in the monsoon and in growing towns — results

Pre-registration: [MONSOON_CITY_PREREG.md](MONSOON_CITY_PREREG.md) (committed 2:35 AM ET, 10 December 2026, before any data were analysed). Every number: [GE1_monsoon.json](../results/GE1_monsoon.json), [GE1_citylights.json](../results/GE1_citylights.json). Figures and the settlement GeoJSON: [monsoon_city/](../results/monsoon_city/).

Reproduce (data go to a cache folder, nothing large is stored in the repo; ~45 min, mostly downloads):

```
pip install -e .[geo]
nprime geo-fetch --cache DIR          # PERSIANN-CDR 1983-2025 (13 GB streamed, 0.6 GB kept) + VIIRS 2013-2020 windows
nprime monsoon --cache DIR --out M     # part M, ~1 min
nprime citylights --cache DIR --out C  # part U, ~2 min
nprime geo-figs --cache DIR --monsoon M/GE1_monsoon.json --city C/GE1_citylights.json --citydir C --out FIGS
```

## Verdicts

| | Prediction | Verdict | Deciding number |
|---|---|---|---|
| M1 | Monsoon rain field emergent (C ≥ 1 nat) and more collective than the pre-monsoon | **Failed** | ≥ 1 nat in 43/43 seasons, but the pre-monsoon is *more* collective, not less: pre < monsoon in only 65 % of years (plug-in), 28 % (Gaussian grade), 12 % (rank check) |
| M2 | Kerala onset is a new phase (twin KL ≥ 1 nat in ≥ 75 % of years, random dates ≤ 25 %) | **Failed** | 52 % of 42 years (median 1.20 nats); random dates 14 % |
| M2b | Onset abrupt (rise ≤ 10 days and ΔBIC ≥ 10) in ≥ 75 % | **Failed** | 33 %; median rise 2.1 days but median ΔBIC 7.7 |
| M3a | Monsoon-season entropy production goes with a more predictable onset | **Failed** | ρ = −0.07, p = 0.68 |
| M3b | Pre-onset entropy production goes with a more predictable onset | **Failed** | ρ = −0.19, p = 0.22 |
| M4a | The monsoon season carries a clock (ln N_T ≥ 0.1 nat in ≥ 75 % of years) | **Passed** | 43/43; median N_T = 1.55 of 12 possible instants (accuracy 28 %, chance 8 %) |
| M4b | Time count tracks entropy production (flagship T3) | **Failed** | ρ = −0.12, p = 0.46; partial ρ = −0.10 |
| U1a | Settlement coherence rises with size | **Passed** | ρ = 0.75, p = 4×10⁻²⁷ (146 settlements, 2019); 2016: ρ = 0.80 |
| U1b | A one-nat size A* exists | **Passed, but the size is wrong** (see check 1) | A* = 4.1 km² (2019), 2.6 km² (2016), 6.5 / 4.3 km² at r_c = 5 / 20; ΔBIC 35–150 |
| U1c | Coherence is internal, not atmospheric (real > spliced in ≥ 75 %) | **Failed in 2019, passed in 2016** | 71 % (2019, n = 80), 89 % (2016) |
| U1d | Mean correlation decays slower than 1/N (a < 1) | **Passed** | a = 0.15 (95 % CI 0.06–0.24) |
| U2 | Town-to-city is abrupt (broken law wins by ΔBIC ≥ 10) | **Failed: smooth** | one law L ∝ A^1.13, broken law ΔBIC −3.2 (2019), −8.3 (2016) |
| U3a | Settlement sizes at the percolation point follow τ = 2.05 ± 0.2 | **Not testable** | no percolation peak inside the pre-registered 2–80 nW range |
| U3b | Percolation threshold rises 2013 → 2020 | **Not testable** | same reason |

4 of 14 pass (M4a, U1a, U1b, U1d), 8 fail, 2 could not be tested.

## Part M: the monsoon

**Data.** NOAA PERSIANN-CDR daily rain on 293 one-degree land cells of India, 1 March–31 October, 1983–2025 (43 seasons). 1984 has a satellite data gap over Kerala in May–July and is left out of the onset tests (amendment A1, a data-quality rule written before the onset tests were run).

1. **The monsoon is not more "emergent" than the dry season.** All-India rain anomalies are far above one nat in every season of every year; at the scale of all India, the one-nat test cannot tell the monsoon from the pre-monsoon. Testing smaller blocks, rain becomes collective at about 6 one-degree cells (≈ 70,000 km²) in both seasons alike. The surprise is the direction: the pre-monsoon field (March–April) is *more* collective than the monsoon by the Gaussian grade (median 18.9 vs 15.5 nats) and by a rank-based check (27.9 vs 15.9 nats; pre-monsoon higher in 88 % of years). Why: in March–April a few widespread weather systems (western disturbances, all-India dry spells) move most of the country together; in the monsoon, active and break spells set central India against the south and the Himalayan foothills, and these opposite swings cancel in the all-India sum. The map of neighbour correlation shows where the monsoon does make rain more shared: the west coast and the Deccan (up to +0.2), while the north and north-east lose shared rain.
2. **The Kerala onset is a step for about half the years.** Across the gridded onset, Kerala rain changes by a median 1.2 nats (twin test), well above random dates (14 % of them reach 1 nat), but only 52 % of years cross 1 nat. The rise itself is fast (median 2 days) but noisy, so a logistic beats a straight ramp clearly in only a third of years.
3. **Entropy production does not tell when the monsoon comes.** Neither the irreversibility of the all-India rain series before the onset nor during the season, nor the physical entropy proxy (latent heat released / 300 K), predicts how far a year's onset is from the usual date.
4. **The monsoon keeps a weak clock, and it does not follow entropy production.** One day's rain map tells which of twelve 10-day blocks of June–September it belongs to 28 % of the time (chance 8 %): N_T ≈ 1.55 distinguishable instants. Years that produce more entropy do not keep more time (ρ = −0.12). This is the second open-data domain, after the brain (study G5, ρ = −0.31), where "time follows entropy production" fails.

## Part U: towns and cities

**Data.** VIIRS Day/Night Band, every clear (M15 brightness temperature ≥ 288 K), moon-free night of January–April, 2013–2020, over 8–13° N, 74.5–78.5° E (Kerala and the adjoining parts of Karnataka and Tamil Nadu): 47–64 nights per year, 30–47 valid looks per pixel, 98–99 % of pixels composited. Settlements are connected lit areas (≥ 10 nW cm⁻² sr⁻¹; 146 in 2019).

1. **Bigger settlements light up as one.** A settlement's pixels brighten and dim together from night to night more as the settlement grows (ρ = 0.75), even after removing what the whole region shares each night, and the mean correlation falls only slowly with size (N^−0.15), so a one-nat size must exist (U1d).
2. **That size is real but larger than the pre-registered estimate.** The pre-registered test put it at 3–6 km², but checks after the run show this is inflated (check 1): neighbouring 15″ pixels repeat the same ~742 m satellite sample (correlation 0.51 at one pixel, falling to a plateau of 0.29 beyond four). Using only pixels at least 1.4 km apart, the one-nat size is **20–39 km² of lit area** (2016, 2019; ΔBIC 42–48). Pixels of the same settlement ≥ 2 km apart correlate 0.18–0.19, against 0.07–0.09 for pixels of different settlements ≥ 20 km apart (check 3), so about half of the shared signal is the settlement's own and half is regional (atmosphere or sensor) that the night-by-night reference does not remove. The spliced control fails in 2019 for the same reason.
3. **There is no special town-to-city size in how light grows.** Total light rises as L ∝ A^1.13 (slightly more than proportional) from 1 km² villages to Bengaluru's 580 km² with one law; a two-part law never wins. The town-to-city change is smooth.
4. **Percolation (exploratory).** Inside the pre-registered 2–80 nW range the lit network never percolates; the cluster-size peak sits at 0.65–1.09 nW, close to the sensor's noise floor. There the size exponent is 1.92–1.99 in every year (2-D percolation: 2.05), and the threshold rises steadily from 2013 to 2020 (ρ = 0.88, p = 0.003): the whole region's light carpet is getting denser. Not pre-registered, close to the noise floor, and 2016–2017 come from a reprocessed series, so this is a lead, not a result.

## Faults, dead ends and what could not be done

1. **ISRO data could not be used.** MOSDAC (INSAT-3D) and Bhuvan (land use) need a personal login and their hosts are refused by the analysis machine's network policy. NASA GPM IMERG (GES DISC) the same. IMD's own pages too, so official onset dates could not be downloaded. Everything here uses open copies on public cloud buckets. With MOSDAC, Bhuvan and NASA Earthdata logins on a machine that can reach those hosts, the same code can be pointed at IMERG and INSAT-3D (`geo_data.py` is the only file to change).
2. **The pre-registered onset rule does not reproduce IMD's dates.** On six years whose IMD onset is public in news reports, the rainfall-only rule on PERSIANN-CDR fires 5–22 days early (9 of 42 years at the earliest allowed date, 10 May). IMD's rule also uses winds and outgoing longwave radiation, and PERSIANN, an infrared product, sees May pre-monsoon thunderstorms over Kerala as monsoon rain. Stricter rainfall thresholds made it worse (late in some years, early in others). M2 and M3 are therefore tests of a *gridded rain onset*, not of IMD's monsoon onset.
3. **One nat is too easy at the scale of a country.** With 293 cells any weak shared weather passes one nat; the pre-registration should have fixed the comparison at the block size where rain first becomes collective (~6 cells).
4. **Pixel oversampling inflated the city coherence** (check 1 above). The pre-registered A* (≈ 4 km²) is a fault of the method; the decimated A* (20–39 km²) is the better number.
5. **Regional night-to-night sharing is not fully removed** by the median reference (check 3), which is why U1c fails in 2019.
6. **Percolation range was chosen wrongly.** The pre-registered 2–80 nW range misses the peak, which lies near 1 nW.
7. **Data layouts changed across years:** 2013–2016 files sit under a different prefix, and the 2016–2017 reprocessing has no lunar-illuminance band; for 2017 the moon rule uses a computed lunar altitude and phase (amendment A2; checked against the lunar band for January 2019, it agrees on 29 of 31 nights and is stricter on the other two).
8. **No population data.** Without census town populations on an open host, "town" and "city" are defined by lit area, not by people.

## Amendments (dated, all before the tests they touch were run)

- **A1 (2026-12-10, about 3 AM ET), data gaps.** A year is left out of M2–M3 if more than 5 % of its 1 May–31 July days have fewer than half of the Kerala cells valid (1984 only). Missing cell-days are neutral (zero anomaly, climatology for the time count).
- **A2 (2026-12-10, about 3 AM ET), missing lunar band.** For granules without the lunar-illuminance band (2016–2017 reprocessing), "moon-free" = computed lunar altitude < −1° at 10.5° N, 76.5° E, or illuminated fraction < 0.05.
- **Checks after the run (not pre-registered):** rank-based (Gaussian copula) grade for M1; decimated coherence, correlation against pixel lag and same-versus-other-settlement pair correlations for U1; percolation scan widened to 0.5–80 nW.

## Credits

Rain: NOAA Climate Data Record PERSIANN-CDR (Ashouri et al. 2015), via the NOAA Open Data Dissemination bucket. Night lights: VIIRS DNB nightly data from the Earth Observation Group, Colorado School of Mines, distributed by the World Bank "Light Every Night" project. Boundaries: DataMeet `datameet/maps` (Survey of India outline). Emergence measures: studies G1, G3, G4 of this project; time count: flagship paper *How much time is there?*.
