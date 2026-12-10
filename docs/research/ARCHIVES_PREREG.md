# Study K2: the records law in ice cores and lake sediments — pre-registration

Written and committed **before any chronology was analysed** (2026-12-10, 2:29 AM ET, commit 02ef4bb). Read so far: the column headers and, while checking the file format, the printed rows of the WAIS Divide – Greenland volcanic tie tables in the BICC repository (`WDC_GICC21_Compare.tab`, 31 ties to 3.6 ka; `WDC_GICC05_Compare.tab`, 67 ties to 11.5 ka), and the header of `WD2014_Accumulation.txt`. No fit, rate or statistic has been computed on any of them. Results go in [ARCHIVES.md](ARCHIVES.md); nothing here is edited after the run except dated amendments.

## Question

The flagship paper *How much time is there?* counts time as N_T = exp I(t; X_t), the number of instants a system's state can tell apart. Law L2 says a clock that lays down **ordered records** gains instants in proportion to its records, N_T → (N+1) e^{−h(p)/p}; law L1 says a clock that only **counts** gains them as a square root. Annual layers in ice and varved lake sediments are the largest natural record clocks on Earth. Which law do they obey, and where does the record degrade?

## Theory fixed in advance (derived before the data; checked numerically by the module)

A chronology reads an age t̂ = t + e(t) from depth, e Gaussian with standard deviation σ(t); t is uniform on [0, T] years. Then ln N_T(T) = I(t; t̂), computed exactly on integer years. Three regimes:

- **R (indexed record)** each layer is dated independently, σ fixed: N_T ≈ T / (√(2πe) σ) for σ ≳ 1 yr and N_T → T+1 for σ ≪ 1 yr. Linear in T (law L2).
- **C (counted layers)** an age is the number of layers counted from the top, so a missed or false layer shifts every older age: independent miscounts with variance q per year give σ² = q t and **N_T ≈ √(T / 2πq)**, the square-root law L1. A layer-counted archive is a counter, not an index, once σ(T) > 1 yr.
- **S (systematic rate error)** σ = c t: **N_T → √(e/2π)/c ≈ 0.658/c**, a ceiling independent of length.
- Absolute anchors (volcanic, tephra, radiometric) reset the accumulated error and restore growth with T.

## Data (fixed now)

1. **Independent counts.** WAIS Divide (WD2014, Antarctica) against the Greenland Ice Core Chronology (GICC05 and its Holocene revision GICC21) at bipolar volcanic ties (BICC repository tables above; also any glacial bipolar tie table found on NOAA/NCEI before analysis). WD and GICC were counted independently on different ice, so the age difference D at a tie is the difference of two counting errors (plus tie-depth error).
2. **Reported uncertainty.** GICC05 depth–age with maximum counting error MCE (NOAA/NCEI World Data Service for Paleoclimatology, NGRIP/GRIP/DYE-3 tables), MCE ≈ 2σ by the GICC05 convention. WD2014 depth–age and accumulation (BICC `WD2014_Accumulation.txt` and the NOAA WD2014 files).
3. **Varves.** NOAA/NCEI varve chronologies that report a counting error with age, and any with an independent age check (tephra or ¹⁴C anchors, or a second count). Selected by a fixed rule: every NOAA varve data set whose file has an age column and a counting-error column, read before analysis; the list is recorded in amendment A1.

Raw data are downloaded by the module and not committed.

## Predictions

- **P1 (counting is a counter).** Increments ΔD of the WD–GICC difference between consecutive ties, over interval lengths Δt, fitted by maximum likelihood with ΔD ~ N(bΔt, qΔt + 2s²) (drift b, random-walk q, tie error s). Pass if q > 0 is required: likelihood ratio against the drift-only model (q = 0) with p < 0.05, in the GICC05 set (0–11.5 ka). Same fit reported for GICC21 (0–3.6 ka).
- **P2 (square-root time).** With σ(t) from the P1 fit for one chronology (half of q, no drift), the log–log slope of N_T(T) over T = 2–11.5 ka lies in [0.35, 0.65]; a slope ≥ 0.9 (record law) fails.
- **P3 (reported errors are systematic).** GICC05 MCE grows close to linearly: log–log slope of MCE(t) over 1–60 ka in [0.8, 1.2]; consequently N_T from σ = MCE/2 has slope < 0.3 over 20–60 ka (saturation, regime S).
- **P4 (reported errors are conservative).** The rms WD–GICC05 difference over 0–11.5 ka, after removing the fitted drift, is smaller than √(σ²_GICC + σ²_WD) from the published MCE/uncertainties at the same ages.
- **P5 (degradation by thinning).** In GICC05, the uncertain-layer rate r = dMCE/dt (per 1 kyr section) rises as annual layer thickness λ = dz/dt falls: Spearman ρ(r, λ) < −0.3 over 0–60 ka. Reported with a partial correlation controlling for δ¹⁸O where available (climate), exploratory.
- **P6 (varves).** For varve records with only a reported error, the error/age ratio c is roughly constant (regime S) in a majority, and N_T saturates near 0.658/c. For varve records with independent anchors, the P1 test is applied; if none is reachable, P6b is recorded as **not tested**.

## Verdicts

"Natural layer archives are counters, not indexed records" is **supported** if P1 and P2 pass, **contradicted** if P1 fails with drift alone explaining the differences (then archives are in regime S), and **undecided** otherwise. P3–P6 are reported with pass/fail. Every failure, and anything that could not be tested (data out of reach, too few ties), is reported with its reason.

## Amendment A1 (2026-12-10, 2:37 AM ET, before the files below were analysed)

1. **NOAA/NCEI is not reachable from the analysis environment** (network policy). The same primary data sets are mirrored, as the original PANGAEA exports, in the public BICC repository (github.com/qmackay/BICC), which is reachable. Used from there, unchanged: GICC05 annual-layer markers with depths in NGRIP1/NGRIP2/GRIP/DYE-3 and MCE, 4–60,202 a b2k (PANGAEA 943193, `Data Storage/Chronologies/GICC05_time_scale.tab`); WD2014 depth–age with 2σ layer-count uncertainty (PANGAEA 902577, `WD2014 Layer Count.tab`). Files are checksummed in the results.
2. **Glacial independent counts (P1, P2 extended).** NGRIP–WAIS Divide bipolar volcanic ties (`Paleochrono BICC Experiment/BICC2025/NGRIP-WDC/iceice_synchro_horizons.txt`: Svensson et al. 2020 plus links marked "Svensson Links Unpub 2025"). Ages from GICC05 (NGRIP depth) and WD2014 (WDC depth), **only where WD2014 is layer counted (≤ 31.2 ka)**; deeper WD2014 is tied by methane to other records and is not an independent count. The same likelihood test as P1 is applied to this set; it is reported as P1g (pass rule as P1).
3. **Disclosure.** Before this amendment the P1 likelihood fit had already been run on the two Holocene tables (WD–GICC05 and WD–GICC21): both prefer the random-walk term (LR p < 1e-3), q ≈ 0.07–0.10 yr²/yr. Those runs used the pre-registered rule unchanged; they are reported as run. The glacial set (P1g), P2–P5 had not been computed.
4. **P5 detail.** λ is the NGRIP annual layer thickness (NGRIP1 above 1372 m, NGRIP2 below); sections of 1 kyr from 1–60 ka. No δ¹⁸O series is in these files, so the climate-controlled partial correlation is replaced by a within-climate check: the correlation is also reported separately for 1–11.7 ka (Holocene) and 11.7–60 ka (glacial). The same r–λ test is reported for WD2014 (2σ/2 as σ) over 1–31 ka, exploratory.
5. **P6 (varves)** depends on NOAA; if the host stays blocked it is recorded as **not tested (data out of reach)**.
