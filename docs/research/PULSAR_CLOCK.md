# Study PSR1: pulsars as natural clocks. Results

Pre-registration: `PULSAR_CLOCK_PREREG.md` (GitHub commit 926f06f, 2026-12-10 07:31 UTC, before
any residual was computed). Code: `nprime/pulsar_clock.py` (`nprime pulsars --out DIR`, about
3 minutes on one core, needs `pip install -e .[pulsars]`). Results: `docs/results/PSR1_pulsar_clock.json`,
epoch residuals `docs/results/PSR1_series.json`. Figures: `docs/research/pulsar-clock/`.

## What was measured

A pulsar is read as a clock whose time error is its timing residual. For 36 millisecond pulsars
(NANOGrav 9-year data set, published GLS timing models, 1.2 to 9.2 years) and two young pulsars
(Vela with Parkes radio TOAs, J0007+7303 in CTA 1 with Fermi LAT gamma-ray TOAs, 9.4 years each,
noise models removed), the quantity of time N_T = exp I(t; X_t) was computed from the structure
function of the epoch residuals with the same Gaussian estimator used for the laboratory clocks.

Check of the data path: PINT 1.1.8 reproduces the published weighted rms (TRES in each par file)
for every pulsar, to 0.01 us for 34 of 36, and to 0.06 us and 0.02 us for J1640+2224 and the
tempo2 par of J1713+0747. Two MSPs (J0931-1902, J1832-0836) have under 20 epochs over 8 months
and no usable lag bin, so 36 of 37 are analysed (35 plus J1713+0747 from its tempo2 par).

## Headline numbers

| | millisecond pulsars (36) | Vela | J0007+7303 |
|---|---|---|---|
| N_T over the full record | 8.3e11 to 2.3e14 (median 4.1e13) | 1.3e8 | 2.2e7 |
| N_T over 3 years | median 1.8e13 | 4.6e7 | 9.0e6 |
| spin-down power (W) | 2.8e25 to 1.1e29 | 6.9e29 | 4.5e28 |
| flywheel quality Q = pi nu^2/nu_dot | 3e19 to 1.3e21 | 2.5e13 | 8.8e12 |
| energy spent per instant (J) | median 2.6e21 | 1.6e30 | 6.0e29 |

For scale, the laboratory caesium clock of study Q1 spends 5.4e-7 J per instant: the best
natural clocks spend about 1e28 times more energy per instant than a caesium beam tube.

## Pre-registered predictions

| | prediction | result | verdict |
|---|---|---|---|
| P1 | b >= 0.85 for >= 80% of MSPs | 72% (26 of 36); median b 0.93 | **failed** |
| P2 | b < 0.7 for both young pulsars | Vela 0.735, J0007+7303 0.693 | **failed** (Vela) |
| P3 | power does not buy instants | MSPs rho = +0.09 (n 21, 5 yr); all rho = -0.21 (n 28, 3 yr); both young pulsars below the MSP median | **passed** |
| P4 | counter ceiling holds, T* > 1e20 K | holds for all; smallest T* = 6.8e27 K; eta = 4 pi N_T^2/Sigma from 1.8e-44 to 4e-28 | **passed** |
| P5 | MSP median R >= 0.5, young R <= 0.2 | MSP median 0.36; Vela 0.028, J0007 0.023 | **failed** (MSP half) |
| P6 | 1-5 MSPs beat white-FM caesium at their span, J1909-3744 among them | none (best J2017+0603 at 0.39 of caesium; J1909-3744 0.09) | **failed** |

Controls: white noise at the real J1909-3744 epochs is recovered exactly (N_T ratio 1.002, b 0.998;
passed). A random walk gives b = 0.61 +/- 0.17 (one realisation each, 20 realisations; 200
realisations: 0.59 +/- 0.01) instead of 0.50 (**failed**, see faults). Shuffling each pulsar's
residuals in time raises b to a median of 0.995; b(shuffled) >= b(real) for 69% of the MSPs, so
the sub-linear growth comes from time order (red noise), not from the rms.

## What the results say

1. **Pulsars are records, not counters, when they are quiet.** Pulsars dominated by white noise
   (J1713+0747, J1909-3744, J1600-3053, J1640+2224, J2317+1439, J1744-1134) keep N_T roughly
   proportional to T (b 0.93 to 1.06): the error does not grow, so every extra year of record adds
   instants at a constant rate, the linear law L2 of the flagship paper. Pulsars with known red spin
   or dispersion noise (B1855+09, B1937+21, B1953+29, J0030+0451, J0613-0200) grow much slower
   (b -0.01 to 0.56). P1 failed because the red-noise fraction of NANOGrav's set (10 of 36 below
   0.85) is larger than predicted; restricting to records of at least 5 years makes it worse (62%),
   so short records are not the cause.
2. **Spending energy does not buy instants (P3).** Across MSPs there is no relation between
   spin-down power and N_T (rho +0.09). Young pulsars spend about 90 to 1,300 times the median MSP's power and hold
   about 400,000 to 2,000,000 times fewer instants over 3 years. This is the same sign as the brain study G5 (N_T against
   entropy production, rho -0.31): in natural clocks the time count is set by noise, not by the
   energy budget. The counter (TUR) ceiling is far from binding (P4): eta is 1e-44 to 4e-28, so N_T sits 14 to 22
   orders of magnitude below the ceiling. It does not constrain a flywheel, because a flywheel's precision comes from inertia (stored kinetic
   energy), not from dissipation. The break temperature, the sink temperature at which the measured
   N_T would reach the counter ceiling, is at least 6.8e27 K for every pulsar.
3. **Inertia does.** N_T per year rises with the flywheel quality Q (Spearman 0.45, p = 0.004,
   n = 38, exploratory). The resonator law (2Q times the counter ceiling) is never close to binding.
4. **A pulsar is a worse short-term clock than caesium, and only some win in the long run.** At its
   own span no MSP holds more instants than a caesium clock extrapolated with white frequency
   noise only (P6 failed). Over a 9-year record that idealised caesium clock has an effective error
   of about 70 ns, while the best pulsars have about 0.3 us (unweighted) or 0.09 us (J1909-3744, weighted).
   Real caesium clocks are not white-FM forever: a clock with a flicker-frequency floor sigma_y holds
   N_T = sqrt(e/2 pi)/sigma_y instants **for every record length** (a short derivation: S(t) = (sigma_y t)^2).
   With a 1e-14 floor, 10 MSPs (18 with the weighted estimator) hold more instants than the caesium
   clock; with 5e-15, 4 (10 weighted); with 1e-15, none (1 weighted, J1909-3744). Which clock "wins"
   is therefore a statement about the caesium clock's flicker floor, which the 6.4-day laboratory
   record cannot measure.
5. **Glitches are resets no model forecasts (P5).** Fitting the first half of the record and reading
   the second, MSPs keep a median of 36% of their in-sample precision; the best keep 80-100% (J1909-3744
   and J2145-0750 0.87, J1455-3330 0.97), red-noise ones 2-10% (B1937+21 and J1910+1256 0.02). Young pulsars keep 2-3%. When the glitch terms are refit with all the data
   (exploratory), Vela and J0007+7303 rise to N_T 1.2e9 and 2.0e9 and J0007's retention to 0.96, but
   that number is circular: the glitch steps in the second half were fitted with second-half data. A
   glitch cannot be forecast, so no in-sample fit measures how well a glitching pulsar keeps time.

## Faults, dead ends and what could not be done

* **Network.** The canonical hosts (data.nanograv.org, zenodo.org, atnf.csiro.au, HEASARC, the Fermi
  Science Support Center, Jodrell Bank's Crab ephemeris, NAIF) are blocked from the analysis machine.
  Data came from exact redistributions on PyPI and GitHub (SHA-256 in the results file). The
  NANOGrav 12.5- and 15-year sets, NICER, the Fermi LAT timing set (about 80 young pulsars) and the
  Jodrell Crab monthly ephemeris (1982 onward) were not reachable, so the young sample is two pulsars.
  ISRO AstroSat (PRADAN) needs a personal login and was not attempted. The ATNF copy is v1.59 (2018).
* **The growth exponent is biased for red processes.** One realisation of a random walk gives
  b = 0.59-0.61, not 0.50. Moving each bin to the mean lag of its pairs did not help. The bias is the
  Jensen gap of ln S estimated from few independent increments at long lags, so every b for a red
  pulsar is biased upward by about +0.1 with scatter +/-0.17. This is also why P2 failed narrowly.
* **Post-fit residuals are circular.** The timing model was fitted to the same data, so the residuals
  are bounded by construction and b is pulled toward 1. The out-of-sample test (P5) is the honest
  version; it uses only spin terms, while astrometry, binary orbits and DMX come from the full-span
  fit, so even R is mildly optimistic.
* **One bad epoch can set the unweighted estimator** (J1909-3744). The weighted estimator fixes that
  but describes the clock as read in its good epochs, so both are given and verdicts use the
  registered unweighted one.
* **Measurement noise is in N_T.** As with the laboratory clocks, the measured error includes the
  telescope, the interstellar medium (dispersion) and the reference clock (TT(BIPM)), so N_T is a lower
  bound on the pulsar's own count.
* **Entropy of a pulsar is not defined by its spin-down alone.** Sigma uses the CMB as the heat sink;
  any hotter sink lowers Sigma, and only a sink above 6.8e27 K would make a pulsar reach the counter
  ceiling. The moment of inertia 1e38 kg m^2 is the canonical value, not measured.
* **Vela without its WAVE model** shows a 9-year swing of about +/-0.6 s: the published noise model
  absorbs timing noise together with glitch recovery, and the two cannot be separated with these TOAs.

## Next

Rerun with the NANOGrav 15-year set, the Fermi LAT timing set and the Jodrell Crab ephemeris if those
hosts are allowed; measure a caesium or maser flicker floor over months (for example from published
clock-comparison series) to turn P6 into a real comparison; derive the b bias analytically.
