# Study PC1: pulsars as natural clocks. Pre-registration

Registered 2026-12-10, before any timing residual of any pulsar below was computed or looked at.
Only file lists, par-file headers and the earlier laboratory clock results
(`docs/results/Q1_real_clocks.json`) had been opened. The commit time of this file on GitHub is the
registration time. Anything changed after that is listed as an amendment at the end, with its time.

## Question

The flagship paper defines the quantity of time of a clock as N_T = exp I(t; X_t), with t uniform
over a history of length T and X_t the clock's reading. A pulsar is a natural clock: the reading is
its rotational phase divided by its spin frequency. Pulsars are flywheels. They lose rotational
energy (spin-down power E_dot = 4 pi^2 I nu |nu_dot|, I = 1e38 kg m^2), but the clock is inertial,
not a driven counter. This study asks how many instants pulsars tell apart, how that grows with
the length of the record, whether the counter (TUR) ceiling and the resonator (2Q) law hold, whether
spending more energy buys more instants, and how pulsars compare with a caesium clock.

## Data (open; nothing committed to the repository)

* D1. NANOGrav 9-year data set v1 (Arzoumanian et al. 2015, ApJ 813, 65): 37 millisecond pulsars,
  published GLS timing models (`*_NANOGrav_9yv1.gls.par`) and TOAs (`*.tim`), as redistributed
  unchanged in the `enterprise-pulsar` 3.5.1 source distribution on PyPI
  (`enterprise/datafiles/ng9/`). The NANOGrav, Zenodo, ATNF, HEASARC, Fermi SSC and Jodrell Bank
  hosts are not reachable from the analysis machine, so PyPI and GitHub copies are used.
* D2. Young pulsars, from the PINT 1.1.8 source distribution (`tests/datafile/`):
  Vela (J0835-4510; Parkes PPTA TOAs, `vela_wave.par/.tim`, two glitches in the model) and
  J0007+7303 (Fermi LAT gamma-ray TOAs, `j0007_ifunc.par/.tim`, three glitches in the model).
  The tempo2 example J1028-5819 is excluded (converted from a tempo2 example file; not known to
  be real data).
* D3. ATNF Pulsar Catalogue v1.59 (Manchester et al. 2005), `psrcat.db` from the
  kernsuite-debian/psrcat GitHub mirror: spin parameters for the population context (E_dot, Q).
* Laboratory comparison: HP 5071A caesium beam clock vs hydrogen maser (study Q1 real clocks,
  `Q1_real_clocks.json`, 6.4 days of 1 s phase data).

## Method (fixed now)

1. Residuals. PINT 1.1.8, ephemeris as in each par file (DE421 / DE405 from the jplephem kernels on
   PyPI), clock corrections from the IPTA GitHub repository. MSPs: residuals of the published
   model, no refit (the published GLS fit already contains the red noise in the residuals).
   Young pulsars: remove the noise-absorbing terms (WAVE harmonics for Vela, IFUNC for J0007+7303),
   keep everything else (glitches included) fixed, refit F0, F1, F2 (weighted least squares).
2. Epochs. TOAs within 1 day are combined into one epoch (weighted mean with the tim-file
   uncertainties, after the par file's EFAC/EQUAD where PINT applies them). The time error of the
   pulsar clock is the epoch residual x(t_k) in seconds.
3. Structure function. S(tau) = mean of (x_k - x_l)^2 over all epoch pairs with |t_k - t_l| in a
   log-spaced lag bin (25 bins from 1 day to the span, bins with < 20 pairs dropped). Below the
   first bin S takes the first bin's value.
4. Time count. Same estimator as the laboratory clocks (Gaussian reading, `nt_gaussian`):
   ln N_T(T) = ln T - < ln sqrt(2 pi e S(t)) >_{t uniform on (0, T]}, for T from 30 days to the span.
   Growth exponent b = slope of ln N_T against ln T fitted on T in [1 yr, span].
5. Out-of-sample clock. Fit a quadratic (phase, F0, F1) to the epoch residuals of the first half
   of the span only, extrapolate it over the second half; e(t) = x(t) - fit. Retention
   R = rms_in / rms_out, rms_in from a quadratic fitted to the second half itself. R = 1 means the
   pulsar keeps time as well beyond its calibration window as within it.
6. Thermodynamics. Sigma/k_B = E_dot T / (k_B T_sink). Counter ceiling N_TUR = sqrt(Sigma / 4 pi k_B).
   Efficiency eta = 4 pi N_T^2 / Sigma. Break temperature T* = E_dot T / (4 pi k_B N_T^2): the sink
   temperature at which the measured N_T would reach the counter ceiling. Quality factor of the
   flywheel Q = omega E_rot / E_dot = pi nu^2 / |nu_dot| = 2 pi nu tau_c, with
   tau_c = nu / (2 |nu_dot|). Resonator ceiling 2 Q N_TUR.
7. Caesium comparison. The caesium time error is extrapolated past its 6.4-day record as white
   frequency noise from its last measured point (rms 2.4 ns at 126,583 s, growing as sqrt(tau)).
   This is optimistic for caesium (it ignores the flicker floor), so any pulsar win is conservative.

## Predictions (pass/fail thresholds fixed now)

* P1 Linear growth for MSPs. b >= 0.85 for at least 80% of the 37 MSPs (record-like law L2,
  N_T roughly proportional to T, because a stable flywheel's error does not grow).
* P2 Young pulsars grow slower. b < 0.7 for both Vela and J0007+7303 (red spin noise makes the
  error grow with lag, as for a counter or worse).
* P3 Energy does not buy instants. Among MSPs with span >= 5 yr, Spearman rho(ln N_T(5 yr), ln E_dot)
  <= +0.2. Over MSPs plus the two young pulsars at T = 3 yr, rho < 0 and both young pulsars lie
  below the MSP median N_T(3 yr) although they spend 100-10,000 times more power.
* P4 Counter ceiling. With T_sink = 2.725 K every pulsar satisfies N_T <= N_TUR over its whole span,
  and the break temperature T* > 1e20 K for every pulsar (no pulsar is anywhere near a counter's
  thermodynamic limit, because a flywheel is not a counter).
* P5 Out-of-sample. Median R >= 0.5 over the MSPs; R <= 0.2 for both young pulsars.
* P6 Pulsar vs caesium. At each pulsar's full span, between 1 and 5 of the 37 MSPs hold more
  instants than the white-FM-extrapolated caesium clock, and J1909-3744 is one of them.

Each prediction is reported as passed or failed. Failures are kept and explained.

## Controls

* Synthetic residuals at the real epochs of J1909-3744: white noise (exact N_T known in closed form,
  b -> 1) and a random walk (b -> 1/2) must be recovered within 5% / 0.05 before real data are used.
* The 37 MSPs are also run with each pulsar's epoch residuals shuffled in time: shuffling keeps the
  rms and removes red noise, so b of the shuffled series must be >= the real b for most pulsars.

## Amendments (after registration; none changes a prediction or threshold)

* A1 (2026-12-10 ~07:40 UTC, implementation). Only the DE421 kernel is available offline, so the two
  young pulsars (par files name DE405) are also run with DE421. Their timing errors are 0.03-2 s,
  far above any DE405/DE421 difference. Young-pulsar residuals are phase-connected with the pulse
  numbers of the full published model, so removing WAVE/IFUNC cannot add phase wraps. J0007+7303
  has no F2 in its par file; F2 is added at 0 and fitted, as registered.
* A2 (2026-12-10 ~07:50 UTC, estimator). The random-walk control failed (b = 0.61, registered
  0.50 +/- 0.05). The lag of each bin is now the mean lag of its pairs instead of the geometric bin
  centre. This did not fix the control (b = 0.61): the bias is a property of estimating a red
  process from one realisation (few independent increments at long lags; Jensen bias of ln S).
  The control failure is reported, not hidden; all b values carry this caveat.
* A3 (2026-12-10 ~07:50 UTC, sensitivity only). Unweighted epoch pairs let one badly measured
  epoch dominate (J1909-3744: one epoch at +9.9 us with a 3.9 us error sets the unweighted rms to
  0.82 us against a weighted 0.05 us). A weighted structure function (pairs weighted by
  1/(err_k^2 + err_l^2)) is reported next to the registered unweighted one. Verdicts use the
  registered estimator.
* A4 (exploratory, labelled as such): young pulsars with the linear glitch terms refit; caesium
  with flicker floors 5e-14 ... 1e-15; MSPs with span >= 5 yr only; N_T per year against Q;
  energy spent per instant.
* A5 (2026-12-10, naming only). The study code is PSR1: the code PC1 was also taken by the
  physical-clocks study. Files are named PSR1_*; the registered text above is unchanged.
