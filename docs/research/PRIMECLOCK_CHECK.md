# Study Q1e: the prime-clock forecast, checked at 10^12 and pushed to 10^13

Code: `nprime/primeclock_check.py` (`nprime primeclock-check --upto 1e13 --out DIR`, about 2 h on 4 cores;
`--whole JSON` reuses a saved pass). The pass is resumable (`primeclock.whole_history(start=row)`).
Results: `docs/results/Q1e_primeclock_check.json`. Figure: `docs/figures/primeclock/fig_primeclock_1e13.png`.

**Statistic.** t uniform on [2, N], X_t = pi(t); N_T = exp I(t; X_t); the flagship paper predicts
N_T/pi(N) -> e^(gamma-1) = 0.65522 under Hardy-Littlewood.

**Forecast P9 (registered 05:23 UTC, inputs 10^6 .. 4x10^9 only).** 10^10 hit (z +0.70), 10^11 hit (+0.69),
10^12 hit: exact 0.710205 against 0.7096 +- 0.0009 (+0.65). The 10^12 value computed earlier by study Q1b
(whole_1e12.json) was not an input: the forecast code holds five hard-coded values up to 4x10^9.

**10^13.** Exact 0.706598. Two forecasts were committed (7c52e97, 19:41 UTC) while the run was at 2x10^11:
A (frozen P9 code) 0.70596 +- 0.00106, hit; B (order-3 Hardy-Littlewood law integrated over the whole history,
plus the measured offset shrinking like L^-2.8) 0.70659 +- 0.00010, hit, off by 0.000008.

**Rate toward e^(gamma-1).**
* The distance ln(N_T/pi) - (gamma-1) is 0.0755 nats at 10^13 (the ratio is still 7.8% above its limit).
  It falls like L^-0.81 over 10^10 .. 10^13, the shape of the first-order law (ln 2 pi L - 1)/2L integrated.
* The exact distance is 1.048 times the first-order prediction at 10^13 (1.060 at 10^10), drifting toward 1.
* The order-3 law explains everything but 0.00058 nats at 10^13; that remainder shrinks like L^-2.84
  (L^-3.0 over the last 30 checkpoints, 6.6x10^12 .. 10^13), as a next term of order (log powers)/L^3 would.
* Locally, in 70 exact shells from 10^8 to 10^13, E[S ln S] sits 0.0005 below the order-3 law at L = 30, the gap shrinking
  about as L^-3; the first-order law is 0.0033 too high there.
So the approach to e^(gamma-1) is the slow Hardy-Littlewood one: within 1% only near 10^145 (study Q1b).

**Not done.** 10^14 needs about 20 h on 4 cores (whole-history pass). New forecasts for 10^14 .. 10^18
are registered in PRIMECLOCK_1E13_PREREG.md, part 2.
