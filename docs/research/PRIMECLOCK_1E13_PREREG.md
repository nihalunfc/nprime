# Prime clock at 10^13: forecasts registered before the computation

Registered 2026-12-08 (UTC, see the commit time of this file) while the exact sieve run to 10^13
was at 2 x 10^11. No value of N_T/pi(N) above 10^12 had been computed by anyone in this project.

Statistic: N_T/pi(N) for t uniform on [2, N] (flagship paper Q1, Sec. 3; `nprime.primeclock.whole_history`).

| forecast | inputs | value at N = 10^13 | refuted if outside |
|---|---|---|---|
| A. P9 code, frozen (`quantity_predictions.prime_forecast`, four fit forms) | exact values 10^6 .. 4 x 10^9 only | 0.70596 +- 0.00106 | 0.70490 .. 0.70702 |
| B. Hardy-Littlewood order-3 whole-history law + measured offset | HL3 local law (study Q1b) integrated over [3, N], plus the offset exact - HL3, which fell from 0.00122 to 0.00072 (in ln) over 10^10 .. 10^12 like L^-2.8, extrapolated | 0.70659 +- 0.00010 | 0.70649 .. 0.70669 |

A is the registered P9 forecast method applied to a new height (P9 itself named 10^10, 10^11, 10^12, 10^15, 10^18).
B is the sharper test: it says the slow approach to e^(gamma-1) = 0.65522 is the Hardy-Littlewood law,
with the remaining offset shrinking roughly as 1/L^3 (L = ln N).

pi(10^13) = 346,065,536,839 (published value) is used to turn the model N_T into a ratio; the run checks it.
