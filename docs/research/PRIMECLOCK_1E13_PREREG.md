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

## Outcome (2026-12-08, run finished 23:35 UTC)

Exact N_T/pi(10^13) = **0.706598** (pi(10^13) = 346,065,536,839, as published).
A: hit, z = +0.60. B: hit, 0.000008 from the forecast (z = +0.08).
P9 at 10^12: exact 0.710205 against 0.7096 +- 0.0009, hit (z = +0.65).

## Part 2: forecasts registered after the 10^13 run, before any computation above 10^13

Method B recalibrated on the exact values 10^10 .. 10^13 (offset from the order-3 law ~ 0.00058 (L/29.93)^-2.84):

| N | forecast N_T/pi(N) | refuted if outside |
|---|---|---|
| 10^14 | 0.70347 +- 0.00005 | 0.70342 .. 0.70352 |
| 10^15 | 0.70073 +- 0.00010 | 0.70063 .. 0.70083 |
| 10^16 | 0.69832 +- 0.00020 | 0.69812 .. 0.69852 |
| 10^18 | 0.69422 +- 0.00040 | 0.69382 .. 0.69462 |

All four sit inside the wider P9 bands where P9 named a height (10^15: 0.7000 +- 0.0014; 10^18: 0.6934 +- 0.0019).

## Outcome at 10^14 (study F1, 2026-12-10)

Exact N_T/pi(10^14) = **0.703472** (pi(10^14) = 3,204,941,750,802, as published). Part-2 forecast 0.70347 +- 0.00005: hit,
off by 0.000002. Frozen P9 code (A) 0.70278 +- 0.00125: hit. Details: FORECASTS_BIG.md. 10^15 .. 10^18 remain open.
