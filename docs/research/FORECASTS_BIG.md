# Study F1: the open forecasts, tested at larger heights

Pre-registration: [FORECASTS_BIG_PREREG.md](FORECASTS_BIG_PREREG.md) (commit cb9e330, 2026-12-10 06:01:59 UTC, before any count;
Amendment 1, commit 9aacce1, 07:53 UTC, also before any count). Results: `docs/results/F1_forecasts_big.json`.
Figures: `docs/figures/forecasts/`. Code: `nprime/csrc/gaphist.c`, `nprime/primeclock_big.py`, `nprime/forecasts_big.py`.
Author: Nihal Vellaramkallingal Sulaiman.

## F1a. Prime clock N_T/pi(N) at 10^14

Exact pass over every prime to 10^14 (C mod-30 wheel sieve, 1,000 chunks of 10^11, joined exactly).
pi(10^14) = 3,204,941,750,802 (published 3,204,941,750,802); pi(10^12), pi(10^13) and N_T/pi at 10^12 (0.710205) and 10^13 (0.706598) reproduced.

| forecast | value | exact | difference | verdict |
|---|---|---|---|---|
| A frozen P9 code | 0.70278 +- 0.00125 | 0.703472 | +0.000695 | hit |
| B HL3 + offset L^-2.84 | 0.70347 +- 0.00005 | 0.703472 | +0.000002 | hit |

Largest gap below 10^14: 804. Ratio to e^(gamma-1): 7.36% above. Rows at every 10^12 in the JSON.

## F1b. Gap-entropy deficit, windows [10^k, 10^k + 10^9)

| k | gaps | deficit (bits) | three-point | z | z first-order | Kerr - kappa (1e-3 nats) |
|---|---|---|---|---|---|---|
| 10³⁵ | 12,406,770 | 0.08882 ± 0.00015 | 0.08889 | -0.45 | +3.21 | -1.75 |
| 10⁴⁰ | 10,860,250 | 0.08975 ± 0.00016 | 0.08965 | +0.68 | +3.47 | -1.90 |
| 10⁵⁰ | 8,684,378 | 0.09117 ± 0.00018 | 0.09084 | +1.88 | +3.66 | -2.02 |
| 10⁶² | 7,004,803 | 0.09220 ± 0.00020 | 0.09192 | +1.46 | +2.61 | -2.16 |
| 10⁷⁵ | 5,791,871 | 0.09314 ± 0.00022 | 0.09280 | +1.56 | +2.34 | -2.13 |
| 10¹⁰⁰ | 4,342,289 | 0.09413 ± 0.00025 | 0.09400 | +0.52 | +0.95 | -2.18 |

chi^2 (6 windows): three-point 9.05 (D1 pass), first-order 48.85. D2 (rising, below D) pass. D3 (below kappa) pass.
Four of six windows sit 1.5-1.9 s.e. above the model (post hoc remark, not significant).

## F1c. Maximal-gap models (M1, frozen) on 300 block maxima at 10^20 .. 10^25

| H | primes | median block max | HL3x | EVT | HL2 | Cramer | window max |
|---|---|---|---|---|---|---|---|
| 10²⁰ | 108,563,126 | 638 | 632 | 622 | 640 | 682 | 870 |
| 10²¹ | 103,406,790 | 659 | 666 | 650 | 672 | 714 | 882 |
| 10²² | 98,698,582 | 682 | 696 | 676 | 702 | 746 | 852 |
| 10²³ | 94,408,808 | 721 | 728 | 700 | 734 | 778 | 850 |
| 10²⁴ | 90,493,951 | 758 | 760 | 724 | 766 | 810 | 1040 |
| 10²⁵ | 86,869,045 | 794 | 792 | 748 | 798 | 842 | 1006 |

| model | mean PIT | z | KS p | verdict |
|---|---|---|---|---|
| HL3x | 0.474 | -1.6 | 0.36 | pass |
| HL2 | 0.442 | -3.5 | 0.013 | pass |
| EVT | 0.605 | +6.3 | 9.7e-08 | fail |
| C | 0.243 | -15.4 | 2.3e-43 | fail |

HL3x stays calibrated where the EVT polynomial-in-L extrapolation (fit range L <= 43) drifts low; the two M1 routes,
which agreed below 5e18, separate from about 10^23 and the data follow HL3x.

## Open

* First gap >= 1856 near 4.0e20 (M1): no record above 1854 published as of 2026-12-10.
* Prime clock 10^15 .. 10^18 (PRIMECLOCK_1E13_PREREG.md part 2).
