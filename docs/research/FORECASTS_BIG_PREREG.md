# Study F1: open forecasts at larger heights (pre-registration)

Registered 2026-12-10 (UTC, see the commit time of this file) before any of the windows below was counted.
Author: Nihal Vellaramkallingal Sulaiman. Model numbers: `docs/results/F1_predictions.json`
(`python -m nprime.forecasts_big predict`), made 2026-12-10T06:01:11Z.

## F1a. Prime clock N_T/pi(N) at N = 10^14

Already registered on 8 December 2026 (PRIMECLOCK_1E13_PREREG.md, part 2) and restated here without change:

| forecast | value at 10^14 | refuted if outside |
|---|---|---|
| A. P9 code, frozen (`quantity_predictions.prime_forecast`, inputs to 4 x 10^9) | 0.70278 +- 0.00125 | 0.70153 .. 0.70403 |
| B. Hardy-Littlewood order-3 law + offset ~ L^-2.84 (calibrated 10^10 .. 10^13) | 0.70347 +- 0.00005 | 0.70342 .. 0.70352 |

Method: exact gap histogram of every prime up to 10^14 (`nprime.primeclock_big`, C wheel sieve in chunks of 10^11),
statistic from `primeclock.summarise` unchanged. Checks: pi(10^13) = 346,065,536,839 and N_T/pi(10^13) = 0.706598 must
be reproduced; pi(10^14) must equal the published 3,204,941,750,802.

## F1b. Gap-entropy deficit (study T1c) in windows [10^k, 10^k + 10^9)

Parameter-free three-point model (A(g) to g = 6000), first-order model for comparison, expected standard error,
and the three-point model in Kerr's normalisation (deficit + H_geo(mu) - H_geo(mu/2); kappa = D + ln 2 = 0.762747 nats).

| window | three-point (bits) | first-order (bits) | expected s.e. | Kerr normalisation (nats) | minus kappa (10^-3 nats) |
|---|---|---|---|---|---|
| 10^35 | 0.08889 | 0.08836 | 0.00015 | 0.76077 | -1.98 |
| 10^40 | 0.08965 | 0.08921 | 0.00016 | 0.76056 | -2.19 |
| 10^50 | 0.09084 | 0.09053 | 0.00018 | 0.76035 | -2.39 |
| 10^62 | 0.09192 | 0.09169 | 0.00020 | 0.76029 | -2.46 |
| 10^75 | 0.09280 | 0.09263 | 0.00022 | 0.76031 | -2.43 |
| 10^100 | 0.09400 | 0.09389 | 0.00025 | 0.76044 | -2.30 |

Tests:
* **D1.** Each window within 3 s.e. of the three-point model; chi^2 over the 6 windows below 16.81 (p = 0.01, 6 dof).
* **D2.** The deficit rises with k at every step (35 -> 40 -> 50 -> 62 -> 75 -> 100) and stays below D = 0.100412 bits in every window.
* **D3.** In Kerr's normalisation every window stays below kappa (the model puts all six 1.9 to 2.5 x 10^-3 nats below, about 10 s.e.).
  The predicted minimum near 10^62 is too shallow (0.1 x 10^-3 nats between 10^50 and 10^75) to resolve with these windows; it is not tested.
  At these heights the three-point and first-order models differ by only 0.5 to 1.5 s.e. per window, so D1 is a test of the three-point model, not a contest between the two.

## F1c. Maximal-gap models of study M1 on fresh windows above 10^20

Windows [H, H + 10^10) at H = 10^20, 10^21, 10^22, 10^23, 10^24, 10^25, cut into blocks of 10^8 (600 block maxima;
the largest gap whose start lies in the block). All lie above the exhaustive record search (about 10^20 in 2026).
Models frozen as in M1: HL3x (third cumulant extrapolated, k3 fit of M1), EVT (Gumbel fit of M1, beta and m polynomial in L,
fitted on windows <= 5 x 10^18), HL2, Cramer (C). Entries: median block maximum (5%-95%), median of the window maximum.

| H | L | HL3x | EVT | HL2 | Cramer |
|---|---|---|---|---|---|
| 1e20 | 46.05 | 632 (572-740), 824 | 622 (562-730), 814 | 640 (578-750), 834 | 682 (616-800), 892 |
| 1e21 | 48.35 | 666 (600-780), 866 | 650 (586-764), 850 | 672 (606-786), 876 | 714 (644-840), 934 |
| 1e22 | 50.66 | 696 (630-816), 910 | 676 (608-794), 886 | 702 (634-824), 918 | 746 (674-878), 978 |
| 1e23 | 52.96 | 728 (658-854), 950 | 700 (630-824), 920 | 734 (662-862), 960 | 778 (702-914), 1020 |
| 1e24 | 55.26 | 760 (686-892), 992 | 724 (652-854), 954 | 766 (690-900), 1002 | 810 (730-952), 1062 |
| 1e25 | 57.56 | 792 (714-930), 1036 | 748 (672-882), 986 | 798 (720-936), 1044 | 842 (758-990), 1104 |

Tests (same rules as M1 H3b): randomised PIT of every block maximum, P(M < G) = exp(-n_b T(G; L_b)) with the block's
own prime count n_b; a model passes if the KS test over the 600 blocks gives p > 0.01. Expected: HL3x passes; Cramer fails;
EVT is an extrapolation in L beyond its fit range (L <= 43) and may fail; it diverges from HL3x by about 40 at 10^25.
Also reported per window: mean PIT (0.5 expected) and its z score.

## Open forecast not testable by computation here

M1 record forecast: the first gap >= 1856 should appear near 4.0 x 10^20 (80% range 1.8 - 7.4 x 10^20). It is settled only
by the exhaustive record search; status recorded from the published record list at the time of the results.

## Decision rule

Every test above is reported in full, pass or fail. Anything not listed is labelled post hoc.

## Amendment 1 (2026-12-10, before any window was counted)

The first run of the F1b/F1c windows stopped on a fault in the end-of-window check of `window_scan` (it raised
after the next prime had already been found) and wrote no output: no window count, histogram or block maximum was
seen. To fit the remaining compute, each F1c height is shortened to [H, H + 5 x 10^9) (50 blocks of 10^8, 300 in
all), counted in parts of 10^9 that join exactly (the gap after a part's last prime belongs to that part). The block
quantiles in the table above do not change; the "window max" column referred to 10^10 and is not tested. The KS rule
(p > 0.01, now over 300 blocks) and all F1a/F1b tests are unchanged.
