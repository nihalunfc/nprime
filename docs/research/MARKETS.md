# Study MK1 results: centralised and decentralised adaptation in markets and networks

Pre-registration: `MARKETS_PREREG.md` (commit 2dd736b at 20:48 UTC, 3:48 PM ET, before any analysis; the commit time is the authoritative one).
Code: `nprime/markets.py`, `nprime/markets_figs.py`, tests `tests/test_markets.py`.
Run: `python -m nprime.markets --cache DIR --out DIR` (about 5 s after download; data from GitHub).
Results: `docs/results/MK1_markets.json`. Paper: `docs/paper/markets/` (Draft v1.0).

**Scorecard: 6 of 16 registered predictions passed.**

| test | prediction | result | verdict |
|---|---|---|---|
| F1 | end of a peg brings a 20-day move above the floats' 99th percentile (8.4 %) in >= 8 of 11 | 8 of 11 (misses: the orderly exits MYR05, CNY05 and CNY15) | pass |
| F2 | top 1 % of days carry >= 2x the variance share of floats | 0.58 against 0.16 (3.7x) | pass |
| F3 | daily SD under control < 1/3 of floats in >= 10 of 11 | 3 of 11 | fail |
| F4 | floats recover from common shocks no slower than managed currencies | 2008: 43 against 10 days; 2020: 19 against 16 | fail |
| S1 | DAI's mean deviation from $1 exceeds USDT's and USDC's | 0.200 % against 0.054 % and 0.018 % | pass |
| S2 | DAI takes at least half of USDC's SVB depeg | 3.36 % against 2.98 % (ratio 1.13) | pass |
| S3 | DAI's depeg episodes last longer than USDT/USDC's | median 2 days against 4.5 | fail |
| S4 | Black Thursday 2020: DAI > +2 %, USDT and USDC within 1 % | DAI +6.4 %, USDC 0.68 %, USDT 1.02 % | fail (USDT by 0.02 points) |
| B1 | memory of the block-rate deviation is ordered BTC > LTC > DOGE, BCH | BTC 1.40, LTC 1.51, DOGE 2.24, BCH 0.43 days | fail |
| B2 | ranges BTC 5-30, LTC 1.5-10, DOGE and BCH < 1.5 days | as above | fail |
| B3 | 2021 relocation: 7-day mean < 115 blocks, back within 5 % of 144 in <= 45 days | min 85.6 on 2 July 2021, back in 12 days | pass |
| C1 | float basket >= 1 nat in >= 80 % of windows | 17 % (Gaussian grade 71 %) | fail |
| C2 | crypto basket >= 1 nat in >= 80 % of windows from 2018, below 1 nat in 2015-16 | 0 % from 2018 (Gaussian 67 %); 2015-16 below | fail |
| C3 | managed basket below floats in >= 80 % of windows | 85 % (Gaussian 92 %) | pass |
| C4 | crisis windows above the median | 2008 window 0.44, 2020 window 0.25, median 0.72 | fail |
| T1 | longer recovery, more instants (Spearman >= 0.5) | -0.13 (n = 36, p = 0.45) | fail |

## What the data say

1. **Central control stores adjustment and releases it at once.** When a peg ends under
   pressure, the move in the next 20 trading days is 1.1 to 6.5 times the largest 20-day move a
   free float makes in 99 % of windows (MXN 1994 51 %, KRW 1997 55 %, BRL 1999 54 %, THB 1997
   27 %, EUR/CHF 2015 21 %, SEK 1992 12 %, GBP 1992 10 %, NOK 1992 9 %). Over a peg's whole life, 58 % of the variance sits in 1 % of the
   days, against 16 % for free floats. Exits that the controller chose (MYR and CNY 2005,
   CNY 2015) did not jump.
2. **A controller helps when the shock is common.** After Lehman (2008) and the March 2020
   shock, managed currencies had smaller volatility peaks (2.9x and 2.2x against 3.5x and 3.8x)
   and recovered faster (10 against 43 days; 16 against 19). This is the opposite of F4 and
   matches the DEAD model's agent result, where a hub wins only when the shock is mostly global.
3. **Calm under a peg is calm against the anchor, not against the dollar.** F3 failed mainly
   because the European pegs (GBP, SEK, NOK 1990-92) were pegs to the ECU, so against the USD
   they were as volatile as floats. The registered test measured the wrong axis for them.
4. **A decentralised stablecoin is looser but not slower.** DAI sits 4 to 11 times further
   from $1 on an average day than the issuer-backed coins, and took the whole of USDC's 2023
   depeg through its USDC collateral (decentralised rules, centralised collateral). Its
   episodes ended as fast as the others', except for the long 2020 premium (278 days).
5. **A local rule restores the block rate within one rule window.** The 2021 relocation of
   Bitcoin mining cut the block rate by 41 %; the difficulty rule brought it back in 12 days
   after the low. The registered AR(1) on daily counts failed because Poisson counting noise
   (variance 1/144 per day) is half the variance. *Post hoc*, with that noise removed, the
   memory of the block-rate deviation is 14.6 days for Bitcoin (its rule window is
   2016 blocks = 14 days) and 3.2 days for Litecoin (window 3.5 days). Dogecoin's daily counts
   are sub-Poissonian (variance 0.00013 against 0.00073), as expected for a rule that
   retargets every block.
6. **One nat.** With the registered plug-in estimator, market baskets rarely reach one nat of
   collective information; the Gaussian grade does in about 70 % of windows for floats and for
   crypto. The plug-in estimator reads low on heavy-tailed returns (12 bins over the full
   range), so C1 and C2 are partly estimator failures. Under both estimators the managed
   basket carries less collective information than the free floats (C3): a controller removes
   shared movement. Crisis years were not above the median (C4).
7. **Time count.** The number of distinguishable instants along a recovery did not grow with
   its length (T1). Within the floats the sign was positive (0.29, n = 18) and within the pegs
   negative (-0.34, n = 11), neither significant.

## Faults and limits

* Daily data only: exchange outages and intraday order-book events are invisible.
  Minute-level exchange data, BGP routing data and power-grid frequency hosts are not reachable
  from the analysis machine.
* The managed group is a declared list, not a measured regime; HKD and CNY behave as hard pegs,
  INR and TWD as managed floats.
* Coin Metrics prices for DAI after April 2025 come from thinner markets (DAI was largely
  migrated to USDS); the 2025 episodes may be partly price-feed effects.
* The CHF floor removes CHF from the float panel in 2011-2015, so C1 has no windows there.
* Post hoc results (item 5 noise correction, Gaussian fractions) were not registered.

## Ledger rows for the time theory

* MK-1. Central control trades many small instants for one large one: variance concentration
  3.7x (F2). The time count of a peg's recovery was not larger than a float's (T1 fail).
* MK-2. Decentralised rule memory equals the rule window (post hoc, BTC 14.6 vs 14 days, LTC
  3.2 vs 3.5 days).
* MK-3. Control lowers collective information (C3 pass, 85-92 % of windows).
