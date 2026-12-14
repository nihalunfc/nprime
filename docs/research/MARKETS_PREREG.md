# Study MK1: centralised and decentralised adaptation in markets and networks

Pre-registration, written and committed before any analysis code was run on the data
(14 December 2026, about 4:05 PM ET). Only file headers and date coverage were inspected.
Results that miss a prediction are reported as misses. Known history (dates of the crises
named below) informed the choice of episodes; the quantitative thresholds are the tests.

## Question

When a system is steered by a central controller (a currency peg, a stablecoin issuer) and when
it is left to many local actors (a free float, a protocol, a mining network with a local rule),
how do the two adapt to shocks? We measure (i) the size of the adjustment when control ends,
(ii) recovery speed, (iii) collective information above shuffled parts (the one-nat test), and
(iv) the time count of the recovery path.

## Data (all public, fetched from GitHub)

* FX: `datasets/exchange-rates`, daily.csv (US Federal Reserve H.10 noon rates, 1971-2026,
  22 currencies). Quote direction is set so every series is the USD price of the currency:
  series whose returns correlate negatively with the Euro series after 1999 are inverted.
* Crypto and stablecoins: `coinmetrics/data` community CSVs (daily), columns `PriceUSD` and
  `BlkCnt`, for btc, eth, ltc, xrp, doge, bch, xmr, usdt, usdc, dai.

Returns are daily log returns on days with a quote; missing days are dropped, not filled.

## Part F: currency pegs (central control) against free floats

Declared peg periods and break dates (de jure / IMF-IRR classification):

| id | currency | controlled period | break |
|---|---|---|---|
| MXN94 | Mexico | 1993-11-08 .. 1994-12-19 | 1994-12-20 |
| THB97 | Thailand | 1990-01-01 .. 1997-07-01 | 1997-07-02 |
| KRW97 | South Korea | 1990-03-02 .. 1997-11-16 | 1997-11-17 |
| BRL99 | Brazil | 1995-03-06 .. 1999-01-12 | 1999-01-13 |
| MYR05 | Malaysia | 1998-09-02 .. 2005-07-20 | 2005-07-21 |
| CNY05 | China | 1995-01-01 .. 2005-07-20 | 2005-07-21 |
| CNY15 | China | 2010-06-21 .. 2015-08-10 | 2015-08-11 |
| CHF15 | Switzerland (EUR/CHF floor) | 2011-09-06 .. 2015-01-14 | 2015-01-15 |
| GBP92 | United Kingdom (ERM) | 1990-10-08 .. 1992-09-15 | 1992-09-16 |
| SEK92 | Sweden (ECU peg) | 1991-05-17 .. 1992-11-18 | 1992-11-19 |
| NOK92 | Norway (ECU peg) | 1990-10-22 .. 1992-12-09 | 1992-12-10 |

CHF15 is measured as EUR/CHF (from the two USD rates); the others against USD.

Float panel: AUD, CAD, JPY, NZD, GBP (from 1992-09-16), SEK (from 1992-11-19),
NOK (from 1992-12-10), CHF (outside 2011-09-06 .. 2015-01-15), EUR; dates 1993-01-01 .. 2026.
Managed group (de facto managed or hard-pegged to USD/basket in 2008-2026): HKD, CNY, SGD, INR,
MYR, TWD, THB.

* F1 (stored adjustment). J = max over 1..20 trading days after the break of the absolute
  cumulative log move from the last controlled close. Prediction: J exceeds the 99th percentile
  of the float panel's pooled 20-day absolute log moves in at least 8 of the 11 breaks.
  (The orderly exits CNY05 and MYR05 are expected to miss.)
* F2 (variance concentration). Over the lifecycle window (controlled period + 250 trading days
  after the break), the share of the sum of squared daily returns carried by the top 1 % of
  days. Prediction: the median over the 11 lifecycles is at least twice the median share of
  float-panel windows of the same lengths.
* F3 (control buys calm). Daily return SD inside each controlled period is below one third of
  the float panel's median SD over the same dates, in at least 10 of 11.
* F4 (recovery after common shocks, 2008-09-15 and 2020-03-09). For each currency, 20-day
  realised volatility; pre-level = median over the 250 trading days before; peak = max over the
  120 days after; half-life = trading days from the peak until log-vol has fallen half-way back
  to the pre-level. Prediction: the float panel's median half-life is no longer than the managed
  group's, at both shocks.

## Part S: stablecoins, centralised issuer (USDT, USDC) against decentralised protocol (DAI)

Deviation d_t = ln(PriceUSD). Common period 2019-11-20 .. end of data.
* S1. Mean |d| of DAI exceeds that of both USDT and USDC.
* S2 (contagion through collateral). Max |d| of DAI over 2023-03-10 .. 2023-03-14 is at least
  half the max |d| of USDC over the same days.
* S3. Episodes: start when |d| > 1 %, end at the first of three consecutive days with
  |d| < 0.25 %. Prediction: DAI's median episode length exceeds the pooled USDT/USDC median.
* S4 (Black Thursday, 2020-03-12 .. 2020-03-14). DAI's max d exceeds +2 %; USDT and USDC
  stay within 1 %.

## Part B: a decentralised local rule (proof-of-work difficulty adjustment)

Block-rate deviation b_t = ln(BlkCnt / target), targets per day: BTC 144, BCH 144, LTC 576,
DOGE 1440. Periods: BTC 2012-01-01..end, LTC 2013-01-01..end, DOGE 2015-01-01..end,
BCH 2020-11-16..end (current rule). AR(1) fit of b_t; e-folding time tau = -1/ln(phi) days.
* B1 (order follows the rule's window). tau_BTC > tau_LTC > max(tau_DOGE, tau_BCH).
* B2 (ranges). tau_BTC in [5, 30] days; tau_LTC in [1.5, 10]; tau_DOGE < 1.5; tau_BCH < 1.5.
* B3 (2021 mining relocation). BTC daily block count, 2021-05-13 .. 2021-07-31: its 7-day mean
  falls below 115, and returns within 5 % of 144 within 45 days of its minimum.

## Part C: collective information (one-nat test)

C = collective information of a basket's daily returns above shuffled parts: histogram KL of the
basket's summed standardised returns against the circular-shift null, minus the null floor
(same estimator as study GE1), with the Gaussian grade 0.5 (R - 1 - ln R),
R = var(sum) / var(null sum), reported alongside. Non-overlapping 250-day windows.
* C1. Float panel, 1999-2026: C >= 1 nat in at least 80 % of windows.
* C2. Crypto basket (BTC, ETH, LTC, XRP, DOGE, BCH, XMR, those trading): C >= 1 nat in at least
  80 % of windows from 2018-01-01; and below 1 nat in the 2015-2016 windows (BTC, LTC, XRP, DOGE,
  XMR, ETH from 2016).
* C3. Managed group (7) has lower C than a 7-currency float subset (AUD, CAD, JPY, NZD, GBP,
  SEK, CHF) in at least 80 % of 2010-2026 windows.
* C4. The float windows containing 2008-09-15 and 2020-03-09 are above the median C of all
  float windows.

## Part T: time count of the recovery path

For each shock episode (11 peg breaks, the 2008 and 2020 shocks for every float, stablecoin
episodes from S3, BTC 2021): the 120 days after the shock are cut into K = 6 blocks of 20 days.
Features per day: |r|, ln of 5-day and 20-day realised volatility, cumulative move since the
shock. LDA decodes the block from the features, trained on the first half of every block and
tested on the second half, then the reverse; ln N_T = mutual information of the pooled confusion
matrix minus its mean under 50 label permutations. Recovery length L = days until 20-day
volatility (deviation, for stablecoins; block-rate deviation, for BTC) is back within 25 % of its
pre-shock level, capped at 250.
* T1. Spearman(L, ln N_T) >= 0.5 across episodes (longer recovery, more instants).

## What counts

16 registered predictions: F1-F4, S1-S4, B1-B3, C1-C4, T1 (B1 and C2 each one test; C2 needs
both halves). Any amendment after this commit is listed as such in the results.
