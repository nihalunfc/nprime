# Pre-registration: systematic search for deviations from the best known prime predictions

Registered 2026-12-07, before any of the data below was computed. The commit that
adds this file is the time stamp. Nothing in this file changes after the first
count is taken; anything added later goes in `ANOMALY.md` and is marked as
post hoc.

## Question

In exact prime data far beyond a full sieve, does any statistic in a fixed,
pre-declared family differ from the best available prediction by more than
chance, after multiple-comparison control, and does it replicate in held-out
windows?

## Data (exact, regenerated, never committed)

Every integer in each window is sieved exactly with base primes up to
sqrt(H + W + pad). Each window is split into 100 blocks of 10^8 integers.
Events are attributed to the block that holds their smallest element; a pad of
4,096 integers past each block makes every count seamless.

* Discovery windows: D_k = [10^k, 10^k + 10^10), k = 11, ..., 18 (8 windows).
* Held-out windows: R_k = [3 * 10^k, 3 * 10^k + 10^10), k = 11, ..., 18 (8 windows).
  Held-out windows are computed but not inspected until the discovery analysis
  and its list of candidates is frozen (written to disk with a time stamp).

If the run time forces it, W drops to 5 * 10^9 for every window alike; this is
recorded and does not depend on any result.

## Test family

Tier 1, exact conjectural asymptotics (no truncated model):

* T1-pairs: #{n: n, n + h prime} for h = 2, 4, ..., 100 (50 tests), against the
  Hardy-Littlewood prediction S({0, h}) * integral dt / log^2 t.
* T1-tuples: (0,2,6), (0,4,6), (0,6,12), (0,4,10), (0,2,6,8), (0,4,6,10)
  (6 tests), against S(H) * integral dt / log^k t.

Tier 2, consecutive-prime statistics, against the first-cumulant
Hardy-Littlewood model (the "three-point" model of study T1c, extended):

  P(n prime, next prime n + g)  =  S(0, g) / L^2 * exp( -A(g) / L ),
  A(g) = sum_{0 < m < g} S(0, m, g) / S(0, g),   L = log n,

with singular series conditioned on n = a mod q where residues are involved
(local factors at p | q replaced by the exact indicator), and the same
construction with two consecutive gaps for joint statistics.

* T2-gaps: consecutive gap counts, g = 2, 4, ..., 80 (40 tests).
* T2-residues: consecutive residue pairs (a, b) mod q for
  q = 3, 4, 5, 7, 8, 10, 12 (4 + 4 + 16 + 36 + 16 + 16 + 16 = 108 tests). This is
  the Lemke Oliver-Soundararajan bias, predicted from Hardy-Littlewood.
* T2-lag1: joint consecutive gaps (g1, g2) with g1, g2 in {2, 4, ..., 24}
  (144 tests).

Total: 348 tests.

## Statistic, noise and decision rule

For each test and window, d_b = observed_b - predicted_b over the 100 blocks.
The window z-score is the t-statistic of the mean of d_b (block-to-block
spread estimates the noise, so no Poisson assumption is made; prime counts are
known to fluctuate less than Poisson). The discovery statistic is the Stouffer
combination over the 8 discovery windows, Z_D = sum z_k / sqrt(8), two-sided.

1. Benjamini-Hochberg at q = 0.01 over all 348 discovery p-values.
2. A discovery survives only if the held-out Stouffer Z_R has the same sign
   with one-sided p < 0.01.
3. Tier 2 survivors are expected, because the model is truncated after the
   first cumulant and the next terms are of order 1/L^2. For each survivor the
   relative residual r = (obs - pred) / pred in all 16 windows is fitted as
   r = alpha / L + beta / L^2. The deviation is attributed to known higher-order
   terms if alpha is within 3 standard errors of 0. A significant alpha (a
   first-order term the model lacks) is flagged as a candidate.
4. Every Tier 1 survivor, and every Tier 2 candidate from step 3, is checked
   against the literature before any claim is made.

Reporting: every test is reported, including all null results. If nothing
survives, that is the result.

## Out of scope for this round

Zeta-zero statistics against GUE: the Odlyzko tables cannot be downloaded from
the cloud session and computing enough high zeros does not fit the time
available. Known finite-height corrections (Bogomolny et al. 2006) were
already reproduced in study 7D.

## Amendment 1 (before any discovery or held-out window was inspected)

A sanity run on [10^9, 10^9 + 2 * 10^8), which is outside both window sets,
showed that the counting code is exact (identical to a brute-force count) and
that the unnormalised first-cumulant model does not sum to the prime count:
sum_g S(0,g)/L^2 exp(-A(g)/L) exceeds 1/L by a factor of about 1 + log(L)/L,
which is the same order as the Lemke Oliver-Soundararajan effect itself. The
Tier 2 predictions are therefore defined as conditional (shape) predictions,
with the observed block totals as normalisers:

* T2-gaps: pred_b(g) = n_b * P(g), with P(g) the model normalised over all
  g <= 1600, n_b the number of consecutive pairs starting in block b.
* T2-residues: pred_b(a, b) = n_b(a) * P(b | a), with the conditioned model
  normalised over g for each starting residue a.
* T2-lag1: pred_b(g1, g2) = n_b(g1) * n_b(g2) / n_b * R(g1, g2), where
  R = [S(0,g1,g1+g2) exp(-A3/L) / L^3] * (1/L) / ([S(0,g1) exp(-A(g1)/L) / L^2]
  [S(0,g2) exp(-A(g2)/L) / L^2]) is the model's correlation ratio (normalising
  constants cancel to first order).

Tier 1 is unchanged. The decision rule is unchanged.
