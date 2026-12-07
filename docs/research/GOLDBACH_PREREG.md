# Study GB1: structure in Goldbach partition counts. Pre-registration

Registered 2026-12-07 20:46 UTC (commit time is the proof), before any of the tests below were run on
the data. Only G(2n) for 2n <= 1e7 had been computed (to validate the code:
G(100) = 6, G(1000) = 28, G(10^6) = 5402 match the literature).

Nothing here is a proof of Goldbach's conjecture, and none of it claims one.

## Data

* G(2n) = #{p <= q primes : p + q = 2n}, exact, for every 2n <= 4e8
  (FFT convolution of the odd-prime indicator, rounded, cross-checked by
  direct counting on 3,038 values).
* Windows of consecutive 2n at 1e10 (and higher if time allows), same method in
  blocks.
* A matched random model ("sieved Cramer"): odd n coprime to 3*5*7*11*13 kept
  with probability (c_z / ln n), everything else removed. Its exact expected
  count E_rand(2n) also comes from an FFT.

Prediction used throughout: HL(2n) = C2 * S(2n) * I(2n), with
C2 = 0.6601618..., S(2n) = prod_{p | n, p > 2} (p-1)/(p-2),
I(2n) = int_2^{2n-2} dt / (ln t ln(2n-t)) (integral form, Hardy-Littlewood 1923).
Residual E(2n) = G(2n) - HL(2n).

## Tests (fixed in advance)

T1. Mean ratio. Decade means of G/HL for 2n in [10^k, 10^(k+1)), k = 4..8.
    PASS if every decade mean above 1e6 is within 0.5% of 1 and |mean - 1|
    shrinks with k. (Expected: replication of known behaviour.)

T2. Size of the fluctuations (Fano factor). F(x) = mean(E^2) / mean(HL) over
    windows of 2n. The sieved-Cramer random model gives F close to 1
    (independent pairs). Hypothesis H-GB2: real primes are *sub-Poissonian*,
    F < 1, by analogy with Montgomery-Soundararajan for primes in short
    intervals. PASS if F < 0.95 in every window above 1e6 and the random model
    gives F within 0.05 of 1 at the same heights. Also report how F moves with x.

T3. Neighbour correlation law. rho(h) = corr(E(2n)/sqrt HL, E(2n+2h)/sqrt HL)
    for h = 1..60. Hypothesis H-GB3 (derived here from the Hardy-Littlewood
    k-tuple heuristic: G(2n) and G(2n+2h) share terms through prime pairs
    q, q+2h): rho(h) = kappa * (T(2h) - 1), where T(2h) = 2 C2 prod_{p | h, p>2}
    (p-1)/(p-2) is the pair singular series (mean value 1).
    PASS if Pearson r(rho, T-1) >= 0.9 over h = 1..60 and kappa > 0.
    Sharper version: for h divisible by a prime ell > 13 (h = 17, 19, 23, ...),
    the random model (which only knows ell <= 13) predicts no extra
    correlation, H-GB3 predicts the full factor. PASS if the real data follow
    T(2h) for those h and the random model does not.

T4. Minimal prime. p_min(2n) = smallest prime p with 2n - p prime.
    (a) Records for 2n <= 4e8 must match the published list (OEIS A025018 /
    A025019); (b) compare the distribution of p_min with a local independence
    model, P(p_min > x) = prod over odd primes p <= x of (1 - P(2n-p prime)),
    P = [gcd(2n-p, 30030) = 1] * prod_{l<=13} l/(l-1) / ln(2n-p).
    Report the mean and the tail at 2n ~ 1e8. Expected: a fit to within a few
    percent; no claim if it fits.

T5. Partition entropy. For each 2n, the positions u = p / 2n of the smaller
    prime in its partitions, 100 bins on (0, 1/2]. Shannon entropy H(2n) vs
    the entropy of the HL density proportional to 1/(ln(2nu) ln(2n(1-u))).
    Report the deficit Delta H and its decay with 2n. Hypothesis: Delta H
    decays like (number of bins) / (2 G ln 2) (pure counting noise); a
    persistent excess deficit would be structure.

Any law that survives is labelled "empirical, from the HL heuristic" unless the
literature search finds it, in which case it is credited and labelled
replication.
