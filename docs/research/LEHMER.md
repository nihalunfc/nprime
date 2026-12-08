# Lehmer's totient problem (study L1)

Question (Lehmer 1932): is there a composite n with phi(n) | n - 1? Open. Nothing here solves it.
Command: `nprime lehmer --out DIR` (`--quick` in CI). Numbers: `docs/results/lehmer.json`.
Paper: `docs/paper/lehmer` (numbers via `python -m nprime.lehmer.paper`).

## Results

| Conclusion | Method A | Method B |
|---|---|---|
| index k >= 3 needs omega(n) >= 5,370, n > 10^22,723 (was 200, Pinch 2006) | cyclic-set bound, float with directed rounding, Q = primes 5..101, 783,360 cyclic subsets | exact rational arithmetic gives the same value (1,991) at Q = 5..53 |
| 3 does not divide n, k >= 4: omega >= 951,980, n > 10^6,378,106 (was 1,000) | same, complete (optimum T = empty set) | - |
| 3 divides n: omega >= 4,763,097,946, n > 10^50,433,243,899 (was 4e7, Burcsi et al. 2011) | same, scan to y = 3.98e11, still rising | same code passes 4e7 at y ~ 2.8e9, the 2011 range; greedy code reproduces Pinch's 153,903-term sequence exactly |
| no Lehmer number among Carmichael numbers <= 1e12 | own Korselt sieve, 8,241 numbers | equal to Pinch's counts at every power of 10 |
| size, not divisibility, is the obstruction | M' (divisibility + size) fits all 13 events D \| c | M (divisibility only) predicts 2.46 Lehmer numbers and 4.9 cases D \| 2, observed 0 and 0 |

Corollary: a Lehmer number with fewer than 5,370 prime factors has n = 2 phi(n) + 1, 3 does not divide n, and v2(n-1) = 1 + sum v2(p-1).

Near misses to 1e12: smallest defect D = 3 at 1729 (index 4/3). Largest n/phi(n) = 1.9375 at 62745 = 3*5*47*89 (D = 16, a power of 2); the ten largest are all multiples of 3 (target 4, Lemma mod 3). Prime to 3: max 1.7907. The 2-part of D exceeds 1 for 96.8%.

Ceiling: the greedy cyclic sequence from 5 passes index 3 after 100,470 primes, so cyclicity + size alone cannot prove more than that for k >= 3.

## Pre-registered checks (LEHMER_PREREG.md, committed before the 1e12 run finished)

- L1 D >= 3 everywhere: pass (min 3 at 1729).
- L2 max E < 2: pass (1.9375).
- L3 M' within 3 sd for c in {8,...,5040}: pass (largest |z| = 2.49 at c = 96); M too for c >= 24: pass.
- L4 M overpredicts c in {1,2,3,4,6}, M' does not: pass.
- L5 sum 1/M keeps growing: pass (2.04 at 1e10, 2.46 at 1e12).
- L6 2-part of D > 1 for >= 90%: pass (96.8%).

## Prior work credited

Lehmer 1932; Cohen-Hagis 1980 (omega >= 14, n > 1e20); Hagis 1988 (3 | n: 298,848); Renze 2004 and Pinch 2006 (omega >= 15, n > 1e30; index 3: 200, index 4: 1000; greedy 153,903);
Burcsi-Czirbusz-Farkas 2011 (3 | n: 4e7); Pomerance 1977, Burek-Zmija 2019 (upper bounds); Luca-Pomerance 2011 (counting).
Unrefereed 2026: Bhattacharjee (16 factors, Zenodo), irreg/lehmer-bound (Lean, n > 1e34). Not used.

## Next

Branch-and-bound over T to push the k >= 3 bound toward the greedy ceiling 100,470; an index-2 search using the closing identity (Lemma 4) with the exact 2-adic filter; Carmichael data past 1e12 to measure how often n/phi(n) > 2.
