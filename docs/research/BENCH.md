# N Prime Bench (NPB-1)

**Nihal Sulaiman, Principal Investigator.** Version 1, 7 December 2026. Code: [`nprime/bench.py`](../../nprime/bench.py). Results: [`docs/results/P5_bench.json`](../results/P5_bench.json). Figures: [`docs/figures/bench/`](../figures/bench/).

```bash
nprime bench --out bench/                       # every baseline, seeds 0-2 (about 4 minutes on 4 cores)
nprime bench --check "li(x) - sqrt(x)/log(x)"   # is this a legal formula-track submission?
nprime bench-kaggle --out kaggle/ --seed S      # Kaggle-style package for tasks C and N
```

## Why a benchmark

Phase 5 asks for equations that beat the classics. Machine learning can fit almost any curve on the data it sees, so the only test that counts is data it has **not** seen, far beyond its training range. NPB-1 fixes the tasks, the ranges, the metrics and the rules before anyone searches. Then "better" is a number, not a claim.

## Tasks

| Task | Submit | Train on | Test on (held out) | Score |
|---|---|---|---|---|
| **G** generator | f(n), an integer formula | n < 10⁵ | 3 random blocks of 200,000 consecutive n in [10⁶, 10⁸] | share of outputs that are prime (higher is better) |
| **C** counting | F(x) ≈ π(x) | x ≤ 10⁸ | 24 x, log-uniform in [10⁹, 10¹²] | mean \|F − π(x)\| ÷ (√x / ln x) (lower is better) |
| **N** n-th prime | P(n) ≈ p_n | n ≤ 5·10⁶ | 24 n, log-uniform in [10⁸, 3·10¹⁰] | median \|π(⌊P(n)⌋) − n\|: how many primes away (lower is better) |
| **K** constant | a prime-representing constant + decoder | — | first 10⁶ primes | decimal digits per prime; must decode exactly (lower is better) |

The unit √x / ln x in task C is the size of error the Riemann hypothesis allows (up to a constant), so a score of 1 means "as rough as RH permits" and 0.03 means 33 times better than that.

## Leakage guards

1. **Extrapolation.** Every test range starts 10× (C) to 1,000× (N, G) beyond the training range.
2. **Fresh draws.** Test points are drawn from a seed at scoring time. Seeds 0–2 are published for reproducibility; a competition uses a secret seed.
3. **Formula track.** A submission is one expression in a whitelisted grammar: + − × ÷ ^, log, sqrt, exp, floor, li, R, EXPL(x, K) (the explicit formula, K ≤ 1,000 zeta zeros), INV_LI, INV_R, INV_EXPL. At most 40 operations and 8 numeric constants of at most 15 significant digits: about 400 bits, far too few to store test answers. No prime tables, sieves, primality tests or exact π(x) algorithms. `nprime bench --check` enforces this.
4. **Open track.** Any model, trained only on the training range, with the input number (n or x) as the only feature. Parameter count is reported.
5. **Cost cap.** One second per test point.
6. **Independent referee.** Test answers come from exact methods that are not formulas: Lucy–Hedgehog π(x) (O(x^¾)) and the segmented sieve, cross-checked against published π(10ᵏ).

## Results (mean of seeds 0, 1, 2)

**Task C, counting** (lower is better; RH units):

| Entry | Kind | Score |
|---|---|---:|
| **N2, 1,000 zeros** | N Prime | **0.031** |
| N2, 100 zeros | N Prime | 0.065 |
| ML hybrid: R(x) + gradient boosting on its residual | ML, ≈12,400 leaf values | 0.175 |
| R(x) (Riemann) | classic | 0.177 |
| li(x) (Gauss) | classic | 1.17 |
| Sparse symbolic regression (Lasso on 12 terms) | ML, formula | 55.6 |
| Legendre 1808 | classic | 424 |
| Gradient boosting on ln x | ML | 5,079 |
| x / ln x | classic | 10,932 |
| Neural net 2×64 on ln x | ML, 4,353 parameters | 126,564 |

**Task N, n-th prime** (median primes away):

| Entry | Kind | Score |
|---|---|---:|
| **N3, 1,000 zeros** | N Prime | **182** |
| N3, 100 zeros | N Prime | 432 |
| ML hybrid: R⁻¹(n) + boosted residual | ML | 999 |
| R⁻¹(n) | classic | 1,290 |
| li⁻¹(n) | classic | 8,036 |
| Cipolla, 3 terms | classic | 164,302 |
| Symbolic regression | ML, formula | 6.8 million |
| Gradient boosting | ML | 25 million |
| n ln n | classic | 145 million |
| Neural net 2×64 | ML | 633 million |

**Task G, generators** (share prime on the test blocks; higher is better):

| Entry | Bateman–Horn C | Train purity (n < 1,000) | **Test purity** |
|---|---:|---:|---:|
| **N5: n² + n + 231,112,550,010,887** (theory-guided search) | **4.94** | 0.290 | **0.280** |
| N1: n² + n + 247,757 | 4.12 | 0.656 | 0.236 |
| Fung–Ruby 47n² − 1701n + 10181 | | 0.504 | 0.195 |
| Euler n² + n + 41 | 3.32 | 0.581 | 0.190 |
| Legendre 2n² + 29 | | 0.496 | 0.166 |
| Search on training counts only (no theory) | 2.86 | 0.474 | 0.164 |

**Task K, constants** (digits per prime, first 10⁶ primes): Fridman et al. 2019: 6.72; N4u: 2.78; N4c: 2.38; information floor (gap entropy): 1.27.

## What the benchmark shows

1. **Pure machine learning cannot extrapolate the primes.** Trained on x ≤ 10⁸, gradient boosting and the neural net predict a flat or wild continuation and miss by thousands to hundreds of thousands of RH units. Sparse symbolic regression finds a plausible formula (0.99978 li(x) + small terms) that fits the training range well and still misses by a factor of 300 more than R(x) at 10¹². The primes' structure beyond the training range lives in the zeta zeros, which no smooth fit on ln x can see.
2. **ML on top of theory helps a little.** Learning only what R leaves over changes almost nothing for counting (0.177 → 0.175), but trims the n-th prime error by about a quarter (1,290 → 999). The zeta zeros (N2, N3) are still about 5 to 6 times better.
3. **Training scores mislead.** In task G the formula with the best training purity (N1, 0.656) is not the best on the test range, and the winner (N5) looks worst on training (0.290), because its values are large at small n. Only the held-out range tells them apart.
4. **The benchmark's first find, N5.** The theory-guided search beats N1 by 19% and Euler by 47% on the held-out blocks, and gives 2,977,116 primes for n < 10⁷ (N1: 2,742,499). How: for every prime p ≤ 41, choose A so that 1 − 4A is a quadratic non-residue mod p, so no prime up to 41 ever divides n² + n + A; combine the choices with the Chinese remainder theorem (A < 2·3·5·…·41 ≈ 3.04·10¹⁴, 15 digits); sample 20 million such A and keep the best Bateman–Horn tail over primes 43–3,000. No primality test is used in the search. **Status:** the method is the one Jacobson and Williams (2003) used with discriminants of up to 70 digits; this specific 15-digit A was not found in a web search. Its first value (n = 0) is composite, like N1's.

## Kaggle

`nprime bench-kaggle` writes tasks C and N as a Kaggle-style competition: `train_count.csv`, `train_nth.csv`, `test_*.csv` (200 rows each), hidden `solution_*.csv` (one third Public, two thirds Private), `sample_submission_*.csv`, `metric.py` (Kaggle custom-metric signature) and `starter.ipynb`. On Kaggle the n-th prime metric uses |P − p_n| / ln p_n (about how many primes away), because Kaggle's scorer cannot run an exact π(x); the nprime harness uses the exact rank. Rules for Kaggle are in the package README; winners' notebooks are re-run on fresh draws.

## References

- P. T. Bateman, R. A. Horn, *Math. Comp.* 16 (1962) 363–367.
- M. J. Jacobson Jr., H. C. Williams, "New quadratic polynomials with high densities of prime values", *Math. Comp.* 72 (2003), no. 241.
- S. L. Brunton, J. L. Proctor, J. N. Kutz, "Discovering governing equations from data by sparse identification of nonlinear dynamical systems", *PNAS* 113 (2016) 3932–3937 (the sparse-regression method used as the symbolic-regression baseline).
- Lucy_Hedgehog's π(x) recursion (Project Euler forum, 2013); M. Deléglise, J. Rivat, *Math. Comp.* 65 (1996) 235–245.
