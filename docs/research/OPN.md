# Odd perfect numbers: near misses, spoofs and the abundancy index near 2

Code: `nprime/opn.py` (sieves), `nprime/opn_figs.py` (analysis, figures o01–o08).
Run: `nprime opn --out DIR` (odd squares to 2.25e18 in about a minute, every odd n to 1e11 in about 35 minutes on 4 cores; `--quick` in about 10 s).
Tests were pre-registered in [OPN_PREREG.md](OPN_PREREG.md) before any run.
Page: https://nihalsulaiman.com/n-prime/odd-perfect/ · Paper: [docs/paper/odd-perfect](../paper/odd-perfect/).

Nothing here proves or disproves that an odd perfect number exists.

## Methods
- **Odd pass.** Segmented divisor-sum sieve over odd n (Numba, 2^21 odd numbers per chunk, 16 chunks in parallel). Per n: abundancy histogram (width 1e-4 on [1, 4], width 1e-7 on [1.99, 2.01], by decade), odd abundant count, every n with |σ(n) − 2n| ≤ 2000, Tóth's set S (d = 2n − σ(n) > 0 divides σ(n)), negative pseudo-primes (σ(n) − 2n > 0 divides σ(n)), and pseudo-primes used α = 2..8 times (x^α | σ(n), candidates ⌊σ/d⌋ and ⌊σ/d⌋ + 1, exact int64 check).
- **Square pass.** Sieve over odd s ≤ 1.5e9; σ(s²) = ∏ (p^(2e+1) − 1)/(p − 1) in int64 (max < 8e18); record Descartes-type and Voight-type hits, the closest square per decade.
- Every reported spoof is rechecked in exact (Python) integer arithmetic.

## Results (labels: proven / exact / observation)
- **Parity lemma (proven).** σ(m)(x + 1) = 2mx with m, x odd forces m square, d(m) | m, x ≡ 1 (mod 4); non-square m only give even x.
- **OP3 (exact).** Odd squares ≤ 2.25e18: only Descartes (3003², x = 22021) and Voight (13167², x = −127). Tóth's bound for a second Descartes-type spoof rises from 1e12 to 2.25e18.
- **OP1 (exact).** S reproduced (7, 48, 227 at 1e3, 1e6, 1e9); 319 at 1e10, 459 at 1e11. Growth looks like a small power X^0.16–0.20, not a logarithm (observation). The "ends in 5" skew follows from σ(n)/n ≈ 2.
- **OP7 (exact).** α = 2..8, odd m ≤ 1e11: 19 solutions, all have even x; Euclid's 28, 496, 8128 reappear as 7·2², 31·2⁴, 127·2⁶.
- **OP4 (half right).** The local density of σ(n)/n at 2 is scale dependent: 0.038 per unit at window 1e-2, 0.0133 at windows ≤ 1e-5 (settled at 1e10–1e11). With the coarse value the smooth heuristic over-predicts per-decade near misses (88 vs 29 and 42); with the fine value it predicts 31 and fits. It passes the pre-registered cumulative rule (ratio 1.90 → 1.27). Expected failure did not happen.
- **OP5 (exact).** About 0.410% of odd numbers are abundant.
- **OP6.** A088012 reproduced; the side expectation "all divisible by 105" failed (159030135, 2586415095); all are divisible by 15.
- **Mechanism (identity + exact).** σ(mp) − 2mp = σ(m) − p·d(m): near misses are Descartes spoofs with a real prime nearby. Closest odd square to perfect below 2.25e18: (3·7·11·13·22027)².

Exact numbers: `results.json` of the run (also on the site at /n-prime/odd-perfect/results.json).
