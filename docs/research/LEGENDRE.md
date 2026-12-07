# Study L1: Legendre, Oppermann and Andrica by three routes

Pre-registration: `LEGENDRE_PREREG.md` (commit adae3a7, before any data). Code: `nprime/legendre.py`,
`nprime/legendre_paper.py`; `nprime legendre --out DIR` then `nprime legendre-paper --data DIR`.
Results: `docs/results/L1_legendre.json`; paper `docs/paper/legendre/`.

No conjecture is proved. The study measures the margin by which Legendre's conjecture holds.

## Results against the pre-registered tests

| Test | Prediction | Result |
|---|---|---|
| T1 two-route verification | 0 failures of L, O, A | passed: 0 failures for n <= 10^8 (direct, BPSW exact below 2^64) and n <= 2e9 (gap table); not new as verification (Sorenson–Webster: 3.33e13, reported 7.05e13) |
| T2 densities of primes n^2+k, k <= 100, n <= 10^8 | Bateman–Horn C(k) within 0.3% rms, abs z < 4 | passed: rms 0.041%, max abs z 1.67; Cramér (C = 1) off by 50% |
| T3 first-prime offset distribution, 8 blocks 10^9..10^16 | M2 chi2/dof < 3, beats M1, M0 by > 50 | passed 8/8: M2 chi2/dof 1.25–2.75; M1 27–133, M0 34–117. Share of offsets = 1 mod 3: data 0.499, M2 0.50, M1 0.34 |
| T4 worst case in M2 95% band | inside | 11 of 14 inside; misses: n < 10^3, and blocks 1e10, 1e16 just below the band. M2 slightly overestimates extremes |
| T5 theorems | table | RH (CMS 2019) short by (22/25) log n; BHP by n^0.05; Dusart 2018 by n/log^3 |
| T6 Erdős #458 | check | Legendre verified to 3.33e13 gives "no gap holds two prime squares" below 1.1e27, so the #458 range 10^24 is unconditional |

## Exact facts proved (Section 3 of the paper)

* Gap reduction for L, O, A (explicit constants).
* For n >= 3, n^2 minus the previous prime is never a perfect square.
* delta+(n) avoids -n^2 mod p for every odd p not dividing n; hence about half of all first offsets are 1 mod 3.
* Under RH (CMS), delta+(n) <= (44/25 + o(1)) n log n, which can never give L.
* Failures of L up to M: O(M^{1/2+eps}) unconditionally (Bazzanella 2000), 0 up to 3.33e13.

## Post hoc

* M2's mean offset is about 0.01 log n^2 too large in every block: a first-order model residual.
* Poisson z-scores of the n^2+k counts have rms 0.64: the counts are sub-Poissonian.
