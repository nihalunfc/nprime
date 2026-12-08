# Study L1: Legendre, Oppermann and Andrica by three routes

Pre-registration: `LEGENDRE_PREREG.md` (commit adae3a7, before any data). Code: `nprime/legendre.py`,
`nprime/legendre_paper.py`; `nprime legendre --out DIR` then `nprime legendre-paper --data DIR`.
Results: `docs/results/L1_legendre.json`; paper `docs/paper/legendre/`.

No conjecture is proved. The study measures the margin by which Legendre's conjecture holds.

## Results against the pre-registered tests

| Test | Prediction | Result |
|---|---|---|
| T1 two-route verification | 0 failures of L, O, A | passed: 0 failures for n <= 10^8 (direct, BPSW exact below 2^64) and n <= 2e9 (gap table); not new as verification (Sorenson–Webster, Res. Number Theory 11 (2025): 7.05e13; arXiv v1: 3.33e13) |
| T2 densities of primes n^2+k, k <= 100, n <= 10^8 | Bateman–Horn C(k) within 0.3% rms, abs z < 4 | passed: rms 0.041%, max abs z 1.67; Cramér (C = 1) off by 50% |
| T3 first-prime offset distribution, 8 blocks 10^9..10^16 | M2 chi2/dof < 3, beats M1, M0 by > 50 | passed 8/8: M2 chi2/dof 1.25–2.75 (18 dof in blocks 1e9 and 1e16, 19 elsewhere); M1 27–133, M0 34–117. Share of offsets = 1 mod 3: data 0.499, M2 0.50, M1 0.34 |
| T4 worst case in M2 95% band | inside | pre-registered single band (all 10^2 <= n <= 10^8): passed, max w 0.580 in [0.48, 0.69]. By decade/block (v1.2, per-n log n^2): 12 of 14 inside; misses: [1e2,1e3) below, [1e6,1e7) just above (0.580 vs 0.573). v1.1 reported 11 of 14 and an overestimate of the extremes; that came from a mid-decade log and a w grid starting at 0.2 in `m2_tail_max`, fixed 8 Dec 2026 |
| T5 theorems | table | RH (CMS 2019) short by (22/25) log n; BHP by n^0.05; Dusart 2018 by n/log^3 |
| T6 Erdős #458 | check | Legendre verified to 7.05e13 gives "no gap holds two prime squares" below 5e27, so the #458 range 10^24 no longer assumes Legendre (it still uses BPSW above 2^64 to locate gaps) |

## Exact facts proved (Section 3 of the paper)

* Gap reduction for L, O, A (explicit constants).
* For n >= 3, n^2 minus the previous prime is never a perfect square.
* delta+(n) avoids -n^2 mod p for every prime p < n^2; for p = 3 the allowed classes are {0,1} (3 !| n) or {1,2} (3 | n), so with an even split inside the allowed classes about half of all first offsets are 1 mod 3.
* Under RH (CMS 2019, Thm 5: a prime in [x, x + (22/25) sqrt(x) log x], x >= 4), delta+(n) <= 1 + (22/25) sqrt(n^2+1) log(n^2+1) = (44/25 + o(1)) n log n, which can never give L.
* Failures of L up to M: O(M^{1/2+eps}) unconditionally (Bazzanella 2000), 0 up to 7.05e13.

## Post hoc

* M2's mean offset is about 0.01 log n^2 too large in every block: a first-order model residual.
* Poisson z-scores of the n^2+k counts have rms 0.64: the counts are sub-Poissonian.

## Review of 8 December 2026 (paper v1.2)

Independent two-pass review: `docs/reviews/2026-12-08-final-six.md` (section in `docs/reviews/final-six/legendre.md`), checks in `docs/reviews/final-six-checks/legendre/`. Changes: M2 worst-case bands recomputed with each n's own log n^2 (T4 above); CMS bound stated in its published form; Sorenson–Webster cited for 7.05e13 directly; residue lemma stated for all primes p < n^2.
