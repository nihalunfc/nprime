# Phase 7 follow-up: the six open Ramanujan problems, pushed

`nprime ramanujan-open --out DIR` (module `nprime/ramanujan_open.py`, ~25 min on 4 cores; `--quick`, `--parts`).
Results: `docs/results/R7_ramanujan_open.json`. Paper draft: `docs/paper/ramanujan-open/`.

None of the six is solved, and no published record is beaten. What the run adds:

- **Exact tau(n) to 8,000,000** via eta^3 (Jacobi) squared sparsely, then two NTT squarings mod five primes and CRT (Deligne bound < M/2). All congruences mod 691, 7, 25, 27, 2^11 hold at 539,777 primes.
- **R08 Lehmer**: tau(p) != 0 for p <= 8e6 (record 8.16e23). Sato–Tate random model: expected zeros beyond the record ~ 3e-111.
- **R10 non-ordinary**: recovers 2, 3, 5, 7, 2411. tau(p) mod p uniform (KS p = 0.86). Model expects 2.44 in (7, 1e10] vs 2 known; next one expected near 10^27.
- **Chebotarev**: share of p with l | tau(p) = l/(l^2-1) for l = 11..31 (|z| <= 1.2); l = 23 gives 1/2.
- **Atkin–Serre**: the exponent 9/2 is the Borel–Cantelli boundary of the Sato–Tate model ((2c/pi) sum 1/p primes with |tau(p)| < c p^(9/2)); counts match for c = 0.5..50. Smallest |tau(p)|/p^4.5 = 0.764 at p = 43.
- **R32 L(Delta, s)**: 59 sign changes of Lambda(6+it) for t <= 100; theta(100)/pi = 58.96, S(100) ~ 0.04.
- **R18 Robin**: holds on all colossally abundant numbers to 10^(7.74e7). Ramanujan's suppressed RH constant 1.3932 for (e^g loglog n - sigma(n)/n) sqrt(log n): data falls from 1.58 (300 digits) to 1.40 (7.7e7 digits), dipping to 1.369. Flagged for experts (lower-order terms), not a contradiction.
- **R21 Brocard**: no solution 7 < n <= 1e9 (28-prime residue sieve; survivor 263625955 killed by q = 263630971).
- **R04 parity**: p(n) odd share 0.500131 to 2e7; all progressions mod <= 32 within 0.498–0.502; runs geometric (chi2 17.2 / 11 dof).
