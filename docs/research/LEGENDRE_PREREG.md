# Pre-registration: Legendre's and Andrica's conjectures by three routes (study L1)

Registered 2026-12-07, before the data below was computed. The commit
that adds this file is the time stamp. Nothing here changes after the first full
count; later additions go in `LEGENDRE.md`, marked post hoc.

Clerical note: the first commit of this file said "UTC 23:30"; the true time is the commit time, 23:10:47 UTC.

Disclosed pilot (before this file): one timing run of 200,000 values
n in [10^9, 10^9 + 2*10^5) gave mean first-prime offset 38.77. No other data was seen.

## Questions

* L (Legendre): for every n >= 1 there is a prime in (n^2, (n+1)^2).
* O (Oppermann, stronger): primes in (n^2 - n, n^2) and (n^2, n^2 + n), n >= 2.
* A (Andrica): sqrt(p_{k+1}) - sqrt(p_k) < 1 for every k. A implies L.

No proof is claimed or expected. The study asks how far each conjecture is from
failing, measured three independent ways, and whether the three agree.

## Literature (checked before registration)

* Sorenson and Webster (ANTS XVI 2024, arXiv:2401.13753) verified Oppermann, hence
  Legendre, for n <= 3.33e13 (later reported to 7.05e13). Our computations do NOT
  extend this; they replicate a lower range by a different route and measure
  statistics that verification does not record.
* Oliveira e Silva, Herzog, Pardi (Math. Comp. 2014): all prime gaps below 4e18,
  maximal 1476. This gives L for n <= 2e9 and A for p <= 4e18.
* Unconditional: Baker-Harman-Pintz (2001) theta = 0.525; Ingham (1937) cubes,
  explicit by Dudek (2016) and Cully-Hugill (2023); Chen (1975) P2 between squares.
* Conditional: Carneiro-Milinovich-Soundararajan (2019) under RH, a prime in
  (x - (22/25) sqrt(x) log x, x] for x >= 4. Bazzanella (2000): all but
  O(N^{1/4+eps}) of the intervals contain primes (hypothesis to be stated as in source).

## Data (exact, regenerated, never committed)

* D1: delta+(n) = (next prime after n^2) - n^2 and delta-(n) = n^2 - (previous prime),
  every 2 <= n <= N1 = 10^8 (values < 10^16 < 2^64, BPSW via gmpy2; BPSW has no
  pseudoprime below 2^64, so every primality decision is rigorous).
* D2: the same for 10^6 consecutive n starting at n = 10^k, k = 9, ..., 16
  (above 2^32 BPSW is probable-prime only; such blocks are used for statistics,
  never for verification claims).
* D3: for each k = 1..100, the exact number of n <= N3 = 10^8 with n^2 + k prime,
  by a polynomial sieve (roots of x^2 = -k mod p for every p <= N3).
* D4: exact counts c(n) = pi((n+1)^2) - pi(n^2) for n <= 10^5.

If run time forces it, N1 and N3 drop to 5 * 10^7 for both alike; this is recorded.

## Pre-registered tests and predictions

T1 (two-route verification). Route A: reduction lemma from the maximal gap table
(a failure at n needs a prime gap >= 2n + 2 containing (n^2, (n+1)^2]).
Route B: direct D1. Prediction: zero failures of L, O and A in both routes and
exact agreement on the overlap n <= 10^8.

T2 (offset densities, Bateman-Horn for x^2 + k). Prediction: observed count for
each k = 1..100 equals C(k) * sum_{n<=N3} 1/log(n^2+k) with
C(k) = prod_{p odd, p not dividing k} (1 - (-k|p)/(p-1)) (Euler product to 10^7).
Pass: rms relative deviation over k < 0.3% and no single |z| > 4 (Poisson z).
Fail for the alternative "Cramér" (C(k) = 1 for all k): rms deviation > 10%.

T3 (first-prime offset after a square). Three models, simulated before D1/D2 are
read, at the same n:
* M0 Cramér: every integer prime with probability 1/log x;
* M1 Granville start: a random integer start, sieved exactly by p <= 100, survivors
  prime with probability prod_{p<=100}(1-1/p)^{-1}/log x;
* M2 square-aware: the same sieve applied to the true values n^2 + j.
Prediction: M2 fits the histogram of delta+(n)/log(n^2) in each D2 block with
chi^2/dof < 3 (20 equal-probability bins), and beats M1 and M0 by Delta chi^2 > 50.
Prediction on residues: delta+(n) is never = -n^2 (mod p) for odd p not dividing n
(exact), and the observed share of delta+ mod 3 = 1 exceeds the M1 share.

T4 (worst case). Prediction from M2: the largest normalised offset
max delta+(n)/log^2(n^2) over n <= N1 lies in the M2 95% band (simulated with the
same number of n). Margin to Legendre: max delta+(n)/(2n+1) over n in each block.

T5 (Method 3, theorems made explicit). For each theorem, the largest offset it
guarantees at n = 10^4, 10^9, 7.05e13, compared with 2n + 1 and the observed worst case.
No pass/fail; the table is the result.

T6 (tie-in). Erdős #458 (study E, nprime/erdos): its 10^24 range needed "no prime
gap holds two prime squares below 10^24", which follows from L for n <= 10^12.
Check whether the published verification of L/O covers it, making that range unconditional.

## Analysis rules

Everything is reported, including failed predictions. Post hoc tests are labelled.
