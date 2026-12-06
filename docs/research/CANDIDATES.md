# Phase 5: candidate equations N1–N4

**Nihal Sulaiman, Principal Investigator.** First draft, 6 December 2026. Code: [`nprime/candidates.py`](../../nprime/candidates.py). Run `nprime candidates --out candidates/` (about 6 minutes on 4 cores; `--quick` about 1 minute). All numbers: [`docs/results/P5_candidates.json`](../results/P5_candidates.json). Figures: [`docs/figures/candidates/`](../figures/candidates/).

These are **candidates**, not results to adopt. Each one starts from a fault that the phase 2 atlas measured in a classic formula, changes one thing to attack that fault, and is scored on the same harness. Every claim below is labelled:

- **Proven**: follows from a published theorem.
- **Exact**: an exact computation over the stated range.
- **Empirical**: measured on a sample; could change elsewhere.
- **Known**: the idea already appears in the literature; N Prime only measures it.

## Summary

| | Equation | Targets the fault of | Beats | Loses on | Status |
|---|---|---|---|---|---|
| **N1** | f(n) = n² + n + A, A chosen by maximising the Bateman–Horn constant C(A) | Euler's polynomial (composites) | Euler: **+24.2% primes** for n < 10⁷; purity 0.26 vs 0.21 at n ≈ 10⁷ | first failure at n = 0 (Euler: 40) | Exact counts; polynomial is **known** (A = 247,757) |
| **N1s** | N1 evaluated only at n where no prime ≤ B divides f(n) | same | purity 0.41 (B = 1,000), never drops a prime | still falls like 1/ln n | Exact |
| **N2** | π_N(x) = Σ_m μ(m)/m [li(x^{1/m}) − Σ_{k≤K} w_k 2Re li(x^{ρ_k/m}) − ln 2 + ∫ dt/(t(t²−1)ln t)] | R(x) and li(x) (smooth, miss the steps) | R(x) at 10¹²: error **+34** vs −1,476 (K = 1,000) | needs more zeros as x grows; damping w_k did **not** help | Formula **known** (Riemann 1859); damping test is ours, empirical |
| **N3** | p̂_n = prime nearest to π_N⁻¹(n) | Willans (exact, 2ⁿ terms) | Cipolla: exact **41%** vs 0.3% of the time (n ≤ 6.6×10⁵) | 289 primes off at n = 10⁹ | Empirical; approach **known** |
| **N4u** | p_{n+1} = p_n + 2⌊M_n x_n⌋, x_{n+1} = M_n x_n − ⌊M_n x_n⌋, M_n from Dusart's gap bound | Mills (misses almost all primes; 3ⁿ digits) | Fridman 2019: **2.4×** fewer digits for 10⁶ primes | still circular: c is built from the primes | **Proven** valid for every n |
| **N4c** | same with M_n = ⌈ln² p_n⌉ | same | Fridman: **2.8×** fewer digits | valid only while every gap < 2⌈ln² p⌉ | Proven below 2⁶⁴ (known gap records); conjectural above |

H7 (proposal): "search-designed formulas beat a named classic on at least one metric within a stated range". N1 beats Euler on coverage, N2 beats R(x), N3 beats Cipolla and Willans, N4 beats Mills and Fridman on digits. H7 is met, **but N1–N3 rediscover known mathematics**, so the honest reading is that the harness can find and rank good formulas, not that new mathematics has been found. N4 is the one construction we did not find in the literature (see N4, prior art).

## N1. Bateman–Horn-optimised quadratic

**Fault it targets.** Euler's n² + n + 41 is prime for n = 0..39, then purity decays to 0.21 by n = 10⁷. The Bateman–Horn conjecture says the density of primes among f(n) is C(f)/ln f(n), where C(f) = Π_p (1 − ω(p)/p)/(1 − 1/p) and ω(p) counts roots of f mod p. So: choose A to make small primes unable to divide f.

**Method.** For every odd A ≤ 10⁷, compute C(A) over primes ≤ 3,000 (Numba, about 20 s; ω(p) = 1 + (1−4A | p) by the Legendre symbol). Re-score the 12 leaders with primes ≤ 10⁶, then count prime values exactly for n < 10⁷ (deterministic Miller–Rabin).

**Results** (exact, n < 10⁷; C in the Hardy–Littlewood convention, Euler = 3.32):

| A | C | prime values | Bateman–Horn predicted | first failure |
|---:|---:|---:|---:|---:|
| 41 (Euler) | 3.320 | 2,208,197 | 2,207,801 | n = 40 (41²) |
| **247,757** | **4.125** | **2,742,499** | 2,742,477 | n = 0 (109 × 2,273) |
| 595,937 | 4.105 | 2,729,507 | 2,729,218 | n = 0 |
| 2,640,161 | 4.019 | 2,670,563 | 2,672,240 | n = 0 |
| 8,930,807 | 4.014 | 2,669,432 | 2,668,371 | n = 0 |

The Bateman–Horn prediction is within 0.1% for every polynomial, which also confirms H2 on a new set.

**N1s variant.** Skip every n where some prime p ≤ B divides f(n) (and f(n) ≠ p). The allowed n are a periodic set, so the rule is a formula, not a primality test. For A = 247,757: purity 0.303 (B = 100) and 0.412 (B = 1,000), keeping 6.66 million of 10 million inputs and losing **no** primes.

**Where it fails.** Figure e01. Every curve falls like C/ln n. Goldbach (1752) proved no non-constant polynomial is prime for all n, because f(n) divides f(n + k·f(n)). A larger C buys a constant factor, never a different curve. Raising A also kills the early run: only the six Heegner-type A ≤ 41 can be prime for n < A − 1 (Rabinowitsch 1913).

**Prior art.** A = 247,757 is recorded as the A giving the most primes for x = 0..999 (Prime Curios). Jacobson and Williams (2003) found larger C under ERH with A of up to 70 digits. N1 is a **rediscovery**, useful as a check that the search works.

## N2. Explicit formula with damped zeros

**Fault it targets.** R(x) is smooth, so it cannot follow the steps of π(x); the explicit formula with a sharp cut-off at K zeros rings (Gibbs). Idea: weight each zero by w_k = 1 − γ_k/γ_{K+1} (Fejér) or a Gaussian, as in Fourier analysis.

**Results** (exact π(x) from the sieve; 1,000 zeros computed with mpmath):

| | li(x) | R(x) | K = 10 | K = 100 | K = 1,000 |
|---|---:|---:|---:|---:|---:|
| RMS error, 1,500 points 10 < x < 10⁶ (sharp) | 37.3 | 5.50 | 3.53 | 2.13 | **0.94** |
| same, Fejér | | | 4.17 | 2.59 | 1.29 |
| same, Gaussian | | | 3.97 | 2.41 | 1.15 |
| share rounding to the exact count (sharp) | | | 39% | 54% | **68%** |
| error at x = 10¹² (sharp / Fejér) | +38,263 | −1,476 | −3,526 / −3,944 | −1,583 / −2,145 | **+34 / −6** |

**Verdict.** Zeros buy accuracy: with 1,000 zeros the error at 10¹² is 43 times smaller than R(x). Damping is **rejected**: it is worse on RMS at every K, and wins only at scattered single points (such as 10¹²), which is luck, not design. Figure e03 shows why: damping blurs every step, so the estimate sits in the wrong half of the step more often.

**Where it fails.** Figure e04. Each zero γ contributes a wave of wavelength about 2π/γ in ln x. To resolve one prime gap near x the sum needs waves down to about ln x / x in relative scale, so, heuristically, the number of zeros needed for an exact count grows like √x (up to logarithms). At 10¹⁰–10¹² the 1,000-zero curve stops improving: x has outgrown the zeros.

**Prior art.** The formula is Riemann's (1859); the R-form is in Riesel and Göhl (1970). Smoothing of explicit formulas is standard in analytic number theory. N Prime's addition is the measurement.

## N3. Nth-prime locator

**Method.** Solve π_N(x) = n by Newton's method (slope 1/ln x, six steps), then take the nearest prime. Score: how many primes away from p_n the answer lands (rank error).

**Results** (290 log-spaced n in 10..664,569, exact ranks):

| method | exact | median rank error |
|---|---:|---:|
| Cipolla's asymptotic formula | 0.3% | 10 |
| N3, no zeros (inverse of the smooth part) | 21% | 2 |
| N3, 100 zeros | 34% | 1 |
| N3, 1,000 zeros | **41%** | 1 |

At large n (1,000 zeros): n = 10⁶ lands 3 primes away, 10⁷ 29, 10⁸ 62, 10⁹ 289. Cost: milliseconds, against 2ⁿ terms for Willans' exact formula.

**Where it fails.** Figure e05. The rank error is the N2 count error, so it inherits N2's growth. Exactness needs a final local correction: count primes exactly up to the estimate and sieve the short gap. That hybrid is how real nth-prime programs (primecount) work, so N3 is **known** in method; the table is our measurement.

## N4. Gap-coded prime constant

**Fault it targets.** Mills' constant gives only one prime in 10²⁵⁰ by its 7th term and needs 3ⁿ-growing precision. Fridman et al. (2019) give every prime from one constant, but encode each prime in full: their constant needs as many digits as writing the primes down. N4 encodes only the **half-gaps** h_n = (p_{n+1} − p_n)/2, in a mixed-radix expansion whose radix M_n is a proven or conjectured bound on the next gap.

**The equation.** Start with p₂ = 3 and x₂ = c. For n ≥ 2:

> p_{n+1} = p_n + 2⌊M_n x_n⌋,  x_{n+1} = M_n x_n − ⌊M_n x_n⌋

with c = Σ_{n≥2} h_n / (M₂ M₃ ⋯ M_n). Decoding is exact whenever 0 ≤ h_n < M_n for every n.

- **N4u (unconditional).** M_n = ⌊g*/2⌋ + 1 with g* = 1 + (p+1)/(25 ln²(p+1)) for p_n + 1 ≥ 396,738, by Dusart (2010): every interval [x, x + x/(25 ln² x)] with x ≥ 396,738 contains a prime. Below that, M_n = p_n (Bertrand). **Proven** valid for all n.
- **N4c (conjectural bound).** M_n = ⌈ln² p_n⌉. Valid while every gap is below 2⌈ln² p⌉. Every maximal gap below 2⁶⁴ is known, and the largest ratio g/ln² p there is 0.9206 (p = 1,693,182,318,746,371; p ≥ 11), so N4c is **proven valid for every prime below 2⁶⁴** and conjectural beyond. Granville's model predicts ratios above 1.12 eventually, still under the 2 that would break it.

c (N4c) = 0.75906709925459010812921672645873050105922775982208…

**Results.** Both constants were built from the first 10,002 primes and decoded back exactly (2 … 104,759, exact big-integer arithmetic). Largest h_n/M_n over every prime ≤ 10¹⁰: 0.37 (0.5 only at p = 3 and 7). Digits of the constant needed for the first 10⁶ primes (from 3 to 15,485,867):

| | Mills | Fridman 2019 | N4u | N4c | information in the gaps (entropy) |
|---|---:|---:|---:|---:|---:|
| digits in total | 259 for 7 primes | 6.72 million | 2.78 million | **2.38 million** | 1.27 million |
| digits per prime at p ≈ 1.5×10⁷ | | 7.19 | 3.05 | **2.44** | 1.30 |

Per prime, Fridman's cost grows like log₁₀ p; N4c's like 2 log₁₀ ln p, so the gap widens without limit.

**Where it fails.** Figure e06. (1) It is **circular**, like Mills and Fridman: c can only be computed from the primes, so it produces nothing that a sieve did not already know. (2) N4c depends on gaps staying below 2⌈ln² p⌉ beyond 2⁶⁴. (3) It cannot beat the entropy of the gaps, about 1.3 digits per prime here and growing like log ln p: a constant cannot hold the primes in fewer digits than the information they carry.

**Prior art.** Fridman et al. (2019) use a mixed radix of primorials and Bertrand's postulate. OEIS A255311 concatenates the gaps as decimal digits, which is not decodable by a formula (a gap of 12 and gaps 1, 2 look the same). We did not find a construction that uses an explicit short-interval theorem as the radix. That novelty claim is limited to our search and should be checked before any publication.

## What next

1. A8/D3 (roadmap): extend N1 to a n² + b n + c and to cubics, with C(f) as fitness, and to A beyond 10⁷ on more cores.
2. D2: symbolic regression on the N2 residual, to test whether anything beyond the zeros is left (expected: no).
3. N3 + exact local count: a full exact nth-prime routine, timed against primecount.
4. N4: an unconditional radix from a stronger explicit gap theorem (smaller digits), and an interactive decoder on the site.

## References

- C. Goldbach, letter to Euler (1752); G. Rabinowitsch, *J. reine angew. Math.* 142 (1913) 153–164.
- P. T. Bateman, R. A. Horn, *Math. Comp.* 16 (1962) 363–367.
- M. J. Jacobson Jr., H. C. Williams, "New quadratic polynomials with high densities of prime values", *Math. Comp.* 72 (2003), no. 241.
- Prime Curios, entry 247757 (t5k.org).
- B. Riemann (1859); H. Riesel, G. Göhl, *Math. Comp.* 24 (1970) 969–983.
- M. Cipolla, *Rend. Accad. Sci. Fis. Mat. Napoli* 8 (1902) 132–166.
- P. Dusart, "Estimates of some functions over primes without R.H.", arXiv:1002.0442 (2010).
- D. Fridman, J. Garbulsky, B. Glecer, J. Grime, M. Tron Florentin, "A prime-representing constant", *Amer. Math. Monthly* 126 (2019) 70–73.
- W. H. Mills, *Bull. Amer. Math. Soc.* 53 (1947) 604.
- OEIS A255311 (prime gap constant). Maximal prime gaps: T. Oliveira e Silva, S. Herzog, S. Pardi, *Math. Comp.* 83 (2014) 2033–2060, and later records.
