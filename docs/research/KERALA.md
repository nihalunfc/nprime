# Phase 7: the Kerala school (Madhava, Nilakantha, Jyesthadeva)

`nprime kerala --out DIR` (about 5 minutes on 4 cores; `--quick` about 15 s, run in CI) rebuilds everything:
`kerala.json` (all numbers, also in `docs/results/K_kerala.json`), `results.md` (26 checks) and figures k01–k05.
Pre-registered tests: [KERALA_PREREG.md](KERALA_PREREG.md). Paper draft: [docs/paper/kerala](../paper/kerala/).

Labels: **Proven** (proof given or standard), **Verified** (exact computation, no proof), **Conjecture** (numerical evidence),
**Known** (in the literature), **Historical-open**.

## 1. Catalogue (18 items, 13 with a numerical check, all pass)
Madhava's arctan, sine and cosine series, the pi/4 and pi/sqrt12 series, his 11-decimal pi, the sine-table radius,
Nilakantha's series, the Yuktibhasa fifth-power series, Paramesvara's circumradius formula (Lhuilier 1782),
Putumana Somayaji's rational values of pi (continued-fraction convergents), Sankara Variyar's 11-digit claim.
What is still open is historical, not mathematical: how Madhava found f2 and f3, and whether the series reached Europe.

## 2. Madhava's corrections at every depth
pi/4 = S_n + (-1)^n R(2n), R(p) = int_0^1 x^p/(1+x^2) dx, R(p-1) + R(p+1) = 1/p.
f_k = k-th convergent of (1/2)/(p + 1^2/(p + 2^2/(p + ...))); f1..f3 are Madhava's (checked symbolically), f4, f5 match
Krishnachandran (arXiv:2405.11134, 2024).

| Result | Status |
|---|---|
| R - f_k ~ (-1)^k (k!)^2 / (2 p^(2k+1)) for large p | Known (J-fraction theory); T4 pass |
| Series of every order: 1/m - f_k(m-1) - f_k(m+1) = (-1)^k 4 (k!)^2 / (m D_k(m-1) D_k(m+1)) | Known pattern (Krishnachandran 2024); short proof here; T5 pass for k <= 14 |
| n terms + depth n (and n+1 terms + depth n) = Lagrange's 1776 continued fraction for arctan 1, convergent by convergent | **Proven** in paper v1.1 (Theorem 1, via the remainder integral e_k(p) = (-1)^k k! int_0^1 x^p u^k dx/(1+x^2), u = (1-x^2)/(1+x^2), and a shift relation in p); also verified exactly for m <= 240 |
| D_n(2n) = n! (-1)^n P_2n(i) (Legendre polynomial at i) | Proven (corollary) |
| D_n(2n) = n! (-1)^n P_2n(i), D_n(2n+2) = n! i^(-2n-1) P_2n+1(i) (Legendre) | Proven (corollary) |
| Fixed p: R - f_k ~ (-1)^k Gamma((p+1)/2)^2 / (2^(p+1) (k+1/2)^p) | Conjecture; T3 pass at p = 3.7, 9.1, 17.5, FAIL at p = 0.37 (2nd term ~ k^-p relative) |
| Rate: -(1/k) log|R(lambda k) - f_k(lambda k)| -> Phi(lambda) = int_0^lambda arcsinh(2/u) du | Conjecture; T9 pass (5 values, error < 4e-7) |
| Best split of work n + k is n = k (follows from Phi; direct search T2 pass) | Corollary of the conjecture |
| Diagonal: E(n,n) = pi (sqrt2-1)^(4n+1) (1 - 1/(8 sqrt2 n) + O(1/n^2)) | Conjecture; T1 pass to n = 5120 |

Same work N = 20: Leibniz alone 1.9 digits of pi/4, 17 terms + f3 9.5 digits, 10 terms + 10 levels 15.2 digits.

## 3. A Kerala-style correction for Euler's prime product
P(x) = prod_{3 <= p <= x} p/(p - chi4(p)) -> pi/4. Heuristic (GRH + LI): log(pi/4) - log P(x) = c(x)(1 - X(x)),
c(x) = -(1/2) E1((1/2) log x), X with mean 0 and variance V = log(4/pi) - gamma + 2 L'(1,chi4)/L(1,chi4) = 0.15557.
All primes below 1e11 (compensated summation, 400 points per decade):

| Test | Prediction | Measured | |
|---|---|---|---|
| T6 mean of Z = eps/c | 1 | 0.992 | pass |
| T6 variance of Z | 0.156 (limit) | 0.191 | pass (within 40%) |
| T7 share of x with P(x) > pi/4 | >= 97% (LI: 99.59%) | 99.14% | pass |
| T8 correction helps | >= 80% | 87.7%; median error 8.1e-6 -> 2.3e-6 | pass |

59,038 sign changes in 33 clusters below 1e11, at different places from the Chebyshev race 3 mod 4 vs 1 mod 4
(same limiting law, phase arg(rho/(rho-1)) per zero). Status: heuristic, likely folklore in comparative prime number theory
(Lamzouri 2016 for Mertens' product; Sheth 2024 at the centre), not found stated for L(1, chi4).

## Unexpected
- U1. The Kerala and European accelerations are the same object: the optimal Madhava scheme is Lagrange's continued fraction.
- U2. Phi'(lambda) = arcsinh(2/lambda): the rate's derivative is a single inverse hyperbolic function.
- U3. The failed T3 shows a slowly decaying second term at small p.
