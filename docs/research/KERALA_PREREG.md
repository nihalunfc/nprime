# Kerala school study: pre-registered tests

Written before the confirmatory runs. Exploratory runs (small sizes) are listed as such.
Notation: S_n = sum_{j<n} (-1)^j/(2j+1); R(p) = pi/4 - ... remainder, so that
pi/4 = S_n + (-1)^n R(2n), with R(p) = int_0^1 x^p/(1+x^2) dx.
f_k(p) = k-th convergent of (1/2)/(p + 1^2/(p + 2^2/(p + ...))); f_1, f_2, f_3 are Madhava's
three corrections. E(n,k) = pi/4 - [S_n + (-1)^n f_k(2n)].

## Exploratory findings (n <= 1280, k <= 8000) that the tests below confirm or refute

X1. Fixed p, k -> infinity: R(p) - f_k(p) ~ (-1)^k Gamma((p+1)/2)^2 / (2^(p+1) (k+1/2)^p).
X2. Fixed total work N = n + k: the error is smallest at n = k (checked N <= 640).
X3. Diagonal: E(n,n) = pi (sqrt2 - 1)^(4n+1) (1 - 1/(8 sqrt2 n) + O(n^-2)).

## Confirmatory tests (pass/fail fixed now)

T1 (X3 at new sizes). For n = 2560 and 5120, r(n) = E(n,n) / (pi (sqrt2-1)^(4n+1)) satisfies
   |n (1 - r(n)) - 1/(8 sqrt2)| < 2e-4. Fail otherwise.
T2 (X2 at new sizes). For N = 1000 and 2001, the argmin over n of |E(n, N-n)| is n = N/2 (N even)
   or n in {1000, 1001} (N odd).
T3 (X1 at non-integer p). For p in {0.37, 3.7, 9.1, 17.5} and k = 20000, 20001, the ratio of
   (R - f_k) to the formula in X1 is within 1e-3 of 1 (sign included).
T4 (large-p law, known). For k = 1..10 and p = 10^4, (R - f_k) p^(2k+1) / ((-1)^k (k!)^2/2) is within
   1e-2 of 1.
T5 (constant numerator, known form). For k = 1..14, 1/m - f_k(m-1) - f_k(m+1) = (-1)^k 4 (k!)^2 / (m D_k(m-1) D_k(m+1))
   exactly (sympy), D_k the monic-times-2 denominator of f_k.

## Prime link: a Kerala-style correction for Euler's prime product for pi/4

P(x) = prod over odd primes p <= x of p/(p - chi(p)), chi the character mod 4; P(x) -> pi/4 (Euler 1737/1748).
eps(x) = log(pi/4) - log P(x). Heuristic (GRH, LI, explicit formula): eps(x) = -1/(sqrt(x) log x) * (1 - X(x) + o(1)),
with X(x) = sum over zeros of x^(i gamma)/(rho - 1), mean 0 and variance V = log(4/pi) - gamma_E + 2 L'(1,chi)/L(1,chi) = 0.1556...
The mean correction ("Madhava term") is c(x) = -(1/2) E1((1/2) log x).

T6. Over x log-uniform in [10^4, 10^11] (grid of 400 points per decade), Z(x) = eps(x)/c(x) has mean in [0.9, 1.1]
    and variance in [0.6 V, 1.4 V].
T7. P(x) > pi/4 (eps < 0) for at least 97% of the grid points in [10^4, 10^11].
T8. The corrected product P(x) exp(c(x)) has smaller |log error| than P(x) at least 80% of grid points.

## Addendum (added after exploratory runs at lambda = 0.5, 1, 2, 3, 5, 10 with k <= 800; before the runs below)

X4. Rate function. For p = lambda k, -(1/k) log|R(p) - f_k(p)| -> Phi(lambda) = int_0^lambda arcsinh(2/u) du
    = 2 arcsinh(lambda/2) + lambda arcsinh(2/lambda). Phi'(lambda) = arcsinh(2/lambda), and at fixed work N = n + k the
    exponent (1-theta) Phi(2 theta/(1-theta)) is maximised exactly at lambda = 2 (n = k), giving rate log(3+2 sqrt2) per unit work.
T9. For lambda in {0.25, 1.5, 4, 7, 20}, the slope [log|e(k1)| - log|e(k2)|]/(k2 - k1) with k1 = 1000, k2 = 2000 equals
    Phi(lambda) to within 1e-5 (absolute).
