"""Near-miss statistics of Lehmer's condition phi(n) | n-1 over Carmichael numbers.

For a Carmichael n = p_1...p_r define
  E(n)  = n/phi(n)                 Euler index   (Lehmer needs E > k >= 2)
  u(n)  = (n-1)/phi(n)             Lehmer index  (Lehmer number <=> integer)
  g(n)  = gcd(phi(n), n-1),  D(n) = phi(n)/g(n)   Lehmer defect (D = 1 <=> Lehmer)
  D2, Dodd = 2-part and odd part of D
  lam(n) = lcm(p_i - 1) (Carmichael function); lam | g always.
Model M (heuristic, Section 5): given lam | n-1, treat (n-1)/lam as uniform
mod phi/lam, so  P(D | c) = gcd-type density computed exactly below.
"""
from __future__ import annotations

import math
from fractions import Fraction


def factor_small(n: int, ps=None):
    f = []
    d = 3
    m = n
    while d * d <= m:
        if m % d == 0:
            f.append(d)
            m //= d
        d += 2
    if m > 1:
        f.append(m)
    return f


def v2(x: int) -> int:
    return (x & -x).bit_length() - 1


def stats(n: int):
    ps = factor_small(n)
    phi = 1
    lam = 1
    for p in ps:
        phi *= p - 1
        lam = lam * (p - 1) // math.gcd(lam, p - 1)
    g = math.gcd(phi, n - 1)
    D = phi // g
    a = [v2(p - 1) for p in ps]
    return {
        "n": n, "r": len(ps), "E": n / phi, "u": (n - 1) / phi,
        "D": D, "log_D_over_log_n": math.log(D) / math.log(n),
        "D2": 1 << v2(D), "Dodd": D >> v2(D),
        "phi_over_lam": phi // lam,
        "sum_a": sum(a), "v2_n1": v2(n - 1),
        "primes": ps,
    }


def prob_D_divides(phi: int, lam: int, n1_over_lam_unused=None, c: int = 1) -> float:
    """Model M: (n-1) = lam * t, t uniform mod M = phi/lam.
    Event D | c  <=>  phi | c (n-1)  <=>  M | c t  <=>  (M / gcd(M, c)) | t.
    Probability = gcd(M, c) / M."""
    M = phi // lam
    return math.gcd(M, c) / M
