"""Exact pi(x) without listing primes: the Legendre-style dynamic programme
popularised by "Lucy_Hedgehog" (a compact form of the Meissel-Lehmer idea).

S(v, p) = #{2 <= n <= v : n is prime or has no prime factor <= p}.
Start with S(v, 1) = v - 1 and, for each prime p <= sqrt(x),

    S(v, p) = S(v, p-1) - [S(v // p, p-1) - S(p-1, p-1)]     for v >= p^2.

Only the ~2 sqrt(x) values v = x // i are ever needed, so memory is
O(sqrt x) and time is O(x^(3/4)). At the end S(x, sqrt x) = pi(x).

`formulas.counting.lucy_pi` is the readable pure-Python version; this is the
same recursion compiled with Numba on flat arrays (about 1,000 times faster).

This is independent of the sieve (no prime is ever listed above sqrt x), so
it is a genuine cross-check of the segmented sieve, and it reaches heights
(10^15, 10^16) that a full sieve cannot reach on a laptop.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit


@njit(cache=True)
def _lucy(n, r):
    small = np.empty(r + 1, np.int64)   # small[v] = S(v)   for v <= r
    large = np.empty(r + 1, np.int64)   # large[i] = S(n//i) for i <= r
    for v in range(r + 1):
        small[v] = v - 1
    small[0] = 0
    for i in range(1, r + 1):
        large[i] = n // i - 1
    for p in range(2, r + 1):
        if small[p] == small[p - 1]:
            continue                     # p is not prime
        sp = small[p - 1]
        p2 = p * p
        # large v = n // i, in decreasing v (increasing i); v >= p^2  <=>  i <= n // p2
        lim = min(r, n // p2)
        for i in range(1, lim + 1):
            d = i * p
            if d <= r:
                large[i] -= large[d] - sp
            else:
                large[i] -= small[n // d] - sp
        # small v, decreasing
        for v in range(r, p2 - 1, -1):
            small[v] -= small[v // p] - sp
    return large[1]


def prime_pi(x: int) -> int:
    """Exact pi(x) for x up to ~10^17 (memory 16 sqrt(x) bytes)."""
    x = int(x)
    if x < 2:
        return 0
    r = math.isqrt(x)
    return int(_lucy(x, r))


def timed(x: int) -> dict:
    t = time.time()
    v = prime_pi(x)
    return dict(x=int(x), pi=v, seconds=round(time.time() - t, 2))
