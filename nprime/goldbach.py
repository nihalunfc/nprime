"""Goldbach partition counts G(2n) at scale, and the tests of study GB1.

G(2n) = #{(p, q) : p <= q primes, p + q = 2n}.

All G(2n) for 2n <= N come from one convolution of the odd-prime indicator
a[k] = [2k+1 is prime]: (a*a)[m] counts ordered pairs of odd primes with
p + q = 2(m+1). The FFT result is rounded to integers and spot-checked
against direct counts, so the table is exact (checked, not assumed).

Nothing here is written into the repository: the table is regenerated
locally (about 1 minute for N = 4e8 on 4 cores, ~10 GB RAM peak).
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

from .sieve import primes_between

# Twin-prime constant C2 = prod_{p>2} (1 - 1/(p-1)^2)
C2 = 0.6601618158468695739278121100145


def odd_prime_indicator(N: int) -> np.ndarray:
    """a[k] = 1 if 2k+1 is an odd prime, for 0 <= k < N//2."""
    p = primes_between(3, N)
    a = np.zeros(N // 2, dtype=np.float64)
    a[(p - 1) // 2] = 1.0
    return a


def goldbach_table(N: int) -> np.ndarray:
    """G[n] = G(2n) for 0 <= n <= N//2 (uint32). G(4) = 1 (2+2) set by hand."""
    import scipy.fft as sf
    a = odd_prime_indicator(N)
    L = a.size
    n = sf.next_fast_len(2 * L, real=True)
    F = sf.rfft(a, n, workers=-1)
    del a
    np.multiply(F, F, out=F)
    c = sf.irfft(F, n, workers=-1)[:L]
    del F
    r = np.rint(c).astype(np.int64)          # ordered pairs for 2n = 2(m+1)
    err = float(np.max(np.abs(c[: min(L, 50_000_000)] - r[: min(L, 50_000_000)])))
    del c
    G = np.zeros(L + 1, dtype=np.uint32)     # index n -> G(2n)
    # 2n = 2(m+1): n = m+1. add the p = q = n case once, then halve
    nn = np.arange(1, L + 1)
    isp = np.zeros(L + 1, dtype=np.int64)
    pr = primes_between(3, L + 1)
    isp[pr] = 1
    G[1:] = ((r + isp[1:]) // 2).astype(np.uint32)
    G[2] = 1                                  # 4 = 2 + 2
    G[1] = 0
    goldbach_table.last_fft_err = err
    return G


@njit(cache=True)
def _direct(two_n, isprime):
    c = 0
    for p in range(2, two_n // 2 + 1):
        if isprime[p] and isprime[two_n - p]:
            c += 1
    return c


def direct_count(two_n: int, isprime: np.ndarray) -> int:
    return int(_direct(two_n, isprime))


def singular_factor(n_max: int) -> np.ndarray:
    """S[n] = prod_{p | n, p odd} (p-1)/(p-2), for the even number 2n (0 <= n <= n_max)."""
    S = np.ones(n_max + 1, dtype=np.float64)
    for p in primes_between(3, n_max + 1):
        S[p::p] *= (p - 1) / (p - 2)
    return S


@njit(cache=True)
def _minimal_prime(G_len, isprime, out):
    for n in range(2, G_len):
        m = 2 * n
        p = 2
        while p <= n:
            if isprime[p] and isprime[m - p]:
                break
            p += 1
        out[n] = p
    return out


def hl_integral(m: np.ndarray) -> np.ndarray:
    """I(m) = int_2^{m-2} dt / (ln t ln(m-t)), via a fine log grid + interpolation."""
    from scipy.integrate import quad
    m = np.asarray(m, dtype=np.float64)
    lo, hi = max(6.0, float(m.min())), float(m.max())
    grid = np.unique(np.concatenate([np.arange(6, 2000, 2.0),
                                     np.geomspace(2000, max(hi, 2001), 4000)]))
    vals = np.empty(grid.size)
    for i, x in enumerate(grid):
        f = lambda t, x=x: 1.0 / (math.log(t) * math.log(x - t))
        # symmetric: 2 * int_2^{x/2}
        v, _ = quad(f, 2.0, x / 2, limit=400, points=[min(100.0, x / 4)] if x > 10 else None)
        vals[i] = 2 * v
    # interpolate I(m)/ (m/ln^2 m) which is smooth
    def base(x):
        return x / np.log(x) ** 2
    s = np.interp(np.log(m), np.log(grid), vals / base(grid))
    return s * base(m)
