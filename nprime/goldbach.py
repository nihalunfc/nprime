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


# ---------------------------------------------------------------- random model
Z_PRIMES = (3, 5, 7, 11, 13)


def sieved_cramer_weights(N: int, zp=Z_PRIMES) -> np.ndarray:
    """w[k] = inclusion probability of the odd number 2k+1 in the sieved Cramer model."""
    boost = 1.0
    for l in zp:
        boost *= l / (l - 1)
    L = N // 2
    w = np.empty(L, dtype=np.float64)
    step = 1 << 24
    for s0 in range(0, L, step):
        k = np.arange(s0, min(L, s0 + step), dtype=np.int64)
        x = 2 * k + 1
        ok = np.ones(k.size, dtype=bool)
        for l in zp:
            ok &= (x % l) != 0
        w[s0:s0 + k.size] = ok * (2.0 * boost / np.log(np.maximum(x, 3).astype(np.float64)))
    w[:8] = 0.0
    for p in zp:
        w[(p - 1) // 2] = 1.0
    np.clip(w, 0.0, 1.0, out=w)
    return w


def _conv_pairs(a: np.ndarray) -> np.ndarray:
    import scipy.fft as sf
    L = a.size
    n = sf.next_fast_len(2 * L, real=True)
    F = sf.rfft(a, n, workers=-1)
    np.multiply(F, F, out=F)
    return sf.irfft(F, n, workers=-1)[:L]


def random_model_table(N: int, seed: int = 0, zp=Z_PRIMES):
    """(G_rand, E_rand) as float32: one draw of the model and its exact expectation (index n -> 2n)."""
    w = sieved_cramer_weights(N, zp).astype(np.float32)
    L = w.size
    rng = np.random.default_rng(seed)
    a = np.empty(L, dtype=np.uint8)
    step = 1 << 24
    for s0 in range(0, L, step):
        a[s0:s0 + step] = rng.random(min(step, L - s0)) < w[s0:s0 + step]
    out = []
    for arr in (a, w):
        c = _conv_pairs(arr.astype(np.float64))
        v = np.zeros(L + 1, dtype=np.float32)
        v[1:] = c
        del c
        # diagonal p = q = n, n odd -> index (n-1)/2
        v[1::2] += arr[: (L + 1) // 2].astype(np.float32)
        v /= 2
        if arr is a:
            np.rint(v, out=v)
        out.append(v)
    return out[0], out[1]


# ------------------------------------------------------- windows at height
def _odd_chunk(s: int, length: int, base: np.ndarray) -> np.ndarray:
    """Indicator of primality of the odd numbers 2k+1, k in [s, s+length) (s may be < 0)."""
    from .sieve import _mark_segment
    out = np.zeros(length, dtype=np.float64)
    if s + length <= 0:
        return out
    off = max(0, -s)
    s2 = s + off
    buf = np.empty(length - off, dtype=np.uint8)
    _mark_segment(buf, 2 * s2, 2 * (s2 + length - off), base)
    out[off:] = buf
    return out


def goldbach_window(two_n0: int, B: int = 1 << 23, progress=None) -> np.ndarray:
    """Exact G(2n) for 2n = two_n0, two_n0 + 2, ..., two_n0 + 2(B-1) (two_n0 even).

    Blocked FFT: for each block X of the odd-prime indicator, convolve with the
    matching 2B-long partner block. Cost ~ (two_n0 / 2B) FFTs of length 3B.
    """
    import scipy.fft as sf
    from .sieve import simple_sieve
    m0 = two_n0 // 2 - 1                      # c[m] counts 2n = 2(m+1)
    top = 2 * (m0 + B) + 2
    base = simple_sieve(math.isqrt(top) + 2)
    nfft = sf.next_fast_len(3 * B, real=True)
    acc = np.zeros(B, dtype=np.float64)
    nblocks = (m0 + B) // B + 1
    for i in range(nblocks):
        X = _odd_chunk(i * B, B, base)
        if not X.any():
            continue
        bs = m0 - i * B - B + 1
        Y = _odd_chunk(bs, 2 * B - 1, base)
        if not Y.any():
            continue
        c = sf.irfft(sf.rfft(X, nfft, workers=-1) * sf.rfft(Y, nfft, workers=-1), nfft, workers=-1)
        acc += c[B - 1: 2 * B - 1]
        if progress and i % 50 == 0:
            progress(i, nblocks)
    r = np.rint(acc).astype(np.int64)
    # diagonal p = q = n
    n_vals = np.arange(two_n0 // 2, two_n0 // 2 + B, dtype=np.int64)
    odd = n_vals % 2 == 1
    k0 = (n_vals[odd][0] - 1) // 2 if odd.any() else 0
    diag = np.zeros(B, dtype=np.int64)
    if odd.any():
        ind = _odd_chunk(int(k0), int(odd.sum()), base)
        diag[odd] = ind.astype(np.int64)
    return (r + diag) // 2


@njit(cache=True)
def _sfac_window(n0, B, primes):
    rem = np.empty(B, np.int64)
    S = np.ones(B)
    for i in range(B):
        v = n0 + i
        while v % 2 == 0 and v > 0:
            v //= 2
        rem[i] = v
    for k in range(primes.shape[0]):
        p = primes[k]
        if p == 2:
            continue
        start = (-n0) % p
        f = (p - 1) / (p - 2)
        for i in range(start, B, p):
            S[i] *= f
            while rem[i] % p == 0:
                rem[i] //= p
    for i in range(B):
        q = rem[i]
        if q > 1:
            S[i] *= (q - 1) / (q - 2)
    return S


def singular_factor_window(n0: int, B: int) -> np.ndarray:
    """S for the even numbers 2n, n in [n0, n0+B)."""
    from .sieve import simple_sieve
    return _sfac_window(n0, B, simple_sieve(math.isqrt(n0 + B) + 1))


def hl_window(two_n0: int, B: int) -> np.ndarray:
    two_n = two_n0 + 2.0 * np.arange(B)
    return C2 * singular_factor_window(two_n0 // 2, B) * hl_integral(two_n)
