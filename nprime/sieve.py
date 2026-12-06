"""Segmented sieve of Eratosthenes (odd-only), parallel via Numba.

This is the ground truth for every other module in N Prime. It is written
from scratch (rather than wrapping primesieve) so the whole pipeline is
auditable and installs with pure ``pip install``.

Design
------
* Only odd numbers are represented: byte ``i`` of a segment starting at
  ``lo`` (even) stands for ``lo + 2*i + 1``.
* Segments are ``SEG`` integers wide (default 2**21, a multiple of every
  power of ten we checkpoint is NOT required: checkpoints are handled by
  splitting the last segment).
* Base primes up to sqrt(hi) are found with a small simple sieve.
* Counting runs segments in parallel (``prange``); each thread owns a
  private buffer, so memory is O(threads * SEG) regardless of ``hi``.
  That is what lets the same code count to 10**11 on a laptop.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit, prange

SEG = 1 << 21  # integers per segment (1 MiB of odd-only bytes)


@njit(cache=True)
def simple_sieve(limit: int) -> np.ndarray:
    """All primes <= limit (small limits only, used for base primes)."""
    if limit < 2:
        return np.zeros(0, dtype=np.int64)
    is_p = np.ones(limit + 1, dtype=np.uint8)
    is_p[0] = 0
    is_p[1] = 0
    i = 2
    while i * i <= limit:
        if is_p[i]:
            for j in range(i * i, limit + 1, i):
                is_p[j] = 0
        i += 1
    return np.nonzero(is_p)[0].astype(np.int64)


@njit(cache=True)
def _mark_segment(buf: np.ndarray, lo: int, hi: int, base: np.ndarray) -> int:
    """Sieve odd numbers in [lo, hi) into buf (lo even). Returns #odd primes.

    buf[i] == 1  <=>  lo + 2i + 1 is prime.
    """
    n = (hi - lo) // 2
    for i in range(n):
        buf[i] = 1
    for k in range(1, base.shape[0]):  # skip 2
        p = base[k]
        pp = p * p
        if pp >= hi:
            break
        start = pp
        if start < lo:
            r = lo % p
            start = lo if r == 0 else lo + (p - r)
        if start % 2 == 0:
            start += p
        for j in range((start - lo) // 2, n, p):
            buf[j] = 0
    # 1 is not prime
    if lo == 0:
        buf[0] = 0
    c = 0
    for i in range(n):
        c += buf[i]
    # numbers that are themselves base primes were never crossed out
    # (we start at p*p), so the count is already correct.
    return c


@njit(parallel=True, cache=True)
def _count_segments(lo0: int, nseg: int, seg: int, base: np.ndarray) -> np.ndarray:
    counts = np.zeros(nseg, dtype=np.int64)
    for s in prange(nseg):
        buf = np.empty(seg // 2, dtype=np.uint8)
        lo = lo0 + s * seg
        counts[s] = _mark_segment(buf, lo, lo + seg, base)
    return counts


def _even_floor(x: int) -> int:
    return x - (x & 1)


def prime_pi(x: int, seg: int = SEG) -> int:
    """Exact pi(x) by full segmented sieve. Linear time, constant memory."""
    return pi_checkpoints([x], seg)[int(x)]




def pi_checkpoints(xs, seg: int = SEG) -> dict:
    """pi(x) for many x in one pass (x values rounded to segment grid handled
    exactly). Returns {x: pi(x)}."""
    xs = sorted(int(v) for v in xs)
    hi = xs[-1] + 2
    hi += hi % 2
    base = simple_sieve(math.isqrt(hi) + 1)
    nseg = hi // seg
    counts = _count_segments(0, nseg, seg, base) if nseg else np.zeros(0, np.int64)
    cum = np.concatenate([[0], np.cumsum(counts)])
    out = {}
    buf = np.empty(seg // 2, dtype=np.uint8)
    for x in xs:
        s = (x + 1) // seg  # full segments strictly below
        c = 1 + int(cum[min(s, nseg)]) if x >= 2 else 0
        lo = s * seg
        if x >= 2 and lo <= x:
            top = x + 1
            top += top % 2
            _mark_segment(buf, lo, top, base)
            m = (x - lo + 1) // 2  # odd numbers lo+1..x (<= x)
            c += int(buf[:m].sum())
        out[x] = c
    return out


@njit(cache=True)
def _extract(buf, lo, n, out, k):
    for i in range(n):
        if buf[i]:
            out[k] = lo + 2 * i + 1
            k += 1
    return k


def primes_between(a: int, b: int, seg: int = SEG) -> np.ndarray:
    """All primes p with a <= p < b, as int64 (memory ~ (b-a)/ln b * 8 bytes)."""
    a, b = int(a), int(b)
    if b <= 2:
        return np.zeros(0, np.int64)
    lo = max(0, _even_floor(a))
    hi = b + (b % 2)
    base = simple_sieve(math.isqrt(hi) + 1)
    est = int(1.3 * (hi - lo) / max(1.0, math.log(max(hi, 3)))) + 64
    out = np.empty(est, dtype=np.int64)
    k = 0
    if a <= 2 < b:
        out[0] = 2
        k = 1
    buf = np.empty(seg // 2, dtype=np.uint8)
    s = lo
    while s < hi:
        e = min(s + seg, hi)
        _mark_segment(buf, s, e, base)
        k = _extract(buf, s, (e - s) // 2, out, k)
        s = e
    out = out[:k]
    return out[(out >= a) & (out < b)]


def is_prime_table(n: int) -> np.ndarray:
    """Boolean table t[i] == (i is prime) for 0 <= i < n. For renderers."""
    t = np.zeros(n, dtype=np.bool_)
    p = primes_between(0, n)
    t[p] = True
    return t


@njit(cache=True)
def _mulmod(a, b, m):
    # a, b < m < 2**63 ; safe via doubling when product would overflow
    if a < 3037000499 and b < 3037000499:
        return (a * b) % m
    r = 0
    a %= m
    while b > 0:
        if b & 1:
            r += a
            if r >= m:
                r -= m
        a += a
        if a >= m:
            a -= m
        b >>= 1
    return r


@njit(cache=True)
def _powmod(b, e, m):
    r = 1
    b %= m
    while e > 0:
        if e & 1:
            r = _mulmod(r, b, m)
        b = _mulmod(b, b, m)
        e >>= 1
    return r


@njit(cache=True)
def is_prime_u63(n: int) -> bool:
    """Deterministic Miller-Rabin for 0 <= n < 2**63."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        x = _powmod(a, d, n)
        if x == 1 or x == n - 1:
            continue
        comp = True
        for _ in range(s - 1):
            x = _mulmod(x, x, n)
            if x == n - 1:
                comp = False
                break
        if comp:
            return False
    return True


@njit(parallel=True, cache=True)
def is_prime_array(vals: np.ndarray) -> np.ndarray:
    out = np.zeros(vals.shape[0], dtype=np.bool_)
    for i in prange(vals.shape[0]):
        v = vals[i]
        out[i] = is_prime_u63(v) if v > 0 else False
    return out
