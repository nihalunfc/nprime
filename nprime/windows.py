"""Exact statistics in windows [H, H + W) at heights a full sieve cannot reach.

A full pass to 10^13 already costs about two hours on four cores; 10^18 would
cost about 20 years. But the primes in a window [H, H + W) only need the base
primes up to sqrt(H + W) (about 5 * 10^7 primes at H = 10^18), so a window of
10^10 integers at 10^18 sieves in minutes. Every number in the window is
tested exactly; nothing is sampled or probabilistic.

Per window we collect: the prime count, twin pairs, the gap histogram, the
largest gap, residue counts mod 4 and the mod-4 race inside the window, and
the 4 x 4 matrix of last-digit transitions between consecutive primes (the
Lemke Oliver-Soundararajan bias).
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange

from .sieve import simple_sieve, _mark_segment

WSEG = 100_000_000  # integers per sub-segment (50 MB odd-only buffer per thread)
GMAX = 4000         # gap histogram size (largest known gap below 2^64 is 1550)
_DIG = np.array([-1, 0, -1, 1, -1, -1, -1, 2, -1, 3], np.int64)  # 1,3,7,9 -> 0..3


@njit(cache=True)
def _win_stats(buf, lo, n, hist, trans, dig, row):
    cnt = 0; first = 0; last = 0; twins = 0; maxgap = 0; maxat = 0
    r41 = 0; r43 = 0
    for i in range(n):
        if buf[i]:
            p = lo + 2 * i + 1
            if cnt == 0:
                first = p
            else:
                g = p - last
                if g == 2:
                    twins += 1
                if g > maxgap:
                    maxgap = g
                    maxat = last
                hist[min(g, hist.shape[0] - 1)] += 1
                a = dig[last % 10]; b = dig[p % 10]
                if a >= 0 and b >= 0:
                    trans[a, b] += 1
            last = p
            cnt += 1
            if p % 4 == 1:
                r41 += 1
            else:
                r43 += 1
    row[0] = cnt; row[1] = first; row[2] = last; row[3] = twins
    row[4] = maxgap; row[5] = maxat; row[6] = r41; row[7] = r43


@njit(parallel=True, cache=True)
def _window(H, nseg, seg, base, rows, hists, trans, dig):
    for s in prange(nseg):
        buf = np.empty(seg // 2, dtype=np.uint8)
        lo = H + s * seg
        _mark_segment(buf, lo, lo + seg, base)
        _win_stats(buf, lo, seg // 2, hists[s], trans[s], dig, rows[s])


def window(H: int, W: int, seg: int = WSEG, base=None) -> dict:
    """Exact statistics for the primes in [H, H + W). H even, W multiple of seg."""
    t0 = time.time()
    H = int(H); W = int(W)
    assert H % 2 == 0 and H >= 4
    seg = min(seg, W)
    assert W % seg == 0 and seg % 2 == 0
    nseg = W // seg
    if base is None or base[-1] ** 2 < H + W:
        base = simple_sieve(math.isqrt(H + W) + 1)
    rows = np.zeros((nseg, 8), np.int64)
    hists = np.zeros((nseg, GMAX), np.int64)
    trans = np.zeros((nseg, 4, 4), np.int64)
    _window(H, nseg, seg, base, rows, hists, trans, _DIG)
    hist = hists.sum(axis=0)
    tr = trans.sum(axis=0)
    cnt = int(rows[:, 0].sum()); twins = int(rows[:, 3].sum())
    maxgap, maxat = 0, 0
    prev = 0
    for s in range(nseg):
        c, first, last, tw, mg, ma = (int(v) for v in rows[s, :6])
        if not c:
            continue
        if prev:
            g = first - prev
            hist[min(g, GMAX - 1)] += 1
            if g == 2:
                twins += 1
            if g > maxgap:
                maxgap, maxat = g, prev
            a, b = _DIG[prev % 10], _DIG[first % 10]
            if a >= 0 and b >= 0:
                tr[a, b] += 1
        if mg > maxgap:
            maxgap, maxat = mg, ma
        prev = last
    r41 = int(rows[:, 6].sum()); r43 = int(rows[:, 7].sum())
    nz = np.nonzero(hist)[0]
    return dict(H=H, W=W, count=cnt, twin_pairs=twins, max_gap=maxgap, max_gap_after=maxat,
                first_prime=int(rows[rows[:, 0] > 0][0, 1]), last_prime=int(prev),
                mod4={"1": r41, "3": r43}, race_mod4=r43 - r41,
                gap_hist={int(g): int(hist[g]) for g in nz},
                last_digit_transitions=tr.tolist(), seconds=round(time.time() - t0, 1))


# ---- model predictions -------------------------------------------------------
C2 = 0.6601618158468695739278121100145  # twin prime constant


def li_diff(a: float, b: float) -> float:
    import mpmath as mp
    return float(mp.li(b) - mp.li(a))


def twin_hl_diff(a: float, b: float) -> float:
    """Hardy-Littlewood: 2 C2 * integral_a^b dt / log(t)^2."""
    import mpmath as mp
    return float(2 * C2 * mp.quad(lambda t: 1 / mp.log(t) ** 2, [a, b]))


def los_diagonal(x: float) -> float:
    """First-order Lemke Oliver-Soundararajan prediction for the share of
    consecutive primes with the same last digit (base 10): each (a, a) has
    density 1/16 * (1 - 1.5 loglog x / log x), so the diagonal share is
    0.25 * (1 - 1.5 loglog x / log x). Lower-order terms are ignored."""
    L = math.log(x)
    return 0.25 * (1 - 1.5 * math.log(L) / L)
