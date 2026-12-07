"""Erdős Problem 850 (Erdős-Woods): x != y with rad(x+i) = rad(y+i) for i = 0, 1, 2?

Exhaustive search over all pairs x < y <= N (no bound on how close x is to y).

Reduction. If x < y and rad(x+i) = rad(y+i) = r_i, then x+i is a multiple of r_i
whose prime support is exactly that of r_i, and x+i < y+i. In particular
y+i != r_i, so y+i is not squarefree, for every i. For each y with y, y+1,
(y+2) all non-squarefree we pick the index i with the smallest
s_i = (y+i)/r_i and try every x+i = r_i * t with 1 <= t < s_i, then test the
other radicals exactly. That visits every candidate pair, so "no hit" is a
proof that no solution has y <= N.

L = 2 reproduces the known two-term families (x, y) = (2^k-2, 2^k(2^k-2)) and
Makowski's (75, 1215); L = 3 is the open question.
"""
from __future__ import annotations

import time
import numpy as np
from numba import njit, prange

SEG = 1 << 20


@njit(cache=True)
def _primes(limit):
    s = np.ones(limit + 1, np.uint8)
    s[0] = 0
    s[1] = 0
    i = 2
    while i * i <= limit:
        if s[i]:
            for j in range(i * i, limit + 1, i):
                s[j] = 0
        i += 1
    return np.nonzero(s)[0].astype(np.int64)


@njit(cache=True)
def _rad_of(n, base):
    r = 1
    m = n
    for t in range(base.shape[0]):
        p = base[t]
        if p * p > m:
            break
        if m % p == 0:
            r *= p
            while m % p == 0:
                m //= p
    if m > 1:
        r *= m
    return r


@njit(cache=True)
def _seg(lo, hi, L, base, rad, cof, hits, nh):
    W = hi - lo + L
    for i in range(W):
        rad[i] = 1
        cof[i] = lo + i
    for t in range(base.shape[0]):
        p = base[t]
        if p * p >= hi + L:
            break
        s = ((lo + p - 1) // p) * p
        for m in range(s, hi + L, p):
            k = m - lo
            rad[k] *= p
            c = cof[k] // p
            while c % p == 0:
                c //= p
            cof[k] = c
    for i in range(W):
        if cof[i] > 1:
            rad[i] *= cof[i]
    cand = 0
    for i in range(hi - lo):
        y = lo + i
        if y < 2:
            continue
        ok = True
        best = -1
        bs = 1 << 62
        for d in range(L):
            s = (y + d) // rad[i + d]
            if s < 2:
                ok = False
                break
            if s < bs:
                bs = s
                best = d
        if not ok:
            continue
        cand += 1
        r = rad[i + best]
        for t in range(1, bs):
            xb = r * t           # candidate x + best
            x = xb - best
            if x < 1:
                continue
            good = True
            for d in range(L):
                if (x + d) % rad[i + d] != 0:
                    good = False
                    break
            if not good:
                continue
            for d in range(L):
                if _rad_of(x + d, base) != rad[i + d]:
                    good = False
                    break
            if good and nh[0] < hits.shape[0]:
                hits[nh[0], 0] = x
                hits[nh[0], 1] = y
                nh[0] += 1
    return cand


@njit(parallel=True, cache=True)
def _run(A, Z, L, base):
    nseg = (Z - A + SEG - 1) // SEG
    cands = np.zeros(nseg, np.int64)
    allhits = np.zeros((nseg, 16, 2), np.int64)
    nhs = np.zeros(nseg, np.int64)
    for s in prange(nseg):
        lo = A + s * SEG
        hi = min(lo + SEG, Z)
        rad = np.empty(SEG + 8, np.int64)
        cof = np.empty(SEG + 8, np.int64)
        hits = np.zeros((16, 2), np.int64)
        nh = np.zeros(1, np.int64)
        cands[s] = _seg(lo, hi, L, base, rad, cof, hits, nh)
        allhits[s] = hits
        nhs[s] = nh[0]
    return cands, allhits, nhs


def search(A: int, Z: int, L: int = 3):
    import math
    base = _primes(int(math.isqrt(Z + L)) + 2)
    t = time.time()
    cands, allhits, nhs = _run(A, Z, L, base)
    hits = []
    for s in range(len(nhs)):
        for j in range(nhs[s]):
            hits.append((int(allhits[s, j, 0]), int(allhits[s, j, 1])))
    return dict(lo=A, hi=Z, L=L, candidates_y=int(cands.sum()), hits=sorted(hits),
                truncated=bool((nhs >= 16).any()), seconds=round(time.time() - t, 1))


if __name__ == "__main__":
    import sys, json
    print(json.dumps(search(int(float(sys.argv[1])), int(float(sys.argv[2])), int(sys.argv[3]))))
