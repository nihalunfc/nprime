"""Erdős Problem 375 (Grimm's conjecture): exhaustive verification.

Statement. If n+1, ..., n+k are all composite, there are distinct primes
p_1, ..., p_k with p_i | n+i.

It suffices to check maximal runs (the composites strictly between two
consecutive primes p < p'), since a matching for a run restricts to every
sub-run. Write k = p' - p - 1.

Reduction used here (elementary, exact):
  * A prime q > k divides at most one of k consecutive integers. So every
    member of the run that has a prime factor > k can take that prime, and
    it can never clash with another member or with any prime <= k.
  * Only the k-smooth members (all prime factors <= k) need a choice, and
    they need a system of distinct representatives among primes <= k.
    We solve that bipartite matching exactly (Kuhn's augmenting paths).

Smooth members are located with a logarithmic sieve over primes <= B
(B = 2048 > every prime gap below 1e18), then factored exactly by trial
division, so the float sieve only decides *which* numbers to look at; it
never decides the answer (the threshold is set so it can only over-flag).
"""
from __future__ import annotations

import math
import time
import numpy as np
from numba import njit, prange

B = 2048            # log-sieve bound; must exceed the largest run length
OV = 4096           # overlap so runs that cross a segment edge are seen whole
SEG = 1 << 20
SCALE = 1500.0      # fixed-point log scale; the uint16 accumulator holds SCALE*log(x) up to x = 9e18


@njit(cache=True)
def _small_primes(limit):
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
def _try(u, adj, deg, match_prime, seen, stamp):
    # Kuhn augmenting path, iterative depth is tiny (<= #smooth members)
    for t in range(deg[u]):
        q = adj[u, t]
        if seen[q] == stamp:
            continue
        seen[q] = stamp
        if match_prime[q] < 0 or _try(match_prime[q], adj, deg, match_prime, seen, stamp):
            match_prime[q] = u
            return True
    return False


@njit(cache=True)
def _segment(lo, hi, base, smallp, logp, isprime, acc, adj, deg, match_prime, seen, out):
    """Check every run whose left prime lies in [lo, hi).

    out: [runs, smooth_members, runs_needing_matching, max_smooth_in_run,
          failures, max_k, first_failure_n, n_at_max_smooth]
    """
    L = hi + OV - lo
    for i in range(L):
        isprime[i] = 1
        acc[i] = 0
    if lo <= 1:
        for i in range(0, 2 - lo):
            isprime[i] = 0
    for t in range(base.shape[0]):
        p = base[t]
        if p * p >= hi + OV:
            break
        s = ((lo + p - 1) // p) * p
        if s < p * p:
            s = p * p
        for m in range(s, hi + OV, p):
            isprime[m - lo] = 0
    for t in range(smallp.shape[0]):
        p = smallp[t]
        lp = logp[t]
        pe = p
        while pe < hi + OV:
            s = ((lo + pe - 1) // pe) * pe
            for m in range(s, hi + OV, pe):
                acc[m - lo] += lp
            if pe > (hi + OV) // p:
                break
            pe *= p
    # walk runs
    i = 0
    while i < hi - lo and not isprime[i]:
        i += 1
    while i < hi - lo:
        j = i + 1
        while j < L and not isprime[j]:
            j += 1
        if j >= L:
            out[4] += 1  # gap too long for overlap: treat as failure to be safe
            break
        k = j - i - 1
        n = lo + i
        out[0] += 1
        if k > out[5]:
            out[5] = k
        if k >= 1:
            if k >= B:
                out[4] += 1
            # collect k-smooth members
            nm = 0
            for r in range(1, k + 1):
                x = n + r
                if acc[i + r] >= SCALE * (math.log(x) - 0.5):
                    # B-smooth: factor exactly, keep if k-smooth
                    y = x
                    d = 0
                    ok = True
                    for t in range(smallp.shape[0]):
                        p = smallp[t]
                        if p * p > y:
                            break
                        if y % p == 0:
                            if p > k:
                                ok = False
                                break
                            adj[nm, d] = p
                            d += 1
                            while y % p == 0:
                                y //= p
                    if ok and y > 1:
                        if y > k:
                            ok = False
                        else:
                            adj[nm, d] = y
                            d += 1
                    if ok:
                        deg[nm] = d
                        nm += 1
            out[1] += nm
            if nm > 1:
                out[2] += 1
                if nm > out[3]:
                    out[3] = nm
                    out[7] = n
                for q in range(k + 1):
                    match_prime[q] = -1
                for u in range(nm):
                    seen[:k + 1] = 0
                    if not _try(u, adj, deg, match_prime, seen, 1):
                        out[4] += 1
                        if out[6] == 0:
                            out[6] = n
                        break
            elif nm == 1 and deg[0] == 0:
                out[4] += 1
        i = j
    return 0


@njit(parallel=True, cache=True)
def _run(A, Z, base, smallp, logp, nthreads):
    nseg = (Z - A + SEG - 1) // SEG
    res = np.zeros((nseg, 8), np.int64)
    for s in prange(nseg):
        lo = A + s * SEG
        hi = min(lo + SEG, Z)
        isprime = np.empty(SEG + OV, np.uint8)
        acc = np.empty(SEG + OV, np.uint16)
        adj = np.zeros((B, 64), np.int64)
        deg = np.zeros(B, np.int64)
        mp = np.empty(B + 1, np.int64)
        seen = np.zeros(B + 1, np.int64)
        out = np.zeros(8, np.int64)
        _segment(lo, hi, base, smallp, logp, isprime, acc, adj, deg, mp, seen, out)
        res[s, :] = out
    return res


def verify(A: int, Z: int):
    """Check Grimm for every maximal composite run whose left prime is in [A, Z)."""
    if SCALE * (math.log(Z + OV) + 0.1) >= 65535:
        raise ValueError("range too high: the uint16 log accumulator would overflow and miss smooth members")
    base = _small_primes(int(math.isqrt(Z + OV)) + 1)
    smallp = _small_primes(B)
    logp = np.round(np.log(smallp.astype(np.float64)) * SCALE).astype(np.uint16)
    t = time.time()
    res = _run(A, Z, base, smallp, logp, 0)
    out = dict(lo=A, hi=Z, runs=int(res[:, 0].sum()), smooth_members=int(res[:, 1].sum()),
               runs_needing_matching=int(res[:, 2].sum()), max_smooth_in_run=int(res[:, 3].max()),
               n_at_max_smooth=int(res[res[:, 3].argmax(), 7]),
               failures=int(res[:, 4].sum()), max_run=int(res[:, 5].max()),
               seconds=round(time.time() - t, 1))
    return out


if __name__ == "__main__":
    import sys, json
    A = int(float(sys.argv[1])); Z = int(float(sys.argv[2]))
    print(json.dumps(verify(A, Z)))
