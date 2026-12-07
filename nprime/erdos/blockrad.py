"""Erdős's stronger form of Problem 677: blocks with the same prime support.

For k > 2 and m >= n + k, Erdős conjectured that (n+1)...(n+k) and (m+1)...(m+k)
have the same set of prime factors only finitely often. We list every such
pair with m + k <= N: compute rad of every block, hash it (product of the
member radicals with the shared-prime correction, reduced mod 2^64), sort,
and verify every hash collision exactly with Python integers.
"""
from __future__ import annotations

import math
import time
import numpy as np
from numba import njit


@njit(cache=True)
def rad_table(N):
    rad = np.ones(N + 1, np.int64)
    for p in range(2, N + 1):
        if rad[p] == 1:  # p prime (no smaller prime divided it)
            for m in range(p, N + 1, p):
                rad[m] *= p
    return rad


def _rad_int(x):
    r, p = 1, 2
    while p * p <= x:
        if x % p == 0:
            r *= p
            while x % p == 0:
                x //= p
        p += 1
    return r * (x if x > 1 else 1)


def block_rad(n, k, rad):
    # rad of the product = lcm of the (squarefree) member radicals
    out = 1
    for i in range(1, k + 1):
        out = math.lcm(out, int(rad[n + i]))
    return out


def search(N: int, k: int):
    t = time.time()
    rad = rad_table(N + k + 1)
    r = rad.astype(np.uint64)
    # Primes >= k divide at most one member, so the product of the member radicals with every
    # prime < k removed equals the large-prime part of rad(block) exactly; reduced mod 2^64 it is
    # a hash. Primes < k are kept exactly as a bitmask. Equal radicals => equal keys, and every
    # key collision is re-checked with exact integers, so the list is complete for m + k <= N.
    small = [p for p in range(2, k) if all(p % q for q in range(2, int(p ** 0.5) + 1))]
    mask = np.zeros(N, np.uint64)
    hh = np.ones(N, np.uint64)
    for i in range(1, k + 1):
        v = r[i:N + i].copy()
        for j, p in enumerate(small):
            div = (v % np.uint64(p)) == 0
            mask |= np.where(div, np.uint64(1 << j), np.uint64(0))
            v = np.where(div, v // np.uint64(p), v)
        hh *= v
    key = hh * np.uint64(0x9E3779B97F4A7C15) + mask
    order = np.argsort(key, kind="stable")
    ks = key[order]
    dup = np.nonzero(ks[1:] == ks[:-1])[0]
    hits = []
    groups = {}
    for d in dup:
        a, b = int(order[d]), int(order[d + 1])
        groups.setdefault(int(ks[d]), set()).update([a, b])
    for g in groups.values():
        g = sorted(g)
        exact = {}
        for n in g:
            exact.setdefault(block_rad(n, k, rad), []).append(n)
        for v, ns in exact.items():
            for i in range(len(ns)):
                for j in range(i + 1, len(ns)):
                    if ns[j] >= ns[i] + k:
                        hits.append((ns[i], ns[j], v))
    hits.sort()
    return dict(N=N, k=k, hits=hits, seconds=round(time.time() - t, 1))


if __name__ == "__main__":
    import sys, json
    print(json.dumps(search(int(float(sys.argv[1])), int(sys.argv[2]))))
