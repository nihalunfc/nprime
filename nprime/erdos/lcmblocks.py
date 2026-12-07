"""Erdős Problem 677: when do lcms of blocks of consecutive integers coincide?

M(n, k) = lcm(n+1, ..., n+k). Question: is M(m, k) != M(n, k) for all m >= n+k?
Erdős also asked about M(n, k) = M(m, l) with m >= n+k, l > 1, and knew only
M(4,3) = M(13,2) = 210 and M(3,4) = M(19,2) = 420.

Exhaustive search by value: every (n, k) with k >= 2, n >= 0 and M(n, k) <= V
is listed, then equal values are grouped. Completeness: M(n,3) >= (n+1)(n+2)(n+3)/2 lets us
bound n by M(n,3) >= (n+1)(n+2)(n+3)/2 > V, and for fixed n stop k once
M(n,k) > V (M is nondecreasing in k).
"""
from __future__ import annotations

import math
import time
from collections import defaultdict

import numpy as np


def search(V: int):
    t = time.time()
    # k = 2: M = (n+1)(n+2), vectorised
    n2 = int(math.isqrt(V)) + 2
    nn = np.arange(0, n2, dtype=np.uint64)
    v2 = (nn + 1) * (nn + 2)
    keep = v2 <= V
    v2 = v2[keep]
    vals2 = set(v2.tolist()) if len(v2) < 5_000_000 else None
    other = defaultdict(list)          # value -> [(n,k)] for k >= 3
    kmax = 2
    n = 0
    while (n + 1) * (n + 2) * (n + 3) // 2 <= V:
        m = (n + 1) * (n + 2)
        k = 2
        while True:
            k += 1
            m = math.lcm(m, n + k)
            if m > V:
                break
            other[m].append((n, k))
            kmax = max(kmax, k)
        n += 1
    # group: collisions among k>=3, and between k>=3 and k=2
    hits = []
    v2set = None
    keys = np.fromiter(other.keys(), dtype=np.uint64, count=len(other))
    in2 = np.isin(keys, v2)
    for key, flag in zip(keys.tolist(), in2.tolist()):
        lst = list(other[key])
        if flag:
            # (m+1)(m+2) = key -> m
            m = (math.isqrt(4 * key + 1) - 3) // 2
            assert (m + 1) * (m + 2) == key
            lst.append((m, 2))
        if len(lst) >= 2:
            lst.sort()
            # keep pairs with disjoint blocks (m >= n+k)
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    (a, ka), (b, kb) = lst[i], lst[j]
                    if b >= a + ka:
                        hits.append(dict(value=key, n=a, k=ka, m=b, l=kb))
    # k=2 vs k=2 never collide ((n+1)(n+2) is strictly increasing)
    return dict(V=V, kmax=kmax, hits=sorted(hits, key=lambda h: h["value"]),
                seconds=round(time.time() - t, 1))


if __name__ == "__main__":
    import sys, json
    print(json.dumps(search(int(float(sys.argv[1]))), indent=0))
