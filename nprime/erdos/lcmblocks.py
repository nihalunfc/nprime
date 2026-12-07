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
    # k = 2 is handled by a perfect-square test: (m+1)(m+2) = v  <=>  4v+1 = (2m+3)^2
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
    for key, lst in other.items():
        lst = list(lst)
        r = math.isqrt(4 * key + 1)
        if r * r == 4 * key + 1 and r >= 3:
            lst.append(((r - 3) // 2, 2))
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
