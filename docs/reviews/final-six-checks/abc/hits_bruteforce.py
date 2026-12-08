"""Brute force: every coprime a<b, c=a+b<=X with rad(abc)<c. No pruning by radical.
Independent of nprime.abc. Usage: python hits_bruteforce.py [X=100000]"""
import sys, math, numpy as np
from numba import njit

def rad_table(X):
    rad = np.ones(X + 1, dtype=np.int64)
    isp = np.ones(X + 1, dtype=bool); isp[:2] = False
    for p in range(2, X + 1):
        if isp[p]:
            isp[2 * p::p] = False
            rad[p::p] *= p
    return rad

@njit(cache=False)
def count(rad, X):
    hits = np.zeros(X + 1, dtype=np.int64)   # hits[c] = number of hits with this c
    for c in range(3, X + 1):
        rc = rad[c]
        for a in range(1, (c + 1) // 2):
            b = c - a
            if rad[a] * rad[b] * rc < c:
                x, y = a, b
                while y:
                    x, y = y, x % y
                if x == 1:
                    hits[c] += 1
    return hits

X = int(float(sys.argv[1])) if len(sys.argv) > 1 else 100000
h = count(rad_table(X), X)
cum = np.cumsum(h)
print("X =", X)
for n in range(1, int(round(math.log10(X))) + 1):
    print(f"hits with c < 10^{n}: {int(cum[10**n - 1])}")
