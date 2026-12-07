"""The score table of the paper (Section 2): N6's score S_T(n) near the edge of its exact range,
and the scores of the false primes 1369 and 2209. Needs 5,000 cached zeta zeros
(data/zeta_zeros.npy, made by any `nprime` command that uses zeros). Run from
the repository root: python docs/paper/practical/score_check.py"""
import math

import numpy as np

from nprime.formulas.counting import zeta_zeros
from nprime.nature import peak_score
from nprime.sieve import is_prime_table

SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)
z = zeta_zeros(5000)
isp = is_prime_table(20001)
for K in (1000, 5000):
    zz = z[:K]
    T = zz[-1]
    for lo, hi in ((int(0.3 * T), int(0.45 * T)), (int(0.45 * T), int(0.6 * T)), (int(0.6 * T), int(0.8 * T))):
        n = np.arange(lo, hi)
        s = peak_score(n, zz)
        P = isp[n]
        sq = np.array([math.isqrt(int(m)) ** 2 == m and bool(isp[math.isqrt(int(m))]) for m in n])
        R = np.array([all(int(m) % p for p in SMALL) for m in n]) & ~P & ~sq
        line = f"K={K} n {lo}-{hi - 1}: primes {s[P].mean():.2f} ({s[P].std():.2f}) missed {np.mean(s[P] <= .5):.0%}"
        if R.any():
            line += f" | rough composites {s[R].mean():.2f} ({s[R].std():.2f}) accepted {np.mean(s[R] > .5):.0%}"
        print(line)
for K in (500, 1000, 2000, 5000):
    print(K, {m: round(float(peak_score(np.array([m]), z[:K])[0]), 2) for m in (1367, 1369, 2207, 2209)})
