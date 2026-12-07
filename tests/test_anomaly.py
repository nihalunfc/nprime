import math

import numpy as np

from nprime import anomaly as an, anomaly_explore as ax
from nprime.sieve import simple_sieve


def test_counts_exact():
    H, W = 10**7, 2 * 10**6
    r = an.window_counts(H, W, blk=10**6)
    P = simple_sieve(H + W + 5000)
    P = P[P >= H]
    inw = P[P < H + W]
    s = set(P.tolist())
    assert r["count"].sum() == len(inw)
    assert r["pairs"].sum(0)[2] == sum(1 for p in inw if p + 6 in s)
    g = np.diff(P)[: len(inw)]
    assert r["gaps"].sum(0)[3] == (g == 6).sum()


def test_conditioned_series_sum():
    for q in (4, 10, 12):
        tot = sum(an.sing((0, 2, 6), (q, a)) for a in range(q) if math.gcd(a, q) == 1)
        assert abs(tot / an.sing((0, 2, 6)) - 1) < 1e-12


def test_moments_match_brute_force():
    import itertools
    g = 14
    s = an.sing((0, g))
    a1 = sum(an.sing((0, m, g)) for m in range(2, g, 2)) / s
    a2 = sum(an.sing((0, a, b, g)) for a, b in itertools.combinations(range(2, g, 2), 2)) / s
    B1, B2 = ax.moments((0, g))
    assert abs(B1 - a1) < 1e-9 and abs(B2 - a2) < 1e-9
    assert abs(ax.factorial_moment((0, g), 2) - a2) < 1e-9
