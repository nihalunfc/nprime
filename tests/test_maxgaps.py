import math
import numpy as np
import pytest

from nprime import maxgaps as M
from nprime import anomaly as A
from nprime.sieve import simple_sieve


def test_window_maxima_exact():
    r = M.window_maxima(10 ** 8, 10 ** 8, 10 ** 7)
    p = simple_sieve(2 * 10 ** 8 + 10 ** 4)
    p = p[p >= 10 ** 8]
    g = np.diff(p)
    for b in range(10):
        lo, hi = 10 ** 8 + b * 10 ** 7, 10 ** 8 + (b + 1) * 10 ** 7
        m = (p[:-1] >= lo) & (p[:-1] < hi)
        assert r["gmax"][b] == g[m].max()
        assert r["count"][b] == m.sum()


def test_B_matches_singular_series():
    t = M.model_tables(40)
    for g in (12, 24, 40):
        s2 = A.sing((0, g))
        B = sum(A.sing((0, a, b, g)) for a in range(2, g, 2) for b in range(a + 2, g, 2)) / s2
        assert abs(t["B"][g // 2 - 1] - B) < 1e-9 * B


def test_C_matches_singular_series():
    t = M.third_order(24)
    g = 24
    s2 = A.sing((0, g))
    C = sum(A.sing((0, a, b, c, g)) for a in range(2, g, 2) for b in range(a + 2, g, 2) for c in range(b + 2, g, 2)) / s2
    assert abs(t["C"][-1] - C) < 1e-9 * C


def test_granville_model_bruteforce():
    gh = M.granville_hist(7, 100)
    L = 15.0
    q = 1 - gh["c"] / L
    cop = [math.gcd(m, 210) == 1 for m in range(400)]
    for G in (10, 40, 100):
        vals = [q ** sum(cop[n + i] for i in range(1, G)) for n in range(210) if cop[n]]
        assert abs(np.mean(vals) - M.granville_tail(gh, [L])[0, G // 2 - 1]) < 1e-12


def test_records_verified():
    pytest.importorskip("gmpy2")
    r = M.records()
    assert len(r) == 85 and r[63]["g"] == 1132 and r[79]["g"] == 1550 and r[-1]["g"] == 1854
