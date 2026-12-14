import numpy as np

from nprime import time_graded as tg
from nprime import time_graded_check as tc


def test_ranks_agree():
    a = np.array([3.0, 1.0, 2.0, 2.0, 5.0])
    assert np.allclose(tg._z(a), tc.ranks(a))


def test_fit_recovers_slope():
    rng = np.random.default_rng(0)
    S = []
    for _ in range(20):
        d = rng.standard_normal(12)
        s = rng.standard_normal(12)
        y = d + 0.05 * rng.standard_normal(12)
        S.append(dict(lnNT=tg._z(y), D30=tg._z(d), steady=tg._z(s)))
    b = tg.fit(S, ("D30", "steady"))
    assert b[0] > 0.8 and abs(b[1]) < 0.15
