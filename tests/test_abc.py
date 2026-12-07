import math

import numpy as np

from nprime import abc


def test_exhaustive_matches_oeis():
    s = abc.search(10 ** 5)
    c = s["c"]
    assert [int(np.sum(c < 10 ** n)) for n in range(1, 6)] == abc.A216370[:5]
    # 1 + 2*3^7 = 5^4*7, quality 1.5679 (best below 10^5)
    i = int(np.argmax(s["q"]))
    assert (int(s["a"][i]), int(s["c"][i])) == (1, 4375)
    assert abs(s["q"][i] - 1.56789) < 1e-4


def test_rad_and_hall():
    r = abc.rad_sieve(100)
    assert r[72] == 6 and r[97] == 97 and r[1] == 1
    rows = abc.hall_search(10 ** 4)
    assert (5234, 378661, -17) in rows
    t = abc.hall_triples(rows)
    assert all(x["q"] >= x["q_bound"] - 1e-12 for x in t)


def test_models_are_laws():
    law = abc.law_of_D(T=30.0, h=0.01, P=1000)
    assert abs(law["f"].sum() + law["beyond"] - 1) < 1e-9
    S = abc.tail_S(law)
    assert S[0] < 1 and np.all(np.diff(S) <= 1e-15)
    M = abc.ExclusiveModel(T=16.0, h=0.1, P=500)
    # a = 1 has no powerful part: e_1 = 0, so P(e_a + e_b + e_c > 0) = P(b or c not squarefree)
    p = M.p_exceed(0, M.idx(math.log(1000)), M.idx(math.log(1001)), 0.0)
    assert 0.3 < p < 0.8


def test_growth_fits_shape():
    g = abc.growth_fits()
    assert set(g["forms"]) == {"power", "exp_sqrt_log_over_loglog", "exp_sqrt_log"}
    assert len(g["local_exponent"]) == 17
