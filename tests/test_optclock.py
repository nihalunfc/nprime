import math

import numpy as np

from nprime import optclock as oc


def test_equal_cells_reach_the_ceiling():
    seq = np.arange(2, 100002, 10)
    NT, r, n = oc.clock_ratio(seq, N=100001)
    assert abs(r - 1) < 1e-9


def test_lucky_and_ludic_match_oeis():
    assert list(oc.lucky(100)[:15]) == [1, 3, 7, 9, 13, 15, 21, 25, 31, 33, 37, 43, 49, 51, 63]       # A000959
    assert list(oc.ludic(100)[:15]) == [2, 3, 5, 7, 11, 13, 17, 23, 25, 29, 37, 41, 43, 47, 53]       # A003309 (from 2)


def test_continuum_constants():
    c = oc.continuum_frontier(bs=[0.0, 0.5], n=60001)
    assert abs(c["ESlnS_exp"] - (1 - oc.GAMMA)) < 1e-6
    assert abs(c["var_psi"] - (math.pi ** 2 / 3 - 3)) < 1e-5
    assert c["rows"][1]["r"] > c["rows"][0]["r"]


def test_frontier_beats_real_gap_laws():
    from nprime.sieve import primes_between
    g = np.diff(primes_between(2, 10**6))[5:]
    st = oc.gap_stats(g)
    f = oc.frontier(st["mean"], st["H"], step=2)
    assert f["r_geo"] < st["r_hist"] < f["r_star"]


def test_maximum_entropy_clocks_tend_to_e_gamma_minus_1():
    rows = oc.exp_gallagher_limit(Ls=(3000,))
    assert abs(rows[0]["r"] - math.exp(oc.GAMMA - 1)) < 2e-3
    assert rows[0]["time_return"] < 0.02


def test_hawkins_density():
    h = oc.hawkins(10**5, 1)
    assert 0.7 < len(h) / (10**5 / math.log(10**5)) < 1.3
