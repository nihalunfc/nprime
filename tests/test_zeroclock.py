import math

import numpy as np

from nprime import zeroclock as zc


def test_wigner_closed_form_is_sqrt_of_prime_constant():
    assert abs(zc.wigner_r(2) - 2 / math.sqrt(math.pi) * math.exp((zc.GAMMA - 1) / 2)) < 1e-12
    assert abs(zc.gamma_r(1) - math.exp(zc.GAMMA - 1)) < 1e-12


def test_gue_gaudin_moments():
    m = zc.spacing_moments(zc.E_gue)
    assert abs(m["norm"] - 1) < 1e-8 and abs(m["mean"] - 1) < 1e-8
    assert abs(m["var"] - 0.17999) < 1e-4
    assert abs(math.exp(-m["slns"]) - 0.9125889) < 1e-6


def test_cue_one_twelfth_law():
    g = zc.spacing_moments(zc.E_gue)["slns"]
    for N in (40.0, 80.0):
        d = N * N * (zc.spacing_moments(zc.E_cue(N))["slns"] - g)
        assert abs(d + 1 / 12) < 2e-4


def test_whole_history_equal_ticks_hit_ceiling():
    t = np.arange(1, 10001, dtype=float)
    lnNT, lnr = zc.whole_history(t)
    assert abs(lnr) < 1e-9


def test_poisson_ticks_give_prime_constant():
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.exponential(size=400000))
    _, lnr = zc.whole_history(t)
    assert abs(lnr - (zc.GAMMA - 1)) < 0.01
