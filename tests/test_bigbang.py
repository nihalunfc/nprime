import numpy as np
from nprime import bigbang as B


def test_time_count_finite_both_ways():
    r = B.time_count()
    assert 1e43 < r["Planck temperature"]["N_T_counter"] < 1e45
    assert r["share_before_recombination"] < 0.01
    assert 0.5 < r["past_fraction_of_all_time"] < 0.95


def test_erde_reduces_to_lcdm():
    a = np.exp(np.linspace(-7, 0, 50))
    p0 = [0.31, 0.68, 0.0224]
    E1 = B.hubble_E("erde", p0 + [0.0, 0.3], a)
    E2 = B.hubble_E("lcdm", p0, a)
    assert np.allclose(E1, E2, rtol=1e-10)
    E3 = B.hubble_E("erde", p0 + [0.2, 0.0], a)    # eps = 0 is a constant
    assert np.allclose(E3, E2, rtol=1e-8)


def test_erde_never_phantom():
    a = np.exp(np.linspace(-3, 0, 200))
    w, _ = B.w_de("erde", [0.31, 0.68, 0.0224, 0.2, 0.4], a)
    assert (w >= -1 - 1e-6).all()
