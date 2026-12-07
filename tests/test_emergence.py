import math

import numpy as np

from nprime import emergence as E


def test_percolation_matches_exact_giant_component():
    cs = np.array([2.0])
    s = E.er_batch(200_000, cs, np.arange(4)).mean()
    assert abs(s - E.er_infinite(2.0)) < 0.01  # 0.7968


def test_kuramoto_threshold_and_branch():
    assert abs(E.KC - 2 * math.sqrt(2 * math.pi) / math.pi) < 1e-12
    assert E.kura_infinite(0.9 * E.KC) == 0.0
    r = E.kura_run(2000, 2.0, "regular", 2, T_burn=60, T_meas=40).mean()
    assert abs(r - E.kura_infinite(2.0)) < 0.03


def test_frequency_schemes_are_standard_normal():
    rng = np.random.default_rng(0)
    for sc in ("random", "regular", "golden", "sqrtp"):
        w = E.frequencies(4000, sc, rng)
        assert abs(w.mean()) < 1e-9 and 0.85 < w.std() < 1.1


def test_watts_single_seed_inside_and_outside_window():
    inside = E.watts_batch(20_000, 4.0, 0.18, 0.0, np.arange(32))
    outside = E.watts_batch(20_000, 12.0, 0.18, 0.0, np.arange(32))
    assert (inside > 0.5).mean() > 0.5 and (outside > 0.5).mean() == 0.0


def test_omega_window_against_sympy():
    import sympy
    lo = 10**12
    primes = np.array(list(sympy.primerange(2, 10**6 + 10)), dtype=np.int64)
    om = E._omega_window(lo, 300, primes)
    assert om.tolist() == [len(sympy.factorint(lo + i)) for i in range(300)]


def test_twin_crossing_recovers_power_law():
    eps = np.logspace(-2, -0.5, 6)
    Ns = np.logspace(1, 9, 33)
    # synthetic scaling form: ratio = 1 + (eps N^(1/3))^2
    up = np.array([[1 + (e * n ** (1 / 3)) ** 2 for e in eps] for n in Ns])
    dn = np.ones_like(up)
    fit = E.fit_power(eps, E.twin_crossing(Ns, eps, up, dn, 2.0))
    assert abs(fit["nu_bar"] - 3.0) < 0.05
