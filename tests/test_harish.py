import math

import numpy as np

from nprime import harish as hc


def test_fast_weights_match_cycle_walk():
    c, nred = hc.trace_weights(60)
    for t in range(3, 61):
        cyc = hc.classes_bruteforce(t)
        assert abs(2 * sum(r for _, r in cyc) - c[t]) < 1e-9
    # trace 3: one class, the cat map [[2,1],[1,1]], N(P0) = ((3+sqrt5)/2)^2
    assert len(hc.classes_bruteforce(3)) == 1
    assert abs(c[3] - 2 * math.log((3 + math.sqrt(5)) / 2)) < 1e-12


def test_prime_geodesic_theorem_and_bias():
    T = 1500
    c, _ = hc.trace_weights(T)
    t = np.arange(T + 1.0)
    lam = (t + np.sqrt(np.maximum(t * t - 4, 0))) / 2
    x = lam[3:] ** 2
    psi = np.cumsum(c)[3:]
    assert abs(psi[-1] / x[-1] - 1) < 2e-3
    E = (psi - c[3:] / 2 - x) / np.sqrt(x)
    assert -2.3 < E[300:].mean() < -1.7


def test_scattering_at_half_is_minus_one():
    assert abs(hc._phi_half() + 1) < 1e-12
