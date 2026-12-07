import math
import numpy as np
from nprime import yangmills as y


def test_quaternion_unitarity_and_strong_coupling():
    L = 4
    up, dn = y.neighbours((L, L, L, L))
    U = y.cold_start(L ** 4)
    assert abs(y.plaquette(U, up) - 1.0) < 1e-12
    y.seed(1)
    beta = 0.5
    for _ in range(20):
        y.sweep(U, up, dn, beta, 1)
    ps = []
    for _ in range(40):
        y.sweep(U, up, dn, beta, 1)
        ps.append(y.plaquette(U, up))
    # links stay in SU(2)
    assert np.abs((U ** 2).sum(-1) - 1).max() < 1e-10
    # small beta: <1/2 Tr U_p> = I2(beta)/I1(beta) + O(beta^5)
    assert abs(np.mean(ps) - y.strong_coupling_plaq(beta)) < 0.01


def test_gauge_invariance_of_observables():
    L = 4
    up, dn = y.neighbours((L, L, L, L))
    U = y.cold_start(L ** 4)
    y.seed(2)
    for _ in range(5):
        y.sweep(U, up, dn, 2.3, 1)
    p0 = y.plaquette(U, up)
    w0 = y.wilson_loops(U, U[:, :3].copy(), up, 2, 2)
    # random gauge transformation g(x): U_mu(x) -> g(x) U_mu(x) g(x+mu)^+
    rng = np.random.default_rng(0)
    g = rng.normal(size=(L ** 4, 4))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    V = np.empty_like(U)
    t = np.empty(4)
    gd = np.empty(4)
    for s in range(L ** 4):
        for mu in range(4):
            y.qmul(g[s], U[s, mu], t)
            y.qdag(g[up[s, mu]], gd)
            y.qmul(t, gd, V[s, mu])
    assert abs(y.plaquette(V, up) - p0) < 1e-12
    w1 = y.wilson_loops(V, V[:, :3].copy(), up, 2, 2)
    assert np.allclose(w0, w1, atol=1e-12)


def test_two_loop_scale_ratio():
    # two-loop running gives a(2.5)/a(2.4) = 0.777; the measured ratio is 0.69 (Teper 1998:
    # 0.1834/0.2660). The gap is the known violation of asymptotic scaling at these couplings.
    r = y.a_lambda(2.5) / y.a_lambda(2.4)
    assert 0.76 < r < 0.79
    assert math.isfinite(r)
