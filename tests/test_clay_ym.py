import math

import numpy as np

from nprime import clay_ym as Y


def _lat(d, L):
    dims = np.array([L] * d, np.int64)
    up, dn, strides = Y._geom(dims)
    return dims, up, dn, strides


def test_geometry_neighbours_are_inverse():
    dims, up, dn, _ = _lat(3, 4)
    s = np.arange(64)
    for mu in range(3):
        assert np.all(dn[up[s, mu], mu] == s)
        # walking L steps returns home
        x = s.copy()
        for _ in range(4):
            x = up[x, mu]
        assert np.all(x == s)


def test_su2_links_stay_unitary_and_cold_plaquette_is_one():
    dims, up, dn, _ = _lat(3, 4)
    U = Y.su2_init(64, 3, False, 0)
    assert abs(Y.su2_plaq(U, up, dn) - 1.0) < 1e-12
    U = Y.su2_init(64, 3, True, 1)
    Y._seed(2)
    for _ in range(5):
        Y.su2_sweep(U, up, dn, 3.0, 2)
    norms = (U ** 2).sum(axis=-1)
    assert np.abs(norms - 1).max() < 1e-12
    S = Y.su2_ape(U, up, dn, 0.5, 3)
    assert np.abs((S ** 2).sum(axis=-1) - 1).max() < 1e-12


def test_strong_coupling_plaquette_3d():
    # at small beta <(1/2) Tr U_p> = I2(beta)/I1(beta) + O(beta^5) ~ beta/4
    dims, up, dn, _ = _lat(3, 4)
    U = Y.su2_init(64, 3, True, 3)
    Y._seed(4)
    beta = 0.5
    for _ in range(30):
        Y.su2_sweep(U, up, dn, beta, 1)
    ps = []
    for _ in range(150):
        Y.su2_sweep(U, up, dn, beta, 1)
        ps.append(Y.su2_plaq(U, up, dn))
    assert abs(np.mean(ps) - Y._bessel_ratio(beta)) < 0.01
    assert abs(np.mean(ps) - beta / 4) < 0.012


def test_gauge_invariance_of_wilson_loops():
    dims, up, dn, strides = _lat(3, 4)
    U = Y.su2_init(64, 3, True, 5)
    G = Y.su2_init(64, 1, True, 6)[:, 0, :]
    Ug = U.copy()
    for s in range(64):
        for mu in range(3):
            g = G[s]; h = G[up[s, mu]]
            q = Y._qm(*g, *U[s, mu])
            Ug[s, mu] = Y._qm(*q, h[0], -h[1], -h[2], -h[3])
    W1 = Y.su2_wilson(U, up, dn, 2, 2); W2 = Y.su2_wilson(Ug, up, dn, 2, 2)
    assert np.allclose(W1, W2, atol=1e-12)
    P1, T1 = Y.su2_slice_ops(U, up, dn, dims, strides, 2)
    P2, T2 = Y.su2_slice_ops(Ug, up, dn, dims, strides, 2)
    assert np.allclose(P1, P2, atol=1e-10) and np.allclose(T1, T2, atol=1e-10)


def test_u1_overrelaxation_preserves_action():
    dims, up, dn, _ = _lat(4, 3)
    Y._seed(7)
    th = np.random.default_rng(7).uniform(-math.pi, math.pi, (81, 4))
    Y.u1_sweep(th, up, dn, 1.0, 0)
    p0 = Y.u1_loops(th, up)[0]
    Y.u1_sweep(th, up, dn, 1.0, 0)  # heat bath changes it
    p1 = Y.u1_loops(th, up)[0]
    # an over-relaxation-only sweep is microcanonical: emulate with n_or and no heat bath
    th2 = th.copy()
    for s in range(81):
        for mu in range(4):
            re, im = Y._u1_staple(th2, up, dn, s, mu, 4)
            th2[s, mu] = -2.0 * math.atan2(im, re) - th2[s, mu]
    assert abs(Y.u1_loops(th2, up)[0] - p1) < 1e-10
    assert p0 != p1


def test_jackknife_mean():
    x = np.arange(20, dtype=float)[:, None]
    v, e, _ = Y._jack((Y._bins(x, 10),), lambda a: a[0])
    assert abs(v - 9.5) < 1e-12
    assert abs(e - np.std(Y._bins(x, 10)[:, 0], ddof=1) / math.sqrt(10)) < 1e-12
