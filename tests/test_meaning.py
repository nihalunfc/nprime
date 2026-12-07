import numpy as np
from nprime import meaning as M


def test_series():
    j = M.j_coeffs(5)
    assert j[1] == 196884 and j[2] == 21493760 and j[0] == 0
    assert M.mock_theta_f(7) == [1, 1, -2, 3, -3, 3, -5, 7]
    assert M.tau_exact(10)[1:8] == [1, -24, 252, -1472, 4830, -6048, -16744]


def test_octonions_compose():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2, 50, 8))
    assert np.allclose(np.linalg.norm(M.omul(x, y), axis=1), np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))


def test_legendre_reciprocity():
    P = np.array([5, 13, 17, 29, 37, 41], dtype=np.int64)
    S = M.legendre_matrix(P)
    assert np.array_equal(S, S.T)


def test_padic_slope():
    ts = np.logspace(-6, 9, 61)
    S = M.padic_entropy(3, 8, 1.0, ts)
    sl = np.gradient(S, np.log(ts))
    mid = (S > 0.25 * S.max()) & (S < 0.75 * S.max())
    assert abs(sl[mid].mean() - 1) < 0.05


def test_goodstein_and_irregular():
    assert len(M.goodstein(3)) - 1 == 5
    assert M._irreg_index(37) == 1 and M._irreg_index(691) == 2
