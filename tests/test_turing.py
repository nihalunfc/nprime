import math

import numpy as np

from nprime import turing as T


def test_threshold_matches_textbook_formula():
    # dense spectrum -> infinite-domain Brusselator threshold (1 + a sqrt(Du/Dv))^2
    qs = np.linspace(1e-3, 4, 200001)
    assert abs(T.b_threshold(qs) - T.bc_inf()) < 1e-6
    assert abs(T.bruss_sigma(T.bc_inf(), [T.BA / math.sqrt(T.DU * T.DV)])[0]) < 1e-9


def test_two_species_margin_agrees_with_grid():
    rng = np.random.default_rng(0)
    J = T.sample_jacobians(2, 4000, rng)
    J = J[T.stable_mask(J)]
    q = T.qgrid()
    for r in (5.0, 50.0):
        D = np.ones((len(J), 2))
        D[:, 1] = r
        t, *_ = T.classify(J, D, q)
        exact = T.turing2(J, r)
        assert not (t & ~exact).any()          # grid never finds a pattern the formula forbids
        assert (exact & ~t).sum() <= 0.1 * exact.sum() + 1  # grid misses only razor-thin bands


def test_lyapunov_spectrum_matches_closed_form():
    J = np.array([[[0.5, 1.0], [-2.0, -1.5]]])
    D = np.array([[1.0, 10.0]])
    q = np.array([0.0, 0.3])
    _, S = T.growth_and_spectrum(J, D, q)
    A = J[0] - 0.3 * np.diag(D[0])
    tr, det = np.trace(A), np.linalg.det(A)
    M = A - tr * np.eye(2)
    C = (det * np.eye(2) + M @ M.T) / (-2 * tr * det)
    assert abs(S[0, 1] - C[0, 0]) < 1e-10


def test_noisy_ring_variance_matches_linear_noise():
    g = T.ring_graph(32)
    sc = T.onset_scan(g, [0.2], [1e5], [0, 1, 2], T_burn=200, T_meas=800)
    sim = np.mean([r["var"] * r["omega"] for r in sc["rows"] if r["sign"] == -1])
    pred = T.predicted_var_below(T.laplacian_spectrum(*g), sc["bc"] * 0.8, 1.0)
    assert abs(sim / pred - 1) < 0.15


def test_quenched_static_response():
    g = T.ring_graph(32)
    sc = T.quenched_scan(g, [0.2], [1e-3], list(range(8)))
    sim = np.mean([r["var"] for r in sc["rows"] if r["sign"] == -1]) / 1e-6
    assert abs(sim / sc["pred_var_per_h2"][0] - 1) < 0.6  # 8 disorder draws, few modes
