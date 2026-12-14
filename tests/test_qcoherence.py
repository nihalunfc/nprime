import math

import numpy as np

from nprime import qcoherence as QC


def test_spectrum_is_twice_the_harmonic_numbers():
    for d in (2, 3, 5, 7):
        assert QC.spectrum_exact(d)
    for d in (4, 17, 64):
        ev = np.sort(np.linalg.eigvalsh(QC.ladder_laplacian(d)))
        assert np.max(np.abs(ev - [2 * QC.harmonic(n) for n in range(d)])) < 1e-9


def test_linear_vector_is_the_time_translation_mode():
    d = 9
    u = np.arange(d) - (d - 1) / 2
    assert np.allclose(QC.ladder_laplacian(d) @ u, 2 * u)


def test_flat_multipliers_and_hessian():
    d = 6
    a = np.ones(d) / math.sqrt(d)
    M = 1 << 15
    assert np.max(np.abs(QC.multipliers(a, M) - QC.lam_flat(d))) < 1e-6
    ev = QC.hessian_tangent(a, 1 << 16)
    # three zero modes (normal, global phase, time translation), then 2 - 2 H_2 = -1
    assert abs(ev[3] + 1) < 2e-3 and ev[0] < 2e-3


def test_no_log_sobolev_counterexample_small_d():
    for d in (3, 5):
        g, at, _ = QC.ls_gap_search(np.ones(d) / math.sqrt(d), starts=6, seed=d)
        assert g < 1e-6 and abs(at) < 1e-9


def test_best_state_d3_is_binomial():
    loss, a = QC.best_state(3)
    assert abs(loss - (math.log(3) - 2 * (1 - math.log(2)))) < 1e-6
    assert np.allclose(a, [0.5, 1 / math.sqrt(2), 0.5], atol=1e-4)


def test_split_bound_covariant():
    rng = np.random.default_rng(3)
    for _ in range(6):
        d = 3
        S, E, g = QC.covariant_generator(rng, d, Q=3.0)
        rho0 = QC.rand_state(rng, d, pure=True)
        rhos, Ipop = QC.pop_info(S, rho0, 4 / g, M=160)
        assert QC.holevo(rhos) <= QC.coh_rel(rho0) + Ipop + 1e-9


def test_classical_ladder_below_quantum():
    I = QC.classical_ladder(4, M=300)
    assert 0.35 < I < 0.42 and I < 2 * (QC.harmonic(4) - 1) - math.log(4)
