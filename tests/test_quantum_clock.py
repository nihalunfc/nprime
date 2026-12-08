import math

import numpy as np

from nprime import quantum_clock as QC


def test_ideal_closed_form_matches_quadrature():
    for d in (1, 2, 3, 5, 8, 33, 256):
        assert abs(QC.ideal_closed(d) - QC.covariant_mi(np.ones(d), M=max(8192, 128 * d))) < 1e-6


def test_ideal_limit_two_one_minus_gamma():
    d = 1 << 14
    assert abs((math.log(d) - QC.ideal_closed(d)) - 2 * (1 - QC.GAMMA)) < 1e-4
    assert abs(QC.ideal_closed(2) - (1 - math.log(2))) < 1e-12


def test_general_search_no_better_than_phase_measurement_d2():
    g, cov = QC.general_povm_search(np.ones(2), restarts=2)
    assert g <= cov + 1e-4


def test_ceiling_never_exceeded_and_thermal_tells_no_time():
    rng = np.random.default_rng(3)
    E = np.sort(rng.uniform(0, 1, 6))
    a = rng.normal(size=6) + 1j * rng.normal(size=6)
    a /= np.linalg.norm(a)
    rho = np.outer(a, a.conj())
    cr = QC.coherence(rho)
    for T in (0.5, 5, 50, 5000):
        assert QC.holevo_T(rho, E, T) <= cr + 1e-9
    assert abs(QC.holevo_T(rho, E, 1e6) - cr) < 1e-3
    assert cr <= QC.thermal_entropy(E, float((np.abs(a) ** 2 * E).sum())) + 1e-9
    th = np.diag(np.exp(-E) / np.exp(-E).sum())
    assert abs(QC.holevo_T(th, E, 10.0)) < 1e-12


def test_gaussian_clock_two_over_e_and_fisher():
    r = QC.gaussian_clock(8)
    assert abs(r["ratio"] - 2 / math.e) < 1e-4
    assert abs(r["accessible"] - r["fisher_bound"]) < 1e-4


def test_page_wootters_entanglement_is_holevo():
    r = QC.pw_deficit(4, M=1024)
    assert abs(r["E"] - math.log(4)) < 1e-9
    assert abs(r["deficit"] - (math.log(4) - QC.ideal_closed(4))) < 1e-6
