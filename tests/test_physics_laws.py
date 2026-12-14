import math

import numpy as np

from nprime import physics_laws as P


def test_zeroth_equal_temperature_below_F0():
    nt = P.walk_nt(1.0, 1.0, 200.0, M=100)
    assert 1.0 < nt <= P.F0 + 1e-3


def test_energy_entropy_ceiling_and_spread_conjecture():
    r = P.e6_quantum(True)
    assert r["violations_NT_le_expHE"] == 0
    assert r["adversarial_max_ratio_MT"] < 1.0
    assert r["adversarial_max_ratio_ML"] > 1.0  # mean-energy form fails (published failure)


def test_free_body_limit():
    nt = P._nt_free_exact(100, n_mc=40000)
    assert abs(nt - math.sqrt(math.e / (2 * math.pi)) * 100) < 3


def test_relaxation_price_rerun():
    r = P.e2_relax(True)
    assert r["violations"] == 0 and r["spent_violations"] == 0


def test_kac_recurrence():
    r = P.e7_kac(True)
    assert r["recurs_at_2N"] and r["coarse_NT"] < r["fine_NT"]
