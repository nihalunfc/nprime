import math

import numpy as np

from nprime import singularity as S


def test_bh_entropy_and_bounds():
    M = 10 * S.M_sun
    # S_BH = A / 4 l_P^2
    A = 16 * math.pi * (S.G * M / S.c**2) ** 2
    assert math.isclose(S.S_BH(M), A / (4 * S.l_P**2), rel_tol=1e-12)
    # a black hole saturates the Bekenstein bound at its own radius
    assert math.isclose(S.S_bekenstein(M, S.schwarzschild_radius(M)), S.S_BH(M), rel_tol=1e-12)
    # extremal Kerr holds half the entropy of a Schwarzschild hole of the same mass
    assert math.isclose(S.S_BH(M, 1.0), 0.5 * S.S_BH(M), rel_tol=1e-12)


def test_lane_emden_n3():
    _, x1, dth = S.lane_emden3()
    assert abs(x1 - 6.89685) < 1e-4
    assert abs(-x1 * x1 * dth - 2.01824) < 1e-4


def test_final_spin_equal_mass():
    assert abs(S.final_spin_rezzolla(1.0, 0.0, 0.0) - 0.686) < 2e-3


def test_lqc_density_cap():
    assert abs(S.lqc()["rho_c_over_rho_Pl"] - 0.41) < 0.005


def test_bianchi9_follows_bkl_map():
    r = S.bianchi9_run(3.7, 2e3)
    u = r["u"]
    assert len(u) >= 4
    for a, b in zip(u[:-1], u[1:]):
        assert abs(b - S.bkl_map(a)) / b < 1e-6
    assert r["constraint_max"] < 1e-6


def test_degenerate_entropy_falls_with_density():
    s1 = S.fermi_entropy_per_particle(1e36, S.m_e, 1e7)[0]
    s2 = S.fermi_entropy_per_particle(1e38, S.m_e, 1e7)[0]
    assert s2 < s1
    # non-relativistic limit: pi^2 kT / (2 E_F)
    n = 1e30
    s, pF, EF = S.fermi_entropy_per_particle(n, S.m_e, 10.0)
    assert math.isclose(s, math.pi**2 * S.kB * 10.0 / (2 * EF), rel_tol=1e-3)


def test_gwtc_reads():
    rows = S.read_gwtc()
    assert len(rows) > 150
    assert any(r["commonName"] == "GW150914" for r in rows)
