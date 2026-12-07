import math

import numpy as np

from nprime import cosmo as C


def test_lcdm_limits_of_extended_models():
    d = C.load_desi()
    p = [0.30, 0.68, 0.0224]
    ref = C.Likelihood("lcdm", ("desi", "cmb"), False, d, None).chi2(p)
    assert abs(C.Likelihood("wcdm", ("desi", "cmb"), False, d, None).chi2(p + [-1.0]) - ref) < 1e-6
    assert abs(C.Likelihood("w0wa", ("desi", "cmb"), False, d, None).chi2(p + [-1.0, 0.0]) - ref) < 1e-6
    assert abs(C.Likelihood("thde", ("desi", "cmb"), False, d, None).chi2(p + [2.0]) - ref) < 1e-4
    assert abs(C.Likelihood("lscdm", ("desi", "cmb"), False, d, None).chi2(p + [50.0 - 46.0]) - ref) > 0  # switch inside grid


def test_distances_against_closed_form():
    # matter-only universe: D_C = 2c/H0 (1 - 1/sqrt(1+z)); check our integrator with Om ~ 1 (tiny Lambda)
    p = [1.0 - 1e-9 - C.OMEGA_R_H2 / 0.7**2, 0.7, 0.0224]
    z, DC, E = C.background("lcdm", p)
    zi = 1.5
    exact = 2 * C.C_KM / 70 * (1 - 1 / math.sqrt(1 + zi))
    assert abs(np.interp(zi, z, DC) / exact - 1) < 2e-3      # radiation makes the small difference


def test_rd_and_cmb_reference():
    p = [0.3153, 0.6736, 0.02237]                             # Planck 2018 LCDM
    assert abs(C.rd_drag(p) - 147.1) < 0.6
    z, DC, E = C.background("lcdm", p)
    o, zs, rs = C.cmb_obs("lcdm", p, z, DC, E)
    assert abs(zs - 1089.9) < 2.0
    assert abs(o[0] - 1.7502) < 0.01 and abs(o[1] - 301.47) < 0.5


def test_hde_matches_li_equation_matter_only():
    # dOmega/dlna = Omega (1 - Omega)(1 + 2 sqrt(Omega)/c) when radiation is absent
    lna = np.linspace(0, -2, 201)
    om = C.hde_omega(0.3, 0.0, 0.8, lna)
    d = np.gradient(om, lna)
    rhs = om * (1 - om) * (1 + 2 * np.sqrt(om) / 0.8)
    assert np.max(np.abs(d[5:-5] - rhs[5:-5])) < 1e-3


def test_horizon_entropy_order():
    assert 122 < math.log10(C.horizon_entropy(67.5)) < 123
