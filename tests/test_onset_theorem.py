import math

from nprime import onset_theorem as O


def test_twin_identity_curie_weiss_and_potts():
    _, lw0, T = O.cw_base(400)
    kab, kba, rhs = O.expfam_kl(lw0, T, 1.05, 0.95)
    assert abs(kab + kba - rhs) < 1e-10 * rhs
    u, g = O.potts_base(120)
    kab, kba, rhs = O.potts_kl(u, g, 120, 0.02)
    assert abs(kab + kba - rhs) < 1e-10 * rhs


def test_cw_limit_constants():
    C = O.cw_constants()
    assert abs(C["c_kl"] - 0.8417) < 2e-4
    assert abs(C["c_twin4"] - 3.5847) < 2e-3
    assert abs(C["kl_over_twin"] - 0.2348) < 2e-4


def test_cw_finite_converges_to_limit():
    x = 0.9174406
    d4, d6 = O.cw_finite_D(10 ** 4, x), O.cw_finite_D(10 ** 6, x)
    assert abs(d6 - 1) < abs(d4 - 1) < 0.03 and abs(d6 - 1) < 0.004


def test_potts_two_state_constant():
    assert abs(O.potts_ln_r_exact() - 0.11885) < 1e-4
    assert abs(O.potts_limit_D(6.7848, O.potts_ln_r_exact()) - 1) < 1e-3
