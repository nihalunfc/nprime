import mpmath as mp

from nprime import kerala as K


def test_madhava_corrections_are_convergents():
    sym, fs = K.symbolic(6)
    assert all(sym["madhava_match"]) and all(sym["krishnachandran_f4_f5_match"])
    assert sym["all_constant_ok"]


def test_remainder_and_diagonal():
    mp.mp.dps = 160
    assert abs(K.R(9) + K.R(11) - mp.mpf(1) / 10) < mp.mpf(10) ** -50
    r = K.E(40, 40) / K.diag_law(40)
    assert abs(40 * (1 - r) - 1 / (8 * 2 ** 0.5)) < 2e-3


def test_lagrange_identity_small():
    assert K.lagrange_identity(30)["ok"]


def test_rate_phi_derivative():
    mp.mp.dps = 30
    for lam in [0.5, 2, 7]:
        assert abs(mp.diff(K.rate_phi, lam) - mp.asinh(2 / mp.mpf(lam))) < 1e-20
