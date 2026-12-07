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


def test_proof_lemmas():
    """Lemma 1 (remainder integral) and Lemma 2 (shift in p) used in the proof of the Lagrange identity."""
    mp.mp.dps = 30

    def I(k, p):
        return mp.quad(lambda x: x ** p * ((1 - x * x) / (1 + x * x)) ** k / (1 + x * x), [0, 1])

    def DN(k, p):
        D, N = [mp.mpf(1), mp.mpf(p)], [mp.mpf(0), mp.mpf(1) / 2]
        for j in range(1, k + 1):
            D.append(p * D[j] + j * j * D[j - 1]); N.append(p * N[j] + j * j * N[j - 1])
        return D, N

    for p in [mp.mpf("2.5"), mp.mpf(6)]:
        D, N = DN(5, p)
        Dm, _ = DN(5, p - 2)
        for k in range(5):
            e = D[k] * K.R(p) - N[k]
            assert abs(e - (-1) ** k * mp.factorial(k) * I(k, p)) < 1e-20
            assert abs(2 * D[k + 1] - (p + 2 * k + 1) * D[k] - (p - 1) * Dm[k]) < 1e-15
            assert abs(2 * (k + 1) * I(k + 1, p) + (p + 2 * k + 1) * I(k, p) - (p - 1) * I(k, p - 2)) < 1e-20
