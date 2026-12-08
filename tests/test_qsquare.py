import math

import numpy as np

from nprime import qsquare as QS


def test_three_clocks_share_the_subentropy():
    rng = np.random.default_rng(0)
    for d in (2, 5, 16):
        m, se = QS.random_tick_entropy(d, 40000, rng)
        assert abs(m - QS.Q(d)) < 5 * se + 1e-3
        assert abs(QS.ideal_lnNT(d) - QS.phase_mi(np.ones(d), M=256 * d)) < 1e-5
        assert abs((math.log(d) - QS.ideal_lnNT(d)) - 2 * (math.log(d) - QS.Q(d))) < 1e-12
    h, se = QS.haar_clock(64, 300, rng)
    assert abs(h - (math.log(64) - QS.Q(64))) < 5 * se


def test_limits():
    d = 1 << 16
    assert abs(QS.Q(d) - math.log(d) - (QS.GAMMA - 1)) < 1e-4


def test_multipliers_closed_form_and_sum():
    for d in (2, 3, 5, 8):
        assert np.max(np.abs(QS.lam_numeric(d) - QS.lam_closed(d))) < 1e-6
        assert abs(QS.lam_closed(d).mean() - QS.ideal_lnNT(d)) < 1e-12


def test_log_sobolev_identity():
    rng = np.random.default_rng(1)
    for d in (3, 6):
        b = rng.normal(size=d) + 1j * rng.normal(size=d)
        b /= np.linalg.norm(b)
        lhs = QS.Phi(b, 512 * d) - np.sum(QS.lam_closed(d) * np.abs(b) ** 2)
        rhs = QS.rel_entropy_to_fejer(b, 4096 * d) - QS.dirichlet(b)  # log singularity at the Fejer zeros
        assert abs(lhs - rhs) < 1e-3
        assert lhs < 0


def test_margin_and_povm_small_d():
    assert QS.max_margin(3, starts=3, steps=400) < 1e-5
    assert QS.covariant_povm_search(3, 6, 0, steps=800) < QS.ideal_lnNT(3) + 1e-5


def test_price_counter_grows_like_NlnN():
    r8, r16 = QS.min_price(8), QS.min_price(16)
    assert r16["ratio_NlnN"] < r8["ratio_NlnN"] < 4
    assert r16["aSigma"] < 4 * math.pi * 16 ** 2
