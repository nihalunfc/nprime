import math

import numpy as np

from nprime import second_law as S


def test_accumulation_chain_rule_and_monotone_K():
    rng = np.random.default_rng(0)
    for _ in range(30):
        d = int(rng.integers(2, 7))
        T = S.rand_stochastic(rng, d)
        P = [S.rand_pmf(rng, d)]
        for _ in range(15):
            P.append(P[-1] @ T)
        lnNT, K, res = S.accumulation_identity(np.array(P))
        assert res < 1e-10
        assert np.min(np.diff(K)) > -1e-12


def test_one_shot_record_counterexample():
    P = np.array([[1, 0], [0, 1], [0, 1.0]])
    assert math.isclose(math.exp(S.mi_rows(P[:2])), 2.0)
    assert math.exp(S.mi_rows(P)) < 1.9


def test_sliding_window_never_rises_and_loss_identity():
    rng = np.random.default_rng(1)
    for _ in range(30):
        d = int(rng.integers(2, 7))
        T = S.rand_stochastic(rng, d, sparse=0.5)
        I, P = S.window_counts(S.rand_pmf(rng, d), T, 5, 12)
        assert np.max(np.diff(I)) < 1e-12
        assert abs((I[0] - I[1]) - S.cond_mi_step(P[0:6], T)) < 1e-12


def test_entropy_price_identity():
    from scipy.linalg import expm
    rng = np.random.default_rng(2)
    Wr = S.rand_generator(rng, 5, drive=3.0)
    L = Wr - np.diag(Wr.sum(1))
    p0 = S.rand_pmf(rng, 5)
    ts = 0.3 + 0.1 * np.arange(9)
    P = np.array([p0 @ expm(L * t) for t in ts])
    ds = 1e-5
    Pp = np.array([p0 @ expm(L * (t + ds)) for t in ts])
    Pm = np.array([p0 @ expm(L * (t - ds)) for t in ts])
    dI = (S.mi_rows(Pp) - S.mi_rows(Pm)) / (2 * ds)
    pred = S.sigma(P.mean(0), Wr) - np.mean([S.sigma(p, Wr) for p in P])
    assert pred <= 0
    assert abs(dI - pred) < 1e-4 * max(1.0, abs(pred))


def test_cat_map_period_and_synergy():
    assert S.cat_period(101) == 25
    E = S.exp_composition(quick=True)
    assert abs(E["synergy"]["I_t_XY_check"] - math.log(2)) < 1e-12
    assert E["synergy"]["I_t_X_check"] < 1e-12
