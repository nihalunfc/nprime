import math

import numpy as np

from nprime import brain_onset as BO


def test_logistic_fit_finds_a_step():
    rng = np.random.default_rng(0)
    t = np.arange(0, 600, 5.0)
    y = 0.2 + 0.8 / (1 + np.exp(-(t - 300) / 4)) + 0.05 * rng.standard_normal(len(t))
    f = BO.logistic_fit(t, y)
    assert abs(f["t0"] - 300) < 10 and f["rise_10_90"] < 40 and f["dBIC"] > 10


def test_ramp_is_not_called_abrupt():
    rng = np.random.default_rng(1)
    t = np.arange(0, 600, 5.0)
    y = t / 600 + 0.05 * rng.standard_normal(len(t))
    f = BO.logistic_fit(t, y)
    assert f["rise_10_90"] > 60 or f["dBIC"] < 10


def test_independent_areas_have_unit_variance_ratio():
    rng = np.random.default_rng(2)
    B = (rng.random((60, 20000)) < 0.2).astype(np.int8)
    blk = [np.arange(0, 20), np.arange(20, 40), np.arange(40, 60)]
    lr, lb = BO.lnR(B, blk)
    assert abs(lr) < 0.05 and all(abs(x) < 0.05 for x in lb)
    Cp, Cg = BO.brain_C(B, blk, rng)
    assert abs(Cp) < 0.02 and Cg < 0.01


def test_shared_updown_state_raises_brain_order_and_bimodality():
    rng = np.random.default_rng(3)
    up = rng.random(20000) < 0.5
    p = np.where(up, 0.4, 0.02)
    B = (rng.random((60, 20000)) < p).astype(np.int8)
    blk = [np.arange(0, 20), np.arange(20, 40), np.arange(40, 60)]
    Cp, Cg = BO.brain_C(B, blk, rng)
    assert Cp > 1
    pytest = __import__("pytest")
    pytest.importorskip("diptest")    # optional extra [brain]; installed in the brain-onset workflow
    assert BO.bimodality(B.sum(0).astype(float))["bimodal"]


def test_thinning_matches_rates():
    rng = np.random.default_rng(4)
    X = rng.poisson(2.0, (5, 50000))
    Y = BO.thin_to(X, np.full(5, 10.0), 0.05, rng)   # 2 spikes/bin at 50 ms = 40 Hz -> 10 Hz
    assert np.allclose(Y.sum(1) / (Y.shape[1] * 0.05), 10.0, rtol=0.03)


def test_area_labels():
    assert BO.is_area("MOs") and BO.is_area("CA1")
    assert not BO.is_area("fiber tracts") and not BO.is_area("root") and not BO.is_area("alv")
