"""Study GE1: estimator checks on synthetic data (no network)."""
import datetime as dt
import math

import numpy as np

from nprime import citylights as C
from nprime import monsoon as M
from nprime.geo_data import bt_m15, moon_state


def test_gauss_grade_one_nat():
    # R - ln R = 3 at the one-nat point
    R = 4.5052
    assert abs(M.gauss_C(R) - 1.0) < 1e-3


def test_collective_independent_vs_shared():
    rng = np.random.default_rng(0)
    T, P = 400, 50
    ind = rng.normal(size=(P, T))
    shared = ind + 1.0 * rng.normal(size=T)[None]
    a = M.collective(ind, rng)
    b = M.collective(shared, rng)
    assert abs(a["C"]) < 0.15 and a["G"] < 0.2
    assert b["C"] > 1.0 and b["G"] > 10


def test_onset_rule():
    D, k = M.NDAY, 20
    r = np.zeros((D, k))
    d0 = M.doy(6, 3)
    r[d0:] = 12.0
    r[M.doy(5, 12)] = 5.0   # isolated shower: fails persistence
    r[M.doy(5, 13)] = 5.0
    assert M.onset_day(r) == d0
    assert M.onset_day(r, strict=False) == M.doy(5, 12)


def test_sigma_irreversible():
    rng = np.random.default_rng(1)
    saw = np.tile(np.r_[np.linspace(0, 1, 9), 0], 30) + 0.01 * rng.normal(size=300)
    edges = np.quantile(saw, [0.25, 0.5, 0.75])
    assert M.sigma_irrev(saw, edges, rng) > 0.3
    sym = rng.normal(size=300)
    assert abs(M.sigma_irrev(sym, np.quantile(sym, [0.25, 0.5, 0.75]), rng)) < 0.1


def test_bt_and_moon():
    # 300 K blackbody at 10.763 um is ~9.7 W m-2 sr-1 um-1
    c1, c2, lam = 1.191042e8, 1.4387752e4, 10.763
    L = c1 / (lam ** 5 * (math.exp(c2 / (lam * 300.0)) - 1))
    assert abs(bt_m15(np.array([L]))[0] - 300.0) < 1e-3
    # full moon 21 Jan 2019 (lunar eclipse), new moon 6 Jan 2019
    assert moon_state(dt.datetime(2019, 1, 21, 5), 0, 0)[1] > 0.98
    assert moon_state(dt.datetime(2019, 1, 6, 1), 0, 0)[1] < 0.02


def test_city_coherence_and_broken_power():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 30)) + 0.8 * rng.normal(size=(60, 1))
    c = C.coherence(X, rng)
    assert c["G"] > 1 and 0.2 < c["rho_bar"] < 0.6
    x = np.linspace(0, 5, 200)
    y = 1.1 * x + rng.normal(scale=0.05, size=200)
    assert C.broken_power(x, y)["dBIC"] < 10
    y2 = np.where(x < 2.5, 1.0 * x, 2.5 + 1.6 * (x - 2.5)) + rng.normal(scale=0.05, size=200)
    b = C.broken_power(x, y2)
    assert b["dBIC"] > 10 and abs(b["slope_change"] - 0.6) < 0.1


def test_percolation_and_tau():
    rng = np.random.default_rng(3)
    comp = (rng.random((200, 200)) < 0.40).astype(float) * 50
    lats, _ = C.grid()
    p = C.percolation(comp, lats[:200], [10.0])
    assert 0 < p[0]["P_inf"] < 1
    a = (1 - rng.random(5000)) ** (-1 / 1.05)   # Pareto, tau = 2.05
    assert abs(C.tau_mle(a)[0] - 2.05) < 0.05
