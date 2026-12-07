import math

import numpy as np

from nprime import gapentropy as ge


def test_D_value_and_kerr_identity():
    D = ge.D_constant(N=10**4, K=40)
    assert D["nats"].startswith("0.06960021192197154441178479")
    P = ge._sieve(10**6).astype(float)
    P = P[P > 2]
    C2 = np.exp(np.log(P * (P - 2) / (P - 1) ** 2).sum())
    kappa = math.log(2 * C2) + (np.log((P - 1) / (P - 2)) / (P - 1)).sum()
    assert abs(kappa - math.log(2) - float(D["nats"])) < 1e-9


def test_deficit_equals_entropy_gap():
    g = np.arange(2, 400, 2, dtype=float)
    rng = np.random.default_rng(1)
    P = np.exp(-g / 20) * rng.uniform(0.5, 1.5, g.size); P /= P.sum()
    mu = (g * P).sum(); r = 1 - 2 / mu
    Q = (1 - r) * r ** (g / 2 - 1)
    H = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    gg = np.arange(2, 20000, 2, dtype=float); QQ = (1 - r) * r ** (gg / 2 - 1)
    assert abs(ge.deficit(P, g) - (H(QQ) - H(P))) < 1e-9


def test_bpsw_window_matches_sieve():
    x, W = 10**12, 2 * 10**5
    w = ge.window_bpsw(x, W)
    n = np.arange(x, x + W)
    base = ge._sieve(math.isqrt(x + W) + 1)
    alive = np.ones(W, bool)
    for p in base:
        alive[(-x) % p::p] = False
    pr = n[alive]
    h = np.bincount(np.diff(pr), minlength=4096)
    assert w["count"] == pr.size and (h[:4096] == w["hist"]).all()


def test_first_order_model_increases_towards_D():
    pl = ge._sieve(10**5)
    a, b = ge.model_first(20.0, pl), ge.model_first(200.0, pl)
    assert 0.04 < a < b < 0.0696002
