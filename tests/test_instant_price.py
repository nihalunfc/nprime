import math

import numpy as np

from nprime import instant_price as ip
from nprime import maxent_primes as me


def test_F_endpoints():
    assert abs(ip.F(0.0) - 1.14218) < 2e-4          # the unbiased-counter constant of Q1
    assert abs(ip.F(50.0) - 50 / math.sqrt(2 * math.pi)) < 0.5


def test_second_instant_price():
    lam = ip.F_inv(2.0)
    assert 28.5 < 2 * lam * lam < 29.7


def test_tkur_saturated_by_biased_walk():
    for u in (0.05, 0.4, 0.9):
        A = 1000.0
        S = A * u * math.log((1 + u) / (1 - u))
        assert abs(ip.tkur(S, A) - A * u * u) < 1e-6 * A


def test_ring_clock_above_frontier():
    r = ip.ring_clock([1.5, 0.9, 1.2], [0.3, 0.4, 0.2], 200, G=150)
    assert r["Sigma"] >= ip.frontier(r["NT"], r["A"])


def test_reset_at_least_landauer():
    r = ip.counter_reset(0.3, 2000, G=300)
    assert r["reset"] >= math.log(r["NT"]) - 1e-9


def test_maxent_primes_small():
    pr = me.seg_primes(10 ** 6, 10 ** 6)
    assert len(pr) == 70435
    s = me.stats(pr)
    m = me.stats(me.sieve_model(10 ** 6, 10 ** 6, len(pr) / 10 ** 6, 31, np.random.default_rng(0)))
    assert abs(s["H_gap"] - m["H_gap"]) < 0.03
