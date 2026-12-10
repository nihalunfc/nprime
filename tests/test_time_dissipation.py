import math

import numpy as np

from nprime.time_dissipation import gauss_irrev, ou_exact_pair_kl, ou_sim


def test_reversible_ou_has_no_irreversibility():
    rng = np.random.default_rng(0)
    x = ou_sim(1.0, 0.0, 0.05, 40_000, rng)
    e = gauss_irrev([x[:, i:i + 1000] for i in range(0, 39_000, 1000)], 1)
    assert abs(e["dv"]) < 2e-3 and abs(e["cv"]) < 2e-3


def test_dv_recovers_exact_pair_kl():
    rng = np.random.default_rng(1)
    x = ou_sim(1.0, 1.0, 0.05, 100_000, rng)
    e = gauss_irrev([x[:, i:i + 1000] for i in range(0, 99_000, 1000)], 5)
    ex = ou_exact_pair_kl(1.0, 1.0, 0.25)
    assert abs(e["dv"] - ex) < 0.1 * ex


def test_scalar_gaussian_is_blind():
    rng = np.random.default_rng(2)
    x = ou_sim(1.0, 2.0, 0.05, 20_000, rng)[:1]
    e = gauss_irrev([x], 1)
    assert abs(e["plugin"]) < 1e-9


def test_decoded_count_is_reversal_invariant():
    from nprime.sleep_time import decode_mi
    rng = np.random.default_rng(3)
    lam = 0.25 * np.exp(0.8 * ou_sim(0.1, 2 * math.pi / 60, 0.05, 1200, rng)[:1] * math.sqrt(0.1))
    X = rng.poisson(np.repeat(lam, 20, 0) * np.linspace(0.5, 1.5, 20)[:, None]).astype(np.int32)
    a = decode_mi(X, 12, np.random.default_rng(5), 2)[1]
    b = decode_mi(X[:, ::-1].copy(), 12, np.random.default_rng(5), 2)[1]
    assert abs(a - b) < 1e-12
