import math

import numpy as np

from nprime import life_onset as lo


def test_polymer_network_counts():
    M, food, kind, rx, ry, rz = lo.polymer_network(4)
    assert M == 30 and food.sum() == 6
    # splits: sum_{k=2}^{4} 2^k (k-1) = 4 + 16 + 48 = 68, two directions
    assert len(kind) == 136


def test_raf_with_food_catalyst():
    net = lo.polymer_network(3)
    R = len(net[2])
    # every reaction catalysed by molecule 0 (food) -> everything is a RAF
    ptr = np.arange(R + 1, dtype=np.int64)
    cat = np.zeros(R, np.int32)
    assert lo.maxraf(net, ptr, cat).all()
    # no catalysts -> empty RAF
    ptr0 = np.zeros(R + 1, np.int64)
    assert lo.maxraf(net, ptr0, np.zeros(0, np.int32)).sum() == 0


def test_poisson_binomial_matches_binomial():
    q = lo.poisson_binomial(np.full(10, 0.3))
    assert np.allclose(q, lo.binom_pmf(10, 0.3))


def test_quasispecies_past_threshold_is_shuffle_law():
    L, sigma = 40, 10.0
    C, pbar, x0 = lo.b_C(L, 1.5 * math.log(sigma) / L, sigma)
    assert C < 1e-6 and abs(pbar - 0.5) < 0.05


def test_quasispecies_inside_threshold_is_emergent():
    L, sigma = 256, 10.0
    C, pbar, x0 = lo.b_C(L, 0.95 * math.log(sigma) / L, sigma)
    assert C > 1.0
