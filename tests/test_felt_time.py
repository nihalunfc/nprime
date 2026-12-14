import numpy as np

from nprime.felt_time import entropy_count


def test_entropy_count_uniform():
    assert abs(entropy_count([2.0] * 9) - 9.0) < 1e-9


def test_entropy_count_single():
    assert abs(entropy_count([5.0]) - 1.0) < 1e-12


def test_entropy_count_bounds():
    rng = np.random.default_rng(0)
    for _ in range(50):
        d = rng.exponential(1.0, 12)
        n = entropy_count(d)
        assert 1.0 <= n <= 12.0 + 1e-9
