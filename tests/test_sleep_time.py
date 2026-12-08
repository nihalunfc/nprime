import numpy as np

from nprime import sleep_time as ST


def test_time_count_sees_drift_not_noise():
    rng = np.random.default_rng(0)
    n, T, K = 40, 1200, 12
    static = rng.poisson(1.0, (n, T))
    drift_rate = np.exp(np.outer(rng.standard_normal(n), np.linspace(-1, 1, T)))
    drift = rng.poisson(drift_rate)
    i0, _ = ST.decode_mi(static, K, rng, nperm=5)
    i1, _ = ST.decode_mi(drift, K, rng, nperm=5)
    assert abs(i0) < 0.05 and i1 > 0.3 and i1 <= np.log(K) + 1e-9


def test_entropy_production_zero_for_reversible_and_positive_for_ratchet():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 8, 200000)                       # iid: reversible
    edges = np.arange(1, 8) - 0.5
    _, s0 = ST.entropy_measures(x, edges)
    y = np.cumsum(rng.random(200000) < 0.9) % 8           # cycles one way
    _, s1 = ST.entropy_measures(y, edges)
    assert s0 < 0.01 and s1 > 0.5


def test_stretches():
    assert ST.stretches_from_bouts([(0, 130), (200, 250)]) == [(0, 60), (60, 120)]


def test_area_labels():
    assert ST.is_area("hpc") and not ST.is_area("unknown") and not ST.is_area("bla/blv")
