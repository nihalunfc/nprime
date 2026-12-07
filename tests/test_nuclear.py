import numpy as np

from nprime import nuclear as Z


def test_endf_float():
    assert Z._f(" 1.555000+1") == 15.55
    assert Z._f("-2.200000-3") == -0.0022
    assert Z._f("") == 0.0


def test_delta3_poisson_and_picket_fence():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.exponential(1, 20000))
    assert abs(Z.delta3(x, 10, nwin=400) - 10 / 15) < 0.08
    assert Z.delta3(np.arange(2000.0), 10) < 1 / 12 + 1e-6      # picket fence: 1/12


def test_rmt_reference_matches_theory():
    rng = np.random.default_rng(1)
    for beta in (1, 2):
        xs = [Z.rmt_sequence(1500, beta, rng) for _ in range(6)]
        s = np.concatenate([np.diff(x) for x in xs])
        assert abs(s.mean() - 1) < 0.01
        r = np.mean([Z.r_ratio(x) for x in xs])
        assert abs(r - Z.R_RATIO[beta]) < 0.01
        d3 = np.mean([Z.delta3(x - x[0], 5, nwin=200) for x in xs])
        assert abs(d3 - Z.delta3_theory(5, beta)[0]) < 0.03


def test_surmise_normalised_mean_one():
    s = np.linspace(1e-6, 8, 200001)
    for beta in (1, 2, 4, 0.5):
        p = np.exp(Z.surmise_logpdf(s, beta))
        assert abs(np.trapezoid(p, s) - 1) < 1e-4
        assert abs(np.trapezoid(s * p, s) - 1) < 1e-4


def test_merge_close():
    assert list(Z.merge_close(np.array([0.0, 1.0, 1.1, 3.0]), 0.2)) == [0.0, 1.05, 3.0]
