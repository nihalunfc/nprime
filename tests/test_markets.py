"""Study MK1: estimator checks on synthetic data (no network)."""
import numpy as np
import pandas as pd

from nprime import markets as M


def test_episodes_start_and_end():
    idx = pd.date_range("2020-01-01", periods=20)
    d = pd.Series([0, 0, 0.02, 0.015, 0.004, 0.001, 0.001, 0.001, 0, 0] + [0] * 10, index=idx)
    e = M.episodes(d)
    assert len(e) == 1 and e[0]["start"] == "2020-01-03" and e[0]["days"] == 3
    assert abs(e[0]["max_dev"] - 0.02) < 1e-12 and not e[0]["censored"]


def test_halflife_of_exponential_decay():
    idx = pd.bdate_range("2000-01-03", periods=700)
    v = np.ones(700)
    t0 = 400
    v[t0:] = 1 + 9 * np.exp(-np.arange(300) / 20)
    s = pd.Series(v, index=idx)
    h = M.halflife(s, idx[t0])
    # log-vol halfway between ln 10 and ln 1: 1 + 9 e^{-t/20} = sqrt(10) -> t = 20 ln(9/2.162)
    assert abs(h["halflife"] - 20 * np.log(9 / (10 ** 0.5 - 1))) <= 1
    assert abs(h["peak_ratio"] - 10) < 1e-9


def test_lnNT_detects_drift_and_not_noise():
    rng = np.random.default_rng(1)
    K, n = 6, 20
    noise = rng.normal(size=(K * n, 4))
    a, _ = M.lnNT(noise, rng)
    drift = noise + np.repeat(np.arange(K), n)[:, None] * 2.0
    b, _ = M.lnNT(drift, rng)
    assert abs(a) < 0.3 and b > 1.2


def test_poisson_noise_hides_memory():
    # AR(1) signal with 14-day memory plus Poisson counting noise of a 144/day target
    rng = np.random.default_rng(2)
    n, phi = 6000, np.exp(-1 / 14)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + 0.03 * rng.normal()
    counts = rng.poisson(144 * np.exp(x))
    b = pd.Series(np.log(counts / 144), index=pd.date_range("2000-01-01", periods=n))
    ph = M.posthoc({"btc": b}, {"C1": {"windows": [{"G": 1}]}, "C2": {"late": [{"G": 1}], "early": []},
                                 "C3": {"pairs": [{"G_managed": 0, "G_float": 1}]}}, log=lambda *_: None)
    assert 9 < ph["btc"]["tau_corrected"] < 20
