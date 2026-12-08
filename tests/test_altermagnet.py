import math

import numpy as np

from nprime import altermagnet as AM


def test_spin_waves_match_real_space_linearisation():
    for d in (0.0, 0.5):
        c = AM.lsw_check(6, J1=1.0, J2=-0.1, delta=d, K=0.2)
        assert c["max_abs_diff"] < 1e-10 and c["max_imag"] < 1e-10


def test_splitting_is_d_wave():
    k = np.linspace(-3, 3, 13)
    kx, ky = np.meshgrid(k, k)
    wp, wm = AM.lswt(kx, ky, delta=0.4)
    assert np.allclose(wp - wm, AM.splitting(kx, ky, delta=0.4))
    wp0, wm0 = AM.lswt(kx, ky, delta=0.0)
    assert np.allclose(wp0, wm0)


def test_collective_information_estimators():
    rng = np.random.default_rng(0)
    x = np.zeros((3000, 64, 3), np.float32)
    x[:, :, 2] = rng.uniform(-1, 1, (3000, 64))
    eps = np.ones(64)
    assert abs(AM.collective_info_ms(x, eps)) < 0.05          # independent spins: no collective nats
    # Gaussian check: P = N(0, chi v/N), null N(0, v/N) -> C = (chi - 1 - ln chi)/2
    v = rng.normal(0, 2.0, 20000)
    null = rng.normal(0, 1.0, 20000)
    assert abs(AM.gauss_null_C(v, null) - 0.5 * (4 - 1 - math.log(4))) < 0.05


def test_monte_carlo_orders_at_low_T():
    s, e = AM.monte_carlo(6, 0.5, n_samples=200, n_eq=400, thin=2, seed=1)
    m = AM.stag(s, e)
    assert np.abs(m).mean() > 0.6 and abs(m.mean()) < 0.3     # ordered, both domains sampled


def test_bands_read_neel_sign_only_in_altermagnet():
    s, e = AM.monte_carlo(4, 0.6, delta=0.5, n_samples=60, n_eq=300, thin=2, seed=2)
    m = AM.stag(s, e)
    p_am = AM.phi2(s, 4, eta=0.5)
    p_af = AM.phi2(s, 4, eta=0.0)
    assert np.corrcoef(m, p_am)[0, 1] > 0.9
    assert np.abs(p_af).mean() < 0.1 * np.abs(p_am).mean()
    assert abs(np.corrcoef(m, p_af)[0, 1]) < 0.5


def test_snapshot_clock():
    Q = 100
    D = 1 / (2 * Q)
    T = 2 * np.pi
    one = AM.snapshot_NT(1.0, 0.0, D, T, hands=1)
    # one hand, one period: counter law w sqrt(T / 4 pi D) = sqrt(Q) within 15 %
    assert abs(one / math.sqrt(Q) - 1) < 0.15
    assert AM.snapshot_NT(1.0, 0.0, D, 1e4) < 1.05            # long history, fully diffused: one instant
    p = AM.vernier_prediction(1.0, 0.125, D)
    assert abs(p["n_unwrap"] - math.pi * Q / 64 / 4) < 1e-12
