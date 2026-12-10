import math

import numpy as np

from nprime import pulsar_clock as pc


def test_flywheel_quality_and_power():
    nu, nd = 339.3156925494014, 1.614825689717e-15          # J1909-3744 (NANOGrav 9-yr)
    assert abs(pc.q_factor(nu, nd) - math.pi * nu * nu / nd) < 1
    assert abs(pc.q_factor(nu, nd) - 2 * math.pi * nu * nu / (2 * nd)) / pc.q_factor(nu, nd) < 1e-12
    assert 2.0e27 < pc.edot(nu, nd) < 2.3e27


def test_epochs_weighted_mean():
    mjd = np.array([100.0, 100.1, 100.2, 105.0])
    x = np.array([1.0, 3.0, 2.0, 7.0])
    err = np.array([1.0, 1.0, 1e9, 2.0])
    t, xk, ek = pc.epochs(mjd, x, err)
    assert len(t) == 2 and abs(xk[0] - 2.0) < 1e-6 and abs(ek[0] - 1 / math.sqrt(2)) < 1e-6


def test_white_noise_time_count_exact():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 3000, 300))
    sig = 1e-7
    x = rng.normal(0, sig, len(t))
    lag, S, _ = pc.structure_pairs(t, x)
    span = t.max() - t.min()
    Ts, NT = pc.nt_curve(lag, S, span)
    exact = span * pc.DAY / math.sqrt(2 * math.pi * math.e * 2 * sig * sig)
    assert abs(NT[-1] / exact - 1) < 0.08
    assert abs(pc.growth_exponent(Ts, NT) - 1) < 0.05


def test_caesium_white_fm_closed_form():
    T = 10 * pc.YEAR
    c = pc.CS_RMS ** 2 / pc.CS_TAU
    assert abs(pc.cs_nt(T, grid=200000) / math.sqrt(T / (2 * math.pi * c)) - 1) < 1e-3


def test_flicker_floor_count_is_constant():
    # S(t) = (s t)^2 gives N_T = sqrt(e / 2 pi) / s at every T
    s = 1e-14
    for T in (1e6, 1e9):
        tg = (np.arange(100000) + 0.5) / 100000 * T
        N = math.exp(math.log(T) - np.mean(0.5 * np.log(2 * math.pi * math.e * (s * tg) ** 2)))
        assert abs(N * s / math.sqrt(math.e / (2 * math.pi)) - 1) < 1e-4


def test_out_of_sample_white_is_near_one():
    rng = np.random.default_rng(8)
    t = np.linspace(0, 3000, 400)
    x = rng.normal(0, 1e-7, len(t))
    r = pc.out_of_sample(t, x, np.full(len(t), 1e-7))
    assert 0.8 < r["R"] <= 1.05


def test_thermo_break_temperature_consistent():
    th = pc.thermo(1e14, 3e8, 1e27)
    assert abs(th["T_break"] / pc.T_CMB - 1 / th["eta"]) / (1 / th["eta"]) < 1e-12
