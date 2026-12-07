import numpy as np

from nprime import emergence_real as ER


def test_min_of_n_shrinks():
    t = np.linspace(0, 100, 1001)
    p = np.where(t > 5, 1.0, 0.0)
    a, b = ER.min_of_n(t, p, 1), ER.min_of_n(t, p, 10)
    assert b["mean"] < a["mean"] and b["iqr"] < a["iqr"]


def test_fireflies_slope_recovers_power_law():
    rng = np.random.default_rng(0)
    iv = {n: 12 + rng.normal(0, 6 / n, 400) for n in (1, 5, 10, 15, 20)}
    out = ER.fireflies(iv, boot=50)
    assert abs(out["fits_N5_to_20"]["iqr"]["slope"] + 1) < 0.25


def test_twin_neurons_ceiling_and_nstar():
    rng = np.random.default_rng(1)
    T, n = 20000, 40

    def pop(c):
        shared = rng.normal(size=T)
        return np.sqrt(c) * shared + np.sqrt(1 - c) * rng.normal(size=(n, T))

    S, W = pop(0.16), pop(0.01)
    r = ER.twin_neurons(S, W, 2)
    assert 3 < r["ratio_ceiling"] < 5
    assert r["Nstar_2x"] is not None and 10 < r["Nstar_2x"] < 60
    assert ER.twin_neurons(S, W, 4)["Nstar_4x"] is None or ER.twin_neurons(S, W, 4)["Nstar_4x"] > 100
    chi = ER.chi_curve(S, [2, 8, 32], rng, reps=5)
    assert chi[0] > chi[1] > chi[2]
