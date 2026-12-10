import math

import numpy as np

from nprime.living_clocks import (analyse_individual, calibrated_brownian_S, mi_corrected, nt_model,
                                  population_counts)
from nprime.quantity_predictions import NT_unwrapped_phase, NT_wrapped_phase


def test_nt_model_matches_prediction_note():
    tc = 166.0
    D = 1 / (4 * math.pi ** 2 * tc)
    for T in (3, 10):
        assert abs(nt_model(T, 1e-6, D, False) / NT_unwrapped_phase(T, tc) - 1) < 0.02
        assert abs(nt_model(T, 1e-6, D, True) / NT_wrapped_phase(T, tc) - 1) < 0.02


def test_calibrated_brownian_matches_monte_carlo():
    rng = np.random.default_rng(0)
    n, k = 120, 30
    g = calibrated_brownian_S(n, k)
    t = np.arange(n, dtype=float)
    acc = np.zeros(k)
    for _ in range(3000):
        x = np.cumsum(rng.standard_normal(n))
        b, a = np.polyfit(t, x, 1)
        x = x - (a + b * t)
        acc += [np.mean((x[j:] - x[:-j]) ** 2) for j in range(1, k + 1)]
    assert np.max(np.abs(acc / 3000 / g - 1)) < 0.05


def test_mi_permutation_baseline_near_zero():
    rng = np.random.default_rng(1)
    lab = np.repeat(np.arange(10), 30)
    I, raw = mi_corrected(lab, rng.integers(0, 8, len(lab)), nperm=30, rng=rng)
    assert raw > 0.05 and abs(I) < 0.05


def test_pipeline_recovers_period_and_forgets_days():
    rng = np.random.default_rng(2)
    b = 1 / 48
    phases, starts = [], []
    for _ in range(30):
        phi = np.cumsum(b + math.sqrt(2 * 0.002 * b) * rng.standard_normal(48 * 9))
        r = analyse_individual(np.cos(2 * np.pi * phi) + 0.3 * rng.standard_normal(len(phi)), 48)
        assert r["rhythmic"] and abs(r["period"] - 48) < 4
        phases.append(r["phase"])
        starts.append(r["edge"])
    pop = population_counts(phases, starts, 48, [1, 6])
    assert pop[1]["counter"] > 1.5 * pop[1]["phase"]
