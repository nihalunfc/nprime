import math

import numpy as np

from nprime import clockdata as C


def test_gaussian_nt_matches_numeric_and_law_L1():
    # counter with drift J = 1 and diffusion D: S(t) = 2 D t, law L1 gives sqrt(T / 4 pi D)
    T, D = 200.0, 0.01  # boundary correction is O(sqrt(D T)/T), 1e-14 for real clocks
    lag = np.logspace(-3, math.log10(T), 400)
    nt = C.nt_gaussian(T, lag, 2 * D * lag)
    exact = C.nt_exact_check(T, lambda t: np.sqrt(2 * D * t), grid=3000)
    assert abs(nt / exact - 1) < 0.015
    assert abs(nt / math.sqrt(T / (4 * math.pi * D)) - 1) < 0.02


def test_structure_function_random_walk():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 1, 200000))
    S = C.structure(x, np.array([1, 10, 100]))
    assert np.allclose(S, [1, 10, 100], rtol=0.05)


def _rows_from(traces):
    rows = []
    for tr in traces:
        for d, tau in tr:
            rows.append([d, 0.0, tau, 0, 0, 0, 0, 0, 2])
        rows[-1][2] = 0.0
        rows.append([0, 0, 0, 0, 0, 0, 0, 1, 0])
    return rows


def test_split_traces_layout():
    rows = _rows_from([[(16.0, 0.02), (16.0, 0.03), (-8.0, 0.01)], [(8.0, 0.05), (8.0, 0.0)]])
    tr = C.split_traces(rows)
    assert len(tr) == 2
    assert np.allclose(tr[0], [[0.02, 16.0], [0.03, -8.0]])
    assert np.allclose(tr[1], [[0.05, 8.0]])


def test_randomness_of_known_steppers():
    rng = np.random.default_rng(3)
    # Poisson stepper (one exponential stage per 8 nm step): r = 1; two equal stages: r = 1/2
    for k, want in ((1, 1.0), (2, 0.5)):
        traces = []
        for _ in range(400):
            n = 60
            tau = rng.gamma(k, 0.01 / k, n)
            traces.append(np.column_stack([tau, np.full(n, 8.0)]))
        e = C.motor_estimates(traces)
        assert abs(e["r"] - want) < 0.08 and abs(e["r_iid"] - want) < 0.08


def test_tur_holds_for_model_counter():
    # biased random walk of 8 nm steps with forward/back rates kf, kb: r * dmu >= 2 with dmu = ln(kf/kb)
    kf, kb = 100.0, 5.0
    r = (kf + kb) / (kf - kb)
    assert r * math.log(kf / kb) >= 2


def test_gaussian_counter_two_instants():
    # the paper's counter reaches N_T = 2 at about 29 nats; N_T -> sqrt(q / 4 pi) for large q
    q2 = C.q_for_two_instants()
    assert 28.5 < q2 < 29.7
    assert abs(C.nt_counter_q(1024.0) / math.sqrt(1024 / (4 * math.pi)) - 1) < 0.05
