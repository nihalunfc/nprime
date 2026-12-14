import math

import numpy as np

from nprime import time_stress as ts
from nprime import time_rerun as tr


def test_arrow_floor_value():
    assert abs(ts.arrow_floor(0.9) - 0.8 * math.log(9)) < 1e-12


def test_arrow_floor_on_random_chains():
    rng = np.random.default_rng(0)
    for _ in range(30):
        P = ts.rand_chain(rng, 3, 0.5)
        S, a = ts.path_tv_sigma(P, 3)
        if a > 0.5:
            assert S >= ts.arrow_floor(a) - 1e-9


def test_relaxation_price():
    R = ts.exp_relaxation(quick=True, log=lambda *a: None)
    assert R["viol_meanD"] == 0 and R["viol_D0"] == 0


def test_counter_unbiased_below_F0():
    W, C = ts.ring(3, 1.0, 1.0)
    NT, S, J, D = ts.counter_NT(W, C, 40, M=160)
    assert 1.12 < NT < ts.F0 and S < 1e-12


def test_records_kinds():
    stamped = ts.records_NT(200, 0.5, 0.1, "stamped")
    marks = ts.records_NT(200, 0.5, 0.0, "marks")
    fading = ts.records_NT(200, 0.5, 0.1, "marks")
    assert stamped > 30 > marks > fading


def test_rerun_constants():
    assert abs(tr.r1_counter_constant()["F0"] - 1.14218) < 2e-5
    r = tr.r5_maxent_constant()
    assert abs(r["E_SlnS"] - r["one_minus_gamma"]) < 1e-10
