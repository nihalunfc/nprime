import math

import numpy as np

from nprime.time_axioms import (count_r, exp_U1, exp_U2, N_poi, ladder_channel_ticks,
                                rand_channel)
from nprime.time_stress import mi_uniform_rows


def test_r0_is_mutual_information():
    rng = np.random.default_rng(0)
    W = rand_channel(rng, 5, 4)
    assert abs(math.log(count_r(W, 0.0)) - mi_uniform_rows(W)) < 1e-12


def test_data_processing_and_chain_rule():
    U1 = exp_U1(np.random.default_rng(1), 200)
    for r in ["-2.0", "-1.0", "-0.5", "0.0"]:
        assert U1[r]["violations"] == 0
    ce = U1["counterexample"]["4096"]
    for r in ["0.5", "1.0", "2.0"]:
        assert ce[r]["after_merge"] > ce[r]["before"]
    U2 = exp_U2(np.random.default_rng(2), 100)
    assert U2["0.0"]["max_abs_dev_nats"] < 1e-12
    assert U2["1.0"]["max_abs_dev_nats"] > 1e-3
    assert abs(U2["block_example"]["N(Y,Z)"]["0.0"] - 8.0) < 1e-9


def test_event_ceiling():
    assert abs(N_poi(1000) - math.sqrt(1000 / (2 * math.pi)) - 0.376) < 0.01
    for d in (1, 4):
        NT = math.exp(mi_uniform_rows(ladder_channel_ticks(100, d, 1.0)))
        assert NT <= N_poi(100) * (1 + 1e-6)
