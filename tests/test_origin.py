import math

import numpy as np

from nprime import origin


def test_seriation_line_and_loop():
    rng = np.random.default_rng(0)
    r = origin.o1_order(rng, quick=True)
    assert r["gas"]["tau_motion"] > 0.99
    assert r["gas"]["arrow_from_entropy_correct"]
    assert r["periodic"]["closure"] < 2 and r["periodic"]["tau_loop"] > 0.9


def test_jacobi_time_and_janus_convexity():
    sim = origin.nbody_janus(np.random.default_rng(7), n=5, T=4.0, quick=True)
    d = origin.o2_duration(sim)
    assert d["max_rel_error"] < 1e-3
    j = origin.o3_janus(sim, np.random.default_rng(1))
    assert j["convex_fraction"] == 1.0
    assert j["lagrange_jacobi_median_rel_err"] < 1e-3


def test_records_union_and_bounds():
    N, p = 80, 0.05
    one = origin._NT_records(N, p)
    four = origin._NT_records(N, 1 - (1 - p) ** 4)
    assert one < four < one ** 4 and four <= N + 1
    # p = 1: every tick distinguishable
    assert abs(origin._NT_records(30, 1.0) - 31) < 1e-9


def test_global_time_without_local_time():
    r = origin.o5_local_global(np.random.default_rng(2), quick=True)
    assert abs(r["bell"]["holevo_global"] - math.log(2)) < 1e-9
    assert r["bell"]["max_change_local_state"] < 1e-12
    assert abs(r["mc_check"]["NT_mc"] - r["mc_check"]["NT_exact"]) / r["mc_check"]["NT_exact"] < 0.05
