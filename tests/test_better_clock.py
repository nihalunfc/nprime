import math

import numpy as np

from nprime.better_clock import (classical_R, counter_law, kernels_classical, analyse, tick_moments,
                                 build_opt, F0)


def test_classical_counter_law_matches_ring_formula():
    cl = counter_law(6, 3.0, classical=True)
    assert abs(cl["R"] - classical_R(6, 3.0)) < 1e-6


def test_classical_count_below_ceiling_and_mass():
    k = kernels_classical(4, 3.0, dt=0.02)
    mu = tick_moments(4, 3.0, 0, classical=True)["mu"]
    res = analyse(k, int(15 * mu / 0.02), M=300)
    assert abs(res["mass_min"] - 1) < 1e-6 and abs(res["mass_max"] - 1) < 1e-6
    assert res["NT_counter"] < res["ceiling"]


def test_tuned_ring_precision():
    # 8-site tuned couplings reach R ~ 35 at sigma = 12 (docs/results/BC1_couplings.json)
    import json, os
    p = os.path.join(os.path.dirname(__file__), "..", "docs", "results", "BC1_couplings.json")
    opt = json.load(open(p))
    J = np.array(opt["8"]["J"])
    st = tick_moments(8, 12.0, opt["8"]["gamma"], Jk=J)
    assert st["R0"] > 30
