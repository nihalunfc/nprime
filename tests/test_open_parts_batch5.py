import math

import numpy as np


def test_weyl_formula_matches_exponents():
    from nprime.singularity_weyl import W_of_u, W_of_p
    for u in (1.0, 1.7, 3.2, 10.0):
        D = 1 + u + u * u
        p = (-u / D, (1 + u) / D, u * (1 + u) / D)
        assert abs(sum(p) - 1) < 1e-12 and abs(sum(x * x for x in p) - 1) < 1e-12
        assert abs(W_of_p(p) - float(W_of_u(u))) < 1e-9
    assert abs(float(W_of_u(1.0)) - 192.0) < 1e-9


def test_packet_count_matches_two_hand_grid():
    from nprime.altermagnet import snapshot_NT
    from nprime.altermagnet_packets import count_mc
    D = 1 / 600
    ex = snapshot_NT(1.0, 0.1, D, 200.0)
    mc, _ = count_mc([1.05, 0.95], D, 200.0, S=1500)
    assert abs(mc / ex - 1) < 0.05
