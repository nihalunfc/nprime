import math

import numpy as np


def test_su3_strong_coupling_plaquette():
    from nprime.su3 import run_plaquette
    p, e = run_plaquette(0.5, L=4, ntherm=20, nmeas=20)
    assert abs(p - 0.5 / 18) < 0.01


def test_poly_runs_match_known_records():
    from nprime.poly_search import _run_len
    from nprime.sieve import is_prime_table
    tab = is_prime_table(200_000)
    buf = np.empty(120, np.int64)
    assert _run_len(np.array([1, 1, 41]), tab, buf) == 40
    assert _run_len(np.array([36, -810, 2753]), tab, buf) == 45


def test_sheet_graph_is_four_regular_torus():
    from nprime.turing_sheet import grid_graph
    indptr, idx = grid_graph(5)
    assert len(indptr) == 26 and len(idx) == 100
    for s in range(25):
        nb = idx[indptr[s]:indptr[s + 1]]
        assert len(set(nb)) == 4 and s not in nb


def test_two_loop_higgs_mass_in_range():
    from nprime.constants_twoloop import run_flow, beta2
    from nprime.emergent_gravity import MT, MPL, SM_IR, VEV
    T = math.log(MPL / MT)
    uv = run_flow(SM_IR, 0, T, beta2)
    uv[4] = 0.0
    lam = run_flow(uv, T, 0, beta2)[4]
    mh = math.sqrt(2 * lam) * VEV
    assert 120 < mh < 135


def test_rfim_prediction_without_disorder():
    from nprime.rfim_onset import predict
    # no disorder: the large-N rule gives the measured N* = 60 at eps = 0.4
    assert abs(predict(0.0, 0.4) - 60) < 5
