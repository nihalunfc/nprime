"""Study CP: the sharp counting ceiling C2' is refuted at equilibrium; the rigorous bracket works."""
import json
import math
import os

from nprime.cp_cert import F0, certified

NET = os.path.join(os.path.dirname(__file__), "..", "docs", "results", "CP_counterexample_net.json")


def edges():
    return [tuple(e) for e in json.load(open(NET))["edges"]]


def test_counterexample_K_alone_beats_F0():
    r = certified(None, None, 2.0, 256, edges=edges(), readout="K")
    assert r["Sigma"] < 1e-12                      # detailed balance
    assert r["Ngrid"] > F0 + 0.004                 # rigorous lower bound I(c;K) <= I(t;K)
    assert r["Nup"] >= r["Ngrid"]


def test_counterexample_state_K_beats_F0():
    r = certified(None, None, 1.0, 256, edges=edges(), readout="xK")
    assert r["Ngrid"] > F0 + 0.007


def test_bracket_unbiased_walk_below_F0():
    # symmetric single-channel walk on a 2-state two-channel ring at equilibrium: certified below F0 at T = 2
    E = [(0, 1, 1.0, 1), (1, 0, 1.0, -1), (0, 1, 1.0, 0), (1, 0, 1.0, 0)]
    r = certified(None, None, 2.0, 1024, edges=E, readout="xK")
    assert r["Nup"] < F0 and r["Ngrid"] <= r["Nup"]


def test_cell_term_formula():
    # E_xi D(Poi(L xi) || Poi(L h/2)) = L h (ln2/2 - 1/4)
    import numpy as np
    mu = 0.37
    xs = (np.arange(20000) + 0.5) / 20000 * mu
    b = mu / 2
    val = np.mean(xs * np.log(xs / b) - xs + b)
    assert abs(val - mu * (math.log(2) / 2 - 0.25)) < 1e-6
