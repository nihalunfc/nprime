import math

import numpy as np

from nprime import emergent_gravity as G


def test_annealed_mapping_exact():
    # average purity of sampled random tensor networks = Ising partition-function ratio
    rng = np.random.default_rng(0)
    W, L, D, db = 2, 2, 2, 2
    num, den = [], []
    for _ in range(3000):
        psi = G._rtn_strip(W, L, D, db, rng, normalise=False)
        n = np.vdot(psi, psi).real
        rho = psi @ psi.conj().T
        num.append(np.vdot(rho, rho).real)
        den.append(n * n)
    ann = -math.log(np.mean(num) / np.mean(den))
    assert abs(ann - G._ising_S2(W, L, D, db)) < 0.08


def test_onsager_tension_and_threshold():
    assert abs(G.DC - (1 + math.sqrt(2))) < 1e-12
    assert G.tau_onsager(2.0) == 0.0
    W = np.arange(6, 13, 2)
    S = np.array([G.S2_strip(int(w), 3 * int(w), 6.0) for w in W])
    A = np.vstack([W, np.log(W), np.ones(len(W)), 1.0 / W]).T
    tau = np.linalg.lstsq(A, S, rcond=None)[0][0]
    assert abs(tau - G.tau_onsager(6.0)) < 0.01
    assert G.S2_strip(8, 24, 2.0) < 1e-3          # below D_c the two ends decouple


def test_syk_ground_entropy():
    r = G.r4_syk_largeN(quick=True)
    assert abs(r["s0"] - 0.2324) < 0.003
    assert 0.37 < r["c"] < 0.42


def test_causal_set_ordering_fraction():
    rng = np.random.default_rng(1)
    r = np.mean([G._cs_stats(G._sprinkle(40, 2, rng))[0] for _ in range(40)])
    assert abs(r - 0.5) < 0.03


def test_rg_quasi_fixed_point_forgets():
    r = G.r7_constants(quick=True)
    f = {x["name"]: x["forgotten_nats"] for x in r["rows"]}
    assert f["yt"] > 1 and f["lambda"] > 1 and f["g3"] < 0
