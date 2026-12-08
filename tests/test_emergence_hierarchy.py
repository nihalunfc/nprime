import math

import numpy as np

from nprime import emergence_hierarchy as H


def test_ferro_blocks_obey_rule_exactly():
    # GHS => strictly sub-Gaussian => G_c = n / Var(M) for any ferromagnetic Ising block
    for edges, n in ((H.lattice_edges(3), 9), (H.er_edges(10, 0.4), 10)):
        for beta in (0.2, 0.5):
            m, lg = H.ising_block_law(n, edges, beta)
            t = H.theorem_threshold(m, lg, n)
            assert t["strict_subgaussian"] and abs(t["ratio"] - 1) < 1e-6


def test_leptokurtic_blocks_order_early():
    m, lg = H.bc_block_law(8, 0.5, 3.5)          # dilute spin-1 blocks, negative lambda
    t = H.theorem_threshold(m, lg, 8)
    assert t["lam"] < 0 and t["ratio"] < 0.9


def test_cw_block_reduces_to_single_transition():
    m, lg = H.cw_block_law(200, 0.5)
    t = H.theorem_threshold(m, lg, 200)
    assert abs(t["G_lin"] - 0.5) < 0.01


def test_oscillator_threshold_limits():
    th = H.kuramoto_thresholds(1e6)               # rigid clusters: K2 -> 2 D2
    assert abs(th["full"] - 0.2) < 1e-3 and abs(th["phase_only"] - 0.2) < 1e-3
    th = H.kuramoto_thresholds(2.5)
    assert th["full"] < th["phase_only"] < th["rigid"]
    assert abs(H.growth_rate(2.5, th["full"])) < 1e-9


def test_nested_ledger_and_chain():
    r = H.nested_model(3, 4, 1.2, 0.7)
    assert r["ledger"] <= r["TC"] + 1e-9
    assert abs(r["budget_sum"] - r["TC"]) < 1e-8
    assert all(c <= b + 1e-9 for c, b in zip(r["C"], r["b"]))


def test_ordered_cap_binary_tree():
    r = H.nested_model(2, 6, 3.0, 1.0)           # strongly ordered, k = 2: C <= ln 2 < 1 nat
    assert max(r["C"]) <= math.log(2) + 1e-9


def test_hs_integral_matches_direct_convolution():
    from scipy.special import logsumexp
    m, lg = H.ising_block_law(9, H.lattice_edges(3), -0.4)
    n, K = 9, 12
    lc = lg.copy()
    for _ in range(K - 1):
        lc = H._lconv(lc, lg)
    S = np.arange(-n * K, n * K + 1, 2).astype(float)
    G_lin = H.theorem_threshold(m, lg, n)["G_lin"]
    for x in (0.8, 1.3, 1.8):
        G = x * G_lin
        lp = lc + G * S ** 2 / (2 * K * n)
        p = np.exp(lp - logsumexp(lp))
        direct = math.sqrt((p * S ** 2).sum()) / (K * n)
        assert abs(direct - H.finite_K_order(m, lg, n, K, [G])[0]) < 1e-4
