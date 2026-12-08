import math

import numpy as np

from nprime import emergence_theory as G


def test_ledger_exact_ising():
    s, E, idx = G.ising_states(4)
    for T in (1.5, 2.269, 4.0):
        r = G.ising_ledger(T, s, E, idx)
        assert r["ledger_ok"] and r["level1_ok"] and r["level2_ok"]
        assert abs(r["TC"] - (r["TC_blocks"] + r["TC_between"])) < 1e-9


def test_product_has_no_collective_information():
    # independent spins: CW with K = 0 is exactly the shuffle null
    assert abs(G.cw_C(200, 0.0)) < 1e-10


def test_grades_curie_weiss():
    chi = 1 / (1 - 0.8)
    assert abs(G.cw_C(20000, 0.8) - 0.5 * (chi - 1 - math.log(chi))) < 0.01
    m = G.cw_mstar(1.2)
    assert abs(G.cw_C(20000, 1.2) / 20000 - G.rate_binary(m)) < 0.002


def test_x1_constant():
    assert abs(G.x1_of_lambda(2.0) ** 2 - 0.8417) < 2e-3
    assert abs(G.x1_of_lambda(1.0) ** 2 - 0.8417 / 2) < 2e-3


def test_log_conv_matches_direct():
    m, lw = G.block_logw(6, 1.3)
    lg = G._norm_log(lw)
    M, lc = G.log_conv_power(m, lg, 4)
    cur = lg.copy()
    for _ in range(3):
        new = np.full(len(cur) + len(lg) - 1, -np.inf)
        for i, a in enumerate(cur):
            new[i:i + len(lg)] = np.logaddexp(new[i:i + len(lg)], a + lg)
        cur = new
    assert np.max(np.abs(cur - lc)) < 1e-4


def test_quick_run(tmp_path):
    r = G.run(str(tmp_path), quick=True, log=lambda *a: None)
    assert all(x["ledger_ok"] for x in r["ledger"]["rows"])
    assert r["hierarchy"]["blocks"][-1]["Gc"] < r["hierarchy"]["blocks"][0]["Gc"]
