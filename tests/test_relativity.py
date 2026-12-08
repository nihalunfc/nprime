import math

import numpy as np

from nprime import relativity as r


def test_reparam_sandwich_and_inertial_equality():
    a = r.r1_reparam(quick=True)
    assert all(c["sandwich_ok"] and c["below_capacity"] for c in a["cases"])
    assert a["inertial"]["abs_diff"] < 1e-12


def test_free_energy_price_holds_and_equilibrium_has_no_time():
    b = r.r2_free_energy(quick=True)
    assert b["min_gap_free_energy_bound"] > -1e-9
    assert b["min_gap_headroom_bound"] > -1e-9
    assert abs(b["stationary"]["lnNT"]) < 1e-10
    for q in b["qubit"]:
        assert q["lnNT"] <= q["bound"] + 1e-9 and abs(q["lnNT_equilibrium_start"]) < 1e-10


def test_tolman_from_infinity_is_height_independent():
    g = r.r3_gravity(quick=True)
    B = [row["B_tolman_from_infinity"]["NT"] for row in g["rows"]]
    assert max(B) - min(B) < 1e-9
    A = [row["A_local_lab"]["NT"] for row in g["rows"]]
    assert all(x >= y for x, y in zip(A, A[1:]))


def test_memory_hidden_behind_horizon():
    m = r.r6_memory(quick=True)
    for row in m["rows"]:
        assert abs(row["lnNT_with_both_wedges"] - math.log(2)) < 1e-9
        assert row["lnNT_with_Rob"] <= math.log(2) + 1e-9
    assert 0.4 < m["limit_infinite_acc_lnNT"] < 0.55


def test_lattice_bisognano_wichmann():
    l5 = r.r5_lattice(quick=True)
    assert l5["intervals"][-1]["mean_rel_dev_middle_allrange"] < 1e-3
    assert abs(l5["S_log_slope"] - 1 / 3) < 0.03


def test_every_foliation_sees_the_arrow():
    s = r.r7_slices(quick=True)
    assert s["all_monotone"]
