import math

import numpy as np

from nprime.pillai import (mordell_local_factor, occupancy, run, same_exponent_census, waring_condition)


def test_known_solutions_and_census():
    r = run(quick=True, workers=2)
    h1 = r["H1"]
    # OEIS A074981 (no solution to Pillai's equation), first terms
    assert h1["no_solution"][:12] == [6, 14, 34, 42, 50, 58, 62, 66, 70, 78, 82, 86]
    assert all(c % 4 == 2 for c in h1["no_solution"])
    # Hall example 378661^2 - 5234^3 = 17 and 13^3 - 3^7 = 10 are found
    assert h1["largest_mixed"]["17"][:2] == [str(378661 ** 2), str(5234 ** 3)]
    assert 378661 ** 2 - 5234 ** 3 == 17
    assert h1["reps_by_c"]["10"] >= 1


def test_same_exponent_and_waring():
    rows = same_exponent_census(100)
    assert (27, 3, 3, 8, 3, 2) in rows          # 3^3 - 2^3 = 19
    fails, closest = waring_condition(300)
    assert fails == []


def test_local_factor_mean_one():
    cs = np.arange(2, 2 + 4 * 27 * 25 * 49 * 13, 4)
    f = mordell_local_factor(cs)
    assert abs(f.mean() - 1) < 1e-9
    # cubes mod 9 are 0, +-1: c = 0, 1, 8 mod 9 are favoured 5/3
    f9 = mordell_local_factor(np.arange(9), (9,))
    assert np.allclose(f9, [5 / 3, 5 / 3, 2 / 3, 2 / 3, 2 / 3, 2 / 3, 2 / 3, 2 / 3, 5 / 3])


def test_occupancy_small():
    o = occupancy(C=20000, nbins=3, workers=2)
    assert o["n_represented"] > 0
    for row in o["rows"]:
        assert 0 < row["observed"] < 1 and math.isfinite(row["predicted_local"])
