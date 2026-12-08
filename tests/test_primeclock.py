import math

import numpy as np

from nprime import primeclock as pc


def test_whole_history_matches_q1():
    r = pc.whole_history(10 ** 8, checkpoints=[10 ** 7, 10 ** 8], log=lambda *a: None)
    a, b = r["rows"]
    assert a["pi"] == 664579 and b["pi"] == 5761455
    assert abs(b["NT_over_pi"] - 0.7329267970350054) < 1e-9  # value in docs/results/Q1_quantity_of_time.json
    # exact identity: ln pi - ln N_T = KL(cell law || uniform) >= 0, and the Renyi-2 lower bound
    assert b["KL_cells"] > 0 and b["renyi2_bound"] < b["NT_over_pi"] < 1


def test_empty_interval_identity():
    r = pc.window_stats(10 ** 7, 10 ** 6)
    c = pc.empty_interval_identity(r["hist"])
    assert abs(c["direct"] - c["via_empty_intervals"]) < 1e-9


def test_friedlander_goldston_constant():
    fg = pc.friedlander_goldston((10 ** 5,))[0]
    assert abs(fg["constant"] - (1 - pc.GAMMA - math.log(2 * math.pi))) < 1e-3


def test_first_order_and_sieve_bound():
    assert abs(float(pc.first_order(1e9)) - (1 - pc.GAMMA)) < 1e-7
    sb = pc.sieve_bound(4.0)
    assert abs(sb["min_ESlnS"] - 1 / (24 * 16)) < 2e-5 and 0.997 < sb["limsup_NT_over_pi"] < 0.998
