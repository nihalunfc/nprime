import numpy as np
from nprime import lab_protocols as lp


def test_bell_counts():
    a, h, alone, s = lp.counts(lp.werner(1.0))
    assert abs(a - np.log(2)) < 1e-12 and abs(h) < 1e-12 and abs(alone) < 1e-12 and abs(s + np.log(2)) < 1e-12


def test_threshold_and_bounds():
    for v in np.linspace(0, 1, 11):
        a, h, _, s = lp.counts(lp.werner(v))
        assert abs(a - (h - s)) < 1e-10          # ln N_T^{A|B} = H(E|B) - S(A|B)
    for r in lp.analogue_unruh():
        assert r['lnNT'] <= r['bound'] + 1e-12
    for r in lp.trap_price(n_traj=200):
        assert r['lnNT'] <= r['bound'] + 1e-9
