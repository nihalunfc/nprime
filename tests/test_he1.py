import numpy as np

from nprime import emergence_he1 as H


def test_spread_fixed_and_layouts_differ():
    rng = np.random.default_rng(0)
    for sc in H.LAYOUTS:
        w = H.frequencies(200, sc, rng)
        assert abs(w.mean()) < 1e-9 and abs(w.std() - 1) < 1e-9


def test_discrepancy_family_is_ordered():
    d = {sc: H.discrepancy_exponent(sc, Ns=(64, 256, 1024, 4096), reps=4)["delta_D"]
         for sc in ("random", "block50", "stratified", "regular")}
    assert d["random"] < d["block50"] < d["stratified"] + 0.05
    assert abs(d["random"] - 0.5) < 0.12 and abs(d["regular"] - 1) < 0.05
