import json
from pathlib import Path

import pytest

from nprime import ceiling_check as cc

EX = Path(__file__).resolve().parents[1] / "docs" / "challenge" / "examples"


def load(name):
    return json.loads((EX / name).read_text())


def test_record_grid_case():
    r = cc.check(load("record-share-grid.json"))
    assert r["valid"] and not r["violation"]
    assert r["Sigma"] == pytest.approx(84.278, abs=1e-3)
    assert r["NT"] == pytest.approx(2.8728, abs=2e-3)
    assert 0.44 < r["share_of_ceiling"] < 0.45
    assert r["route_spread"] < 3e-3


def test_routes_agree_at_same_resolution():
    W = [[0, 2, 0.5], [0.5, 0, 2], [2, 0.5, 0]]
    C = [[0, 1, -1], [-1, 0, 1], [1, -1, 0]]
    import numpy as np
    W = np.array(W, float); C = np.array(C, float)
    a, _ = cc.rows_fourier(W, C, 5.0, 80, "xK")
    b, lost = cc.rows_direct(W, C, 5.0, 80, "xK")
    assert abs(lost) < 1e-10
    assert cc.mutual_info_rows(a) == pytest.approx(cc.mutual_info_rows(b), abs=1e-9)


def test_equilibrium_counter_approaches_F0_from_below():
    r = cc.check(load("record-margin-equilibrium.json"))
    assert r["Sigma"] < 1e-12
    assert 1.13 < r["NT"] < cc.F0


def test_new_record_is_detected_when_record_lowered(monkeypatch):
    monkeypatch.setitem(cc.RECORDS, "K", 1.0)
    r = cc.check(load("record-margin-equilibrium.json"))
    assert r["new_record"] is True and r["violation"] is True
    assert cc.main([str(EX / "record-margin-equilibrium.json")]) == 2


def test_invalid_submissions_rejected():
    bad = dict(load("record-share-grid.json"))
    bad["rates"] = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]  # one-way ring: no reverse jumps
    r = cc.check(bad)
    assert not r["valid"] and any("detailed balance" in p for p in r["problems"])
    bad2 = dict(load("record-share-grid.json")); bad2["currents"] = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    assert not cc.check(bad2)["valid"]
    assert not cc.check({"kind": "other"})["valid"]


def test_relaxation_price_examples():
    r = cc.check(load("relaxation-cycle.json"))
    assert r["lnNT"] == pytest.approx(r["D0"]) and not r["violation"]
    r = cc.check(load("relaxation-lazy.json"))
    assert r["lnNT"] <= r["mean_D"] <= r["D0"]


def test_relaxation_random_chains_never_violate():
    import numpy as np
    rng = np.random.default_rng(7)
    for _ in range(50):
        d = int(rng.integers(2, 6))
        P = rng.dirichlet(np.full(d, 0.5), size=d)
        sub = {"kind": "relaxation", "transition": P.tolist(), "p0": rng.dirichlet(np.full(d, 0.3)).tolist(),
               "steps": int(rng.integers(1, 30)), "start": int(rng.integers(0, 3))}
        assert not cc.check(sub)["violation"]


def test_equilibrium_counterexamples_beat_F0_for_both_readouts():
    for name, lo in (("counterexample-xK.json", 1.1495), ("counterexample-K.json", 1.1466)):
        r = cc.check(load(name))
        assert r["valid"] and r["Sigma"] < 1e-12
        assert r["beats_F0_ceiling"] and r["NT"] > lo
        assert not r["new_record"]
    for name in ("record-equilibrium-K.json", "record-equilibrium-xK.json"):
        r = cc.check(load(name))
        assert abs(r["excess"] - r["record"]) < 2e-4
    assert cc.main([str(EX / "counterexample-xK.json")]) == 0
