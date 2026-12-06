from nprime import constmap as CM
from nprime.constants import catalogue


def test_graph_is_consistent():
    ids = {n[0] for n in CM.NODES}
    assert len(ids) == len(CM.NODES)
    for a, b, t, lab, text, ev in CM.EDGES:
        assert a in ids and b in ids and t in CM.TYPES and text
    for n in CM.NODES:
        assert n[3] in CM.KINDS and n[6] and n[7]


def test_catalogue_symbols_exist():
    syms = {c["sym"] for c in catalogue()}
    for n in CM.NODES:
        if n[5]:
            assert n[5] in syms, n[5]


def test_thermal_and_koide():
    th = CM._thermal()
    assert abs(th["sigma"] - th["sigma_si"]) / th["sigma_si"] < 1e-12
    assert abs(th["cmb_n_per_cm3"] - 410.7) < 0.5
    k = CM._koide({"mμ/me": {"value": 206.7682827}, "mτ/me": {"value": 3477.23, "unc": 0.23}})
    assert abs(k["value"] - 2 / 3) < 3 * k["unc"]
