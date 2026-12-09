import math

from nprime import primeclock_check as pck


def test_check_pipeline_small(tmp_path):
    r = pck.run(out=str(tmp_path), upto=4e8, log=lambda *a: None)
    rows = {int(x["N"]): x for x in r["rows"]}
    assert rows[10 ** 8]["pi"] == 5761455
    assert abs(rows[10 ** 8]["NT_over_pi"] - 0.7329267970350054) < 1e-9
    # every exact value sits above the limit e^(gamma-1) and the order-3 law is closer than first order
    for x in r["rows"]:
        assert x["deficit"] > 0
    big = rows[4 * 10 ** 8]
    assert abs(big["off_hl3"]) < abs(big["off_first"])
    assert r["shells"] and all(s["gaps"] > 0 for s in r["shells"])
    assert (tmp_path / "fig_primeclock_1e13.png").exists()


def test_registered_values():
    assert abs(pck.LIMIT - math.exp(pck.GAMMA - 1)) < 1e-15
    m, h = pck.P9[1e12]
    assert abs(m - 0.7096) < 1e-4 and abs(h - 0.0009) < 1e-4
