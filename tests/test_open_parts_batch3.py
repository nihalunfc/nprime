import ast
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "docs" / "results"


def _sigma(n):
    s, p = 1, 2
    while p * p <= n:
        if n % p == 0:
            t, q = 1, 1
            while n % p == 0:
                n //= p; q *= p; t += q
            s *= t
        p += 1
    return s * (n + 1) if n > 1 else s


def test_two_fake_spoofs_satisfy_spoof_equation():
    d = json.loads((RES / "OP9_two_fake_spoofs.json").read_text())
    rows = d["rows"] if isinstance(d["rows"], list) else ast.literal_eval(d["rows"])
    two = [r for r in rows if r["kind"] == "two fakes"]
    assert len(two) >= 2
    for r in rows:
        s, x, y = r["s"], r["x"], r["y"]
        m = s * s
        assert _sigma(m) * (x + 1) * (y * y + y + 1) == 2 * m * x * y * y
        assert int(r["n"]) == m * x * y * y


def test_2sat_unsat_rises_above_threshold():
    from nprime.sat_twin import p_unsat
    lo = p_unsat(400, 0.6, 200)[0]
    hi = p_unsat(400, 1.6, 200)[0]
    assert lo < 0.05 and hi > 0.9


def test_record_formula_close_to_exact_under_motion():
    import numpy as np
    from nprime.record_motion import exact, formula
    om, w = [0.0, 0.7], [0.6, 0.4]
    for N, p in ((60, 0.05), (120, 0.2)):
        e, f = exact(N, p, om, w), formula(N, p, om, w)
        assert abs(f - e) / e < 0.06
