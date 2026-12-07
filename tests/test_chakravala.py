import math

from nprime import chakravala as ck


def test_three_methods_agree_and_L1():
    for d in range(2, 1500):
        if math.isqrt(d) ** 2 == d:
            continue
        x, y, steps, _ = ck.chakravala(d)
        xr, yr, R = ck.rcf_solution(d)
        xb, yb, _ = ck.bhaskara(d)
        assert (x, y) == (xr, yr) == (xb, yb)
        q = ck.rcf(d)
        S = ck.removed(q) * (1 if len(q) % 2 == 0 else 2)
        assert steps + 1 == R - S, d


def test_bhaskara_61_and_scan():
    x, y, B = ck.bhaskara(61)
    assert (x, y) == (1766319049, 226153980)
    T = ck.scan(2, 20001)
    assert T["ok"].all()
    res = ck.analyse(T, 20000)
    for r in ("1", "3", "7"):
        b = res["bhaskara_primes"][r]
        assert b["n"] == b["midpoint"]
    assert abs(res["pooled"][-1]["C_over_R"] - ck.TAU) < 2e-3
