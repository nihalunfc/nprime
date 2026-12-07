import math

import numpy as np

from nprime import clay_bsd as B


def _ap(ainvs, ps):
    A = B.coeff_array([str(list(ainvs))])
    return B.ap_table(A, np.array(ps, dtype=np.int64))[0]


def test_ap_11a1():
    # 11a1: y^2 + y = x^3 - x^2 - 10x - 20; a_p from the q-expansion q prod (1-q^n)^2 (1-q^11n)^2
    ap = _ap([0, -1, 1, -10, -20], [2, 3, 5, 7, 11, 13, 17, 19])
    assert list(ap) == [-2, -1, 1, -2, 1, 4, -2, 0]


def test_ap_bad_reduction_and_big_coefficients():
    # 11a2 has a6 = -263580 (several limbs mod small p); split multiplicative at 11 -> a_11 = 1
    assert list(_ap([0, -1, 1, -7820, -263580], [2, 3, 11])) == [-2, -1, 1]
    # a coefficient larger than 2^62 reduces correctly
    big = 2 ** 100 + 7
    A = B.coeff_array([f"[0,0,0,0,{big}]"])
    assert B._mod(A[0, 4], 101) == big % 101
    assert B._mod(B.coeff_array([f"[0,0,0,0,{-big}]"])[0, 4], 101) == (-big) % 101


def test_lvalue_11a1():
    ps = B.primes_upto(200)
    ap = B.ap_table(B.coeff_array(["[0,-1,1,-10,-20]"]), ps)[0]
    # Cremona: L(11a1, 1) = 0.253841860855911
    assert abs(B.lvalue(ap, ps, 11, 0) - 0.253841860855911) < 1e-12


def test_delaunay_limits():
    assert math.isclose(B.delaunay(3, 0), 1 - np.prod([1 - 3.0 ** (1 - 2 * i) for i in range(1, 60)]))
    assert B.delaunay(2, 1) < B.delaunay(2, 0)
