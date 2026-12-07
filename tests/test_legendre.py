import math
import gmpy2
from nprime.legendre import bh_constant, _count_task, _offsets_chunk, _class_number, _fund_disc


def test_landau_constant():
    # Hardy-Littlewood constant for n^2 + 1 (OEIS A199401): 1.3728134628...
    assert abs(bh_constant(1)[0] - 1.3728134628) < 1e-9


def test_class_numbers():
    assert _class_number(-3) == 1 and _class_number(-4) == 1 and _class_number(-23) == 3
    assert _fund_disc(2) == -8 and _fund_disc(3) == -3 and _fund_disc(12) == -3


def test_n2_plus_1_count():
    # primes n^2 + 1 below 10^12 (n <= 10^6): 54110 (OEIS A083844)
    assert _count_task((10 ** 6, 1))[1] == 54110


def test_small_offsets():
    R = _offsets_chunk((2, 3000))
    assert R["fail_L"] == 0 and R["fail_O_left"] == 0 and R["fail_O_right"] == 0
    assert R["left_square"] == 0
    assert not any(R["excl_violations"].values())
    # brute-force check of the first values
    for n in range(2, 60):
        p = int(gmpy2.next_prime(n * n))
        assert n * n < p < (n + 1) ** 2
