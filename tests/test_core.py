import numpy as np
import sympy

from nprime.sieve import prime_pi, pi_checkpoints, primes_between, is_prime_array
from nprime.known import PI_POW10
from nprime.layouts import ulam_xy
from nprime.formulas.counting import lucy_pi
from nprime.formulas import generators as G


def test_pi_small_matches_sympy():
    for x in [0, 1, 2, 3, 10, 97, 1000, 2**21 - 1, 2**21, 2**21 + 1, 10**6 + 3]:
        assert prime_pi(x) == sympy.primepi(x)


def test_pi_powers_of_ten():
    got = pi_checkpoints([10**k for k in range(1, 9)])
    assert all(got[10**k] == PI_POW10[k] for k in range(1, 9))


def test_primes_between_window():
    p = primes_between(999_000, 1_001_000)
    assert all(sympy.isprime(int(q)) for q in p)
    assert len(p) == sympy.primepi(1_000_999) - sympy.primepi(998_999)


def test_miller_rabin_64bit():
    v = np.array([2**61 - 1, 2**61 + 1, 10**18 + 9, 561, 1, 0, 2], dtype=np.int64)
    assert is_prime_array(v).tolist() == [sympy.isprime(int(a)) and a > 1 for a in v]


def test_lucy_agrees():
    assert lucy_pi(10**7) == PI_POW10[7]


def test_ulam_first_ring():
    x, y = ulam_xy(np.arange(1, 10, dtype=np.int64))
    assert list(zip(x, y)) == [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def test_euler_first_failure():
    v = G.euler(41)
    ok = is_prime_array(v)
    assert ok[:40].all() and not ok[40] and v[40] == 41 * 41


def test_willans_exact():
    assert G.willans(8).tolist() == [2, 3, 5, 7, 11, 13, 17, 19]
