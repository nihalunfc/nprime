"""Fast checks for phase 7D (practical.py); no zeta zeros needed."""
import math

import numpy as np

from nprime import practical as P
from nprime.sieve import is_prime_table


def test_miller_rabin_matches_sieve():
    isp = is_prime_table(5000)
    assert all(P.miller_rabin(n) == bool(isp[n]) for n in range(5000))


def test_erdos_turan_is_golomb():
    for p in (5, 7, 11, 13, 17):
        assert P.max_coincidence(P.erdos_turan(p)) == 1


def test_zc_composite_law():
    # worst cross-correlation = 1/sqrt(smallest prime factor) for composite N, 1/sqrt(N) for prime N
    assert abs(P.zc_worst_cross(31) - 1 / math.sqrt(31)) < 1e-9
    assert abs(P.zc_worst_cross(35) - 1 / math.sqrt(5)) < 1e-9


def test_reed_solomon_needs_a_field():
    assert P.rs_erasure_failure(31, trials=50) == 0.0
    assert P.rs_erasure_failure(35, trials=50) > 0.5


def test_crt_unique_for_coprime():
    sol = P.crt_solve([3 % 7, 3 % 11, 3 % 13], (7, 11, 13), 1001)
    assert sol.tolist() == [3]


def test_uniform_bank_is_orthogonal():
    assert P.bank_worst_cross(np.arange(16) * 2 * np.pi)[0] < 1e-9
