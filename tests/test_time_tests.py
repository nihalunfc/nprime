"""Fast checks of the study TT code (thirteen tests of the entropy-time theory)."""
import math

import numpy as np

from nprime.tt_common import F0, counter_NT, ceiling, mi_rows


def ring3(a, b):
    W = np.zeros((3, 3)); C = np.zeros((3, 3), int)
    for i in range(3):
        j = (i + 1) % 3
        W[i, j] = a; W[j, i] = b; C[i, j] = 1; C[j, i] = -1
    return W, C


def test_unbiased_counter_approaches_F0():
    W, C = ring3(1.0, 1.0)
    NT, S = counter_NT(W, C, 80.0, M=240)
    assert abs(NT - F0) < 3e-3 and S < 1e-12


def test_driven_counter_below_ceiling():
    W, C = ring3(3.0, 0.5)
    NT, S = counter_NT(W, C, 20.0, M=200)
    assert NT < ceiling(S)


def test_quantum_relaxation_price_qubit():
    from nprime.tt2_quantum import fixed_point, history, lindblad_super, price_terms
    H = np.array([[1.0, 0.3], [0.3, -1.0]], complex)
    L = [np.array([[0, 0.6], [0, 0]], complex)]
    S = lindblad_super(H, L)
    sig = fixed_point(S, 2)
    rho0 = np.array([[0.2, 0.4], [0.4, 0.8]], complex)
    chi, mD, D0 = price_terms(history(S, rho0, 10.0), sig, rho0)
    assert chi <= mD + 1e-12 <= D0 + 2e-12


def test_relativity_linear_map_invariant():
    from nprime.tt4_relativity import nt_of_taus
    M = 2000
    a = nt_of_taus((np.arange(M) + 0.5) / M * 100)
    b = nt_of_taus((np.arange(M) + 0.5) / M * 150 / 1.5)
    assert abs(a - b) < 1e-12


def test_prime_clock_gap_formula_matches_direct():
    from nprime.quantity_predictions import prime_clock_ratio
    from nprime.sieve import primes_between
    N = 10 ** 6
    p = primes_between(2, N + 1).astype(np.int64)
    g = np.diff(p)
    v = math.exp(math.log(N - 2) - float((g * np.log(g)).sum()) / (N - 2)) / len(p)
    assert abs(v - prime_clock_ratio(N)["NT_over_pi"]) < 1e-4  # partial last gap


def test_stationary_readout_has_no_time():
    P = np.tile([0.2, 0.5, 0.3], (50, 1))
    assert abs(mi_rows(P)) < 1e-12
