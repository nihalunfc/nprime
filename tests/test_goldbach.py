import numpy as np

from nprime.goldbach import (goldbach_table, goldbach_window, direct_count, singular_factor,
                             singular_factor_window, hl_integral, C2)
from nprime.sieve import is_prime_table


def test_table_known_values_and_direct():
    G = goldbach_table(200_000)
    assert G[2] == 1 and G[3] == 1 and G[5] == 2          # 4, 6, 10
    assert G[50] == 6 and G[500] == 28                    # 100, 1000
    isp = is_prime_table(200_001)
    for n in (7, 1234, 9999, 54321, 99_999):
        assert int(G[n]) == direct_count(2 * n, isp)


def test_window_matches_table():
    G = goldbach_table(400_000)
    w = goldbach_window(300_000, B=1 << 12)
    assert np.array_equal(w, G[150_000:150_000 + (1 << 12)].astype(np.int64))


def test_singular_factor_window():
    S = singular_factor(60_000)
    assert np.allclose(singular_factor_window(50_000, 5_000), S[50_000:55_000])


def test_hl_close_to_counts():
    G = goldbach_table(2_000_000).astype(float)
    n = np.arange(500_000, 1_000_000)
    HL = C2 * singular_factor(1_000_000)[n] * hl_integral(2.0 * n)
    r = (G[n] / HL).mean()
    assert abs(r - 1) < 0.005


def test_hl_theory_local_algebra_and_sub_poisson():
    import numpy as np
    from nprime.goldbach_theory import predicted_fano, q_table
    ells = [3, 5, 7, 11, 13]
    M = int(np.prod(ells)); m = np.arange(M)
    S = np.ones(M)
    for l in ells:
        S = np.where(m % l == 0, S * (l - 1) / (l - 2), S)
    p, pp = 19, 79
    w = np.ones(M)
    for l in ells:
        w *= ((m - p) % l != 0) * ((m - pp) % l != 0) * (l / (l - 1)) ** 2
    C = np.prod([l * (l - 2) / (l - 1) ** 2 for l in ells])
    Q = np.prod([l / (l - 1) if (pp - p) % l == 0 else 1 - 1 / ((l - 1) * (l - 2)) for l in ells])
    assert abs((w / S).mean() - C * Q) < 1e-12
    F1 = predicted_fano(1e7, 1_000)["F_pred"]
    F2 = predicted_fano(1e7, 100_000)["F_pred"]
    assert 0.3 < F2 < F1 < 1.0


def test_parity_factor_is_the_missing_two():
    from nprime.goldbach_theory import predicted_fano, predicted_fano_sieved
    for X, y in ((1e8, 1_000), (1e10, 20_000)):
        new = predicted_fano(X, y)["F_pred"]
        old = predicted_fano(X, y, parity=False)["F_pred"]
        assert abs((1 - new) - 2 * (1 - old)) < 1e-9          # exactly twice the deficit
        assert abs(new - predicted_fano_sieved(X, y)) < 2e-3  # independent derivation agrees


def test_sieved_model_matches_monte_carlo():
    import math
    import scipy.fft as sf
    from nprime.goldbach import _odd_chunk
    from nprime.goldbach_theory import predicted_fano_sieved
    from nprime.sieve import simple_sieve, primes_between
    X, W, y, z = 10**8, 1 << 18, 2_000, 13
    base = simple_sieve(100)
    ky = (y - 1) // 2 + 1
    A = _odd_chunk(0, ky, base)
    s0 = X // 2 - ky
    q = 2.0 * (s0 + np.arange(W + ky - 1)) + 1
    w = 2.0 / np.log(q)
    for l in primes_between(3, z + 1):
        w = np.where(q % l == 0, 0.0, w * l / (l - 1))
    nh = X // 2 + np.arange(W)
    S = np.ones(W)
    for l in primes_between(3, z + 1):
        S[nh % l == 0] *= (l - 1) / (l - 2)
    rng = np.random.default_rng(7)
    draw = (rng.random(w.size) < w).astype(float)
    nfft = sf.next_fast_len(W + 2 * ky, real=True)
    G = np.rint(sf.irfft(sf.rfft(A, nfft) * sf.rfft(draw, nfft), nfft)[ky - 1: ky - 1 + W])
    mu = (G / S).mean() * S
    F_mc = float(np.mean((G - mu) ** 2 / mu))
    assert abs(F_mc - predicted_fano_sieved(X, y, z)) < 0.03
