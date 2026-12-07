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
    assert 0.5 < F2 < F1 < 1.0
