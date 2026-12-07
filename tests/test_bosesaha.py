import math

import numpy as np
import sympy

from nprime.bosesaha import A_shape, condensed_mean, factor_stats, fd_fit


def _brute(x):
    N = np.zeros(64, int); s3 = np.zeros(64, int); s2 = np.zeros(64, int); Nsq = np.zeros(64, int)
    for n in range(2, x + 1):
        f = sympy.factorint(n); o = sum(f.values())
        N[o] += 1; s3[o] += f.get(3, 0); s2[o] += f.get(2, 0)
        if max(f.values()) == 1:
            Nsq[len(f)] += 1
    return N, s2, s3, Nsq


def test_factor_stats_exact():
    x = 30000
    S = factor_stats(x, seg=4096)
    N, s2, s3, Nsq = _brute(x)
    assert (S["N"] == N).all()
    assert (S["sumnu"][:, 0] == s2).all() and (S["sumnu"][:, 1] == s3).all()
    assert (S["Nsq"] == Nsq).all()


def test_bijection_odd_part():
    # {n <= x : Omega(n) = k}  <->  {m odd : m / 2^Omega(m) <= x / 2^k, Omega(m) <= k}
    x, k = 5000, 7
    lhs = sum(1 for n in range(2, x + 1) if sum(sympy.factorint(n).values()) == k)
    rhs = 0
    for m in range(1, x + 1, 2):
        om = sum(sympy.factorint(m).values()) if m > 1 else 0
        if om <= k and m * 2 ** (k - om) <= x:
            rhs += 1
    assert lhs == rhs


def test_condensed_limit():
    assert abs(condensed_mean(3, 1e300) - 2.0) < 0.02
    assert abs(condensed_mean(5, 1e300) - 2 / 3) < 0.01
    assert A_shape(1.0) == 0.0


def test_fd_fit_recovers():
    ps = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29], float)
    f = 1 / ((ps / 4.0) ** 1.3 + 1)
    r = fd_fit(ps, f)
    assert abs(r["P"] - 4.0) < 1e-6 and abs(r["beta"] - 1.3) < 1e-6


def test_shell_counts_match_brute():
    from nprime.bosesaha import shell_counts
    lnY, A, B = shell_counts(200.0, nb=2000)
    brute = 0
    for m in range(1, 200 * 2 ** 14, 2):  # (3/2)^Omega <= 200 forces Omega <= 13
        om = sum(sympy.factorint(m).values()) if m > 1 else 0
        if m <= 200 * 2 ** om:
            brute += 1
    assert A[-1] == brute
