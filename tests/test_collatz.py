import math

import numpy as np

from nprime import collatz as C


def test_sigma_table_known_values():
    s = C.sigma_table(100)
    # T-map steps: 27 needs 70 (shortcut), 7 needs 11, 2 needs 1
    assert s[2] == 1 and s[7] == 11 and s[27] == 70


def test_theta_three_halves_is_collatz():
    p = 3 * C.Q // 2
    for n in range(1, 2000, 2):
        assert (p * n + C.Q - 1) // C.Q == (3 * n + 1) // 2


def test_trivial_two_cycles_exact():
    for p in (int(1.9 * C.Q) | 1, int(1.97 * C.Q) | 1, int(1.5 * C.Q) + 1):
        label, dist, first, mins, lens, nc = C.theta_fates(5000, p, C.Q, 10**15, 100000)
        found = sorted(int(m) for m, L in zip(mins, lens) if L == 2)
        lim = C.Q / (2 * C.Q - p)
        expect = [n for n in range(1, 5000, 2) if n < lim]
        assert found == expect


def test_lundberg_root_and_kappa():
    r = C.lundberg_r(2.5)
    assert abs(0.5 * 2.5 ** -r + 0.5 * 2 ** r - 1) < 1e-12
    assert abs((1 - r) - 0.6505) < 0.001  # Kontorovich-Lagarias eta_5
    a, c = 2.0 ** -2, (1 / 3) * 1.5 ** 2
    assert abs(1 - c - a * a - a * c) < 1e-12  # kappa = 2 solves the two-type equation


def test_collatz_family_has_one_cycle_from_small_starts():
    label, dist, first, mins, lens, nc = C.theta_fates(100000, 3 * C.Q // 2, C.Q, 10**15, 100000)
    assert nc == 1 and mins[0] == 1 and lens[0] == 2 and (label[1:] == 0).all()


def test_tree_visits_sum_rule():
    N, M = 5000, 20000
    S = C.tree_visits(N, M)
    s = C.sigma_table(N)
    assert S[1] == N - 1
    # every orbit point below M is counted once
    tot = 0
    for n in range(1, N):
        x = n
        while True:
            if x < M:
                tot += 1
            if x == 1:
                break
            x = (3 * x + 1) // 2 if x & 1 else x // 2
    assert S.sum() == tot


def test_3x_plus_b_known_cycles():
    mins, lens, esc, basin = C.affine_cycles(10000, 3, 5, 10**15, 10**6)
    assert {1, 19, 23, 187, 347}.issubset(set(int(m) for m in mins))
