import itertools

import numpy as np

from nprime import clay_sat as C


def _brute(n, clauses):
    cnt = 0
    for bits in itertools.product([False, True], repeat=n):
        if all(any(bits[abs(l) - 1] == (l > 0) for l in cl) for cl in clauses):
            cnt += 1
    return cnt


def _pysat_count(clauses):
    from pysat.solvers import Solver
    cnt = 0
    with Solver(name="minisat22", bootstrap_with=[list(map(int, c)) for c in clauses]) as s:
        while s.solve():
            m = s.get_model()
            s.add_clause([-x for x in m])
            cnt += 1
    return cnt


def test_bitparallel_count_matches_pysat_and_python():
    rng = np.random.default_rng(0)
    for n, alpha in ((8, 2.0), (9, 3.5), (10, 4.3)):
        cl = C.random_3sat(n, int(round(alpha * n)), rng)
        k = C.n_solutions(n, cl)
        assert k == _brute(n, cl.tolist()) == _pysat_count(cl.tolist())


def test_count_empty_and_unit():
    assert C.n_solutions(7, np.array([[1, 0, 0]])) == 64
    assert C.n_solutions(7, np.array([[1, 0, 0], [-1, 0, 0]])) == 0


def test_factor_cnf_143_and_prime():
    r = C.sat_factor(143)
    assert r["sat"] and sorted((r["p"], r["q"])) == [11, 13]
    assert C.sat_factor(139)["sat"] is False          # prime: UNSAT
    assert C.sat_factor(3 * 61)["sat"]


def test_is_prime():
    small = [n for n in range(2, 300) if all(n % d for d in range(2, int(n ** 0.5) + 1))]
    assert [n for n in range(300) if C.is_prime(n)] == small
