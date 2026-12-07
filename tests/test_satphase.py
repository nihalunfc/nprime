"""Tests for the SAT phase-transition study (nprime satphase)."""
import numpy as np
import pytest

from nprime import satphase as S
from nprime import satfactor as F


def _brute_sat(n, v, neg):
    return [x for x in range(1 << n)
            if all(any((((x >> v[j, t]) & 1) == 1) != bool(neg[j, t]) for t in range(v.shape[1]))
                   for j in range(len(v)))]


def _brute_xor(n, v, rhs):
    return [x for x in range(1 << n)
            if all((sum((x >> v[j, t]) & 1 for t in range(v.shape[1])) & 1) == int(rhs[j])
                   for j in range(len(v)))]


def test_enumerate_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(80):
        n = int(rng.integers(5, 13))
        m = int(rng.integers(1, 5 * n))
        v, neg = S.gen_ksat(n, m, 3, rng)
        got = sorted(S.enumerate_solutions(n, v, neg, False).tolist())
        assert got == _brute_sat(n, v, neg)


def test_twosat_matches_enumeration():
    rng = np.random.default_rng(1)
    for _ in range(120):
        n = int(rng.integers(4, 14))
        m = int(rng.integers(1, 3 * n))
        v, neg = S.gen_ksat(n, m, 2, rng)
        sat = len(S.enumerate_solutions(n, v, neg, False)) > 0
        assert S.twosat(n, v, neg) == sat


def test_xorsat_rank_matches_enumeration():
    rng = np.random.default_rng(2)
    for _ in range(120):
        n = int(rng.integers(4, 13))
        m = int(rng.integers(1, 2 * n))
        v, _ = S.gen_ksat(n, m, 3, rng)
        rhs = rng.random(m) < 0.5
        neg = np.zeros((m, 3), bool)
        neg[:, 0] = rhs
        sat = len(S.enumerate_solutions(n, v, neg, True)) > 0
        assert S.xorsat(n, v, rhs) == sat


def test_multiplier_cnf_decodes_to_factors():
    from pysat.solvers import Solver
    rng = np.random.default_rng(3)
    for bits in (12, 14, 16, 18):
        N, p, q = F._semiprime(bits, rng)
        hb = bits // 2
        nv, cl, P, Q = F.multiplier_cnf(N, hb, bits - hb)
        with Solver(name="minisat22", bootstrap_with=cl) as s:
            assert s.solve()
            mdl = set(x for x in s.get_model() if x > 0)
        pv = sum(1 << i for i, b in enumerate(P) if b in mdl)
        qv = sum(1 << i for i, b in enumerate(Q) if b in mdl)
        assert pv > 1 and qv > 1 and pv * qv == N


def test_walk_solves_easy_instances():
    rng = np.random.default_rng(4)
    v, neg = S.gen_ksat(300, int(3.0 * 300), 3, rng)
    assert S.walk(300, v, neg, False, 0.567, 300 * 300, 1) >= 0


def test_quick_pipeline_runs():
    from nprime import satphase_run as SR
    res = SR.compute_all(quick=True, workers=2)
    ana = SR.analyze(res)
    # thresholds land in the right ballpark
    big = max(ana["c1_threshold"]["3xor"], key=int)
    assert 0.7 < ana["c1_threshold"]["3xor"][big] < 1.1
    assert 3.8 < ana["c1_threshold"]["3sat"][big] < 5.2
    # factoring scales as a power of N below 1 (no worse than brute, no magic speedup)
    assert 0.3 < ana["c5_rate"]["conf_bits_per_bit"] < 1.2
    assert SR.summary_lines(ana)
