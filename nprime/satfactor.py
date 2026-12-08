"""C5: factoring a semiprime written as a SAT instance, and how its cost scales.

We encode N = P * Q with a ripple-carry array multiplier (Tseitin clauses), fix the bit
length of each factor, force both factors > 1, and hand the CNF to a CDCL solver.  The
point of the project's "why primes resist a formula" page is that public-key cryptography
rests on factoring being hard, not on primes lacking a formula.  Here we measure that
hardness directly, as CDCL conflicts versus the bit length of N, and compare it with the
sqrt(N) work of trial division.

Factoring (as a decision problem) is in NP and in coNP (a factor is a witness; a Pratt
primality certificate witnesses the complement), so unless NP = coNP it is not
NP-complete.  It is the standard example of a problem believed to be strictly between
P and NP-complete.
"""
from __future__ import annotations

import time

import numpy as np


def multiplier_cnf(N, abits, bbits):
    """CNF for P*Q == N with P an abits number, Q a bbits number, both with top bit = 1
    (so both factors are >= 2^(bits-1)).  Returns (nvars, clauses, Pvars, Qvars)."""
    clauses = []
    counter = [0]

    def nv():
        counter[0] += 1
        return counter[0]

    TRUE = nv()
    clauses.append([TRUE])

    def AND(a, b):
        if a == TRUE:
            return b
        if b == TRUE:
            return a
        z = nv()
        clauses.append([-z, a])
        clauses.append([-z, b])
        clauses.append([z, -a, -b])
        return z

    def half(a, b):
        s = nv()
        c = nv()
        clauses.append([-s, a, b]); clauses.append([-s, -a, -b])
        clauses.append([s, -a, b]); clauses.append([s, a, -b])
        clauses.append([-c, a]); clauses.append([-c, b]); clauses.append([c, -a, -b])
        return s, c

    def full(a, b, cin):
        s1, c1 = half(a, b)
        s2, c2 = half(s1, cin)
        cout = nv()
        clauses.append([cout, -c1]); clauses.append([cout, -c2])
        clauses.append([-cout, c1, c2])
        return s2, cout

    P = [nv() for _ in range(abits)]
    Q = [nv() for _ in range(bbits)]
    clauses.append([P[-1]])        # top bits set: no leading-zero symmetry, factors > 1
    clauses.append([Q[-1]])

    # partial products pp[i][j] = P[i] AND Q[j]; accumulate into the product bits
    width = abits + bbits
    acc = [None] * width
    for i in range(abits):
        carry = TRUE if False else None
        row = [AND(P[i], Q[j]) for j in range(bbits)]
        c = None
        for j in range(bbits):
            pos = i + j
            a = row[j]
            if acc[pos] is None:
                if c is None:
                    acc[pos] = a
                else:
                    acc[pos], c = half(a, c)
            else:
                if c is None:
                    acc[pos], c = half(acc[pos], a)
                else:
                    acc[pos], c = full(acc[pos], a, c)
        pos = i + bbits
        while c is not None:
            if pos >= width:
                clauses.append([-c])   # overflow must be zero
                break
            if acc[pos] is None:
                acc[pos] = c
                c = None
            else:
                acc[pos], c = half(acc[pos], c)
            pos += 1

    for pos in range(width):
        bit = (N >> pos) & 1
        node = acc[pos]
        if node is None:
            if bit:
                clauses.append([TRUE]); clauses.append([-TRUE])   # unsat: product bit forced 0
        else:
            clauses.append([node] if bit else [-node])
    return counter[0], clauses, P, Q


def _semiprime(bits, rng):
    """A balanced semiprime N = p*q with p,q ~ bits/2 bits each (p != q)."""
    from sympy import nextprime
    hb = bits // 2
    lo = 1 << (hb - 1)
    hi = (1 << hb) - 1
    while True:
        p = int(nextprime(rng.integers(lo, hi)))
        q = int(nextprime(rng.integers(lo, hi)))
        if p != q and (p * q).bit_length() == bits:
            return p * q, p, q


def factor_task(args):
    """Factor `trials` balanced semiprimes of `bits` bits with CDCL.  A per-instance conflict
    budget keeps a pathologically hard instance from blocking the run; such instances are
    recorded as censored (they only make the true cost larger, never smaller)."""
    bits, seed, trials = args[0], args[1], args[2]
    budget = args[3] if len(args) > 3 else 4_000_000
    from pysat.solvers import Solver
    rng = np.random.default_rng(seed)
    conf = []
    tsolve = []
    censored = 0
    hb = bits // 2
    for _ in range(trials):
        N, p, q = _semiprime(bits, rng)
        nvars, clauses, P, Q = multiplier_cnf(N, hb, bits - hb)
        t0 = time.time()
        with Solver(name="minisat22", bootstrap_with=clauses, use_timer=False) as s:
            s.conf_budget(budget)
            r = s.solve_limited()
            st = s.accum_stats()
        tsolve.append(time.time() - t0)
        c = st.get("conflicts", 0)
        if r is None:                     # budget exhausted: unsolved, cost >= budget
            censored += 1
            c = max(c, budget)
        conf.append(c)
    conf = np.array(conf, float)
    return {"bits": bits, "trials": trials, "clauses": len(clauses), "vars": nvars,
            "censored": censored, "conf_med": float(np.median(conf)),
            "conf_mean": float(conf.mean()), "conf_max": float(conf.max()),
            "sec_med": float(np.median(tsolve)), "sec_mean": float(np.mean(tsolve))}


def trial_division_ops(bits, seed, trials):
    """Reference: number of trial divisions to factor a balanced semiprime of this size (~sqrt N)."""
    rng = np.random.default_rng(seed)
    ops = []
    from sympy import primerange
    for _ in range(trials):
        N, p, q = _semiprime(bits, rng)
        lo = min(p, q)
        cnt = 0
        for d in primerange(2, lo + 1):
            cnt += 1
            if N % d == 0:
                break
        ops.append(cnt)
    return {"bits": bits, "trial_primes_med": float(np.median(ops))}
