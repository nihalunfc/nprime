"""The scoring harness (proposal §4.1): one ground truth, four axes.

Coverage  C_f(N) = |f(N) ∩ P ∩ [1,N]| / pi(N)
Purity    Q_f(K) = #{n <= K : f(n) in P} / K
Cost      wall time per distinct prime produced (+ digits of a constant)
First failure = least n with f(n) not prime
"""
from __future__ import annotations

import math
import time

import numpy as np
import sympy

from .sieve import is_prime_array, pi_checkpoints, prime_pi
from .formulas import generators as G
from .formulas import counting as C
from .known import PI_POW10


def _isprime(vals):
    if vals.dtype == object:
        return np.array([v > 1 and sympy.isprime(int(v)) for v in vals], bool)
    return is_prime_array(vals.astype(np.int64))


def score_polynomial(key):
    g = G.GENERATORS[key]
    t = time.perf_counter()
    v = g.fn(g.default_k)
    ok = _isprime(v)
    dt = time.perf_counter() - t
    distinct = np.unique(v[ok])
    N = int(v.max())
    piN = prime_pi(N) if N < 2 * 10**11 else int(sympy.li(N))
    bad = np.nonzero(~ok)[0]
    K = len(v)
    blocks = [float(ok[: 10**j].mean()) for j in range(1, int(math.log10(K)) + 1)]
    return dict(key=key, name=g.name, family=g.family, expression=g.expression, K=K,
                purity=float(ok.mean()), coverage=float(distinct.size / piN), N=N,
                first_failure=int(bad[0]) if bad.size else None,
                first_failure_value=int(v[bad[0]]) if bad.size else None,
                distinct_primes=int(distinct.size), seconds=dt,
                sec_per_prime=dt / max(distinct.size, 1), fails_by=g.fails_by,
                purity_by_decade=blocks)


def score_jsww(K=200_000):
    g = G.GENERATORS["jsww"]
    t = time.perf_counter()
    v = g.fn(K)
    pos = np.array([x > 0 for x in v])
    dt = time.perf_counter() - t
    return dict(key="jsww", name=g.name, family=g.family, expression=g.expression, K=K,
                purity=float(pos.mean()), coverage=0.0, first_failure=0,
                distinct_primes=int(pos.sum()), seconds=dt, fails_by="cost",
                negative_fraction=float((~pos).mean()),
                note="random inputs in 0..8; every positive value would be prime")


def score_mills(K=7):
    t = time.perf_counter()
    ps = G.mills_primes(K)
    dt = time.perf_counter() - t
    digits = G.mills_digits_needed(ps)
    # coverage: how many of the primes below p_n does the formula hit?
    cov = []
    for n, p in enumerate(ps, 1):
        piN = prime_pi(int(p)) if p < 10**11 else float(sympy.li(int(p)))
        cov.append(n / piN)
    return dict(key="mills", name="Mills' constant", family="Prime-representing constants",
                expression="floor(A^(3^n))", K=K, purity=1.0, coverage=float(cov[-1]),
                coverage_by_n=[float(c) for c in cov], first_failure=None,
                digits_of_p=[len(str(p)) for p in ps], digits_of_A_needed=digits,
                distinct_primes=K, seconds=dt, fails_by="misses (and circular)")


def score_willans(K=9):
    out, secs, ops = [], [], []
    for n in range(1, K + 1):
        c = [0]
        t = time.perf_counter()
        out.append(G.willans_nth_prime(n, c))
        secs.append(time.perf_counter() - t)
        ops.append(c[0])
    truth = [int(sympy.prime(n)) for n in range(1, K + 1)]
    sieve_t = []
    from .sieve import primes_between
    for n in range(1, K + 1):
        t = time.perf_counter()
        primes_between(0, 2 ** n + 1)
        sieve_t.append(time.perf_counter() - t)
    return dict(key="willans", name="Willans' formula", family="Indicator-based exact formulas",
                expression=G.GENERATORS["willans"].expression, K=K, purity=1.0, coverage=1.0,
                correct=out == truth, first_failure=None, seconds=sum(secs),
                seconds_by_n=secs, ops_by_n=ops, terms_by_n=[2 ** n for n in range(1, K + 1)],
                fails_by="cost")


def score_rowland(K=1_000_000):
    t = time.perf_counter()
    d = G.rowland(K)
    dt = time.perf_counter() - t
    ok = d > 1
    firsts = {}
    for i in np.nonzero(ok)[0]:
        firsts.setdefault(int(d[i]), int(i) + 2)
    primes_seen = sorted(firsts)
    piN = prime_pi(max(primes_seen))
    return dict(key="rowland", name="Rowland's sequence", family="Recurrence generators",
                expression=G.GENERATORS["rowland"].expression, K=K,
                purity=float(ok.mean()), coverage=len(primes_seen) / piN,
                distinct_primes=len(primes_seen), first_failure=0,
                largest_prime=max(primes_seen), seconds=dt,
                sec_per_prime=dt / len(primes_seen), fails_by="misses",
                first_appearance=firsts)


def score_mersenne(K=430):
    t = time.perf_counter()
    flags, ps = G.mersenne(K)
    dt = time.perf_counter() - t
    return dict(key="mersenne", name="Mersenne numbers 2^p - 1", family="Special forms",
                expression="2^p - 1, p prime", K=K, purity=float(flags.mean()),
                prime_exponents=[int(p) for p, f in zip(ps, flags) if f],
                max_exponent_tested=int(ps[-1]), first_failure=int(np.argmin(flags)),
                seconds=dt, fails_by="composites")


def score_fermat():
    # Pepin's test up to F_13; F_5..F_32 are proven composite (literature).
    res = []
    for n in range(0, 14):
        F = (1 << (1 << n)) + 1
        res.append(pow(3, (F - 1) // 2, F) == F - 1 if n > 0 else True)
    return dict(key="fermat", name="Fermat numbers 2^(2^n)+1", family="Special forms",
                expression="2^(2^n) + 1", K=14, purity=sum(res) / len(res),
                prime_n=[n for n, r in enumerate(res) if r], first_failure=5, fails_by="composites")


def score_sieve(N=10**10):
    t = time.perf_counter()
    c = prime_pi(N)
    dt = time.perf_counter() - t
    return dict(key="sieve", name="Segmented sieve (ground truth)", family="Sieves",
                expression="Eratosthenes, odd-only, segmented, parallel", K=N, purity=1.0,
                coverage=1.0, first_failure=None, distinct_primes=c, seconds=dt,
                sec_per_prime=dt / c, verified=c == PI_POW10[int(math.log10(N))], fails_by="none (algorithm, not a formula)")


def score_counting(kmax=12, measured: dict | None = None):
    rows = []
    for k in range(1, kmax + 1):
        x = 10**k
        truth = (measured or {}).get(x, PI_POW10[k])
        row = {"x": x, "pi": truth}
        for key, (_, f) in C.COUNTERS.items():
            est = f(x)
            row[key] = est
            row[key + "_err"] = est - truth
            row[key + "_rel"] = (est - truth) / truth
            row[key + "_rh"] = (est - truth) / (math.sqrt(x) / math.log(x))
        rows.append(row)
    return rows


def time_exact_counting(kmax=11):
    rows = []
    for k in range(5, kmax + 1):
        x = 10**k
        t = time.perf_counter(); a = C.lucy_pi(x); tl = time.perf_counter() - t
        t = time.perf_counter(); b = prime_pi(x); ts = time.perf_counter() - t
        rows.append(dict(x=x, lucy=a, sieve=b, lucy_s=tl, sieve_s=ts, agree=a == b == PI_POW10[k]))
    return rows
