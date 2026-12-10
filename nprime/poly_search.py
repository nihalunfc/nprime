"""Wider search for prime-rich polynomials (equations page, open part; roadmap A8).

Exhaustive over every quadratic a n^2 + b n + c with 1 <= a <= 50, |b| <= 2000, |c| <= 20000,
and every cubic a n^3 + b n^2 + c n + d with 1 <= a <= 3, |b| <= 30, |c| <= 300, |d| <= 3000:
the longest run n = 0, 1, 2, ... for which |f(n)| is prime and all values are distinct
(Euler n^2 + n + 41 gives 40; Fung-Ruby |47 n^2 - 1701 n + 10181| gives 43, the known record
for quadratics). The share of primes among the first 1,000 values is measured for the best.

    python -m nprime.poly_search -> docs/results/EQ_poly_search.json
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from .sieve import is_prime_table

LIM = 20_000_000


@njit(cache=True)
def _isp(v, tab):
    if v < 0:
        v = -v
    if v < tab.size:
        return tab[v]
    if v % 2 == 0:
        return False
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


@njit(cache=True)
def _run_len(co, tab, vals):
    """Run of distinct |f(n)| prime from n = 0 (co: coefficients, highest degree first)."""
    nmax = vals.size
    k = 0
    for n in range(nmax):
        v = 0
        for c in co:
            v = v * n + c
        v = abs(v)
        if not _isp(v, tab):
            return k
        for j in range(k):
            if vals[j] == v:
                return k
        vals[k] = v
        k += 1
    return k


@njit(parallel=True, cache=True)
def _quad(tab, A, B, cs, thresh):
    out = np.zeros((A * (2 * B + 1), 4), np.int64)
    for ia in prange(A):
        a = ia + 1
        co = np.empty(3, np.int64)
        buf = np.empty(120, np.int64)
        for ib in range(2 * B + 1):
            b = ib - B
            best = 0; bc = 0
            for c in cs:
                co[0] = a; co[1] = b; co[2] = c
                r = _run_len(co, tab, buf)
                if r > best:
                    best = r; bc = c
            out[ia * (2 * B + 1) + ib, 0] = a
            out[ia * (2 * B + 1) + ib, 1] = b
            out[ia * (2 * B + 1) + ib, 2] = bc
            out[ia * (2 * B + 1) + ib, 3] = best
    return out


@njit(parallel=True, cache=True)
def _cubic(tab, A, B, C, ds):
    nrow = A * (2 * B + 1) * (2 * C + 1)
    out = np.zeros((nrow, 5), np.int64)
    for idx in prange(nrow):
        a = idx // ((2 * B + 1) * (2 * C + 1)) + 1
        rem = idx % ((2 * B + 1) * (2 * C + 1))
        b = rem // (2 * C + 1) - B
        c = rem % (2 * C + 1) - C
        co = np.empty(4, np.int64)
        buf = np.empty(120, np.int64)
        best = 0; bd = 0
        for d in ds:
            co[0] = a; co[1] = b; co[2] = c; co[3] = d
            r = _run_len(co, tab, buf)
            if r > best:
                best = r; bd = d
        out[idx, 0] = a; out[idx, 1] = b; out[idx, 2] = c; out[idx, 3] = bd; out[idx, 4] = best
    return out


def density(co, tab, N=1000):
    k = 0
    for n in range(N):
        v = 0
        for c in co:
            v = v * n + int(c)
        if _isp(abs(v), tab):
            k += 1
    return k / N


def run():
    t0 = time.time()
    tab = is_prime_table(LIM)
    pr = np.flatnonzero(tab[:20001]).astype(np.int64)
    q = _quad(tab, 50, 2000, np.concatenate([-pr[::-1], pr]), 0)
    q = q[np.argsort(-q[:, 3])]
    top_q = [dict(a=int(r[0]), b=int(r[1]), c=int(r[2]), run=int(r[3]),
                  density_1000=density(r[:3], tab)) for r in q[:25]]
    t1 = time.time()
    pd = np.flatnonzero(tab[:3001]).astype(np.int64)
    cu = _cubic(tab, 3, 30, 300, np.concatenate([-pd[::-1], pd]))
    cu = cu[np.argsort(-cu[:, 4])]
    top_c = [dict(a=int(r[0]), b=int(r[1]), c=int(r[2]), d=int(r[3]), run=int(r[4]),
                  density_1000=density(r[:4], tab)) for r in cu[:25]]
    ref = dict(euler=dict(run=int(_run_len(np.array([1, 1, 41]), tab, np.empty(120, np.int64))), density_1000=density([1, 1, 41], tab)),
               fung_ruby=dict(run=int(_run_len(np.array([47, -1701, 10181]), tab, np.empty(120, np.int64))),
                              density_1000=density([47, -1701, 10181], tab)))
    return dict(quadratics=top_q, cubics=top_c, reference=ref,
                ranges=dict(quad="1<=a<=50, |b|<=2000, |c|<=20000", cubic="1<=a<=3, |b|<=30, |c|<=300, |d|<=3000"),
                seconds_quad=t1 - t0, seconds_cubic=time.time() - t1)


if __name__ == "__main__":
    r = run()
    out = Path(__file__).resolve().parents[1] / "docs" / "results" / "EQ_poly_search.json"
    out.write_text(json.dumps(r, indent=1))
    print(r["reference"])
    for x in r["quadratics"][:10]:
        print(x)
    for x in r["cubics"][:10]:
        print(x)
    print(r["seconds_quad"], r["seconds_cubic"])
