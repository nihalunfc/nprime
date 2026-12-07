"""Erdős Problem 458: does lcm(1..p_{k+1}-1) < p_k * lcm(1..p_k) for all k?

Exact reformulation. Going from lcm(1..p_k) to lcm(1..p_{k+1}-1) multiplies
by q once for every prime power q^a (a >= 2) strictly inside the gap
(p_k, p_{k+1}), and by nothing else. So the inequality is equivalent to

    J_k := prod { q : q prime, a >= 2, p_k < q^a < p_{k+1} }  <  p_k.

We call log J_k / log p_k the "jump exponent" E_k; the conjecture is E_k < 1
for every k. This module enumerates every gap that contains a prime power
and computes J_k exactly (gmpy2 integers, BPSW-strength primality; for
numbers below 2^64 gmpy2's test is deterministic in practice and BPSW has
no known counterexample).

Coverage:
  part A  every prime square q^2 <= XA, with its whole gap;
  part B  every prime power q^a, a >= 3, below XB, with its whole gap.
Every gap containing a prime power with p_{k+1} <= XA is in A or B.
"""
from __future__ import annotations

import math
import time
import gmpy2
from gmpy2 import mpz


def powers_in(lo: int, hi: int):
    """All prime powers q^a (a >= 2) with lo < q^a < hi, as (q, a)."""
    out = []
    a = 2
    while (1 << a) < hi:
        r0 = int(gmpy2.iroot(mpz(lo), a)[0]) + 1
        r1 = int(gmpy2.iroot(mpz(hi - 1), a)[0])
        for q in range(max(r0, 2), r1 + 1):
            if gmpy2.is_prime(q):
                v = q ** a
                if lo < v < hi:
                    out.append((q, a))
        a += 1
    return out


def gap_of(P: int):
    return int(gmpy2.prev_prime(P)) if P > 2 else None, int(gmpy2.next_prime(P))


def analyse_gap(P: int):
    p, nxt = gap_of(P)
    pw = powers_in(p, nxt)
    J = 1
    for q, _ in pw:
        J *= q
    return p, nxt, pw, J


def scan(bases, exps_min, X, records, seen, stats):
    """Visit gaps containing q^a, a >= exps_min, q in bases, q^a <= X."""
    for q in bases:
        a = exps_min
        v = q ** a
        while v <= X:
            if v > 2:
                p = int(gmpy2.prev_prime(v))
                if p not in seen:
                    seen.add(p)
                    p, nxt, pw, J = analyse_gap(v)
                    stats["gaps"] += 1
                    if len(pw) >= 2:
                        stats["multi"] += 1
                    E = math.log(J) / math.log(p)
                    if J >= p:
                        stats["fail"].append((p, nxt, pw))
                    records.append((E, p, nxt, pw))
            a += 1
            v = q ** a


def primes_upto(n):
    out = []
    q = 2
    while q <= n:
        out.append(q)
        q = int(gmpy2.next_prime(q))
    return out


def run(XA=10**14, XB=10**24, keep=60):
    import numpy as np
    from nprime.sieve import simple_sieve
    t = time.time()
    stats = dict(gaps=0, multi=0, fail=[])
    rec = []
    seenA = set()
    qa = simple_sieve(int(math.isqrt(XA))).tolist()
    # part A: squares only (exponent exactly 2 handled by scan with exps_min=2 and X=XA
    # covers higher powers below XA too)
    scan(qa, 2, XA, rec, seenA, stats)
    tA = time.time() - t
    seenB = set()
    statsB = dict(gaps=0, multi=0, fail=[])
    recB = []
    qb = simple_sieve(int(gmpy2.iroot(mpz(XB), 3)[0])).tolist()
    scan(qb, 3, XB, recB, seenB, statsB)
    allrec = rec + recB
    allrec.sort(key=lambda r: -r[0])
    multi = sorted([r for r in allrec if len(r[3]) >= 2], key=lambda r: -r[0])
    # records of E over increasing p ("record-setting" from the top down)
    big = [r for r in allrec if r[1] > 10**6]
    big.sort(key=lambda r: -r[0])
    return dict(XA=XA, XB=XB, gapsA=stats["gaps"], multiA=stats["multi"],
                gapsB=statsB["gaps"], multiB=statsB["multi"],
                failures=stats["fail"] + statsB["fail"],
                top=[(round(e, 6), p, n, pw) for e, p, n, pw in allrec[:keep]],
                top_multi=[(round(e, 6), p, n, pw) for e, p, n, pw in multi[:keep]],
                top_above_1e6=[(round(e, 6), p, n, pw) for e, p, n, pw in big[:20]],
                seconds=round(time.time() - t, 1), secondsA=round(tA, 1))


if __name__ == "__main__":
    import sys, json
    from decimal import Decimal
    XA = int(Decimal(sys.argv[1])); XB = int(Decimal(sys.argv[2]))
    print(json.dumps(run(XA, XB), default=str))


# ---------------------------------------------------------------------------
# Exponent budget (the lemma behind the reduction)
#
# Suppose p_{k+1} - p_k < 2 sqrt(p_k). Then a gap holds at most one d-th power
# for every d >= 2 (consecutive d-th powers above p differ by more than
# 2 sqrt(p)). Two prime powers q^a, r^b in one gap with gcd(a, b) = d >= 2 would
# be two d-th powers, so the exponents present are pairwise coprime, and
#     J_k < prod_{a in S} p_{k+1}^{1/a}.
# A failure J_k >= p_k therefore needs sum_{a in S} 1/a >= log p_k / log p_{k+1},
# which is 1 - o(1). The helpers below enumerate the cheapest such S.

def coprime_sets(max_size=6, max_exp=60, target=0.95):
    """Pairwise-coprime exponent sets (elements >= 2) with sum 1/a >= target."""
    from fractions import Fraction
    out = []

    def rec(start, chosen, s):
        if s >= target:
            out.append((tuple(chosen), float(s)))
            return
        if len(chosen) == max_size:
            return
        for a in range(start, max_exp + 1):
            if all(math.gcd(a, c) == 1 for c in chosen):
                # prune: even max_size-len copies of 1/a cannot reach target
                if s + Fraction(max_size - len(chosen), a) < target:
                    break
                rec(a + 1, chosen + [a], s + Fraction(1, a))

    rec(2, [], Fraction(0))
    return out


def min_powers_needed():
    """Smallest |S| with sum >= 1: overall, and when S lacks 2 or lacks 3."""
    res = {}
    sets = coprime_sets(max_size=6, max_exp=400, target=1.0)
    res["any"] = min(len(s) for s, _ in sets)
    res["without_square_and_cube_together"] = min(len(s) for s, _ in sets if not (2 in s and 3 in s))
    return res
