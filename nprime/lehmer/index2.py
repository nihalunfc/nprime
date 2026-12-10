"""Exhaustive search for Lehmer numbers of index 2 with few prime factors.

A Lehmer number of index 2 has n - 1 = 2 phi(n). It is odd, squarefree, cyclic, and 3 does not
divide it (3 | n forces index = 1 mod 3). Write n = m p with p the largest prime. Then
    p = (2 phi(m) - 1) / (2 phi(m) - m),
so p is determined by m, and m/phi(m) < 2. Primes are added in increasing order; with t primes
still to add after a partial product P = m/phi(m), the next prime q must satisfy
P (q/(q-1))^t > 2, i.e. q < x/(x - 1) with x = (2/P)^(1/t) (the bound used by Lehmer, Cohen and Hagis).

With two primes q < p left, (A q - B)(A p - B) = B^2 - A(B + 1) with A = 2 phi(m) - m,
B = 2 phi(m), so both are found by enumerating divisors (exact, no loop over q).

Two-adic check. Every p - 1 is even, so 2^r divides phi(n) and n = 1 + 2 phi(n) = 1 (mod 2^(r+1)).
At the last step this means m p = 1 (mod 2^(1 + sum v2(p_i - 1))), which fixes p modulo a power of
two; candidates for the last-but-one prime that give the wrong residue are skipped without the
division.

Floating point is used only to bound loops; every candidate p is computed in exact integers.
"""
from __future__ import annotations
import math, time, json, sys
import numpy as np
from ..sieve import primes_between


def search(r, pmax_cap=10 ** 7, log=None):
    """Every index-2 Lehmer number with exactly r prime factors (r >= 2). Returns the list (empty)
    and counts of nodes visited."""
    ps = [int(p) for p in primes_between(5, pmax_cap)]
    found = []
    nodes = [0, 0]  # nodes, leaf candidates checked

    def cyclic_ok(q, chosen):
        for a in chosen:
            if q % a == 1:
                return False
        return True

    def rec(start, chosen, m, ph, P):
        nodes[0] += 1
        t = r - len(chosen)          # primes still to add
        from sympy import isprime, divisors
        if t == 2:
            # (A q - B)(A p - B) = B^2 - A (B + 1), A = 2 phi(m) - m, B = 2 phi(m)
            A, B = 2 * ph - m, 2 * ph
            if A <= 0:
                return
            N = B * B - A * (B + 1)
            nodes[1] += 1
            last = chosen[-1] if chosen else 3
            cands = []
            if N > 0:
                for d in divisors(N):
                    e = N // d
                    if d > e:
                        break
                    cands += [(d, e), (-e, -d)]
            elif N < 0:
                for d in divisors(-N):
                    cands += [(-d, (-N) // d)]
            else:
                return
            for d, e in cands:
                if (d + B) % A or (e + B) % A:
                    continue
                q, p = (d + B) // A, (e + B) // A
                if q > p:
                    q, p = p, q
                if q <= last or q == p or not isprime(q) or not isprime(p):
                    continue
                allp = chosen + [q, p]
                if any(b % a == 1 for a in allp for b in allp if a < b):
                    continue
                n = m * q * p
                if (n - 1) == 2 * ph * (q - 1) * (p - 1):
                    found.append(n)
            return
        if t == 1:
            if 2 * ph <= m:
                return
            num, den = 2 * ph - 1, 2 * ph - m
            nodes[1] += 1
            if num % den:
                return
            p = num // den
            if (chosen and p <= chosen[-1]) or not cyclic_ok(p, chosen) or not isprime(p):
                return
            if (m * p - 1) == 2 * ph * (p - 1):
                found.append(m * p)
            return
        # next prime q < 1/(1 - (2/P)^(1/t)) + 1
        x = (2.0 / P) ** (1.0 / t)
        qmax = 1.0 / (1.0 - 1.0 / x) + 2
        if qmax > pmax_cap:
            raise RuntimeError('prime cap too small')
        for i in range(start, len(ps)):
            q = ps[i]
            if q > qmax:
                break
            if not cyclic_ok(q, chosen):
                continue
            P2 = P * q / (q - 1)
            if P2 >= 2.0 + 1e-12 and t > 1:
                continue
            rec(i + 1, chosen + [q], m * q, ph * (q - 1), P2)

    t0 = time.time()
    rec(0, [], 1, 1, 1.0)
    return dict(r=r, found=found, nodes=nodes[0], leaves=nodes[1], seconds=round(time.time() - t0, 1))


if __name__ == '__main__':
    for r in map(int, sys.argv[1:]):
        print(json.dumps(search(r)), flush=True)
