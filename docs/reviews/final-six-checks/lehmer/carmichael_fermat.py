"""Carmichael numbers up to X by a different route from the study's Korselt sieve:
odd composite n with 2^(n-1) = 1 mod n (vectorised numpy, n < 2^31 so products fit in uint64),
then Korselt's criterion checked on the full factorisation (sympy).  Also near-miss statistics
(D = phi/gcd(phi, n-1), E = n/phi, M = phi/lcm(p-1)) for comparison with docs/results/lehmer.json.
Usage: python carmichael_fermat.py X
"""
import json, math, sys
from fractions import Fraction
import numpy as np
from sympy import factorint
from sieve_util import small_primes

X = int(float(sys.argv[1])); assert X < 2 ** 31
base = small_primes(int(X ** .5) + 1)
seg = 2 * 10 ** 7
psp = []
for lo in range(3, X + 1, seg):
    hi = min(lo + seg, X + 1)
    comp = np.zeros(hi - lo, bool)
    for p in base:
        if p * p >= hi: break
        st = max(p * p, ((lo + p - 1) // p) * p)
        comp[st - lo::p] = True
    n = np.arange(lo, hi, dtype=np.uint64)
    sel = comp & (n % 2 == 1)
    n = n[sel]
    e = n - 1
    r = np.ones_like(n)
    for b in range(30, -1, -1):
        r = (r * r) % n
        bit = ((e >> np.uint64(b)) & np.uint64(1)).astype(bool)
        r = np.where(bit, (r * np.uint64(2)) % n, r)
    psp.extend(int(v) for v in n[r == 1])
carm = []
for n in psp:
    f = factorint(n)
    if all(e == 1 for e in f.values()) and len(f) >= 2 and all((n - 1) % (p - 1) == 0 for p in f):
        carm.append((n, sorted(f)))
print(f"base-2 Fermat pseudoprimes <= {X:.0e}: {len(psp)};  Carmichael numbers: {len(carm)}")
for k in range(3, int(round(math.log10(X))) + 1):
    print(f"  C(10^{k}) = {sum(1 for n, _ in carm if n <= 10 ** k)}")
best_D = None; best_E = None; sinvM = 0.0; lehmer = []
for n, ps in carm:
    phi = math.prod(p - 1 for p in ps)
    lam = math.lcm(*[p - 1 for p in ps])
    D = phi // math.gcd(phi, n - 1); E = Fraction(n, phi); M = phi // lam
    sinvM += 1 / M
    if D == 1: lehmer.append(n)
    if best_D is None or (D, n) < best_D[:2]: best_D = (D, n, ps)
    if best_E is None or E > best_E[0]: best_E = (E, n, ps)
print(f"Lehmer numbers: {lehmer}; min D = {best_D[0]} at {best_D[1]} = {best_D[2]}")
print(f"max n/phi = {float(best_E[0]):.6f} at {best_E[1]} = {best_E[2]}; (n-1)/phi = {Fraction(best_E[1]-1, math.prod(p-1 for p in best_E[2]))}")
print(f"sum 1/M (model M expected Lehmer count) up to X: {sinvM:.4f}")
