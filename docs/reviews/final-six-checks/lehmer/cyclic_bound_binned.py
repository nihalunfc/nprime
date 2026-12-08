"""Cyclic-set bound for large scans (k0 = 4, case 3 does not divide n, Q = primes 5..qmax).
Primes in (qmax, y] are binned by the set of q in Q with p = 1 mod q.  For each cyclic T the
eligible count and the log-sum (math.fsum per bin) follow from the bins disjoint from T.
T whose total stays below the target contribute |T| + count (a valid lower bound); T that cross are
located by a cumulative sum and the minimising crossing is certified with mpfr interval products.
Usage: python cyclic_bound_binned.py qmax k0 ymax
"""
import itertools, math, sys
import numpy as np
import gmpy2
from gmpy2 import mpfr
from sieve_util import primes_upto, small_primes

qmax, k0, ymax = int(sys.argv[1]), int(sys.argv[2]), int(float(sys.argv[3]))
Q = [int(q) for q in small_primes(qmax) if q >= 5]
P = primes_upto(ymax); P = P[P > qmax]
mask = np.zeros(P.shape[0], np.int64)
for j, q in enumerate(Q):
    mask |= (P % q == 1).astype(np.int64) << j
lg = np.log1p(1.0 / (P - 1.0))
nb = 1 << len(Q)
order = np.argsort(mask, kind='stable')
ms = mask[order]; starts = np.searchsorted(ms, np.arange(nb + 1))
bc = np.diff(starts)
bl = np.array([math.fsum(lg[order[starts[b]:starts[b + 1]]]) for b in range(nb)])
used = np.nonzero(bc)[0]

def cyclic(T):
    return all((b - 1) % a for a in T for b in T if a < b)

rows = []
for r in range(len(Q) + 1):
    for T in itertools.combinations(Q, r):
        if not cyclic(T):
            continue
        tm = sum(1 << Q.index(q) for q in T)
        ok = used[(used & tm) == 0]
        cnt = int(bc[ok].sum()); tot = math.fsum(bl[ok])
        need = math.log(k0) - sum(math.log(q / (q - 1)) for q in T)
        rows.append([len(T) + cnt, T, tot > need - 1e-9, tm, need])
done = [r for r in rows if r[2]]
for r in done:  # exact crossing
    sel = np.ones(P.shape[0], bool)
    sel[(mask & r[3]) != 0] = False
    cs = np.cumsum(lg[sel]); N = int(np.searchsorted(cs, r[4], side='right')) + 1
    r[0] = len(r[1]) + N; r.append(N)
rows.sort(key=lambda r: r[0])
best = rows[0]
print(f"Q=5..{qmax}, k0={k0}, cyclic subsets={len(rows)}, y={ymax:.3g}, finished T: {len(done)}")
print(f"bound = {best[0]} (complete: {best[2]}), best T = {list(best[1])}")
if best[2]:
    T, N = best[1], best[5]
    sel = np.ones(P.shape[0], bool); sel[(mask & best[3]) != 0] = False
    ps = P[sel][:N]
    def prod(ps, rnd):
        ctx = gmpy2.get_context(); ctx.precision = 256; ctx.round = rnd
        x = mpfr(1)
        for q in T: x = x * q / (q - 1)
        for p in ps: x = x * int(p) / int(p - 1)
        return x
    lo, up = prod(ps, gmpy2.RoundDown), prod(ps[:-1], gmpy2.RoundUp)
    print(f"certified: product over N={N} terms >= {float(lo):.15f} > {k0}; over N-1 terms <= {float(up):.15f}; last prime {ps[-1]}")
print("smallest unfinished |T|+count:", min((r[0] for r in rows if not r[2]), default=None))
