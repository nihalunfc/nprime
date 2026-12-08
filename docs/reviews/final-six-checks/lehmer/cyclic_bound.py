"""Independent recomputation of the cyclic-set bound (Theorem 'cyclic', case 3 does not divide n).

For Q = all primes in [5, qmax], every cyclic T in Q, eligible primes p > qmax with p != 1 mod q (q in T),
N_T = least N with prod_T q/(q-1) * prod_{j<=N} s_j/(s_j-1) > k0.  Bound = min_T |T| + N_T.
The crossing index is located with float64 cumulative sums and then certified with gmpy2 mpfr
interval arithmetic (256 bits, round-down for the lower product, round-up for the upper product):
product over first N_T terms is > k0 (lower bound) and over first N_T - 1 terms is <= k0 (upper bound).
Usage: python cyclic_bound.py qmax k0 ymax
"""
import itertools, math, sys
import numpy as np
import gmpy2
from gmpy2 import mpfr
from sieve_util import primes_upto, small_primes

qmax, k0, ymax = int(sys.argv[1]), int(sys.argv[2]), int(float(sys.argv[3]))
Q = [int(q) for q in small_primes(qmax) if q >= 5]
P = primes_upto(ymax); P = P[P > qmax]
lg = np.log1p(1.0 / (P - 1.0))
res = {q: (P % q == 1) for q in Q}

def cyclic(T):
    return all((b - 1) % a for a in T for b in T if a < b)

def prod_bound(T, ps, rnd):
    ctx = gmpy2.get_context(); ctx.precision = 256; ctx.round = rnd
    x = mpfr(1)
    for q in T:
        x = x * q / (q - 1)
    for p in ps:
        x = x * int(p) / int(p - 1)
    return x

Ts = [T for r in range(len(Q) + 1) for T in itertools.combinations(Q, r) if cyclic(T)]
best = None; results = []
for T in Ts:
    m = np.ones(P.shape[0], bool)
    for q in T:
        m &= ~res[q]
    ps = P[m]
    gain = sum(math.log(q / (q - 1)) for q in T)
    need = math.log(k0) - gain
    if need < 0:
        N = 0
    else:
        cs = np.cumsum(lg[m])
        idx = int(np.searchsorted(cs, need, side='right'))  # first index with cs > need
        if idx >= cs.shape[0]:
            results.append((len(T) + cs.shape[0], T, False)); continue
        N = idx + 1
    results.append((len(T) + N, T, True, N))
results.sort(key=lambda r: r[0])
kmin = results[0][0]
# certify every T that finished within 20% of the minimum, exactly
cert = 0
for r in results:
    if r[0] > 1.2 * kmin:
        break
    if not r[2]:
        continue  # its |T| + (eligible count up to y) is itself a valid lower bound
    T, N = r[1], r[3]
    m = np.ones(P.shape[0], bool)
    for q in T:
        m &= ~res[q]
    ps = P[m][:N]
    lo = prod_bound(T, ps, gmpy2.RoundDown)
    up = prod_bound(T, ps[:-1], gmpy2.RoundUp) if N > 0 else prod_bound(T, [], gmpy2.RoundUp)
    assert lo > k0 and (N == 0 or up <= k0), (T, N, lo, up)
    cert += 1
unf = [r for r in results if not r[2]]
print(f"Q=5..{qmax} ({len(Q)} primes), k0={k0}, cyclic subsets={len(Ts)}, scan y={ymax:.3g}")
print("minimum attained by a finished T (complete):", results[0][2])
print(f"bound min_T(|T|+N_T) = {kmin}, best T = {list(results[0][1])}, certified {cert} near-minimal T exactly")
print(f"unfinished T: {len(unf)}, smallest unfinished |T|+count = {min((r[0] for r in unf), default=None)}")
print("next best:", [(r[0], list(r[1])) for r in results[1:4]])
