"""Independent check of the 3 | n bound at a small scan limit y.
n = 3 * (primes = 2 mod 3).  Q = primes = 2 mod 3 up to 113 (15 primes); T cyclic in Q;
eligible: p = 2 mod 3, p > 113, p != 1 mod q for q in T.  Target: (3/2) prod_T q/(q-1) prod_j s_j/(s_j-1) > 4.
If no T crosses by y, the bound is min_T 1 + |T| + #eligible(<= y).
Also reports the margin (target log minus achieved log) of the closest T.
Usage: python three_divides.py y
"""
import itertools, math, sys
import numpy as np
from sieve_util import primes_upto

y = int(float(sys.argv[1]))
Q = [q for q in range(5, 114) if q % 3 == 2 and all(q % d for d in range(2, int(q ** .5) + 1))]
assert len(Q) == 15
segs = []
step = 10 ** 8
cnt_bins = np.zeros(1 << 15, np.int64); log_bins = [[] for _ in range(1 << 15)]
lo = 0
P = primes_upto(y)
P = P[(P > 113) & (P % 3 == 2)]
mask = np.zeros(P.shape[0], np.int64)
for j, q in enumerate(Q):
    mask |= (P % q == 1).astype(np.int64) << j
lg = np.log1p(1.0 / (P - 1.0))
bc = np.bincount(mask, minlength=1 << 15)
bl = np.bincount(mask, weights=lg, minlength=1 << 15)
used = np.nonzero(bc)[0]
def cyclic(T):
    return all((b - 1) % a for a in T for b in T if a < b)
rows = []
for r in range(16):
    for T in itertools.combinations(Q, r):
        if not cyclic(T):
            continue
        tm = sum(1 << Q.index(q) for q in T)
        ok = used[(used & tm) == 0]
        need = math.log(4 / 1.5) - sum(math.log(q / (q - 1)) for q in T)
        rows.append((1 + len(T) + int(bc[ok].sum()), need - float(bl[ok].sum()), T))
rows.sort()
print(f"y={y:.3g}: cyclic subsets {len(rows)}, primes 2 mod 3 in (113,y]: {P.shape[0]}")
print(f"bound = {rows[0][0]:,}  best T = {list(rows[0][2])}")
c = min(rows, key=lambda r: r[1])
d = math.prod((q - 2) / (q - 1) for q in c[2])
print(f"smallest remaining log-margin to the target over all T: {c[1]:.4f} at T = {list(c[2])} (must be > 0: no T finished)")
print(f"  density factor of that T: {d:.4f}; Mertens growth of its log-sum from y to 4e11 ~ (d/2) ln(ln 4e11 / ln y) = {d / 2 * math.log(math.log(4e11) / math.log(y)):.4f}")
