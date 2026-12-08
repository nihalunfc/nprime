"""Exhaustive abc hits with c <= X, single thread, written independently of nprime.abc.
For a hit rad(a)rad(b)rad(c) < c, so min(rad a, rad b)^2 * rad(c) < c. For each c we loop over the
integers x < c with rad(x)^2 * rad(c) < c (pre-sorted by radical), take y = c - x and test exactly.
A pair is kept once: from the member with the smaller radical (ties: the smaller number).
Prints decade counts, tail counts, top qualities, max RST ratio and merit.  Usage: python hits_radwalk.py 1e8"""
import sys, math, numpy as np
from numba import njit

@njit(cache=False)
def rad_sieve(X):
    rad = np.ones(X + 1, dtype=np.uint32)
    for p in range(2, X + 1):
        if rad[p] == 1:                      # p prime: untouched so far
            for m in range(p, X + 1, p):
                rad[m] *= p
    return rad

@njit(cache=False)
def walk(rad, X, xs, rx, out_a, out_c):
    n = 0
    nx = len(xs)
    for c in range(3, X + 1):
        rc = np.int64(rad[c])
        for i in range(nx):
            r = rx[i]
            if r * r * rc >= c:
                break
            x = xs[i]
            if x >= c:
                continue
            y = c - x
            ry = np.int64(rad[y])
            if r * ry * rc >= c:
                continue
            # keep once: x must be the "owner" (smaller radical, tie -> smaller value)
            if ry < r or (ry == r and y < x):
                continue
            g, h = x, y
            while h:
                g, h = h, g % h
            if g != 1:
                continue
            out_a[n] = min(x, y); out_c[n] = c
            n += 1
    return n

X = int(float(sys.argv[1]))
rad = rad_sieve(X)
rmax = math.isqrt(X) + 1
small = np.nonzero(rad[1:] <= rmax)[0] + 1
o = np.lexsort((small, rad[small]))
xs = small[o].astype(np.int64); rx = rad[xs].astype(np.int64)
out_a = np.zeros(200000, np.int64); out_c = np.zeros(200000, np.int64)
n = walk(rad, X, xs, rx, out_a, out_c)
a, c = out_a[:n], out_c[:n]; b = c - a
k = rad[a].astype(float) * rad[b].astype(float) * rad[c].astype(float)
q = np.log(c) / np.log(k)
print("X =", X, "hits:", n)
for e in range(1, int(round(math.log10(X))) + 1):
    print(f"c < 10^{e}: {int(np.sum(c < 10**e))}")
for lam in (1.1, 1.2, 1.3, 1.4, 1.5):
    print(f"q > {lam}: {int(np.sum(q > lam))}")
for i in np.argsort(-q)[:8]:
    print(f"top: {a[i]} + {b[i]} = {c[i]}  q = {q[i]:.4f}")
lk = np.log(k)
rho = np.log(c / k) / (4 * np.sqrt(3 * lk / np.log(lk)))
merit = (q - 1) ** 2 * lk * np.log(lk)
i = int(np.argmax(rho)); j = int(np.argmax(merit))
print(f"max rho = {rho[i]:.4f} at {a[i]}+{b[i]}={c[i]};  max merit = {merit[j]:.3f} at {a[j]}+{b[j]}={c[j]}")
for e in range(1, int(round(math.log10(X))) + 1):
    m = (c >= 10 ** (e - 1)) & (c < 10 ** e)
    if m.any():
        print(f"max q in [10^{e-1},10^{e}): {q[m].max():.4f}")
