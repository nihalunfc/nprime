"""All x <= X with 0 < |x^3 - y^2| <= sqrt(x) (numpy, vectorised; independent of nprime.abc).
y is the nearest integer to x^1.5 (float64, then +-1); x^3 - y^2 is evaluated mod 2^64, which is exact
whenever the true value is small; every candidate is re-checked with Python integers.
Then: primitive cases as abc triples, exact quality (sympy factorint), and the bound 3/(3 - ln r/ln x).
Usage: python hall_search.py [X=1e9]"""
import sys, math, numpy as np
from sympy import factorint

def rad(n):
    r = 1
    for p in factorint(n):
        r *= p
    return r

X = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10**9
found = set()
step = 10**7
for lo in range(2, X + 1, step):
    x = np.arange(lo, min(lo + step, X + 1), dtype=np.uint64)
    xf = x.astype(np.float64)
    y0 = np.rint(xf * np.sqrt(xf)).astype(np.uint64)
    x3 = x * x * x                       # wraps mod 2^64
    lim = np.sqrt(xf)
    for d in (-1, 0, 1):
        y = y0 + np.uint64(d) if d >= 0 else y0 - np.uint64(1)
        k = (x3 - y * y).view(np.int64)  # exact if |true k| < 2^63
        idx = np.nonzero((k != 0) & (np.abs(k.astype(np.float64)) <= lim + 1))[0]
        for i in idx:
            xi, yi = int(x[i]), int(y[i])
            kk = xi**3 - yi * yi
            if kk != 0 and kk * kk <= xi:
                found.add((xi, yi, kk))
rows = sorted(found)
print(f"X = {X}: {len(rows)} cases with 0<|x^3-y^2|<=sqrt(x)")
prim = 0
for xi, yi, kk in rows:
    g = math.gcd(xi, yi)
    if g != 1:
        print(f"  non-primitive x={xi} y={yi} k={kk} gcd={g}")
        continue
    prim += 1
    a, b, c = (kk, yi * yi, xi**3) if kk > 0 else (-kk, xi**3, yi * yi)
    assert a + b == c and math.gcd(a, b) == 1
    R = rad(a) * rad(b) * rad(c)
    q = math.log(c) / math.log(R)
    r = math.sqrt(xi) / abs(kk)
    bound = 3 / (3 - math.log(r) / math.log(xi))
    print(f"  primitive x={xi} k={kk} r={r:.3f} q={q:.4f} bound={bound:.4f} q>=bound: {q >= bound - 1e-12}  rad<=|k|xy: {R <= abs(kk)*xi*yi}")
print("primitive:", prim)
