"""Spoofs with two fake primes (odd).

Parity lemma (proved here). In an odd spoof n = m * prod x_i^{e_i} with
sigma~(n) = sigma(m) prod (1 + x_i + ... + x_i^{e_i}) = 2n, the right side has exactly one
factor 2. A factor 1 + x + ... + x^e with x odd is even exactly when e is odd. So exactly one
component, real or fake, carries an odd exponent, and it is 1 mod 4 in the Euler sense. With
two fake primes both to the first power, (x + 1)(y + 1) is divisible by 4: impossible. So the
first two-fake case is x^1 * y^2 with the real part m an odd square (sigma(m) odd):

    sigma(m) (x + 1)(y^2 + y + 1) = 2 m x y^2,   x = 1 (mod 4).

For each m the solution is x = sigma(m) Y / (k y^2 - sigma(m)(y + 1)), Y = y^2 + y + 1,
k = 2m - sigma(m). As |y| grows, x -> x_inf = sigma(m)/k, with
|x - x_inf| = 2 m sigma(m) |y + 1| / |k D|, D = k y^2 - sigma(m)(y + 1).
An integer x != x_inf needs |x - x_inf| >= delta (delta = distance of x_inf to the nearest
other integer), which bounds |y|. The search runs every odd y with 3 <= |y| <= that bound
(capped at YCAP; capped m are listed). For |y| >= 4 sigma/|k| + 2 one has |D| >= |k| y^2/2 and
|x - x_inf| <= 8 m sigma / (k^2 |y|), so the bound is max(8 m sigma/(k^2 delta), 4 sigma/|k| + 2). Candidates from floating point are re-checked exactly.
"""
from __future__ import annotations
import math, json, time, sys
import numpy as np
from numba import njit

YCAP = 2 * 10 ** 7


@njit(cache=True)
def _search(s_lo, s_hi, sig, out, cap, capped, ncap):
    nout = 0
    for s in range(s_lo, s_hi + 1, 2):
        m = float(s) * float(s)
        S = float(sig[s])          # sigma(s^2)
        k = 2.0 * m - S
        if k == 0.0:
            continue
        xinf = S / k
        if abs(xinf) > 1e8:
            # abundancy of m within 2e-8 of 2: float search is blind here; listed for exact follow-up
            if ncap[0] < capped.shape[0]:
                capped[ncap[0]] = -s
            ncap[0] += 1
            continue
        x0 = math.floor(xinf + 0.5)
        fr = xinf - math.floor(xinf)
        delta = min(fr, 1.0 - fr)
        if delta < 1e-12:
            delta = 1.0
        # rigorous: for |y| >= 4S/|k| + 2, |D| >= |k| y^2 / 2, so |x - xinf| <= 8 m S / (k^2 |y|),
        # which is below delta once |y| > 8 m S / (k^2 delta)
        yb = max(8.0 * m * S / (k * k * delta), 4.0 * S / abs(k) + 2.0) + 2.0
        if yb > YCAP:
            if ncap[0] < capped.shape[0]:
                capped[ncap[0]] = s
            ncap[0] += 1
            yb = YCAP
        Y = int(yb)
        for yy in range(3, Y + 1, 2):
            for sg in (1, -1):
                y = float(sg * yy)
                Yv = y * y + y + 1.0
                D = k * y * y - S * (y + 1.0)
                if D == 0.0:
                    continue
                x = S * Yv / D
                xr = math.floor(x + 0.5)
                if abs(xr) < 2 or xr == x0:
                    continue  # x = x0 (the integer nearest x_inf) is solved exactly as a quadratic in y
                if abs(x - xr) < 1e-6 * max(1.0, abs(x)) or abs(x) > 1e9:
                    if nout < cap:
                        out[nout, 0] = s; out[nout, 1] = int(sg * yy); out[nout, 2] = int(xr) if abs(x) < 9e18 else 0
                    nout += 1
    return nout


@njit(cache=True)
def _sigma_sq_table(N):
    """sigma(s^2) for odd s <= N, as float64 (exact below 2^53, i.e. s up to ~6e7)."""
    spf = np.zeros(N + 1, np.int64)
    for i in range(2, N + 1):
        if spf[i] == 0:
            for j in range(i, N + 1, i):
                if spf[j] == 0:
                    spf[j] = i
    sig = np.zeros(N + 1, np.int64)
    for s in range(1, N + 1, 2):
        t = s; r = 1
        while t > 1:
            p = spf[t]; e = 0
            while t % p == 0:
                t //= p; e += 1
            q = 1; acc = 1
            for _ in range(2 * e):
                q *= p; acc += q
            r *= acc
        sig[s] = r
    return sig


def sigma_sq(s):
    import sympy
    return int(sympy.divisor_sigma(s * s))


def _check(rows, out, n):
    import sympy
    for s, y, _ in out[:n].tolist():
        m = s * s; Sg = sigma_sq(s); Yv = y * y + y + 1
        D = (2 * m - Sg) * y * y - Sg * (y + 1)
        if D == 0 or (Sg * Yv) % D:
            continue
        x = Sg * Yv // D
        if abs(x) < 2 or x % 4 != 1:
            continue
        assert Sg * (x + 1) * Yv == 2 * m * x * y * y
        real_x = x > 1 and sympy.isprime(x) and math.gcd(x, m) == 1
        real_y = abs(y) > 1 and y > 0 and sympy.isprime(y) and math.gcd(y, m) == 1 and y != x
        kind = 'two fakes' if not (real_x or real_y) else ('one fake (y real)' if real_y and not real_x else ('one fake (x real)' if real_x and not real_y else 'odd perfect'))
        rows.append(dict(s=s, m=m, x=x, y=y, kind=kind, n=str(m * x * y * y)))


def _quad_all(rows, S, sig):
    from math import isqrt
    seen = {(r['s'], r['y']) for r in rows}
    out = []
    for s in range(1, S + 1, 2):
        m = s * s; Sg = int(sig[s]); k = 2 * m - Sg
        if k == 0:
            continue
        x0 = (2 * Sg + k) // (2 * k) if k > 0 else -((2 * Sg - k) // (-2 * k))
        for x in (x0 - 1, x0, x0 + 1):
            if abs(x) < 2 or x % 4 != 1:
                continue
            a = 2 * m * x - Sg * (x + 1); b = c = -Sg * (x + 1)
            if a == 0:
                continue
            disc = b * b - 4 * a * c
            if disc < 0:
                continue
            r = isqrt(disc)
            if r * r != disc:
                continue
            for num in (-b + r, -b - r):
                if num % (2 * a) == 0:
                    y = num // (2 * a)
                    if abs(y) >= 3 and y % 2 and (s, y) not in seen:
                        out.append((s, y, x))
    return out


def run(S, block=2000):
    """Search odd s <= S in blocks (each block's float candidates are checked exactly before the next)."""
    t0 = time.time()
    sig = _sigma_sq_table(S)
    cap = 1 << 21
    out = np.zeros((cap, 3), np.int64); capped = np.zeros(1 << 16, np.int64); ncap = np.zeros(1, np.int64)
    rows, ncand = [], 0
    for lo in range(1, S + 1, block):
        n = _search(lo, min(S, lo + block - 1), sig, out, cap, capped, ncap)
        assert n <= cap, (lo, n)
        ncand += n
        _check(rows, out, n)
    extra = _quad_all(rows, S, sig)
    if extra:
        arr = np.array(extra, np.int64)
        _check(rows, arr, len(extra))
    return dict(S=S, rows=rows, candidates=ncand, capped=capped[:min(int(ncap[0]), capped.shape[0])].tolist(), ncapped=int(ncap[0]),
                seconds=round(time.time() - t0, 1))

if __name__ == '__main__':
    S = int(float(sys.argv[1]))
    r = run(S)
    from collections import Counter
    print(S, len(r['rows']), Counter(x['kind'] for x in r['rows']), 'capped', r['ncapped'], r['seconds'])
    for x in r['rows'][:40]: print(x)
    if len(sys.argv) > 2: json.dump(r, open(sys.argv[2], 'w'))
