"""Odd squares past 2.25e18: Descartes-type spoofs m*x with m = s^2 odd, s up to 1e10 and beyond.

Above s ~ 3e9, s^2 and sigma(s^2) overflow 64 bits. The sieve here never needs them exactly:
it computes the abundancy r = sigma(s^2)/s^2 in floating point from the factorisation of s, and
flags s whenever
  * |2 - r| < FLAG_NEAR (the number is close to perfect; checked exactly), or
  * the would-be fake prime x = r/(2 - r) is within X_TOL of an integer (|x| >= 2).
For |2 - r| >= FLAG_NEAR, |x| < 2/FLAG_NEAR and the float error in x is below 1e-6, far inside
X_TOL, so no spoof can be missed; every flagged s is then re-checked with exact integers
(Python big ints from the factorisation). The pass also keeps the closest odd square to perfect
in each decade of s^2.
"""
from __future__ import annotations
import math, time, json, os
import numpy as np
from numba import njit, prange
from .opn import small_primes

FLAG_NEAR = 1e-4
X_TOL = 1e-4
CAP = 1 << 15


@njit(cache=True)
def _chunk(a, m, primes, out_s, nrec, rmin, rarg):
    rem = np.empty(m, np.int64)
    rr = np.empty(m, np.float64)
    for i in range(m):
        rem[i] = a + 2 * i
        rr[i] = 1.0
    last = a + 2 * (m - 1)
    for j in range(1, primes.shape[0]):
        p = primes[j]
        if p * p > last:
            break
        f = ((a + p - 1) // p) * p
        if f % 2 == 0:
            f += p
        i = (f - a) // 2
        while i < m:
            r = rem[i] // p
            e = 1
            while r % p == 0:
                r //= p
                e += 1
            rem[i] = r
            # sigma(p^2e)/p^2e = (1 - p^-(2e+1)) / (1 - 1/p)
            pf = float(p)
            rr[i] *= (1.0 - pf ** (-(2 * e + 1))) / (1.0 - 1.0 / pf)
            i += p
    for i in range(m):
        s = a + 2 * i
        if s == 1:
            continue
        if rem[i] > 1:
            q = float(rem[i])
            rr[i] *= 1.0 + 1.0 / q + 1.0 / (q * q)
        r = rr[i]
        g = 2.0 - r
        ag = g if g >= 0 else -g
        # decade of n = s^2
        dd = int(2.0 * math.log10(float(s)))
        if ag < rmin[dd]:
            rmin[dd] = ag
            rarg[dd] = s
        keep = False
        if ag < FLAG_NEAR:
            keep = True
        else:
            x = r / g
            xr = math.floor(x + 0.5)
            if abs(xr) >= 2 and abs(x - xr) < X_TOL:
                keep = True
        if keep and nrec[0] < out_s.shape[0]:
            out_s[nrec[0]] = s
            nrec[0] += 1


@njit(parallel=True, cache=True)
def _batch(starts, ms, primes, out_s, nrec, rmin, rarg):
    for c in prange(starts.shape[0]):
        _chunk(starts[c], ms[c], primes, out_s[c], nrec[c], rmin[c], rarg[c])


def sigma_sq(s, primes):
    """Exact sigma(s^2) and the factorisation of s (trial division by primes <= sqrt s)."""
    f = {}
    t = s
    for p in primes[1:]:
        p = int(p)
        if p * p > t:
            break
        while t % p == 0:
            f[p] = f.get(p, 0) + 1
            t //= p
    if t > 1:
        f[t] = f.get(t, 0) + 1
    S = 1
    for p, e in f.items():
        S *= (p ** (2 * e + 1) - 1) // (p - 1)
    return S, f


def run(A, Z, chunk=1 << 21, slots=24, log=print, state=None):
    """Odd s in [A, Z] (A odd). Returns flagged s, exact spoof hits and per-decade minima."""
    primes = small_primes(int(math.isqrt(Z)) + 2)
    D = 48
    rmin = np.full(D, np.inf); rarg = np.zeros(D, np.int64)
    hits, near, flagged = [], [], 0
    a = A; t0 = time.time()
    while a <= Z:
        starts = []
        while len(starts) < slots and a <= Z:
            starts.append(a); a += 2 * chunk
        k = len(starts)
        out_s = np.zeros((k, CAP), np.int64); nrec = np.zeros((k, 1), np.int64)
        rm = np.full((k, D), np.inf); ra = np.zeros((k, D), np.int64)
        ms = np.array([min(chunk, (Z - s0) // 2 + 1) for s0 in starts], np.int64)
        _batch(np.array(starts, np.int64), ms, primes, out_s, nrec, rm, ra)
        for dd in range(D):
            j = int(np.argmin(rm[:, dd]))
            if rm[j, dd] < rmin[dd]:
                rmin[dd] = rm[j, dd]; rarg[dd] = ra[j, dd]
        for c in range(k):
            assert nrec[c, 0] < CAP, "flag buffer full"
            for s in out_s[c, :nrec[c, 0]].tolist():
                flagged += 1
                S, f = sigma_sq(s, primes)
                n = s * s
                d = 2 * n - S
                if d != 0 and S % d == 0 and abs(S // d) >= 2:
                    hits.append(dict(s=s, m=str(n), x=S // d, factors={str(p): e for p, e in f.items()}))
                if abs(d) * 10 ** 4 < n:
                    near.append((s, (S - 2 * n) / n))
        if log:
            log(f"  s up to {a - 2:.4e}: flagged {flagged}, hits {len(hits)} ({time.time() - t0:.0f} s)")
    dec = [dict(decade=dd, s=int(rarg[dd]), rel=float(rmin[dd])) for dd in range(D) if np.isfinite(rmin[dd])]
    return dict(A=A, Z=Z, flagged=flagged, hits=hits, decade_min=dec, seconds=round(time.time() - t0, 1),
                near_count=len(near))


if __name__ == '__main__':
    import sys
    A = int(float(sys.argv[1])) | 1; Z = int(float(sys.argv[2]))
    r = run(A, Z)
    print(json.dumps(r)[:2000])
