"""Odd perfect numbers, computationally (tests OP1-OP7, see docs/research/OPN_PREREG.md).

Nothing here proves or disproves the existence of an odd perfect number. The
code measures near misses: odd n whose abundancy sigma(n)/n is close to 2,
Descartes-type spoofs D = n*x with sigma(n)(x+1) = 2nx, and squared pseudo-prime
spoofs sigma(n)(x^2+x+1) = 2nx^2.

Two sieves:
  * ``odd_pass(N)``  every odd n <= N (segmented divisor-sum sieve)
  * ``square_pass(S)`` every odd square n = s^2, s <= S (sieve on s, sigma(s^2)
    from the factorisation of s), reaching n <= S^2.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange

LO, HI, NB = 1.0, 4.0, 30000            # coarse abundancy histogram, width 1e-4
FW, FNB = 1e-2, 200000                  # fine histogram on [2-FW, 2+FW], width 1e-7
NEAR_K = 2000                           # keep every odd n with |sigma-2n| <= NEAR_K
AMAX = 8                                # largest pseudo-prime exponent searched
CAP = 1 << 14                           # record buffer per chunk


def small_primes(n):
    s = np.ones(n + 1, dtype=np.bool_)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0].astype(np.int64)


@njit(cache=True)
def _dec(n):
    k = 0
    v = n
    while v >= 10:
        v //= 10
        k += 1
    return k


@njit(cache=True)
def _isqrt(v):
    if v <= 0:
        return 0
    r = np.int64(math.sqrt(float(v)))
    while r * r > v:
        r -= 1
    while (r + 1) * (r + 1) <= v:
        r += 1
    return r


@njit(cache=True)
def _sigma_chunk(a, m, primes, rem, sig):
    """sigma(n) for odd n = a, a+2, ..., (m values). rem, sig scratch arrays."""
    for i in range(m):
        rem[i] = a + 2 * i
        sig[i] = 1
    last = a + 2 * (m - 1)
    for j in range(1, primes.shape[0]):          # odd primes only
        p = primes[j]
        if p * p > last:
            break
        # first odd multiple of p >= a
        f = ((a + p - 1) // p) * p
        if f % 2 == 0:
            f += p
        i = (f - a) // 2
        while i < m:
            r = rem[i] // p
            pk = p
            t = 1 + p
            while r % p == 0:
                r //= p
                pk *= p
                t += pk
            rem[i] = r
            sig[i] *= t
            i += p
    for i in range(m):
        if rem[i] > 1:
            sig[i] *= rem[i] + 1


@njit(cache=True)
def _process(a, m, primes, hist, fine, near_n, near_s, nnear, toth_n, toth_x, ntoth,
             q2_n, q2_x, nq2, neg_n, neg_x, nneg, abund, cnt):
    rem = np.empty(m, np.int64)
    sig = np.empty(m, np.int64)
    _sigma_chunk(a, m, primes, rem, sig)
    for i in range(m):
        n = a + 2 * i
        s = sig[i]
        dd = _dec(n)
        cnt[dd] += 1
        I = s / n
        b = int((I - LO) * (NB / (HI - LO)))
        if b < 0:
            b = 0
        if b >= NB:
            b = NB - 1
        hist[dd, b] += 1
        if I >= 2.0:
            abund[dd] += 1
        u = I - 2.0 + FW
        if u >= 0.0 and u < 2 * FW:
            fine[dd, int(u * (FNB / (2 * FW)))] += 1
        e = s - 2 * n
        if e <= NEAR_K and e >= -NEAR_K and nnear[0] < CAP:
            near_n[nnear[0]] = n
            near_s[nnear[0]] = s
            nnear[0] += 1
        d = 2 * n - s
        if d > 0:
            if s % d == 0 and ntoth[0] < CAP:            # Toth's set S
                toth_n[ntoth[0]] = n
                toth_x[ntoth[0]] = s // d
                ntoth[0] += 1
            # pseudo-prime x used alpha times, alpha = 2..AMAX:
            #   sigma(n) (1 + x + ... + x^alpha) = 2 n x^alpha.
            # gcd(x, 1+...+x^alpha) = 1, so x^alpha | sigma(n); then q = sigma/x^alpha
            # and q (1 + ... + x^alpha) = 2n exactly (int64, no overflow).
            # 1 + 1/x < 2n/sigma < x/(x-1) puts the real root x_alpha in
            # (x1, x1 + 1) with x1 = sigma/d, so the integer candidates are
            # floor(x1) and floor(x1) + 1; x^2 | sigma is tested first.
            x1 = s // d
            for xx in range(max(2, x1), x1 + 2):
                if xx * xx > s or s % (xx * xx) != 0:
                    continue
                pw = xx * xx
                for al in range(2, AMAX + 1):
                    if al > 2:
                        if pw > s // xx:
                            break
                        pw *= xx
                    if s % pw != 0:
                        break
                    q = s // pw
                    acc = np.int64(0)
                    t = np.int64(1)
                    for _ in range(al + 1):
                        acc += q * t
                        t *= xx
                    if acc == 2 * n and nq2[0] < CAP:
                        q2_n[nq2[0]] = n * 100 + al
                        q2_x[nq2[0]] = xx
                        nq2[0] += 1
        elif d < 0:
            # Voight-type: negative pseudo-prime x = -sigma/(sigma-2n), used once
            if s % (-d) == 0 and nneg[0] < CAP:
                neg_n[nneg[0]] = n
                neg_x[nneg[0]] = -(s // (-d))
                nneg[0] += 1


@njit(parallel=True, cache=True)
def _batch(starts, ms, primes, hist, fine, near_n, near_s, nnear, toth_n, toth_x, ntoth,
           q2_n, q2_x, nq2, neg_n, neg_x, nneg, abund, cnt):
    for c in prange(starts.shape[0]):
        _process(starts[c], ms[c], primes, hist[c], fine[c], near_n[c], near_s[c], nnear[c],
                 toth_n[c], toth_x[c], ntoth[c], q2_n[c], q2_x[c], nq2[c], neg_n[c], neg_x[c], nneg[c], abund[c], cnt[c])


def odd_pass(N, chunk=1 << 21, slots=16, log=print):
    """All odd n in [1, N]. Returns a dict of numpy arrays / lists."""
    N = int(N)
    primes = small_primes(int(math.isqrt(N)) + 2)
    D = len(str(N)) + 1
    tot = dict(hist=np.zeros((D, NB), np.int64), fine=np.zeros((D, FNB), np.int64),
               abund=np.zeros(D, np.int64), cnt=np.zeros(D, np.int64))
    near, toth, q2, neg = [], [], [], []
    a = 1
    t0 = time.time()
    while a <= N:
        starts = []
        while len(starts) < slots and a <= N:
            starts.append(a)
            a += 2 * chunk
        k = len(starts)
        hist = np.zeros((k, D, NB), np.int64)
        fine = np.zeros((k, D, FNB), np.int64)
        bufs = [np.zeros((k, CAP), np.int64) for _ in range(8)]
        cn = [np.zeros((k, 1), np.int64) for _ in range(4)]
        abund = np.zeros((k, D), np.int64)
        cnt = np.zeros((k, D), np.int64)
        st = np.array(starts, np.int64)
        ms = np.array([min(chunk, (N - s0) // 2 + 1) for s0 in starts], np.int64)
        _batch(st, ms, primes, hist, fine, bufs[0], bufs[1], cn[0], bufs[2], bufs[3], cn[1],
               bufs[4], bufs[5], cn[2], bufs[6], bufs[7], cn[3], abund, cnt)
        # drop values beyond N in the last chunk
        tot["hist"] += hist.sum(0)
        tot["fine"] += fine.sum(0)
        tot["abund"] += abund.sum(0)
        tot["cnt"] += cnt.sum(0)
        for c in range(k):
            assert max(cn[j][c, 0] for j in range(4)) < CAP
            near += list(zip(bufs[0][c, :cn[0][c, 0]].tolist(), bufs[1][c, :cn[0][c, 0]].tolist()))
            toth += list(zip(bufs[2][c, :cn[1][c, 0]].tolist(), bufs[3][c, :cn[1][c, 0]].tolist()))
            q2 += [(v // 100, v % 100, x) for v, x in zip(bufs[4][c, :cn[2][c, 0]].tolist(), bufs[5][c, :cn[2][c, 0]].tolist())]
            neg += list(zip(bufs[6][c, :cn[3][c, 0]].tolist(), bufs[7][c, :cn[3][c, 0]].tolist()))
        log(f"  odd pass: up to {a - 2:.3e} ({time.time() - t0:.0f} s)")
    # The last batch may overrun N: histograms then include n slightly above N.
    # The run uses N with a whole number of batches when exactness matters
    # (tested); records are filtered here.
    top = a - 2
    return dict(N=N, top=top, near=sorted(t for t in near if t[0] <= N),
                toth=sorted(t for t in toth if t[0] <= N), q2=sorted(t for t in q2 if t[0] <= N),
                neg=sorted(t for t in neg if t[0] <= N), **tot)


# ---------------------------------------------------------------- odd squares
@njit(cache=True)
def _square_chunk(a, m, primes, out_s, out_sig, nrec, near_lim, mins, cnt, rmin, rarg):
    rem = np.empty(m, np.int64)
    sig = np.empty(m, np.int64)
    for i in range(m):
        rem[i] = a + 2 * i
        sig[i] = 1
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
            # sigma(p^(2e)) = 1 + p + ... + p^(2e)
            t = 1
            pk = 1
            for _ in range(2 * e):
                pk *= p
                t += pk
            sig[i] *= t
            i += p
    for i in range(m):
        s = a + 2 * i
        if rem[i] > 1:
            r = rem[i]
            sig[i] *= r * r + r + 1
        n = s * s
        S = sig[i]
        dd = _dec(n)
        cnt[dd] += 1
        e = S - 2 * n
        ae = e if e >= 0 else -e
        if ae < mins[dd]:
            mins[dd] = ae
        rel = ae / n
        if s > 1 and rel < rmin[dd]:
            rmin[dd] = rel
            rarg[dd] = s
        d = 2 * n - S
        keep = False
        if d > 0 and S % d == 0:
            keep = True
        if d < 0 and S % (-d) == 0:
            keep = True
        if ae <= near_lim:
            keep = True
        if keep and nrec[0] < out_s.shape[0]:
            out_s[nrec[0]] = s
            out_sig[nrec[0]] = S
            nrec[0] += 1


@njit(parallel=True, cache=True)
def _square_batch(starts, ms, primes, out_s, out_sig, nrec, near_lim, mins, cnt, rmin, rarg):
    for c in prange(starts.shape[0]):
        _square_chunk(starts[c], ms[c], primes, out_s[c], out_sig[c], nrec[c], near_lim, mins[c], cnt[c],
                      rmin[c], rarg[c])


def square_pass(S, chunk=1 << 21, slots=16, near_lim=10 ** 6, log=print):
    """Every odd square n = s^2 with odd s <= S. Records Toth hits and |sigma-2n| <= near_lim."""
    S = int(S)
    assert S <= 2 * 10 ** 9, "sigma(s^2) must fit in int64"
    primes = small_primes(int(math.isqrt(S)) + 2)
    recs = []
    D = 2 * len(str(S)) + 2
    mins = np.full(D, np.iinfo(np.int64).max, np.int64)
    cnt = np.zeros(D, np.int64)
    rmin = np.full(D, np.inf)
    rarg = np.zeros(D, np.int64)
    a = 1
    t0 = time.time()
    while a <= S:
        starts = []
        while len(starts) < slots and a <= S:
            starts.append(a)
            a += 2 * chunk
        k = len(starts)
        out_s = np.zeros((k, CAP), np.int64)
        out_sig = np.zeros((k, CAP), np.int64)
        nrec = np.zeros((k, 1), np.int64)
        mn = np.full((k, D), np.iinfo(np.int64).max, np.int64)
        cn = np.zeros((k, D), np.int64)
        rm = np.full((k, D), np.inf)
        ra = np.zeros((k, D), np.int64)
        ms = np.array([min(chunk, (S - s0) // 2 + 1) for s0 in starts], np.int64)
        _square_batch(np.array(starts, np.int64), ms, primes, out_s, out_sig, nrec, near_lim, mn, cn, rm, ra)
        mins = np.minimum(mins, mn.min(0))
        for dd in range(D):
            j = int(np.argmin(rm[:, dd]))
            if rm[j, dd] < rmin[dd]:
                rmin[dd] = rm[j, dd]
                rarg[dd] = ra[j, dd]
        cnt += cn.sum(0)
        for c in range(k):
            assert nrec[c, 0] < CAP
            recs += list(zip(out_s[c, :nrec[c, 0]].tolist(), out_sig[c, :nrec[c, 0]].tolist()))
        log(f"  square pass: s up to {a - 2:.3e} ({time.time() - t0:.0f} s)")
    recs = sorted(r for r in recs if r[0] <= S)
    return dict(S=S, top=a - 2, recs=recs, mins=mins, cnt=cnt, rmin=rmin, rarg=rarg)


# ---------------------------------------------------------------- exact helpers
def sigma_exact(n):
    """sigma(n) with sympy (arbitrary precision), for checks."""
    import sympy
    s = 1
    for p, e in sympy.factorint(n).items():
        p, e = int(p), int(e)
        s *= (p ** (e + 1) - 1) // (p - 1)
    return s


def factor_str(n):
    import sympy
    f = sympy.factorint(n)
    return " * ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(f.items()))


@njit(cache=True)
def _div_chunk(a, m, primes, lo, hi, out):
    rem = np.empty(m, np.int64)
    sig = np.empty(m, np.int64)
    _sigma_chunk(a, m, primes, rem, sig)
    for i in range(m):
        n = a + 2 * i
        I = sig[i] / n
        if I >= lo and I < hi:
            out[0] += 1
            if n % 3 == 0:
                out[1] += 1
            if n % 5 == 0:
                out[2] += 1
            if n % 15 == 0:
                out[3] += 1


def divisibility_control(N, lo, hi, chunk=1 << 20):
    """Among odd n <= N with lo <= sigma(n)/n < hi: counts (all, 3|n, 5|n, 15|n)."""
    primes = small_primes(int(math.isqrt(N)) + 2)
    out = np.zeros(4, np.int64)
    a = 1
    while a <= N:
        m = min(chunk, (N - a) // 2 + 1)
        _div_chunk(a, m, primes, lo, hi, out)
        a += 2 * chunk
    return out.tolist()
