"""All Carmichael numbers up to X by a Korselt sieve (independent of tables).

Korselt: odd composite n is Carmichael iff n is squarefree and p-1 | n-1 for
every prime p | n.  For a prime p,  (p | n and p-1 | n-1)  <=>  n = p (mod p(p-1)).
So for every odd prime p <= sqrt(X) we multiply rad[n] by p on the
progression n = p (mod p(p-1)) only (X/(p(p-1)) hits), and n is Carmichael
iff the product of its "Korselt-good" primes equals n and n is composite.
Largest prime of a Carmichael n is < sqrt(n) (n = Pm, m = 1 mod P-1, m > 1
forces m >= P), so primes <= sqrt(X) suffice.  Work ~ 0.27 X.

Checked against Pinch's published counts C(10^k).
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit, prange

from ..sieve import simple_sieve

PINCH_COUNTS = {3: 1, 4: 7, 5: 16, 6: 43, 7: 105, 8: 255, 9: 646, 10: 1547,
                11: 3605, 12: 8241, 13: 19279, 14: 44706, 15: 105212,
                16: 246683, 17: 585355, 18: 1401644, 19: 3381806,
                20: 8220777, 21: 20138200}


@njit(cache=True)
def _segment(lo, hi, ps, out, cap):
    # odd n in [lo, hi), lo odd; index i <-> n = lo + 2i
    m = (hi - lo + 1) // 2
    rad = np.ones(m, dtype=np.int64)
    cntp = np.zeros(m, dtype=np.int8)
    for k in range(ps.shape[0]):
        p = ps[k]
        if p * p > hi:
            break
        M = p * (p - 1)
        # first n >= lo with n = p mod M
        r = (p - lo) % M
        n = lo + r
        while n < hi:
            i = (n - lo) >> 1
            rad[i] *= p
            cntp[i] += 1
            n += M
    c = 0
    for i in range(m):
        n = lo + 2 * i
        if cntp[i] >= 2 and rad[i] == n:
            if c < cap:
                out[c] = n
            c += 1
    return c


@njit(parallel=True, cache=True)
def _run(X, seg, ps, nseg, cap):
    outs = np.zeros((nseg, cap), dtype=np.int64)
    cnts = np.zeros(nseg, dtype=np.int64)
    for s in prange(nseg):
        lo = 1 + s * seg
        hi = min(lo + seg, X + 1)
        if lo % 2 == 0:
            lo += 1
        cnts[s] = _segment(lo, hi, ps, outs[s], cap)
    return outs, cnts


def carmichael_upto(X: int, seg: int = 1 << 25, cap: int = 4096) -> np.ndarray:
    ps = simple_sieve(int(math.isqrt(X)) + 1)
    ps = ps[ps > 2].astype(np.int64)
    nseg = (X + seg - 1) // seg
    out = []
    # run in batches of segments to bound memory
    B = 64
    for b0 in range(0, nseg, B):
        nb = min(B, nseg - b0)
        lo0 = b0 * seg
        outs, cnts = _run_batch(X, seg, ps, b0, nb, cap)
        if (cnts > cap).any():
            raise RuntimeError("segment cap exceeded")
        for s in range(nb):
            out.extend(outs[s, :cnts[s]].tolist())
    return np.array(sorted(out), dtype=np.int64)


@njit(parallel=True, cache=True)
def _run_batch(X, seg, ps, b0, nb, cap):
    outs = np.zeros((nb, cap), dtype=np.int64)
    cnts = np.zeros(nb, dtype=np.int64)
    for t in prange(nb):
        s = b0 + t
        lo = 1 + s * seg
        hi = min(lo + seg, X + 1)
        if lo >= hi:
            continue
        cnts[t] = _segment(lo, hi, ps, outs[t], cap)
    return outs, cnts
