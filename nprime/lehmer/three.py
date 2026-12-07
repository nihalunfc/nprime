"""Lehmer's totient problem, case 3 | n: a rigorous lower bound on omega(n).

Facts used (all proved in docs/paper/lehmer, Section 2):
  (F1) a Lehmer number n is odd, squarefree and *cyclic*: no prime p | n
       has p = 1 (mod q) for another prime q | n.
  (F2) n/phi(n) = k + 1/phi(n) with k = (n-1)/phi(n) an integer, so
       prod_{p|n} p/(p-1) > k.
  (F3) if 3 | n then every other prime p | n is = 2 (mod 3) (by F1) and
       k = 1 (mod 3), so k >= 4.

Bound.  Fix a list SMALL of small primes = 2 (mod 3).  For a Lehmer number
n with 3 | n put T = {q in SMALL : q | n}.  By F1, T is cyclic and every
other prime p | n is > max(SMALL), = 2 (mod 3), and p != 1 (mod q) for
all q in T ("T-eligible").  Replacing those primes by the smallest
T-eligible primes can only raise prod p/(p-1).  Hence

    4 < (3/2) * prod_{q in T} q/(q-1) * P_T(N),
    P_T(N) = product of p/(p-1) over the first N T-eligible primes,

where N = omega(n) - 1 - |T|.  So omega(n) >= min_T (1 + |T| + N_T) with
N_T the least N for which the right side exceeds 4.  Logs are summed with
an upward bias per term, so a computed N_T can only be too small: the
bound stays valid under rounding.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

from ..sieve import primes_between

SMALL = (5, 11, 17, 23, 29, 41, 47, 53, 59, 71, 83, 89, 101, 107, 113)


SMALL_NO3 = (5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)


def cyclic_subsets(small=SMALL):
    m = len(small)
    out = []
    for T in range(1 << m):
        qs = [small[i] for i in range(m) if T >> i & 1]
        if all((b - 1) % a for a in qs for b in qs if a < b):
            out.append(T)
    return np.array(out, dtype=np.int64)


@njit(cache=True)
def _masks(ps, small, only2mod3=True):
    n = ps.shape[0]
    mk = np.zeros(n, dtype=np.int64)
    lg = np.zeros(n, dtype=np.float64)
    ok = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        p = ps[i]
        if p % 3 == 0 or (only2mod3 and p % 3 != 2):
            continue
        ok[i] = 1
        m = 0
        for j in range(small.shape[0]):
            if p % small[j] == 1:
                m |= 1 << j
        mk[i] = m
        # upward-biased log(p/(p-1))
        lg[i] = math.log1p(1.0 / (p - 1)) * (1.0 + 1e-12) + 1e-300
    return mk, lg, ok


@njit(cache=True)
def _scan(mk, lg, ok, Ts, need, cnt, acc, done, res, ps, lastp):
    """Advance every unfinished T through this chunk.

    Primes are first binned by their exclusion mask; a T only needs the bins
    disjoint from it.  A T whose threshold is crossed inside the chunk is
    rescanned prime by prime to find the exact crossing index.
    """
    nb = 0
    for i in range(mk.shape[0]):
        if ok[i] and mk[i] + 1 > nb:
            nb = mk[i] + 1
    bc = np.zeros(nb, dtype=np.int64)
    bl = np.zeros(nb, dtype=np.float64)
    for i in range(mk.shape[0]):
        if ok[i]:
            bc[mk[i]] += 1
            bl[mk[i]] += lg[i]
    used = np.nonzero(bc)[0]
    for t in range(Ts.shape[0]):
        if done[t]:
            continue
        T = Ts[t]
        sa = 0.0
        sc = 0
        for u in used:
            if (u & T) == 0:
                sa += bl[u]
                sc += bc[u]
        if acc[t] + sa * (1.0 + 1e-12) <= need[t]:
            acc[t] += sa
            cnt[t] += sc
            continue
        a = acc[t]
        c = cnt[t]
        for i in range(mk.shape[0]):
            if ok[i] and (mk[i] & T) == 0:
                a += lg[i]
                c += 1
                if a > need[t]:
                    done[t] = 1
                    res[t] = c
                    lastp[t] = ps[i]
                    break
        acc[t] = a
        cnt[t] = c


def run(y_max=int(2e10), chunk=int(5e7), small=SMALL, log=print, progress=None,
        k_min=4, with3=True):
    """with3=True: case 3 | n (pool = primes 2 mod 3, base factor 3/2).
    with3=False: case 3 does not divide n (pool = all primes >= 5), base 1.
    k_min: lower bound for the Lehmer index k (4 when 3 | n; 2 or 3 otherwise)."""
    small_a = np.array(small, dtype=np.int64)
    Ts = cyclic_subsets(small)
    gain = np.array([sum(math.log(q / (q - 1)) for i, q in enumerate(small) if T >> i & 1)
                     for T in Ts])
    # need: pool log-sum must exceed log(4/(3/2)) - gain(T); use a slightly
    # smaller threshold (downward bias) so N_T can only be underestimated.
    base = math.log(1.5) if with3 else 0.0
    need = (math.log(k_min) - base - gain) - 1e-12
    nT = len(Ts)
    cnt = np.zeros(nT, dtype=np.int64)
    acc = np.zeros(nT)
    done = np.zeros(nT, dtype=np.uint8)
    res = np.zeros(nT, dtype=np.int64)
    lastp = np.zeros(nT, dtype=np.int64)
    pop = np.array([bin(int(T)).count("1") for T in Ts])
    lo = max(small) + 1
    # primes = 2 (mod 3) below lo, for the lower bound on n
    _sm = [q for q in range(5, lo) if all(q % d for d in range(2, int(q**.5) + 1)) and (q % 3 == 2 or (not with3 and q % 3 == 1))]
    cum_n = len(_sm)
    cum_log10 = sum(math.log10(q) for q in _sm)
    pop0 = 1 if with3 else 0
    checkpoints = [(lo, cum_n, cum_log10)]
    while lo < y_max:
        hi = min(lo + chunk, y_max)
        ps = primes_between(lo, hi).astype(np.int64)
        mk, lg, ok = _masks(ps, small_a, with3)
        _scan(mk, lg, ok, Ts, need, cnt, acc, done, res, ps, lastp)
        two = ps[ps % 3 == 2] if with3 else ps[ps % 3 != 0]
        cum_n += int(two.shape[0])
        cum_log10 += float(np.log10(two.astype(np.float64)).sum()) * (1.0 - 1e-12)
        checkpoints.append((int(hi), cum_n, cum_log10))
        if progress is not None:
            progress(int(hi), int(np.min(np.where(done == 1, pop0 + pop + res, pop0 + pop + cnt))))
        # bound so far: undone T have K >= 1+|T|+cnt
        Kcur = np.where(done == 1, pop0 + pop + res, pop0 + pop + cnt)
        kmin = int(Kcur.min())
        # finished when the minimum is attained by a done T and no undone T can be lower
        und = done == 0
        lower_undone = int((pop0 + pop + cnt)[und].min()) if und.any() else 10**18
        lower_done = int((pop0 + pop + res)[~und].min()) if (~und).any() else 10**18
        log(f"  y={hi:.3e}  done {int(done.sum())}/{nT}  min K so far {kmin:,}  (done {lower_done:,}, undone >= {lower_undone:,})")
        if lower_done <= lower_undone:
            break
        lo = hi
    K = np.where(done == 1, pop0 + pop + res, pop0 + pop + cnt)
    i = int(np.argmin(K))
    best_T = [q for j, q in enumerate(small) if Ts[i] >> j & 1]
    # n >= 3 * (product of the K-1 smallest primes = 2 mod 3): use the last
    # checkpoint whose count does not exceed K-1 (a valid, slightly weaker bound)
    Kb = int(K[i])
    lg_n = math.log10(3.0) if with3 else 0.0
    for (_, c_, l_) in checkpoints:
        if c_ <= Kb - pop0:
            lg_n = (math.log10(3.0) if with3 else 0.0) + l_
    # naive bound (Hagis-type: no cyclic exclusions, all small primes allowed)
    return {
        "omega_lower_bound": int(K[i]),
        "log10_n_lower_bound": lg_n,
        "checkpoints": checkpoints[::max(1, len(checkpoints) // 200)],
        "complete": bool(done[i]) and int(K[i]) <= int((pop0 + pop + cnt)[done == 0].min() if (done == 0).any() else 10**18),
        "best_T": best_T,
        "last_prime": int(lastp[i]),
        "y_reached": int(hi),
        "n_subsets": int(nT),
        "per_T_top": sorted(
            [{"T": [q for j, q in enumerate(small) if Ts[t] >> j & 1], "K": int(K[t]), "done": bool(done[t])}
             for t in range(nT)], key=lambda d: d["K"])[:12],
    }


@njit(cache=True)
def _naive_scan(ps, acc, need, cnt):
    for i in range(ps.shape[0]):
        p = ps[i]
        if p % 3 != 2:
            continue
        acc += math.log1p(1.0 / (p - 1)) * (1.0 + 1e-12)
        cnt += 1
        if acc > need:
            return acc, cnt, p, True
    return acc, cnt, 0, False


def naive(y_max=int(1e9), chunk=int(5e7)):
    """Hagis-type bound: 3 * first N primes = 2 mod 3 from 5, no exclusions."""
    need = math.log(8.0 / 3.0) - 1e-12
    acc, cnt, lo = 0.0, 0, 5
    while lo < y_max:
        ps = primes_between(lo, lo + chunk).astype(np.int64)
        acc, cnt, p, hit = _naive_scan(ps, acc, need, cnt)
        if hit:
            return {"omega_lower_bound": 1 + int(cnt), "last_prime": int(p)}
        lo += chunk
    return {"omega_lower_bound": None}
