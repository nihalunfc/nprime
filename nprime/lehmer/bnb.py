"""Branch-and-bound for the cyclic-set bound (Lehmer index k >= k_min, 3 does not divide n).

The cyclic-set bound of three.py fixes a list SMALL and enumerates every cyclic subset T of it,
completing each with the smallest T-eligible primes. This module computes the same relaxed
minimum for a much longer list SMALL = the first J primes from 5 (any J; masks are J-bit words), by depth-first search
over include/exclude decisions in increasing order, with the bound

    LB(node) = |chosen so far| + least number of primes, taken in increasing order from the first
               undecided one and skipping those = 1 (mod q) for a chosen q, whose upward-rounded
               log(p/(p-1)) sum crosses log k_min - (log-sum so far).

LB is a valid lower bound for every leaf below the node (later choices only remove primes), and
at a leaf it equals the cyclic-set value of that T. Logs are rounded up and the target down, so
a computed count can only be too small, as in three.py. The result is the exact minimum over all
cyclic T within the first J primes, which is a rigorous lower bound on omega(n).
"""
from __future__ import annotations
import math, time, json, sys
import numpy as np
from numba import njit
from ..sieve import primes_between


@njit(cache=True)
def _prep(ps, J, W):
    n = ps.shape[0]
    mk = np.zeros((n, W), np.uint64)
    lg = np.zeros(n, np.float64)
    for i in range(n):
        p = ps[i]
        for j in range(min(J, i)):
            if p % ps[j] == 1:
                mk[i, j >> 6] |= np.uint64(1) << np.uint64(j & 63)
        lg[i] = math.log1p(1.0 / (p - 1)) * (1.0 + 1e-12) + 1e-300
    return mk, lg


@njit(cache=True)
def _ok(mk, i, T, W):
    for w in range(W):
        if (mk[i, w] & T[w]) != 0:
            return False
    return True


@njit(cache=True)
def _lb(j, T, need, mk, lg, W):
    a = 0.0
    c = 0
    for i in range(j, mk.shape[0]):
        if _ok(mk, i, T, W):
            a += lg[i]
            c += 1
            if a > need:
                return c
    return -1  # did not cross: primes list too short


@njit(cache=True)
def _dfs(j, T, s, c, J, W, target, mk, lg, best, bestT, stats):
    stats[0] += 1
    need = target - s
    if need <= 0.0:
        if c < best[0]:
            best[0] = c; bestT[:] = T
        return
    k = _lb(j, T, need, mk, lg, W)
    if k < 0:
        stats[1] += 1
        return
    if c + k >= best[0]:
        return
    if j == J:
        best[0] = c + k; bestT[:] = T
        return
    if _ok(mk, j, T, W):
        T2 = T.copy()
        T2[j >> 6] |= np.uint64(1) << np.uint64(j & 63)
        _dfs(j + 1, T2, s + lg[j], c + 1, J, W, target, mk, lg, best, bestT, stats)
    _dfs(j + 1, T, s, c, J, W, target, mk, lg, best, bestT, stats)


def run(J=24, k_min=3, y_max=int(1.2e7), start_best=None):
    ps = primes_between(5, y_max).astype(np.int64)
    W = (J + 63) // 64
    mk, lg = _prep(ps, J, W)
    target = math.log(k_min) - 1e-12
    best = np.array([start_best or 10 ** 9], np.int64)
    bestT = np.zeros(W, np.uint64)
    stats = np.zeros(2, np.int64)
    t0 = time.time()
    _dfs(0, np.zeros(W, np.uint64), 0.0, 0, J, W, target, mk, lg, best, bestT, stats)
    T = [int(ps[i]) for i in range(J) if (int(bestT[i >> 6]) >> (i & 63)) & 1]
    return dict(J=J, small_max=int(ps[J - 1]), k_min=k_min, omega_lower_bound=int(best[0]), best_T=T,
                nodes=int(stats[0]), short=int(stats[1]), seconds=round(time.time() - t0, 1), y_max=y_max)


if __name__ == '__main__':
    for J in map(int, sys.argv[1:]):
        print(json.dumps(run(J)), flush=True)
