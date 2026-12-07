"""Fast Kaprekar-routine engine on difference vectors (numba).

For n digits a1>=...>=an in base B the routine's output depends only on
d_i = a_i - a_{n+1-i} (i = 1..k, k = n//2), because
    desc - asc = sum_i d_i (B^(n-i) - B^(i-1)).
So the state space is the set of non-increasing k-tuples (d1>=...>=dk>=0),
about B^k/k! states instead of B^n numbers. State 0 (all digits equal) is
the trivial fixed point and is excluded from every count.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _step(code, B, n, k):
    # decode d-vector (most significant = d1)
    d = np.empty(k, np.int64)
    c = code
    for i in range(k - 1, -1, -1):
        d[i] = c % B
        c //= B
    D = 0
    for i in range(k):
        D += d[i] * (B ** (n - 1 - i) - B ** i)
    dig = np.empty(n, np.int64)
    for i in range(n):
        dig[i] = D % B
        D //= B
    dig.sort()  # ascending
    out = 0
    for i in range(k):
        out = out * B + (dig[n - 1 - i] - dig[i])
    return out


@njit(cache=True)
def _valid(code, B, k):
    prev = B
    c = code
    d = np.empty(k, np.int64)
    for i in range(k - 1, -1, -1):
        d[i] = c % B
        c //= B
    for i in range(k):
        if d[i] > prev:
            return False
        prev = d[i]
    return code != 0


@njit(cache=True)
def analyse(B, n):
    """Return (cycle_id_of_each_cycle_rep, lengths, reps, max_tail, nstates).

    Walk every valid start; colour states by walk id to find terminal cycles.
    """
    k = n // 2
    N = B ** k
    nxt = np.empty(N, np.int64)
    for s in range(N):
        nxt[s] = _step(s, B, n, k)
    state = np.zeros(N, np.int64)     # 0 unseen, >0 walk id, -1 done
    depth = np.full(N, -1, np.int64)  # distance to cycle
    cyc_len = np.zeros(N, np.int64)   # for cycle members / propagated
    reps = []
    lens = []
    path = np.empty(N + 1, np.int64)
    wid = 0
    nvalid = 0
    for s0 in range(1, N):
        if not _valid(s0, B, k):
            continue
        nvalid += 1
        if state[s0] == -1:
            continue
        wid += 1
        m = 0
        s = s0
        while state[s] == 0:
            state[s] = wid
            path[m] = s
            m += 1
            s = nxt[s]
        if state[s] == wid:  # new cycle found
            # locate s in path
            j = 0
            while path[j] != s:
                j += 1
            L = m - j
            rep = s
            for t in range(j, m):
                depth[path[t]] = 0
                cyc_len[path[t]] = L
                if path[t] < rep:
                    rep = path[t]
            reps.append(rep)
            lens.append(L)
            m = j
        # unwind tail
        base = depth[s]
        cl = cyc_len[s]
        for t in range(m - 1, -1, -1):
            base += 1
            depth[path[t]] = base
            cyc_len[path[t]] = cl
        for t in range(m):
            state[path[t]] = -1
        state[s] = -1
    maxtail = 0
    for s0 in range(1, N):
        if _valid(s0, B, k) and depth[s0] > maxtail:
            maxtail = depth[s0]
    return np.array(lens, np.int64), np.array(reps, np.int64), maxtail, nvalid


def decode(code, B, k):
    d = []
    for _ in range(k):
        d.append(code % B)
        code //= B
    return tuple(reversed(d))


def cycles(B, n):
    """List of (length, rep d-vector) for nontrivial terminal cycles (cycle {0} excluded)."""
    lens, reps, maxtail, nvalid = analyse(B, n)
    k = n // 2
    out = [(int(L), decode(int(r), B, k)) for L, r in zip(lens, reps) if r != 0]
    return sorted(out), int(maxtail), int(nvalid)


def value_of(dvec, B, n):
    """Kaprekar number (the n-digit difference) produced from a d-vector."""
    return sum(int(d) * (B ** (n - 1 - i) - B ** i) for i, d in enumerate(dvec))
