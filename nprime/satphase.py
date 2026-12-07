"""P vs NP through phase transitions (study C1, Clay problem track).

Random constraint problems change from almost-always-solvable to almost-never-solvable
at a sharp clause density alpha = M/N.  This module measures that change, the shape of
the solution space on both sides, and what it costs algorithms to cross it:

  2-SAT      in P (implication graph, linear time)          continuous transition
  3-SAT      NP-complete                                    discontinuous (backbone jumps)
  3-XORSAT   in P (Gaussian elimination over GF(2))         same clustering geometry as 3-SAT
  FACTOR     factoring written as SAT (see satfactor.py)    in NP and coNP

  C1  exact enumeration of every solution for N <= 20: P(sat), entropy, backbone, clusters
  C2  finite-size scaling: window W(N) ~ N^(-1/nu) and the project's twin test N*(eps)
  C3  cost: CDCL conflicts vs alpha and N (easy-hard-easy), exponential rate at the peak
  C4  local search (focused walk) vs Gaussian elimination on 3-XORSAT, and on 3-SAT

Random-instance behaviour is average-case; it says nothing about worst-case P vs NP
(Levin 1986; Bogdanov-Trevisan 2006).
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

ALPHA_S = {2: 1.0, 3: 4.26675, 4: 9.931}   # 2-SAT proven; k>=3 cavity values (MMZ 2006)
XOR_S = {3: 0.917935}                       # 3-XORSAT satisfiability (proven, Dubois-Mandler 2002)
XOR_D = {3: 0.818469}                       # 3-XORSAT clustering (2-core appears)
SAT_D = {3: 3.86, 4: 9.38}                  # clustering alpha_d (KMRSZ 2007)


def gen_ksat(n, m, k, rng):
    """m clauses, k distinct variables each, random signs.  vars (m,k) int32, neg (m,k) bool."""
    v = rng.integers(0, n, (m, k), dtype=np.int64)
    while k > 1:
        s = np.sort(v, 1)
        bad = np.any(s[:, 1:] == s[:, :-1], 1)
        if not bad.any():
            break
        v[bad] = rng.integers(0, n, (int(bad.sum()), k))
    return v.astype(np.int32), rng.random((m, k)) < 0.5


def to_dimacs(v, neg):
    return ((v.astype(np.int64) + 1) * np.where(neg, -1, 1)).tolist()


def pool_map(func, tasks, workers=4):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(func, tasks, chunksize=1))


# --------------------------------------------------------------------------- C1 exact enumeration

@njit(cache=True)
def enumerate_solutions(n, v, neg, xor):
    """Every satisfying assignment (as an int bitmask).  xor=True: neg[:,0] is the parity."""
    m, k = v.shape
    out = np.empty(1 << n, np.int64)
    c = 0
    for x in range(1 << n):
        ok = True
        for j in range(m):
            if xor:
                s = 0
                for t in range(k):
                    s ^= (x >> v[j, t]) & 1
                if s != (1 if neg[j, 0] else 0):
                    ok = False
                    break
            else:
                sat = False
                for t in range(k):
                    if (((x >> v[j, t]) & 1) == 1) != neg[j, t]:
                        sat = True
                        break
                if not sat:
                    ok = False
                    break
        if ok:
            out[c] = x
            c += 1
    return out[:c]


@njit(cache=True)
def _root(par, x):
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


@njit(cache=True)
def geometry(n, sols):
    """(backbone fraction, clusters under single flips, largest-cluster share, mean pair distance/N)."""
    s = len(sols)
    idx = -np.ones(1 << n, np.int64)
    for i in range(s):
        idx[sols[i]] = i
    par = np.arange(s)
    for i in range(s):
        for b in range(n):
            j = idx[sols[i] ^ (1 << b)]
            if j > i:
                ra = _root(par, i)
                rb = _root(par, j)
                if ra != rb:
                    par[ra] = rb
    cnt = np.zeros(s, np.int64)
    for i in range(s):
        cnt[_root(par, i)] += 1
    ncl = 0
    big = 0
    for i in range(s):
        if cnt[i] > 0:
            ncl += 1
            big = max(big, cnt[i])
    andv = sols[0]
    orv = sols[0]
    for i in range(s):
        andv &= sols[i]
        orv |= sols[i]
    bb = 0
    for b in range(n):
        if ((andv >> b) & 1) == ((orv >> b) & 1):
            bb += 1
    np.random.seed(s)
    tot = 0.0
    npairs = min(4000, s * (s - 1) // 2)
    for t in range(npairs):
        d = sols[np.random.randint(s)] ^ sols[np.random.randint(s)]
        h = 0
        while d:
            d &= d - 1
            h += 1
        tot += h
    return bb / n, ncl, big / s, tot / max(1, npairs) / n


def c1_task(args):
    fam, n, alpha, seed, trials = args
    rng = np.random.default_rng(seed)
    m = int(round(alpha * n))
    rows = []
    for _ in range(trials):
        v, neg = gen_ksat(n, m, 3, rng)
        sols = enumerate_solutions(n, v, neg, fam == "3xor")
        if len(sols) == 0:
            rows.append((0, np.nan, np.nan, np.nan, np.nan, np.nan))
        else:
            bb, ncl, big, md = geometry(n, sols)
            rows.append((1, math.log2(len(sols)) / n, bb, ncl, big, md))
    a = np.array(rows, float)
    sat = a[:, 0] > 0
    out = {"fam": fam, "n": n, "alpha": alpha, "trials": trials, "p_sat": float(sat.mean())}
    if sat.any():
        b = a[sat]
        out.update(entropy=float(b[:, 1].mean()), backbone=float(b[:, 2].mean()),
                   clusters=float(b[:, 3].mean()), multi=float((b[:, 3] > 1).mean()),
                   big=float(b[:, 4].mean()), dist=float(b[:, 5].mean()))
    return out


# --------------------------------------------------------------------------- polynomial-time deciders

@njit(cache=True)
def twosat(n, v, neg):
    """2-SAT by Kosaraju SCC on the implication graph.  Literal node 2i (x_i), 2i+1 (not x_i)."""
    m = v.shape[0]
    V = 2 * n
    head = -np.ones(V, np.int64)
    nxt = np.empty(2 * m, np.int64)
    to = np.empty(2 * m, np.int64)
    rhead = -np.ones(V, np.int64)
    rnxt = np.empty(2 * m, np.int64)
    rto = np.empty(2 * m, np.int64)
    e = 0
    for j in range(m):
        a = 2 * v[j, 0] + (1 if neg[j, 0] else 0)
        b = 2 * v[j, 1] + (1 if neg[j, 1] else 0)
        for h in range(2):
            u = (a ^ 1) if h == 0 else (b ^ 1)
            w = b if h == 0 else a
            to[e] = w
            nxt[e] = head[u]
            head[u] = e
            rto[e] = u
            rnxt[e] = rhead[w]
            rhead[w] = e
            e += 1
    order = np.empty(V, np.int64)
    oc = 0
    seen = np.zeros(V, np.bool_)
    stack = np.empty(V, np.int64)
    it = np.empty(V, np.int64)
    for s in range(V):
        if seen[s]:
            continue
        sp = 0
        stack[0] = s
        it[0] = head[s]
        seen[s] = True
        while sp >= 0:
            u = stack[sp]
            ed = it[sp]
            if ed == -1:
                order[oc] = u
                oc += 1
                sp -= 1
                continue
            it[sp] = nxt[ed]
            w = to[ed]
            if not seen[w]:
                seen[w] = True
                sp += 1
                stack[sp] = w
                it[sp] = head[w]
    comp = -np.ones(V, np.int64)
    c = 0
    for t in range(V - 1, -1, -1):
        s = order[t]
        if comp[s] >= 0:
            continue
        sp = 0
        stack[0] = s
        comp[s] = c
        while sp >= 0:
            u = stack[sp]
            sp -= 1
            ed = rhead[u]
            while ed != -1:
                w = rto[ed]
                if comp[w] < 0:
                    comp[w] = c
                    sp += 1
                    stack[sp] = w
                ed = rnxt[ed]
        c += 1
    for i in range(n):
        if comp[2 * i] == comp[2 * i + 1]:
            return False
    return True


@njit(cache=True)
def xorsat(n, v, rhs):
    """Is the GF(2) system solvable?  Bitset Gaussian elimination; column n holds the rhs."""
    m = v.shape[0]
    W = (n + 1 + 63) // 64
    A = np.zeros((m, W), np.uint64)
    one = np.uint64(1)
    for j in range(m):
        for t in range(v.shape[1]):
            x = v[j, t]
            A[j, x >> 6] ^= one << np.uint64(x & 63)
        if rhs[j]:
            A[j, n >> 6] ^= one << np.uint64(n & 63)
    r = 0
    for col in range(n):
        w = col >> 6
        bit = one << np.uint64(col & 63)
        p = -1
        for i in range(r, m):
            if A[i, w] & bit:
                p = i
                break
        if p < 0:
            continue
        if p != r:
            for q in range(W):
                tmp = A[p, q]
                A[p, q] = A[r, q]
                A[r, q] = tmp
        for i in range(m):
            if i != r and (A[i, w] & bit):
                for q in range(w, W):
                    A[i, q] ^= A[r, q]
        r += 1
        if r == m:
            break
    wn = n >> 6
    bn = one << np.uint64(n & 63)
    for i in range(r, m):
        if A[i, wn] & bn:
            return False
    return True


def poly_task(args):
    fam, n, alpha, seed, trials = args
    rng = np.random.default_rng(seed)
    m = int(round(alpha * n))
    ok = 0
    t0 = time.time()
    for _ in range(trials):
        if fam == "2sat":
            v, neg = gen_ksat(n, m, 2, rng)
            ok += twosat(n, v, neg)
        else:
            v, _ = gen_ksat(n, m, 3, rng)
            ok += xorsat(n, v, rng.random(m) < 0.5)
    return {"fam": fam, "n": n, "alpha": alpha, "trials": trials, "p_sat": ok / trials,
            "sec": time.time() - t0}


# --------------------------------------------------------------------------- CDCL (MiniSat 2.2 via python-sat)

def cdcl_task(args):
    k, n, alpha, seed, trials = args
    from pysat.solvers import Solver
    rng = np.random.default_rng(seed)
    m = int(round(alpha * n))
    sat = 0
    conf = []
    t0 = time.time()
    for _ in range(trials):
        v, neg = gen_ksat(n, m, k, rng)
        with Solver(name="minisat22", bootstrap_with=to_dimacs(v, neg)) as s:
            sat += bool(s.solve())
            conf.append(s.accum_stats().get("conflicts", 0))
    conf = np.array(conf, float)
    return {"fam": f"{k}sat", "n": n, "alpha": alpha, "trials": trials, "p_sat": sat / trials,
            "conf_med": float(np.median(conf)), "conf_mean": float(conf.mean()),
            "conf_q90": float(np.quantile(conf, 0.9)), "sec": time.time() - t0}


# --------------------------------------------------------------------------- C4 focused local search

@njit(cache=True)
def walk(n, v, neg, xor, noise, maxflips, seed):
    """Focused local search; returns flips used or -1.  SAT: WalkSAT-SKC (break counts).
    XOR: pick a violated equation, flip its variable that breaks fewest satisfied equations
    (random variable with probability noise)."""
    np.random.seed(seed)
    m, k = v.shape
    x = np.random.randint(0, 2, n).astype(np.int64)
    deg = np.zeros(n + 1, np.int64)
    for j in range(m):
        for t in range(k):
            deg[v[j, t] + 1] += 1
    start = np.cumsum(deg)
    occ = np.empty(start[n], np.int64)
    fill = start[:-1].copy()
    for j in range(m):
        for t in range(k):
            occ[fill[v[j, t]]] = j
            fill[v[j, t]] += 1
    val = np.zeros(m, np.int64)       # SAT: number of true literals; XOR: parity
    target = np.zeros(m, np.int64)
    for j in range(m):
        if xor:
            target[j] = 1 if neg[j, 0] else 0
        for t in range(k):
            if xor:
                val[j] ^= x[v[j, t]]
            elif (x[v[j, t]] == 1) != neg[j, t]:
                val[j] += 1
    pos = -np.ones(m, np.int64)
    uns = np.empty(m, np.int64)
    nu = 0
    for j in range(m):
        bad = (val[j] != target[j]) if xor else (val[j] == 0)
        if bad:
            pos[j] = nu
            uns[nu] = j
            nu += 1
    for f in range(maxflips):
        if nu == 0:
            return f
        j = uns[np.random.randint(nu)]
        best = v[j, 0]
        bestc = 1 << 40
        for t in range(k):
            y = v[j, t]
            c = 0
            for q in range(start[y], start[y + 1]):
                jj = occ[q]
                if xor:
                    if val[jj] == target[jj]:
                        c += 1
                elif val[jj] == 1:
                    for tt in range(k):
                        if v[jj, tt] == y and ((x[y] == 1) != neg[jj, tt]):
                            c += 1
            if c < bestc:
                bestc = c
                best = y
        if (xor or bestc > 0) and np.random.random() < noise:
            best = v[j, np.random.randint(k)]
        y = best
        x[y] ^= 1
        for q in range(start[y], start[y + 1]):
            jj = occ[q]
            if xor:
                wasbad = val[jj] != target[jj]
                val[jj] ^= 1
                isbad = not wasbad
            else:
                wasbad = val[jj] == 0
                for tt in range(k):
                    if v[jj, tt] == y:
                        if (x[y] == 1) != neg[jj, tt]:
                            val[jj] += 1
                        else:
                            val[jj] -= 1
                isbad = val[jj] == 0
            if wasbad and not isbad:
                p = pos[jj]
                last = uns[nu - 1]
                uns[p] = last
                pos[last] = p
                pos[jj] = -1
                nu -= 1
            elif isbad and not wasbad:
                pos[jj] = nu
                uns[nu] = jj
                nu += 1
    return -1


def ls_task(args):
    """Local search on satisfiable instances: planted 3-XORSAT (always solvable) or random 3-SAT
    (alpha below threshold).  Also times Gaussian elimination on the same XOR instance."""
    fam, n, alpha, seed, trials, budget = args
    rng = np.random.default_rng(seed)
    m = int(round(alpha * n))
    flips = []
    ge = []
    for t in range(trials):
        if fam == "3sat":
            v, neg = gen_ksat(n, m, 3, rng)
            flips.append(walk(n, v, neg, False, 0.567, int(budget * n), seed * 1000 + t))
        else:
            v, _ = gen_ksat(n, m, 3, rng)
            xs = rng.integers(0, 2, n)
            par = (xs[v].sum(1) % 2).astype(np.bool_)
            neg = np.zeros((m, 3), np.bool_)
            neg[:, 0] = par
            flips.append(walk(n, v, neg, True, 0.25, int(budget * n), seed * 1000 + t))
            t0 = time.perf_counter()
            assert xorsat(n, v, par)
            ge.append(time.perf_counter() - t0)
    r = np.array(flips, float)
    ok = r >= 0
    out = {"fam": fam, "n": n, "alpha": alpha, "trials": trials, "budget": budget,
           "solved": float(ok.mean()),
           "flips_per_n_med": float(np.median(np.where(ok, r, np.inf)) / n) if ok.mean() > 0.5 else None}
    if ge:
        out["gauss_sec_med"] = float(np.median(ge))
    return out
