"""Study OL: is the origin of life a one-nat onset?

Pre-registration: docs/research/LIFE_ONSET_PREREG.md (committed before this file existed).

Model A  Kauffman / Hordijk-Steel binary polymer chemistry with random catalysis:
         maximal RAF, a stochastic presence chemistry, collective information C of
         the number of molecules present against its shuffle (Poisson-binomial) law,
         and the time count N_T = e^{I(t; phi_t)} of ignition from the food set.
Model B  Eigen quasispecies on a single-peak landscape: exact law of the Hamming
         distance d, C = KL(P(d) || Bin(L, E[d]/L)), twin one-nat size L*(eps),
         time count of melting / holding from an all-master start.

    nprime life-onset --out life-onset/          (~30-60 min on 4 cores)
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit
from scipy.special import gammaln, logsumexp

ONE_NAT = 1.0

# ============================================================================ Model A
A_PARAMS = dict(a=0.5, s=0.002, delta=0.2, burn=500, steps=4000, surrogates=10,
                nt_runs=200, nt_tau=100)
A_GRID_N = (6, 7, 8)
A_GRID_F = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
A_NETS = 12
A1_N = (6, 7, 8, 9, 10)          # A1 pass/fail uses 8, 9, 10; 6, 7 give f_RAF for A3
A1_F = tuple(round(0.5 + 0.1 * i, 2) for i in range(26))
A1_NETS = 100


def polymer_network(n):
    """Molecules = binary strings of length 1..n (index = 2^len - 2 + value).
    Returns (M, food mask, reactions as arrays) with reaction r: kind 0 ligation
    x+y->z, kind 1 cleavage z->x+y."""
    M = 2 ** (n + 1) - 2
    off = lambda k: 2 ** k - 2
    zs, xs, ys = [], [], []
    for k in range(2, n + 1):
        for v in range(2 ** k):
            z = off(k) + v
            for i in range(1, k):          # x = first i letters, y = last k-i
                x = off(i) + (v >> (k - i))
                y = off(k - i) + (v & ((1 << (k - i)) - 1))
                zs.append(z); xs.append(x); ys.append(y)
    zs, xs, ys = (np.array(a, np.int32) for a in (zs, xs, ys))
    P = len(zs)
    # reactions: first P ligations, next P cleavages
    kind = np.concatenate([np.zeros(P, np.int8), np.ones(P, np.int8)])
    rz = np.concatenate([zs, zs]); rx = np.concatenate([xs, xs]); ry = np.concatenate([ys, ys])
    food = np.zeros(M, bool)
    food[: off(3)] = True                 # lengths 1 and 2
    return M, food, kind, rx, ry, rz


def random_catalysis(M, R, f, rng, pair=False):
    """Each molecule catalyses each reaction with p = f/R. Returns CSR (ptr, cat) by reaction.
    pair=True: Hordijk-Steel convention, one reversible reaction per split (R/2 of them),
    the same catalysts for the ligation and the cleavage."""
    if pair:
        ptr, cat = random_catalysis(M, R // 2, f, rng)
        P = R // 2
        ptr2 = np.concatenate([ptr, ptr[1:] + ptr[-1]])
        return ptr2, np.concatenate([cat, cat])
    p = f / R
    counts = rng.binomial(R, p, size=M)
    mols = np.repeat(np.arange(M, dtype=np.int32), counts)
    rxns = np.concatenate([rng.choice(R, size=c, replace=False) for c in counts]) if counts.sum() else np.zeros(0, np.int64)
    order = np.argsort(rxns, kind="stable")
    rxns, mols = rxns[order], mols[order]
    ptr = np.zeros(R + 1, np.int64)
    np.add.at(ptr, rxns + 1, 1)
    ptr = np.cumsum(ptr)
    return ptr, mols.astype(np.int32)


@njit(cache=True)
def _maxraf(M, food, kind, rx, ry, rz, ptr, cat, removed):
    R = kind.shape[0]
    alive = np.ones(R, np.bool_)
    for r in range(R):
        # a knocked-out molecule can be neither reactant, product nor catalyst
        if kind[r] == 0:
            if removed[rx[r]] or removed[ry[r]] or removed[rz[r]]:
                alive[r] = False
        else:
            if removed[rz[r]] or removed[rx[r]] or removed[ry[r]]:
                alive[r] = False
    while True:
        # closure of food under alive reactions
        cl = food.copy()
        for i in range(M):
            if removed[i]:
                cl[i] = False
        changed = True
        while changed:
            changed = False
            for r in range(R):
                if not alive[r]:
                    continue
                if kind[r] == 0:
                    if cl[rx[r]] and cl[ry[r]] and not cl[rz[r]]:
                        cl[rz[r]] = True; changed = True
                else:
                    if cl[rz[r]] and (not cl[rx[r]] or not cl[ry[r]]):
                        cl[rx[r]] = True; cl[ry[r]] = True; changed = True
        drop = False
        for r in range(R):
            if not alive[r]:
                continue
            ok = cl[rx[r]] and cl[ry[r]] if kind[r] == 0 else cl[rz[r]]
            if ok:
                ok = False
                for j in range(ptr[r], ptr[r + 1]):
                    if cl[cat[j]]:
                        ok = True; break
            if not ok:
                alive[r] = False; drop = True
        if not drop:
            return alive


def maxraf(net, ptr, cat, removed=None):
    M, food, kind, rx, ry, rz = net
    if removed is None:
        removed = np.zeros(M, np.bool_)
    return _maxraf(M, food, kind, rx, ry, rz, ptr, cat, removed)


@njit(cache=True)
def _simulate(M, food, kind, rx, ry, rz, ptr, cat, a, s, delta, steps, seed, x0):
    np.random.seed(seed)
    R = kind.shape[0]
    x = x0.copy()
    out = np.zeros((steps, M), np.bool_)
    prod = np.zeros(M, np.bool_)
    for t in range(steps):
        prod[:] = False
        for r in range(R):
            if kind[r] == 0:
                if not (x[rx[r]] and x[ry[r]]):
                    continue
            else:
                if not x[rz[r]]:
                    continue
            c = False
            for j in range(ptr[r], ptr[r + 1]):
                if x[cat[j]]:
                    c = True; break
            pr = a if c else s
            if np.random.random() < pr:
                if kind[r] == 0:
                    prod[rz[r]] = True
                else:
                    prod[rx[r]] = True; prod[ry[r]] = True
        for i in range(M):
            if food[i]:
                x[i] = True
            elif prod[i]:
                x[i] = True
            elif x[i] and np.random.random() < delta:
                x[i] = False
        out[t] = x
    return out


def simulate(net, ptr, cat, steps, seed, x0=None, p=A_PARAMS):
    M, food, kind, rx, ry, rz = net
    if x0 is None:
        x0 = food.copy()
    return _simulate(M, food, kind, rx, ry, rz, ptr, cat, p["a"], p["s"], p["delta"], steps, seed, x0)


def poisson_binomial(m):
    q = np.zeros(len(m) + 1); q[0] = 1.0
    k = 0
    for pi in m:
        if pi <= 0:
            continue
        k += 1
        q[1:k + 1] = q[1:k + 1] * (1 - pi) + q[:k] * pi
        q[0] *= (1 - pi)
    return q


def plugin_kl_vs(phi, q):
    h = np.bincount(phi, minlength=len(q)).astype(float)
    h /= h.sum()
    ok = h > 0
    return float((h[ok] * (np.log(h[ok]) - np.log(np.maximum(q[ok], 1e-300)))).sum())


def collective_C(X, rng, nsur):
    """X: (T, parts) bool. C = plug-in KL(phi || Poisson-binomial(marginals)) - circular-shift floor."""
    T = X.shape[0]
    m = X.mean(0)
    q = poisson_binomial(m)
    phi = X.sum(1)
    raw = plugin_kl_vs(phi, q)
    floor = []
    for _ in range(nsur):
        lags = rng.integers(0, T, size=X.shape[1])
        idx = (np.arange(T)[:, None] - lags[None, :]) % T
        Xs = np.take_along_axis(X, idx, 0)
        floor.append(plugin_kl_vs(Xs.sum(1), q))
    return raw - float(np.mean(floor)), raw, float(np.mean(floor))


def plugin_mi(labels, vals):
    lab = np.unique(labels, return_inverse=True)[1]
    val = np.unique(vals, return_inverse=True)[1]
    J = np.zeros((lab.max() + 1, val.max() + 1))
    np.add.at(J, (lab, val), 1.0)
    J /= J.sum()
    pa, pb = J.sum(1), J.sum(0)
    ok = J > 0
    return float((J[ok] * (np.log(J[ok]) - np.log(np.outer(pa, pb)[ok]))).sum())


def time_count(net, ptr, cat, seed, p=A_PARAMS):
    runs, tau = p["nt_runs"], p["nt_tau"]
    phis = np.zeros((runs, tau), np.int32)
    nonfood = ~net[1]
    for k in range(runs):
        X = simulate(net, ptr, cat, tau, seed * 1000 + k, p=p)
        phis[k] = X[:, nonfood].sum(1)
    t = np.tile(np.arange(tau), runs)
    v = phis.ravel()
    I = plugin_mi(t, v)
    rng = np.random.default_rng(seed)
    Inull = plugin_mi(rng.permutation(t), v)
    return math.exp(max(I - Inull, 0.0)), I, Inull


def a_cell(args):
    """One network of the dynamic grid."""
    n, f, k = args[:3]
    p = dict(A_PARAMS)
    if len(args) > 3:
        p["delta"] = args[3]
    net = polymer_network(n)
    M, food = net[0], net[1]
    rng = np.random.default_rng(10_000 * n + int(round(f * 100)) * 100 + k)
    ptr, cat = random_catalysis(M, len(net[2]), f, rng)
    alive = maxraf(net, ptr, cat)
    raf_size = int(alive.sum())
    X = simulate(net, ptr, cat, p["burn"] + p["steps"], seed=int(rng.integers(1 << 30)), p=p)[p["burn"]:]
    Xn = X[:, ~food]
    C, raw, floor = collective_C(Xn, rng, p["surrogates"])
    NT, I, Inull = time_count(net, ptr, cat, seed=int(rng.integers(1 << 20)), p=p)
    res = dict(n=n, f=f, k=k, delta=p["delta"], raf=raf_size, C=C, C_raw=raw, C_floor=floor,
               mean_present=float(Xn.sum(1).mean()), sd_present=float(Xn.sum(1).std()),
               NT=NT, I_t=I, I_null=Inull)
    # DEAD exploratory: knockout robustness + centralised hub version (n = 8, RAF networks)
    if n == 8 and raf_size > 0:
        res.update(_dead(net, ptr, cat, alive, rng, p))
    return res


def _knockout(net, ptr, cat):
    M, food = net[0], net[1]
    nonfood = np.where(~food)[0]
    keep = 0
    for i in nonfood:
        rem = np.zeros(M, np.bool_); rem[i] = True
        if maxraf(net, ptr, cat, rem).sum() > 0:
            keep += 1
    return keep / len(nonfood)


def _dead(net, ptr, cat, alive, rng, p=A_PARAMS):
    M, food = net[0], net[1]
    R = len(net[2])
    raf_r = np.where(alive)[0]
    # hub: the RAF-produced molecule that already catalyses most RAF reactions
    cnt = np.zeros(M, int)
    for r in raf_r:
        for j in range(ptr[r], ptr[r + 1]):
            cnt[cat[j]] += 1
    cnt[food] = -1
    hub = int(np.argmax(cnt))
    lists = [list(cat[ptr[r]:ptr[r + 1]]) for r in range(R)]
    for r in raf_r:
        lists[r] = [hub]
    ptr2 = np.zeros(R + 1, np.int64)
    ptr2[1:] = np.cumsum([len(l) for l in lists])
    cat2 = np.array([c for l in lists for c in l], np.int32)
    out = dict(dead_robust_decentral=_knockout(net, ptr, cat),
               dead_robust_central=_knockout(net, ptr2, cat2),
               dead_raf_central=int(maxraf(net, ptr2, cat2).sum()))
    X = simulate(net, ptr2, cat2, p["burn"] + p["steps"], seed=int(rng.integers(1 << 30)), p=p)[p["burn"]:]
    Xn = X[:, ~food]
    out["dead_C_central"] = collective_C(Xn, rng, p["surrogates"])[0]
    out["dead_mean_present_central"] = float(Xn.sum(1).mean())
    return out


def a1_cell(args):
    n, f = args[:2]
    pair = len(args) > 2 and args[2]
    net = polymer_network(n)
    hits = 0
    for k in range(A1_NETS):
        rng = np.random.default_rng(1_000_000 + 100_000 * n + int(round(f * 100)) * 1000 + k)
        ptr, cat = random_catalysis(net[0], len(net[2]), f, rng, pair=pair)
        hits += int(maxraf(net, ptr, cat).sum() > 0)
    return dict(n=n, f=f, p_raf=hits / A1_NETS, pair=bool(pair))


def half_crossing(xs, ys, level):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    for i in range(1, len(xs)):
        if ys[i - 1] < level <= ys[i]:
            return float(xs[i - 1] + (level - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1]))
    return float(xs[0]) if ys[0] >= level else None


# ============================================================================ Model B
B_SIGMA = (2.0, 10.0, 100.0)
B_L = (16, 32, 64, 128, 256, 512, 1024, 2048)


def _log_binom_pmf(n, p, kmax):
    k = np.arange(min(n, kmax) + 1)
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)


def mutation_matrix(L, u, tol=1e-18):
    """Banded error-class transition matrix Q[k, j] (dense, float)."""
    lam = u * L
    amax = int(min(L, lam + 12 * math.sqrt(lam + 1) + 40))
    Q = np.zeros((L + 1, L + 1))
    for j in range(L + 1):
        la = np.exp(_log_binom_pmf(L - j, u, amax))     # forward mutations a
        lb = np.exp(_log_binom_pmf(j, u, amax))         # back mutations b
        conv = np.convolve(la, lb[::-1])                # index i <-> a - b = i - (len(lb)-1)
        k = j + np.arange(len(conv)) - (len(lb) - 1)
        ok = (k >= 0) & (k <= L)
        Q[k[ok], j] += conv[ok]
    return Q


def quasispecies(L, u, sigma, x0=None, iters=None):
    """Stationary law of d (largest eigenvector of Q W)."""
    Q = mutation_matrix(L, u)
    w = np.ones(L + 1); w[0] = sigma
    A = Q * w[None, :]
    if L <= 300:
        vals, vecs = np.linalg.eig(A)
        i = int(np.argmax(vals.real))
        v = np.abs(vecs[:, i].real)
    else:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import eigs
        vals, vecs = eigs(csr_matrix(A), k=1, which="LR", tol=1e-13, maxiter=100000)
        v = np.abs(vecs[:, 0].real)
    return v / v.sum()


def binom_pmf(L, p):
    k = np.arange(L + 1)
    if p <= 0:
        q = np.zeros(L + 1); q[0] = 1; return q
    if p >= 1:
        q = np.zeros(L + 1); q[-1] = 1; return q
    return np.exp(gammaln(L + 1) - gammaln(k + 1) - gammaln(L - k + 1) + k * math.log(p) + (L - k) * math.log1p(-p))


def kl(p, q):
    ok = p > 1e-300
    return float((p[ok] * (np.log(p[ok]) - np.log(np.maximum(q[ok], 1e-300)))).sum())


def b_C(L, u, sigma):
    P = quasispecies(L, u, sigma)
    pbar = float((np.arange(L + 1) * P).sum() / L)
    return kl(P, binom_pmf(L, pbar)), pbar, float(P[0])


def b_twin(L, eps, sigma):
    u0 = math.log(sigma) / L
    Pp = quasispecies(L, u0 * (1 - eps), sigma)
    Pm = quasispecies(L, u0 * (1 + eps), sigma)
    return kl(Pp, Pm)


def b_Lstar(eps, sigma, Lmax=4096):
    """Smallest L with twin KL >= 1 nat (integer bisection after doubling)."""
    lo = int(math.ceil(3 * math.log(sigma) * (1 + eps)))   # keeps u < 1/3
    if b_twin(lo, eps, sigma) >= ONE_NAT:
        return lo
    hi = 2 * lo
    while b_twin(hi, eps, sigma) < ONE_NAT:
        lo, hi = hi, hi * 2
        if hi > Lmax:
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if b_twin(mid, eps, sigma) >= ONE_NAT:
            hi = mid
        else:
            lo = mid
    return hi


def b_timecount(L, eps, sigma, T=200):
    u = math.log(sigma) / L * (1 - eps)
    Q = mutation_matrix(L, u)
    w = np.ones(L + 1); w[0] = sigma
    A = Q * w[None, :]
    x = np.zeros(L + 1); x[0] = 1.0
    rows = []
    for t in range(1, T + 1):
        x = A @ x; x /= x.sum()
        rows.append(x.copy())
    P = np.array(rows)
    mix = P.mean(0)
    H = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())
    I = H(mix) - float(np.mean([H(r) for r in P]))
    return math.exp(I), I


def b_cell(args):
    sigma, L = args
    out = []
    for eps in np.round(np.arange(-0.5, 0.901, 0.05), 3):
        u = math.log(sigma) / L * (1 - eps)
        C, pbar, x0 = b_C(L, u, sigma)
        out.append(dict(sigma=sigma, L=L, eps=float(eps), C=C, pbar=pbar, x_master=x0))
    return out


def b_lstar_cell(args):
    sigma, eps = args
    return dict(sigma=sigma, eps=eps, Lstar=b_Lstar(eps, sigma))


# ============================================================================ driver
def _jsonable(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


def run(out="life-onset", workers=4, quick=False):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = dict(prereg="docs/research/LIFE_ONSET_PREREG.md", params=A_PARAMS)

    with ProcessPoolExecutor(workers) as ex:
        # ---- Model B (exact)
        bL = B_L if not quick else (16, 64, 256)
        rows = [r for cell in ex.map(b_cell, [(s, L) for s in B_SIGMA for L in bL]) for r in cell]
        res["B_C"] = rows
        eps_list = [0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]
        res["B_Lstar"] = list(ex.map(b_lstar_cell, [(s, e) for s in B_SIGMA for e in eps_list]))
        res["B_timecount"] = [dict(sigma=s, eps=e, NT=b_timecount(256, e, s)[0])
                              for s in B_SIGMA for e in (0.5, -0.5)]
        print(f"[B] done {time.time()-t0:.0f}s", flush=True)

        # ---- A1 RAF probability
        a1n = A1_N if not quick else (6, 7, 8)
        res["A1"] = list(ex.map(a1_cell, [(n, f) for n in a1n for f in A1_F]))
        print(f"[A1] done {time.time()-t0:.0f}s", flush=True)

        # ---- dynamic grid
        nets = A_NETS if not quick else 2
        jobs = [(n, f, k) for n in A_GRID_N for f in A_GRID_F for k in range(nets)]
        res["A_grid"] = list(ex.map(a_cell, jobs))
        print(f"[A] done {time.time()-t0:.0f}s", flush=True)

    res["runtime_s"] = time.time() - t0
    res["verdicts"] = verdicts(res)
    with open(os.path.join(out, "OL_life_onset.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=_jsonable)
    return res


def verdicts(res):
    v = {}
    # A1
    fr = {}
    for n in sorted({r["n"] for r in res["A1"]}):
        rr = [r for r in res["A1"] if r["n"] == n]
        fr[n] = half_crossing([r["f"] for r in rr], [r["p_raf"] for r in rr], 0.5)
    v["A1_f_raf"] = fr
    v["A1_pass"] = all(fr.get(n) is not None and 1 <= fr[n] <= 2 for n in (8, 9, 10) if n in fr)
    g = res["A_grid"]
    g8 = [r for r in g if r["n"] == 8]
    w = [r for r in g8 if r["raf"] > 0]; wo = [r for r in g8 if r["raf"] == 0]
    fa = np.mean([r["C"] >= 1 for r in w]) if w else None
    fb = np.mean([r["C"] < 1 for r in wo]) if wo else None
    v["A2"] = dict(raf_networks=len(w), frac_raf_C_ge_1=fa, noraf_networks=len(wo), frac_noraf_C_lt_1=fb,
                   pass_=bool(fa is not None and fb is not None and fa > 0.5 and fb > 0.5))
    # A3: f_C(n) vs f_RAF(n) computed with the A1 method for the same n
    fC, fR = {}, {}
    for n in A_GRID_N:
        rr = [r for r in g if r["n"] == n]
        med = [float(np.median([r["C"] for r in rr if r["f"] == f])) for f in A_GRID_F]
        fC[n] = half_crossing(A_GRID_F, med, 1.0)
        fR[n] = v["A1_f_raf"].get(n)
    v["A3"] = dict(f_C=fC, f_RAF=fR)
    # f_RAF for n = 6, 7 come from the A1 method run on those n (computed in finish())
    # A4
    fs = sorted({r["f"] for r in g if r["raf"] == 0})
    fmax = None
    for f in sorted(A_GRID_F, reverse=True):
        if any(r["f"] == f and r["raf"] == 0 for r in g):
            fmax = f; break
    frac = {n: float(np.mean([r["C"] >= 1 for r in g if r["n"] == n and r["f"] == fmax])) for n in A_GRID_N}
    v["A4"] = dict(f=fmax, frac_C_ge_1=frac, pass_=frac[8] >= frac[6])
    # A5
    cells, wins = 0, 0
    for n in A_GRID_N:
        for f in A_GRID_F:
            rr = [r for r in g if r["n"] == n and r["f"] == f]
            a = [r["NT"] for r in rr if r["raf"] > 0]; b = [r["NT"] for r in rr if r["raf"] == 0]
            if a and b:
                cells += 1; wins += int(np.median(a) > np.median(b))
    v["A5"] = dict(cells=cells, raf_more=wins, pass_=bool(cells and wins > cells / 2))
    # B1
    b1 = {}
    for s in B_SIGMA:
        rr = [r for r in res["B_C"] if r["sigma"] == s and r["L"] == 1024]
        if not rr:
            continue
        lo = max(r["C"] for r in rr if r["eps"] <= -0.1 + 1e-9)
        hi = max(r["C"] for r in rr if r["eps"] > 0)
        b1[s] = dict(max_C_past=lo, max_C_ordered=hi, pass_=lo < 0.01 and hi >= 1)
    v["B1"] = dict(per_sigma=b1, pass_=bool(b1) and all(x["pass_"] for x in b1.values()))
    # B2
    b2 = {}
    for s in B_SIGMA:
        rr = [r for r in res["B_Lstar"] if r["sigma"] == s and r["Lstar"] and 0.02 <= r["eps"] <= 0.3]
        if len(rr) >= 3:
            slope = np.polyfit(np.log([r["eps"] for r in rr]), np.log([r["Lstar"] for r in rr]), 1)[0]
            b2[s] = dict(exponent=float(-slope), pass_=0.8 <= -slope <= 1.2)
    v["B2"] = dict(per_sigma=b2, pass_=bool(b2) and all(x["pass_"] for x in b2.values()))
    # B3
    b3 = {}
    for s in B_SIGMA:
        a = [r["NT"] for r in res["B_timecount"] if r["sigma"] == s and r["eps"] == 0.5][0]
        b = [r["NT"] for r in res["B_timecount"] if r["sigma"] == s and r["eps"] == -0.5][0]
        b3[s] = dict(NT_ordered=a, NT_past=b, pass_=a < b)
    v["B3"] = dict(per_sigma=b3, pass_=all(x["pass_"] for x in b3.values()))
    return v


# ============================================================================ amendment E (exploratory)
E3_EPS = (0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03)


def _b_eps0(args):
    sigma, L = args
    C, pbar, x0 = b_C(L, math.log(sigma) / L, sigma)
    return dict(sigma=sigma, L=L, C=C, pbar=pbar, x_master=x0)


def run_amendment(first_json, out="life-onset", workers=4):
    with open(first_json) as fh:
        first = json.load(fh)
    t0 = time.time()
    am = {}
    with ProcessPoolExecutor(workers) as ex:
        am["E1_A1_pair"] = list(ex.map(a1_cell, [(n, f, True) for n in A1_N for f in A1_F]))
        fr = {}
        for n in A1_N:
            rr = [r for r in am["E1_A1_pair"] if r["n"] == n]
            fr[n] = half_crossing([r["f"] for r in rr], [r["p_raf"] for r in rr], 0.5)
        am["E1_f_raf_pair"] = fr
        am["E1_pass"] = all(fr[n] is not None and 1 <= fr[n] <= 2 for n in (8, 9, 10))
        print(f"[E1] {time.time()-t0:.0f}s", flush=True)
        am["E3_Lstar"] = list(ex.map(b_lstar_cell, [(s, e) for s in B_SIGMA for e in E3_EPS]))
        e3 = {}
        for s in B_SIGMA:
            rr = [r for r in am["E3_Lstar"] if r["sigma"] == s and r["Lstar"]]
            sl = np.polyfit(np.log([r["eps"] for r in rr]), np.log([r["Lstar"] for r in rr]), 1)[0]
            e3[s] = dict(exponent=float(-sl), pass_=0.8 <= -sl <= 1.2, n=len(rr))
        am["E3"] = e3
        print(f"[E3] {time.time()-t0:.0f}s", flush=True)
        am["E4_eps0"] = list(ex.map(_b_eps0, [(s, L) for s in B_SIGMA for L in B_L]))
        print(f"[E4] {time.time()-t0:.0f}s", flush=True)
        am["E2"] = {}
        for d in (0.05, 0.02):
            jobs = [(n, f, k, d) for n in A_GRID_N for f in A_GRID_F for k in range(A_NETS)]
            grid = list(ex.map(a_cell, jobs))
            fake = dict(first); fake["A_grid"] = grid
            v = verdicts(fake)
            am["E2"][str(d)] = dict(grid=grid, A2=v["A2"], A3=v["A3"], A4=v["A4"], A5=v["A5"])
            print(f"[E2 delta={d}] {time.time()-t0:.0f}s", flush=True)
    am["runtime_s"] = time.time() - t0
    first["amendment_E"] = am
    with open(os.path.join(out, "OL_life_onset.json"), "w") as fh:
        json.dump(first, fh, indent=1, default=_jsonable)
    return am


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "life-onset"
    if "--amend" in sys.argv:
        run_amendment(sys.argv[sys.argv.index("--amend") + 1], out)
    else:
        run(out, quick="--quick" in sys.argv)


# ============================================================================ post-hoc (exploratory, after amendment E)
def _split_cell(args):
    n, f, k, delta = args
    p = dict(A_PARAMS); p["delta"] = delta
    net = polymer_network(n)
    food = net[1]
    rng = np.random.default_rng(10_000 * n + int(round(f * 100)) * 100 + k)
    ptr, cat = random_catalysis(net[0], len(net[2]), f, rng)
    maxraf(net, ptr, cat)                      # (rng not used by maxraf; kept for identical draws)
    X = simulate(net, ptr, cat, p["burn"] + p["steps"], seed=int(rng.integers(1 << 30)), p=p)[p["burn"]:]
    Xn = X[:, ~food]
    phi = Xn.sum(1)
    hi = phi.max()
    out = dict(n=n, f=f, k=k)
    # ignition = first step where phi exceeds half its maximum and stays above a quarter for 200 steps
    ig = None
    for t in np.where(phi > hi / 2)[0]:
        if (phi[t:t + 200] > hi / 4).all():
            ig = int(t); break
    out["ignition_step"] = ig
    r2 = np.random.default_rng(7)
    if ig is not None and ig >= 500:
        out["C_before"] = collective_C(Xn[:ig - 50], r2, 10)[0]
    if ig is not None and len(phi) - ig >= 1000:
        out["C_after"] = collective_C(Xn[ig + 100:], r2, 10)[0]
    return out


def run_split(results_json, workers=4):
    with open(results_json) as fh:
        r = json.load(fh)
    g = r["amendment_E"]["E2"]["0.05"]["grid"]
    jobs = [(x["n"], x["f"], x["k"], 0.05) for x in g if x["C"] >= 1]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_split_cell, jobs))
    r["posthoc_split"] = rows
    with open(results_json, "w") as fh:
        json.dump(r, fh, indent=1, default=_jsonable)
    return rows
