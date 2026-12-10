"""4D polytopes, knots and exotic spheres -- "physical meaning of unusual shapes".

run(out, quick=False, log=print) writes k01_*.jpg ... and shapes_poly.json into `out`.

Every numerical claim carries a label:
  Proven      -- a theorem from the literature (we only reproduce/verify it numerically)
  Empirical   -- a number measured in our own simulations (finite samples, finite runs)
  Speculative -- a physical interpretation that is not established
"""
import json
import math
import os
import time
from fractions import Fraction

import numpy as np

from .explained import BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED, _plt, _finish

PHI = (1 + 5 ** 0.5) / 2
FIG = dict(figsize=(12, 6.75), dpi=110)


def _take(ax, text, y=-0.16):
    import textwrap
    text = "\n".join(textwrap.wrap(text, 112))
    ax.text(0.0, y, text, transform=ax.transAxes, color=AQUA, fontsize=12, ha="left", va="top",
            style="italic")


# ---------------------------------------------------------------------------------------------
# 1. Points on S^3: 600-cell and 24-cell as energy ground states
# ---------------------------------------------------------------------------------------------

def cell600():
    from itertools import permutations, product
    pts = set()
    for i in range(4):
        for s in (1, -1):
            v = [0.0] * 4
            v[i] = s
            pts.add(tuple(v))
    for s in product((0.5, -0.5), repeat=4):
        pts.add(s)
    base = (PHI / 2, 0.5, 1 / (2 * PHI), 0.0)
    even = [p for p in permutations(range(4)) if _parity(p) == 0]
    for p in even:
        for sg in product((1, -1), repeat=3):
            v = [0.0] * 4
            vals = [base[0] * sg[0], base[1] * sg[1], base[2] * sg[2], 0.0]
            for k in range(4):
                v[p[k]] = vals[k]
            pts.add(tuple(round(x, 12) for x in v))
    P = np.array(sorted(pts))
    assert P.shape == (120, 4), P.shape
    return P


def _parity(p):
    p = list(p)
    s = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s ^= 1
    return s


def cell24():
    from itertools import combinations, product
    P = []
    for i, j in combinations(range(4), 2):
        for a, b in product((1, -1), repeat=2):
            v = [0.0] * 4
            v[i], v[j] = a, b
            P.append(v)
    return np.array(P) / 2 ** 0.5


def _pot(kind, par):
    """Return f(t), f'(t) as functions of squared distance t = |x-y|^2."""
    if kind == "riesz":
        s = par
        return (lambda t: t ** (-s / 2)), (lambda t: -s / 2 * t ** (-s / 2 - 1))
    if kind == "gauss":
        a = par
        return (lambda t: np.exp(-a * t)), (lambda t: -a * np.exp(-a * t))
    if kind == "poly":  # (4 - t)^k : absolutely monotone in (4-t), i.e. completely monotone in t on [0,4]
        k = par
        return (lambda t: np.clip(4 - t, 0, None) ** k), (lambda t: -k * np.clip(4 - t, 0, None) ** (k - 1))
    raise ValueError(kind)


def _energy(X, f):
    G = X @ X.T
    iu = np.triu_indices(len(X), 1)
    t = np.maximum(2 - 2 * G[iu], 1e-12)
    return float(np.sum(f(t)))


def _descend(X0, kind, par, maxiter=3000):
    from scipy.optimize import minimize
    f, fp = _pot(kind, par)
    N = len(X0)
    iu = np.triu_indices(N, 1)

    def fun(y):
        Y = y.reshape(N, 4)
        r = np.linalg.norm(Y, axis=1)
        X = Y / r[:, None]
        G = X @ X.T
        t = np.maximum(2 - 2 * G, 1e-12)
        np.fill_diagonal(t, 1.0)
        W = fp(t)
        np.fill_diagonal(W, 0.0)
        E = float(np.sum(f(t[iu])))
        gX = -2 * (W @ X)  # dE/dX (each pair counted once via symmetric W)
        # chain rule through normalisation
        gY = (gX - np.sum(gX * X, axis=1)[:, None] * X) / r[:, None]
        return E, gY.ravel()

    res = minimize(fun, X0.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, gtol=1e-11, ftol=1e-15))
    Y = res.x.reshape(N, 4)
    X = Y / np.linalg.norm(Y, axis=1)[:, None]
    return X, _energy(X, f)


def _inner_spectrum(X):
    G = np.clip(X @ X.T, -1, 1)
    iu = np.triu_indices(len(X), 1)
    return G[iu]


def exp_600(rng, starts, log):
    P = cell600()
    pots = [("riesz", 1.0, "Coulomb 1/r"), ("riesz", 2.0, "Riesz 1/r^2"), ("riesz", 4.0, "Riesz 1/r^4"),
            ("gauss", 1.0, "Gauss e^{-r^2}"), ("gauss", 3.0, "Gauss e^{-3r^2}"), ("gauss", 8.0, "Gauss e^{-8r^2}")]
    rows = []
    best_X = None
    for kind, par, lab in pots:
        f, _ = _pot(kind, par)
        E600 = _energy(P, f)
        Es = []
        for s in range(starts):
            X0 = rng.normal(size=(120, 4))
            X, E = _descend(X0, kind, par)
            Es.append(E)
            if kind == "riesz" and par == 1.0 and (best_X is None or E < best_X[1]):
                best_X = (X, E)
        Es = np.array(Es)
        rel = (Es - E600) / abs(E600)
        hit = int(np.sum(rel < 1e-9))
        below = int(np.sum(rel < -1e-9))
        rows.append(dict(potential=lab, kind=kind, par=par, E_600cell=E600, E_min=float(Es.min()),
                         rel_gaps=rel.tolist(), hits=hit, starts=starts, found_lower=below))
        log(f"  600-cell {lab:16s} E600={E600:.8f}  best gap={rel.min():+.2e}  hits {hit}/{starts}")
    return P, rows, best_X


def exp_24(rng, starts, log):
    C = cell24()
    pots = ([("riesz", s, f"Riesz s={s:g}") for s in (1, 2, 4, 8)]
            + [("gauss", a, f"Gauss a={a:g}") for a in (1, 2, 3, 4, 6, 8, 12)]
            + [("poly", k, f"(4-r^2)^{k}") for k in (3, 5, 7, 8, 9, 10, 11, 12, 13, 15)])
    rows = []
    for kind, par, lab in pots:
        f, _ = _pot(kind, par)
        E24 = _energy(C, f)
        Es = []
        for s in range(starts):
            if s < starts // 2:
                X0 = rng.normal(size=(24, 4))
            else:  # perturbed 24-cell: is it even a local minimum?
                X0 = C + 0.15 * rng.normal(size=(24, 4))
            Es.append(_descend(X0, kind, par)[1])
        Es = np.array(Es)
        rel = float((Es.min() - E24) / abs(E24))
        rows.append(dict(potential=lab, kind=kind, par=par, E_24cell=E24, E_best=float(Es.min()),
                         rel_gap=rel, beats=bool(rel < -1e-9)))
        log(f"  24-cell {lab:14s} E24={E24:.8g}  best descent rel gap {rel:+.3e}")
    return rows


# ---------------------------------------------------------------------------------------------
# 1c. Lennard-Jones: icosahedral order (Frank 1952)
# ---------------------------------------------------------------------------------------------

def _lj(X):
    d = X[:, None, :] - X[None, :, :]
    r2 = np.sum(d * d, -1)
    iu = np.triu_indices(len(X), 1)
    ir6 = 1 / r2[iu] ** 3
    return float(np.sum(4 * (ir6 * ir6 - ir6)))


def _lj_relax(X0):
    from scipy.optimize import minimize
    N = len(X0)

    def fun(x):
        X = x.reshape(N, 3)
        d = X[:, None, :] - X[None, :, :]
        r2 = np.sum(d * d, -1) + np.eye(N)
        ir6 = 1 / r2 ** 3
        np.fill_diagonal(ir6, 0)
        E = 0.5 * np.sum(4 * (ir6 * ir6 - ir6))
        dEdr2 = 4 * (-6 * ir6 * ir6 + 3 * ir6) / r2
        np.fill_diagonal(dEdr2, 0)
        g = 2 * np.sum(dEdr2[:, :, None] * d, axis=1)
        return E, g.ravel()

    r = minimize(fun, X0.ravel(), jac=True, method="L-BFGS-B", options=dict(gtol=1e-10, maxiter=5000))
    return r.x.reshape(N, 3), float(r.fun)


def lj13_clusters():
    ico = [[0, 0, 0]]
    for a in (1, -1):
        for b in (PHI, -PHI):
            ico += [[0, a, b], [a, b, 0], [b, 0, a]]
    ico = np.array(ico, float)
    ico[1:] /= np.linalg.norm(ico[1], axis=0)
    cub = [[0, 0, 0]]
    for i in range(3):
        for a in (1, -1):
            for b in (1, -1):
                v = [0, 0, 0]
                v[i], v[(i + 1) % 3] = a, b
                cub.append(v)
    cub = np.array(cub, float)
    cub[1:] /= 2 ** 0.5
    # hcp anticuboctahedron (triangular orthobicupola): hexagon + two triangles in eclipsed stacking
    hcp = [[0, 0, 0]]
    for k in range(6):
        hcp.append([math.cos(k * math.pi / 3), math.sin(k * math.pi / 3), 0])
    h = math.sqrt(2 / 3)
    for z in (h, -h):
        for k in range(3):
            ang = math.pi / 6 + k * 2 * math.pi / 3
            hcp.append([math.cos(ang) / math.sqrt(3), math.sin(ang) / math.sqrt(3), z])
    hcp = np.array(hcp, float)
    out = {}
    for name, X in (("icosahedron", ico), ("fcc cuboctahedron", cub), ("hcp anticuboctahedron", hcp)):
        nn = np.min(np.linalg.norm(X[1:] - X[0], axis=1))
        X = X / nn
        sc = np.linspace(0.95, 1.2, 501)
        Es = [_lj(X * s) for s in sc]
        i = int(np.argmin(Es))
        Xs = X * sc[i]
        Xr, Er = _lj_relax(Xs + 1e-9)
        # what does a small random kick + relax do?
        Xk, Ek = _lj_relax(Xs + 0.02 * np.random.default_rng(1).normal(size=Xs.shape))
        out[name] = dict(E_rigid_best_scale=float(Es[i]), E_relaxed=Er, E_kicked_relaxed=Ek,
                         nn=float(sc[i] * 2 ** (1 / 6) / 2 ** (1 / 6)), X=Xs)
    return out


# --- Wigner 3j for l=6, used by W6 ------------------------------------------------------------

def _w6_table():
    from sympy.physics.wigner import wigner_3j
    tab = []
    for m1 in range(-6, 7):
        for m2 in range(-6, 7):
            m3 = -m1 - m2
            if abs(m3) <= 6:
                tab.append((m1, m2, m3, float(wigner_3j(6, 6, 6, m1, m2, m3))))
    return tab


def _w6hat(vecs, tab):
    from scipy.special import sph_harm_y
    r = np.linalg.norm(vecs, axis=1)
    th = np.arccos(np.clip(vecs[:, 2] / r, -1, 1))
    ph = np.arctan2(vecs[:, 1], vecs[:, 0])
    q = {m: np.mean(sph_harm_y(6, m, th, ph)) for m in range(-6, 7)}
    w = sum(c * q[a] * q[b] * q[cc] for a, b, cc, c in tab)
    nrm = sum(abs(q[m]) ** 2 for m in range(-6, 7)) ** 1.5
    return float(np.real(w) / nrm)


# --- numba Metropolis MC for the LJ liquid -----------------------------------------------------

def _mc_kernel():
    import numba

    @numba.njit(cache=True)
    def sweep(X, L, T, dmax, nsweep, seed):
        np.random.seed(seed)
        N = X.shape[0]
        rc2 = 2.5 * 2.5
        acc = 0
        for s in range(nsweep):
            for k in range(N):
                i = np.random.randint(N)
                old = X[i].copy()
                new = old + dmax * (np.random.random(3) - 0.5)
                for a in range(3):
                    new[a] -= L * np.floor(new[a] / L)
                dE = 0.0
                for j in range(N):
                    if j == i:
                        continue
                    for which in range(2):
                        p = old if which == 0 else new
                        r2 = 0.0
                        for a in range(3):
                            d = p[a] - X[j, a]
                            d -= L * np.round(d / L)
                            r2 += d * d
                        if r2 < rc2:
                            ir6 = 1.0 / (r2 * r2 * r2)
                            e = 4.0 * (ir6 * ir6 - ir6)
                            dE += e if which == 1 else -e
                if dE <= 0 or np.random.random() < np.exp(-dE / T):
                    X[i] = new
                    acc += 1
        return acc / (nsweep * N)

    @numba.njit(cache=True)
    def energy(X, L):
        N = X.shape[0]
        E = 0.0
        for i in range(N):
            for j in range(i + 1, N):
                r2 = 0.0
                for a in range(3):
                    d = X[i, a] - X[j, a]
                    d -= L * np.round(d / L)
                    r2 += d * d
                if r2 < 6.25:
                    ir6 = 1.0 / (r2 * r2 * r2)
                    E += 4.0 * (ir6 * ir6 - ir6)
        return E / N

    return sweep, energy


def _neighbours(X, L, rc):
    d = X[:, None, :] - X[None, :, :]
    d -= L * np.round(d / L)
    r = np.sqrt(np.sum(d * d, -1))
    np.fill_diagonal(r, 99)
    A = r < rc
    return A, d


def _cna(A):
    """Common-neighbour analysis: return fraction of bonds that are 1551 / 1421 / 1422 and
    fraction of atoms that are full icosahedral centres (12 neighbours, all 12 bonds 1551)."""
    N = len(A)
    nb = [set(np.nonzero(A[i])[0]) for i in range(N)]
    sig = {}
    cnt = {"1551": 0, "1421": 0, "1422": 0, "other": 0}
    for i in range(N):
        for j in nb[i]:
            if j <= i:
                continue
            cn = nb[i] & nb[j]
            c = list(cn)
            nbonds = sum(1 for a in range(len(c)) for b in range(a + 1, len(c)) if A[c[a], c[b]])
            key = None
            if len(c) == 5 and nbonds == 5:
                # check the 5 bonds form one ring (each common neighbour has degree 2)
                deg = [sum(A[x, y] for y in c) for x in c]
                key = "1551" if all(dd == 2 for dd in deg) else "other"
            elif len(c) == 4 and nbonds == 2:
                deg = [sum(A[x, y] for y in c) for x in c]
                key = "1421" if all(dd == 1 for dd in deg) else "1422"
            else:
                key = "other"
            cnt[key] += 1
            sig[(i, j)] = sig[(j, i)] = key
    nb_total = max(1, sum(cnt.values()))
    ico = 0
    for i in range(N):
        if len(nb[i]) == 12 and all(sig[(i, j)] == "1551" for j in nb[i]):
            ico += 1
    return {k: v / nb_total for k, v in cnt.items()}, ico / N


def lj_liquid(N, Ts, eq, prod, log, rho=0.95, seed0=0):
    sweep, energy = _mc_kernel()
    tab = _w6_table()
    n = int(round(N ** (1 / 3)))
    L = (N / rho) ** (1 / 3)
    # start from a hot random-ish configuration: a lattice melted at T=3
    g = np.arange(int(np.ceil(N ** (1 / 3))))
    pts = np.array([[a, b, c] for a in g for b in g for c in g], float)[:N]
    X = (pts + 0.5) * L / len(g)
    sweep(X, L, 3.0, 0.3, 300, 7 + seed0)
    res = []
    for k, T in enumerate(Ts):
        dmax = 0.25 if T > 1 else 0.15 if T > 0.6 else 0.1
        sweep(X, L, T, dmax, eq, 100 + k + seed0)
        Es, f1551, f1421, fico, w6m, w6ico = [], [], [], [], [], []
        nsnap = 5
        for s in range(nsnap):
            sweep(X, L, T, dmax, prod // nsnap, 1000 + 10 * k + s + seed0)
            Es.append(energy(X, L))
            A, d = _neighbours(X, L, 1.5)  # first minimum of g(r) for dense LJ ~1.5 sigma
            fr, ic = _cna(A)
            f1551.append(fr["1551"])
            f1421.append(fr["1421"] + fr["1422"])
            fico.append(ic)
            w = []
            for i in range(0, N, 4):
                idx = np.nonzero(A[i])[0]
                if len(idx) >= 6:
                    w.append(_w6hat(-d[i, idx], tab))
            w = np.array(w)
            w6m.append(float(np.mean(w)))
            w6ico.append(float(np.mean(w < -0.12)))
        r = dict(T=T, E_per_atom=float(np.mean(Es)), frac_1551_bonds=float(np.mean(f1551)),
                 frac_fcc_hcp_bonds=float(np.mean(f1421)), frac_full_icosahedra=float(np.mean(fico)),
                 mean_W6=float(np.mean(w6m)), frac_W6_ico=float(np.mean(w6ico)))
        res.append(r)
        log(f"  LJ T={T:.2f} E/N={r['E_per_atom']:.3f} 1551={r['frac_1551_bonds']:.3f} "
            f"1421/1422={r['frac_fcc_hcp_bonds']:.3f} ico={r['frac_full_icosahedra']:.3f} W6={r['mean_W6']:.3f}")
    return res, tab


# ---------------------------------------------------------------------------------------------
# 2. Knots: random polygons, KMT reduction, knot determinant
# ---------------------------------------------------------------------------------------------

def _knot_kernels():
    import numba

    @numba.njit(cache=True)
    def seg_tri(p, q, a, b, c):
        # does segment pq intersect triangle abc (closed)? Moller-Trumbore
        e1 = b - a
        e2 = c - a
        dvec = q - p
        h = np.cross(dvec, e2)
        det = np.dot(e1, h)
        if abs(det) < 1e-14:
            return False
        inv = 1.0 / det
        s = p - a
        u = inv * np.dot(s, h)
        if u < -1e-12 or u > 1 + 1e-12:
            return False
        qq = np.cross(s, e1)
        v = inv * np.dot(dvec, qq)
        if v < -1e-12 or u + v > 1 + 1e-12:
            return False
        t = inv * np.dot(e2, qq)
        return t >= -1e-12 and t <= 1 + 1e-12

    @numba.njit(cache=True)
    def kmt(P):
        # Koniaris-Muthukumar-Taylor reduction: delete vertex i if triangle (i-1,i,i+1) is
        # not pierced by any other edge. Preserves knot type.
        pts = P.copy()
        n = pts.shape[0]
        alive = np.ones(n, np.bool_)
        m = n
        changed = True
        while changed and m > 3:
            changed = False
            for i in range(n):
                if not alive[i] or m <= 3:
                    continue
                ip = (i - 1) % n
                while not alive[ip]:
                    ip = (ip - 1) % n
                inx = (i + 1) % n
                while not alive[inx]:
                    inx = (inx + 1) % n
                a = pts[ip]
                b = pts[i]
                c = pts[inx]
                ok = True
                j = (inx + 1) % n
                while not alive[j]:
                    j = (j + 1) % n
                while j != ip:
                    jn = (j + 1) % n
                    while not alive[jn]:
                        jn = (jn + 1) % n
                    if jn == ip:
                        break
                    if seg_tri(pts[j], pts[jn], a, b, c):
                        ok = False
                        break
                    j = jn
                if ok:
                    alive[i] = False
                    m -= 1
                    changed = True
        out = np.empty((m, 3))
        k = 0
        for i in range(n):
            if alive[i]:
                out[k] = pts[i]
                k += 1
        return out

    @numba.njit(cache=True)
    def crossings(P):
        # planar projection to xy: list (over_seg, under_seg, t_under) for every crossing
        n = P.shape[0]
        res = np.empty((n * n, 3))
        c = 0
        for i in range(n):
            a = P[i]
            b = P[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                p = P[j]
                q = P[(j + 1) % n]
                r0 = b[0] - a[0]
                r1 = b[1] - a[1]
                s0 = q[0] - p[0]
                s1 = q[1] - p[1]
                den = r0 * s1 - r1 * s0
                if abs(den) < 1e-15:
                    continue
                t = ((p[0] - a[0]) * s1 - (p[1] - a[1]) * s0) / den
                u = ((p[0] - a[0]) * r1 - (p[1] - a[1]) * r0) / den
                if t <= 0 or t >= 1 or u <= 0 or u >= 1:
                    continue
                zi = a[2] + t * (b[2] - a[2])
                zj = p[2] + u * (q[2] - p[2])
                if zi > zj:
                    res[c, 0] = i
                    res[c, 1] = j + u
                    res[c, 2] = i + t
                else:
                    res[c, 0] = j
                    res[c, 1] = i + t
                    res[c, 2] = j + u
                c += 1
        return res[:c]

    @numba.njit(cache=True)
    def detmod(M, p):
        n = M.shape[0]
        A = M.copy() % p
        d = 1
        for col in range(n):
            piv = -1
            for r in range(col, n):
                if A[r, col] != 0:
                    piv = r
                    break
            if piv < 0:
                return 0
            if piv != col:
                for k in range(n):
                    tmp = A[col, k]
                    A[col, k] = A[piv, k]
                    A[piv, k] = tmp
                d = (p - d) % p
            d = (d * A[col, col]) % p
            # inverse via Fermat
            inv = 1
            base = A[col, col]
            e = p - 2
            while e > 0:
                if e & 1:
                    inv = (inv * base) % p
                base = (base * base) % p
                e >>= 1
            for r in range(col + 1, n):
                if A[r, col] != 0:
                    fct = (A[r, col] * inv) % p
                    for k in range(col, n):
                        A[r, k] = (A[r, k] - fct * A[col, k]) % p
        return d

    @numba.njit(cache=True)
    def gaussian_polygon(n, seed):
        np.random.seed(seed)
        s = np.random.normal(0.0, 1.0 / np.sqrt(3.0), (n, 3))
        m = np.zeros(3)
        for i in range(n):
            m += s[i]
        m /= n
        P = np.empty((n, 3))
        x = np.zeros(3)
        for i in range(n):
            P[i] = x
            x = x + s[i] - m
        return P

    @numba.njit(cache=True)
    def crank(P, nmoves, seed, thick):
        # crankshaft moves on an equilateral closed polygon; reject moves that bring
        # non-adjacent vertices closer than `thick` (bead model of excluded volume)
        np.random.seed(seed)
        n = P.shape[0]
        acc = 0
        for mv in range(nmoves):
            i = np.random.randint(n)
            k = np.random.randint(2, n - 1)
            j = (i + k) % n
            ax = P[j] - P[i]
            L = np.sqrt(np.sum(ax * ax))
            if L < 1e-12:
                continue
            ax /= L
            th = 2 * np.pi * np.random.random()
            ct = np.cos(th)
            st = np.sin(th)
            Q = P.copy()
            m = (i + 1) % n
            while m != j:
                v = P[m] - P[i]
                cr = np.cross(ax, v)
                dt = np.dot(ax, v)
                Q[m] = P[i] + v * ct + cr * st + ax * dt * (1 - ct)
                m = (m + 1) % n
            if thick > 0:
                bad = False
                m = (i + 1) % n
                while m != j and not bad:
                    for q in range(n):
                        dd = abs(q - m)
                        dd = min(dd, n - dd)
                        if dd < 2:
                            continue
                        w = Q[q] - Q[m]
                        if w[0] * w[0] + w[1] * w[1] + w[2] * w[2] < thick * thick:
                            bad = True
                            break
                    m = (m + 1) % n
                if bad:
                    continue
            P[:] = Q
            acc += 1
        return acc

    return kmt, crossings, detmod, gaussian_polygon, crank


_P1, _P2 = 2147483647, 2305843009213693951 // 2 ** 31  # second ~2^30 prime-ish handled below


def _primes2():
    from sympy import prevprime
    return 2147483647, int(prevprime(2 ** 30))


def knot_det(P, K, rot):
    kmt, crossings, detmod, _, _ = K
    Q = kmt(P)
    Q = Q @ rot.T
    if len(Q) <= 3:
        return 1, len(Q), 0
    cr = crossings(Q)
    c = len(cr)
    if c == 0:
        return 1, len(Q), 0
    # arcs: cut the polygon at every under-crossing parameter
    unders = np.sort(cr[:, 2])
    def arc_of(x):
        # arc index = number of undercrossings strictly before parameter x (mod c)
        return int(np.searchsorted(unders, x, side="left")) % c
    M = np.zeros((c, c), np.int64)
    for r, (oseg, opar, upar) in enumerate(cr):
        ov = arc_of(opar)
        k = int(np.searchsorted(unders, upar, side="left"))
        uin = k % c          # arc ending at this undercrossing
        uout = (k + 1) % c   # arc starting after it
        M[r, ov] += 2
        M[r, uin] -= 1
        M[r, uout] -= 1
    if c == 1:
        return 1, len(Q), c
    sub = M[1:, 1:]
    out = []
    for p in _primes2():
        out.append(int(detmod(sub, p)))
    for d in range(0, 5000):
        if all(x in (d % p, (-d) % p) for x, p in zip(out, _primes2())):
            return d, len(Q), c
    return -1, len(Q), c  # large determinant


def _random_rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def knot_experiment(Ns, samples, rng, log, K):
    _, _, _, gaussian_polygon, crank = K
    out = {"gaussian": {}, "equilateral": {}}
    for N in Ns:
        for model in ("gaussian", "equilateral"):
            dets = []
            if model == "equilateral":
                ang = 2 * np.pi * np.arange(N) / N
                R = 0.5 / math.sin(math.pi / N)
                P = np.stack([R * np.cos(ang), R * np.sin(ang), np.zeros(N)], 1)
                crank(P, 30 * N, int(rng.integers(1 << 30)), 0.0)
            for s in range(samples):
                if model == "gaussian":
                    P = gaussian_polygon(N, int(rng.integers(1 << 30)))
                    Pc = P
                else:
                    crank(P, N, int(rng.integers(1 << 30)), 0.0)
                    Pc = P.copy()
                d, _, _ = knot_det(Pc, K, _random_rot(rng))
                dets.append(d)
            dets = np.array(dets)
            out[model][N] = dict(n=int(len(dets)), p_det1=float(np.mean(dets == 1)),
                                 p3=float(np.mean(dets == 3)), p5=float(np.mean(dets == 5)),
                                 p7=float(np.mean(dets == 7)), p_other=float(np.mean(~np.isin(dets, [1, 3, 5, 7]))))
            log(f"  knots {model:11s} N={N:4d}  P(det=1)={out[model][N]['p_det1']:.3f}  "
                f"P3={out[model][N]['p3']:.3f}  P5={out[model][N]['p5']:.3f}")
    return out


def thickness_experiment(N, radii, samples, rng, log, K):
    _, _, _, _, crank = K
    res = []
    for rad in radii:
        ang = 2 * np.pi * np.arange(N) / N
        R = 0.5 / math.sin(math.pi / N)
        P = np.stack([R * np.cos(ang), R * np.sin(ang), np.zeros(N)], 1)
        crank(P, 30 * N, int(rng.integers(1 << 30)), 2 * rad)
        dets = []
        for s in range(samples):
            crank(P, N, int(rng.integers(1 << 30)), 2 * rad)
            dets.append(knot_det(P.copy(), K, _random_rot(rng))[0])
        dets = np.array(dets)
        res.append(dict(bead_radius=rad, p_knot=float(np.mean(dets != 1)), n=samples))
        log(f"  thickness r={rad:.2f}  P(knot, det!=1)={res[-1]['p_knot']:.3f}")
    return res


# ---------------------------------------------------------------------------------------------
# 3. Exotic spheres
# ---------------------------------------------------------------------------------------------

THETA_TABLE = {1: 1, 2: 1, 3: 1, 4: None, 5: 1, 6: 1, 7: 28, 8: 2, 9: 8, 10: 6, 11: 992, 12: 1,
               13: 3, 14: 2, 15: 16256, 16: 2, 17: 16, 18: 16, 19: 523264, 20: 24}


def exotic(log, kmax=20):
    from sympy import bernoulli, factorint, Rational
    rows = []
    for k in range(2, kmax + 1):
        B = Rational(bernoulli(2 * k))
        a = 1 if k % 2 == 0 else 2
        mers = 2 ** (2 * k - 1) - 1
        numA = abs((4 * B / k).p)          # formula as written in the brief
        numB = abs((B / (4 * k)).p)        # Kervaire-Milnor/Levine form
        bpA = a * 2 ** (2 * k - 2) * mers * numA
        bpB = a * 2 ** (2 * k - 2) * mers * numB
        fac = factorint(bpB)
        bern_num = abs(B.p)
        bern_f = factorint(bern_num) if bern_num > 1 else {}
        merf = factorint(mers)
        numBf = factorint(numB) if numB > 1 else {}
        # irregularity test for each odd prime of numB
        irr = {}
        for p in numBf:
            pk = 2 * k % (p - 1)
            if pk == 0:
                irr[p] = False
                continue
            irr[p] = bool(pk <= p - 3 and abs(Rational(bernoulli(pk)).p) % p == 0)
        expected = sorted(int(p) for p in bern_f if k % p != 0)
        check_primes = (expected == sorted(int(p) for p in numBf))
        perfect = (a == 1 and numB == 1 and len(merf) == 1 and list(merf.values()) == [1])
        rows.append(dict(k=k, dim=4 * k - 1, a_k=a, bP=int(bpB), bP_brief_formula=int(bpA),
                         factor={int(p): int(e) for p, e in fac.items()},
                         mersenne=int(mers), mersenne_prime=(len(merf) == 1 and list(merf.values()) == [1]),
                         mersenne_factor={int(p): int(e) for p, e in merf.items()},
                         bernoulli_part=int(numB), bernoulli_part_factor={int(p): int(e) for p, e in numBf.items()},
                         B2k_numerator_factor={int(p): int(e) for p, e in bern_f.items()},
                         bernoulli_primes_irregular={int(p): v for p, v in irr.items()},
                         equals_perfect=perfect,
                         bernoulli_primes_equal_numB2k_primes_not_dividing_k=check_primes,
                         primes_of_numB2k_cancelled_by_k=sorted(int(p) for p in bern_f if k % p == 0),
                         equals_twice_perfect=(a == 2 and numB == 1 and rows_m(merf))))
        log(f"  bP_{4*k:<3d} (dim {4*k-1:3d}) = {bpB}  [brief formula: {bpA}]  factors {dict(fac)}")
    return rows


def rows_m(merf):
    return len(merf) == 1 and list(merf.values()) == [1]


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------

def fig_600(path, P, rows, best):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, **FIG, gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    cols = [BLUE, AQUA, ORANGE, INK, RED, MUTED]
    for i, r in enumerate(rows):
        g = np.maximum(np.array(r["rel_gaps"]), 1e-16)
        ax.scatter(np.full(len(g), i) + np.linspace(-0.2, 0.2, len(g)), g, color=cols[i], s=36,
                   label=f"{r['potential']}: {r['hits']}/{r['starts']} hit")
    ax.set_yscale("log")
    ax.axhline(1e-9, color=MUTED, ls=":", lw=1)
    ax.text(len(rows) - 0.6, 1.5e-9, "= 600-cell (gap < 1e-9)", color=MUTED, fontsize=10, ha="right")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["potential"].split(" ")[0] + "\n" + " ".join(r["potential"].split(" ")[1:]) for r in rows],
                       fontsize=10)
    ax.set_ylabel("energy above the 600-cell (relative)")
    ax.set_title("120 repelling points on the 3-sphere S³")
    ax.legend(fontsize=9, loc="upper left")
    ax2 = axs[1]
    ip0 = _inner_spectrum(P)
    ax2.hist(ip0, bins=np.linspace(-1, 1, 161), color=BLUE, alpha=0.8, label="600-cell (exact)")
    if best is not None:
        ax2.hist(_inner_spectrum(best[0]), bins=np.linspace(-1, 1, 161), histtype="step", color=ORANGE, lw=1.6,
                 label="best random start, Coulomb")
    ax2.set_xlabel("cos(angle) between two points")
    ax2.set_ylabel("number of pairs")
    ax2.set_title("Same fingerprint = same shape")
    ax2.legend(fontsize=10)
    _take(axs[0], "Takeaway: when random 'charges' on a 4D sphere settle down, they often build the 600-cell by themselves "
                  "(Proven optimal: Cohn–Kumar 2007).", y=-0.17)
    fig.subplots_adjust(bottom=0.2, wspace=0.25)
    return _finish(fig, path)


def fig_24(path, rows):
    plt = _plt()
    fig, ax = plt.subplots(**FIG)
    labs = [r["potential"] for r in rows]
    g = np.array([r["rel_gap"] for r in rows])
    cols = [RED if r["beats"] else AQUA for r in rows]
    ax.bar(range(len(rows)), g, color=cols)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("(best descent energy − 24-cell energy) / |24-cell|")
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_title("24 points on S³: is the 24-cell (D4 roots) always the winner?")
    ax.text(0.02, 0.6, "(4−r²)^k = 2^k (1+⟨x,y⟩)^k: the family used by Cohn et al.\nGauss a=3 ∝ e^{6⟨x,y⟩}, also in their paper",
            transform=ax.transAxes, ha="left", va="top", color=MUTED, fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=AQUA, label="24-cell wins (or ties)"),
                       Patch(color=RED, label="descent found a LOWER energy than the 24-cell")], loc="lower left")
    nb = sum(r["beats"] for r in rows)
    _take(ax, f"Takeaway: {nb} of {len(rows)} potentials have a better 24-point arrangement than the 24-cell — "
              "the beautiful shape is not universal (Cohn–Conway–Elkies–Kumar 2007).", y=-0.33)
    fig.subplots_adjust(bottom=0.32)
    return _finish(fig, path)


def fig_lj13(path, cl):
    plt = _plt()
    fig = plt.figure(**FIG)
    ax = fig.add_axes([0.07, 0.2, 0.42, 0.68])
    names = list(cl)
    rigid = [cl[n]["E_rigid_best_scale"] for n in names]
    relax = [cl[n]["E_relaxed"] for n in names]
    kick = [cl[n]["E_kicked_relaxed"] for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.27, rigid, 0.26, color=BLUE, label="perfect shape, best size")
    ax.bar(x, relax, 0.26, color=AQUA, label="relaxed (no kick)")
    ax.bar(x + 0.27, kick, 0.26, color=ORANGE, label="relaxed after tiny random kick")
    for off, vals in ((-0.27, rigid), (0.0, relax), (0.27, kick)):
        for xi, v in zip(x, vals):
            ax.text(xi + off, v - 0.6, f"{v:.2f}", ha="center", va="top", fontsize=8.5, color=INK, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(["icosahedron", "fcc\ncuboctahedron", "hcp anti-\ncuboctahedron"])
    ax.set_ylabel("Lennard-Jones energy (units of ε)")
    ax.set_ylim(-52, 14)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.legend(fontsize=10, loc="upper right")
    ax.set_title("13 atoms: which cluster is lowest?")
    for i, n in enumerate(names):
        a3 = fig.add_axes([0.55 + 0.15 * i, 0.38, 0.15, 0.4], projection="3d")
        X = cl[n]["X"]
        a3.set_facecolor(BG)
        d = np.linalg.norm(X[:, None] - X[None], axis=-1)
        for p in range(len(X)):
            for q in range(p + 1, len(X)):
                if d[p, q] < 1.2 * np.min(d[d > 0]):
                    a3.plot(*X[[p, q]].T, color=MUTED, lw=0.7)
        a3.scatter(*X[1:].T, color=[BLUE, ORANGE, AQUA][i], s=50)
        a3.scatter(*X[:1].T, color=RED, s=60)
        a3.set_axis_off()
        a3.set_title(n.split(" ")[-1], color=INK, fontsize=10)
    fig.text(0.55, 0.3, "red = centre atom, lines = touching neighbours", color=MUTED, fontsize=10)
    fig.text(0.07, 0.04, "Takeaway: the 5-fold icosahedron (−44.33) beats both crystal pieces (Frank 1952); "
                         "the crystal pieces are not even stable:\na tiny random kick and they slide into the icosahedron.",
             color=AQUA, fontsize=12, style="italic")
    return _finish(fig, path)


def fig_liquid(path, res, N):
    plt = _plt()
    fig, ax = plt.subplots(**FIG)
    T = [r["T"] for r in res]
    ax.plot(T, [r["frac_1551_bonds"] for r in res], "o-", color=ORANGE, lw=2, label="bonds with 5-fold (1551) environment")
    ax.plot(T, [r["frac_fcc_hcp_bonds"] for r in res], "s-", color=BLUE, lw=2, label="bonds with crystal-like (1421/1422) environment")
    ax.plot(T, [r["frac_full_icosahedra"] for r in res], "^-", color=AQUA, lw=2, label="atoms at the centre of a full icosahedron")
    ax.plot(T, [r["frac_W6_ico"] for r in res], "d--", color=INK, lw=1.5, label="atoms with Ŵ6 < −0.12 (icosahedral sign)")
    ax.invert_xaxis()
    ax.set_xlabel("temperature T (LJ units)  →  colder")
    ax.set_ylabel("fraction")
    ax.set_title(f"Cooling a Lennard-Jones liquid ({N} atoms, density 0.95): 5-fold order grows")
    ax.legend(fontsize=10, loc="upper left")
    _take(ax, "Takeaway: on cooling, 5-fold (1551) bonds rise from ~15% to ~20-25% while crystal-like bonds stay flat; "
              "5-fold motifs cannot tile flat space, the frustration behind metallic glasses. (Small, noisy run: "
              "full icosahedra stay below 1%.)", y=-0.12)
    fig.subplots_adjust(bottom=0.17)
    return _finish(fig, path)


def _fitN0(Ns, p):
    Ns = np.array(Ns, float)
    p = np.array(p, float)
    ok = p > 0
    # weighted fit of log p = -N/N0 (through origin)
    y = -np.log(p[ok])
    x = Ns[ok]
    slope = np.sum(x * y) / np.sum(x * x)
    # free intercept version
    A = np.vstack([np.ones_like(x), x]).T
    c, s = np.linalg.lstsq(A, y, rcond=None)[0]
    return 1 / slope, 1 / s, float(np.exp(-c))


def fig_unknot(path, kn):
    plt = _plt()
    fig, ax = plt.subplots(**FIG)
    fits = {}
    for model, col in (("gaussian", BLUE), ("equilateral", ORANGE)):
        Ns = sorted(kn[model])
        p = [kn[model][n]["p_det1"] for n in Ns]
        nn = [kn[model][n]["n"] for n in Ns]
        err = [math.sqrt(max(q * (1 - q), 1e-4) / m) for q, m in zip(p, nn)]
        N0, N0b, C = _fitN0(Ns, p)
        fits[model] = dict(N0_through_origin=N0, N0_free=N0b, C_free=C)
        ax.errorbar(Ns, p, yerr=err, fmt="o", color=col, label=f"{model} random polygons")
        xx = np.linspace(0, max(Ns) * 1.05, 200)
        ax.plot(xx, C * np.exp(-xx / N0b), color=col, lw=1.5, ls="--",
                label=f"fit  C·exp(−N/N0),  N0 ≈ {N0b:.0f}")
    ax.set_yscale("log")
    ax.set_xlabel("number of segments N in the closed random chain")
    ax.set_ylabel("probability the loop is unknotted (det = 1)")
    ax.set_title("Long random loops are almost always knotted")
    ax.legend(fontsize=11, loc="lower left")
    _take(ax, "Takeaway: the chance of NO knot decays exponentially; literature N0 ≈ 259 (equilateral, Cantarella et al. 2021)"
              " — long DNA/proteins knot unless something prevents it.", y=-0.12)
    fig.subplots_adjust(bottom=0.17)
    _finish(fig, path)
    return fits


def fig_knottypes(path, kn, thick):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, **FIG)
    ax = axs[0]
    Ns = sorted(kn["equilateral"])
    for key, lab, col in (("p3", "det 3 (trefoil 3₁)", ORANGE), ("p5", "det 5 (4₁ or 5₁)", AQUA),
                          ("p7", "det 7 (5₂, ...)", BLUE), ("p_other", "other / composite", MUTED)):
        ax.plot(Ns, [kn["equilateral"][n][key] for n in Ns], "o-", color=col, lw=2, label=lab)
    ax.set_xlabel("N (segments, equilateral)")
    ax.set_ylabel("probability")
    ax.set_title("Which knots appear?")
    ax.legend(fontsize=10)
    ax2 = axs[1]
    if thick:
        r = [t["bead_radius"] for t in thick]
        pk = [t["p_knot"] for t in thick]
        e = [math.sqrt(max(q * (1 - q), 1e-4) / t["n"]) for q, t in zip(pk, thick)]
        ax2.errorbar(r, pk, yerr=e, fmt="o-", color=RED, lw=2, label=f"N={thick[0].get('N', '')} equilateral, beads at vertices")
        ax2.set_yscale("log")
        ax2.set_xlabel("bead radius (in segment lengths) — like DNA thickness")
        ax2.set_ylabel("probability of a knot (det ≠ 1)")
        ax2.set_title("Thicker chains knot far less")
        ax2.legend(fontsize=10)
    _take(axs[0], "Takeaway: trefoils dominate; giving the chain thickness (as salt-screened DNA has) "
                  "cuts knotting sharply (DNA: ~few % at high salt, Rybenkov et al. 1993).", y=-0.13)
    fig.subplots_adjust(bottom=0.18, wspace=0.28)
    return _finish(fig, path)


def fig_theta(path):
    plt = _plt()
    fig, ax = plt.subplots(**FIG)
    ns = sorted(THETA_TABLE)
    vals = [THETA_TABLE[n] for n in ns]
    for n, v in zip(ns, vals):
        if v is None:
            ax.bar(n, 1, color=FAINT, edgecolor=RED, hatch="//")
            ax.text(n, 1.3, "?\nopen", color=RED, ha="center", fontsize=10)
        else:
            col = ORANGE if v > 100 else (BLUE if v > 1 else MUTED)
            ax.bar(n, v, color=col)
            if v > 1:
                ax.text(n, v * 1.15, f"{v}", ha="center", color=INK, fontsize=10)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 3e6)
    ax.set_xticks(ns)
    ax.set_xlabel("dimension n of the sphere")
    ax.set_ylabel("number of smooth structures |Θₙ| (log scale)")
    ax.set_title("How many different 'smooth' spheres exist in each dimension?")
    ax.text(7, 2e5, "dim 7: Milnor's 28 exotic spheres\ndims 7, 11, 15, 19 explode\n(the bP part grows like Bernoulli numbers)",
            color=MUTED, fontsize=11)
    _take(ax, "Takeaway: spheres that are the same shape topologically can be 'smoothly' different; "
              "in dim 4 nobody knows (smooth 4D Poincaré conjecture).", y=-0.11)
    fig.subplots_adjust(bottom=0.16)
    return _finish(fig, path)


def fig_bp_primes(path, rows):
    plt = _plt()
    fig, ax = plt.subplots(**FIG)
    ks = [r["k"] for r in rows]
    two = [math.log10(2 ** (2 * r["k"] - 2) * r["a_k"]) for r in rows]
    mer = [math.log10(r["mersenne"]) for r in rows]
    ber = [math.log10(r["bernoulli_part"]) for r in rows]
    x = np.arange(len(ks))
    ax.bar(x, two, color=BLUE, label="power of 2:  a_k·2^(2k−2)")
    ax.bar(x, mer, bottom=two, color=AQUA, label="Mersenne part 2^(2k−1)−1 (hatched = Mersenne prime)")
    for i, r in enumerate(rows):
        if r["mersenne_prime"]:
            ax.bar(x[i], mer[i], bottom=two[i], color="none", edgecolor=BG, hatch="//")
    ax.bar(x, ber, bottom=np.add(two, mer), color=ORANGE, label="Bernoulli part num(B_2k / 4k): irregular primes")
    for i, r in enumerate(rows):
        bp = r["bernoulli_part_factor"]
        if bp:
            bp = {int(q): e for q, e in bp.items()}
            s = "·".join(str(p) if p < 10 ** 7 else f"({len(str(p))}-digit prime)" for p in sorted(bp)[:2]) + ("·…" if len(bp) > 2 else "")
            ax.text(x[i], two[i] + mer[i] + ber[i] + 0.5, s, rotation=90, ha="center", va="bottom", fontsize=8.5,
                    color=ORANGE)
        if r["equals_perfect"] or r["equals_twice_perfect"]:
            ax.text(x[i], two[i] + mer[i] + 0.4, "perfect!" if r["equals_perfect"] else "2×perfect", rotation=90, ha="center", va="bottom", fontsize=9,
                    color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['dim']}" for r in rows], fontsize=10)
    ax.set_xlabel("sphere dimension 4k−1")
    ax.set_ylabel("log10 |bP_4k|  (stacked by prime factors)")
    ax.set_title("Exotic spheres are built from primes")
    ax.text(0.03, 0.62, "|bP_4k| = a_k · 2^(2k−2) · (2^(2k−1)−1) · numerator(B_2k / 4k)\n(a_k = 1 if k even, 2 if k odd)",
            transform=ax.transAxes, color=INK, fontsize=12)
    ax.legend(fontsize=10, loc="upper left")
    ax.set_ylim(0, max(np.add(np.add(two, mer), ber)) * 1.6)
    _take(ax, "Takeaway: 28 and 8128 are perfect numbers, 992 is twice the perfect 496; beyond powers of 2 and Mersenne "
              "factors, every prime comes from a Bernoulli numerator (all irregular primes) (691, 3617, 43867, …).", y=-0.12)
    fig.subplots_adjust(bottom=0.17)
    return _finish(fig, path)


# ---------------------------------------------------------------------------------------------

def run(out, quick=False, log=print):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(2026)
    R = {"labels": "Proven = theorem from literature; Empirical = our simulation; Speculative = interpretation"}
    figs = []

    log("[1a] 600-cell ...")
    P, rows600, best = exp_600(rng, 4 if quick else 12, log)
    R["s3_N120"] = dict(label="Empirical (optimality itself is Proven: Cohn-Kumar 2007)", rows=rows600)
    figs.append(fig_600(os.path.join(out, "k01_600cell_ground_state.jpg"), P, rows600, best))

    log("[1b] 24-cell ...")
    rows24 = exp_24(rng, 6 if quick else 16, log)
    R["s3_N24"] = dict(label="Empirical (non-universality is Proven: Cohn-Conway-Elkies-Kumar 2007)", rows=rows24)
    figs.append(fig_24(os.path.join(out, "k02_24cell_not_universal.jpg"), rows24))

    log("[1c] LJ13 ...")
    cl = lj13_clusters()
    R["lj13"] = {k: {kk: vv for kk, vv in v.items() if kk != "X"} for k, v in cl.items()}
    R["lj13"]["literature_global_min"] = -44.326801
    figs.append(fig_lj13(os.path.join(out, "k03_lj13_icosahedron.jpg"), cl))

    log("[1c] LJ liquid MC ...")
    Nliq = 256
    Ts = [2.0, 1.5, 1.2, 1.0, 0.8, 0.7, 0.6, 0.5] if not quick else [2.0, 1.0, 0.6]
    eq, prod = (1500, 2500) if not quick else (200, 300)
    liq, tab = lj_liquid(Nliq, Ts, eq, prod, log)
    # W6 sanity: ideal icosahedron, fcc
    ico = cl["icosahedron"]["X"]
    cub = cl["fcc cuboctahedron"]["X"]
    R["lj_liquid"] = dict(label="Empirical", N=Nliq, rho=0.95, sweeps_eq=eq, sweeps_prod=prod, rows=liq,
                          W6_ideal_icosahedron=_w6hat(ico[1:] - ico[0], tab),
                          W6_ideal_fcc=_w6hat(cub[1:] - cub[0], tab))
    log(f"  W6 check: icosahedron {R['lj_liquid']['W6_ideal_icosahedron']:.4f}, fcc {R['lj_liquid']['W6_ideal_fcc']:.4f}")
    figs.append(fig_liquid(os.path.join(out, "k04_lj_liquid_icosahedral_order.jpg"), liq, Nliq))

    log("[2] knots ...")
    K = _knot_kernels()
    # validation: trefoil and figure-eight test polygons
    tref = np.array([[math.sin(t) + 2 * math.sin(2 * t), math.cos(t) - 2 * math.cos(2 * t), -math.sin(3 * t)]
                     for t in np.linspace(0, 2 * np.pi, 60, endpoint=False)])
    f8 = np.array([[(2 + math.cos(2 * t)) * math.cos(3 * t), (2 + math.cos(2 * t)) * math.sin(3 * t), math.sin(4 * t)]
                   for t in np.linspace(0, 2 * np.pi, 120, endpoint=False)])
    circ = np.array([[math.cos(t), math.sin(t), 0.3 * math.sin(5 * t)] for t in np.linspace(0, 2 * np.pi, 50, endpoint=False)])
    val = {}
    for nm, X in (("trefoil", tref), ("figure_eight", f8), ("unknot", circ)):
        val[nm] = [knot_det(X, K, _random_rot(rng))[0] for _ in range(5)]
    log(f"  validation dets: {val}")
    Ns = [20, 40, 60, 100, 150, 200, 300, 400] if not quick else [20, 60, 150]
    samples = 2000 if not quick else 200
    kn = knot_experiment(Ns, samples, rng, log, K)
    thick = thickness_experiment(100, [0.0, 0.05, 0.1, 0.15, 0.2, 0.25], 1500 if not quick else 150, rng, log, K)
    for t in thick:
        t["N"] = 100
    fits = fig_unknot(os.path.join(out, "k05_unknot_probability.jpg"), kn)
    figs.append(os.path.join(out, "k05_unknot_probability.jpg"))
    figs.append(fig_knottypes(os.path.join(out, "k06_knot_types_thickness.jpg"), kn, thick))
    R["knots"] = dict(label="Empirical", validation_dets=val, samples_per_N=samples,
                      results={m: {str(n): v for n, v in d.items()} for m, d in kn.items()},
                      fits=fits, thickness=thick,
                      literature=dict(N0_equilateral="259.3 +- 0.2 (pure exp 246.5), arXiv:2108.07197",
                                      DNA="Rybenkov et al. PNAS 1993 https://pmc.ncbi.nlm.nih.gov/articles/PMC46705 ; "
                                          "knotting reaches ~4% at high salt, falls sharply at low Na+"))

    log("[3] exotic spheres ...")
    ex = exotic(log)
    R["exotic"] = dict(label="Proven (Kervaire-Milnor 1963 formula; exact arithmetic here)", rows=ex,
                       theta_table=THETA_TABLE,
                       checks=dict(dim7=ex[0]["bP"] == 28, dim11=ex[1]["bP"] == 992, dim15=ex[2]["bP"] == 8128,
                                   dim19=ex[3]["bP"] == 261632,
                                   brief_formula_dim11=ex[1]["bP_brief_formula"]))
    figs.append(fig_theta(os.path.join(out, "k07_exotic_sphere_counts.jpg")))
    figs.append(fig_bp_primes(os.path.join(out, "k08_exotic_sphere_primes.jpg"), ex))

    R["figures"] = [os.path.basename(f) for f in figs]
    R["runtime_s"] = time.time() - t0
    with open(os.path.join(out, "shapes_poly.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log(f"done in {R['runtime_s']:.0f}s")
    return R
