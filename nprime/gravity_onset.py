"""Study G2b: where does geometry really switch on? Quenched and curved random tensor networks.

Follow-up to study G2 (nprime/emergent_gravity.py, Sec. 13 of the emergence paper). G2 found that in
the ANNEALED (Renyi-2 averaged) random tensor network (RTN) on a flat square lattice, a Ryu-Takayanagi
"area" law with tension tau(D) = ln[D(D-1)/(D+1)] switches on at bond dimension D_c = 1 + sqrt 2.
Two things were left open: the physical (QUENCHED) network is more entangled, so its threshold is
lower (Vasseur, Potter, You, Ludwig 2019 expect 1 < D_c < 2; Levy and Clark 2021 measured
D_c = 2.02(7) for a log-normal mix of integer bond dimensions on a PEPS-like grid), and the bulk was
flat. Holography lives in a CURVED (hyperbolic) bulk.

  R1  exact annealed solver for any planar bulk: the Renyi-2 -> Ising mapping (Hayden et al. 2016)
      gives a zero-field Ising model whose boundary conditions are fixed by a ring of ghost spins
      with couplings +-M; the partition function is computed exactly with the Kac-Ward determinant
      (sparse LU). Checked against brute-force enumeration and against G2's transfer matrix.
  R2  flat quenched threshold: exact contraction of sampled complex-Gaussian networks on W x W
      square strips (boundary legs at the two ends, dimension 2), von Neumann and Renyi-2 entropy of
      one end. At a critical point a fixed-aspect entropy is scale-free, so the threshold is where
      dS/dlnW changes sign. Three ensembles that interpolate the bond dimension continuously:
      F1 bonds 2 with probability p else 1 (D~ = 2^p), F2 bonds 3 w.p. p else 2 (D~ = 2 (3/2)^p),
      F3 every bond 2 with Schmidt weights (1, t). D~ = exp E[ln D] is Levy and Clark's convention.
  R3  hyperbolic bulk, annealed, exact: the binary tiling of the hyperbolic plane (layer k is a ring
      of n0 2^k sites, each site has one parent and two children; quasi-isometric to H^2), as a
      disk and as an open wedge. Single-interval entropy (log law), its slope per layer c(D), the
      hyperbolic threshold, and the mutual information of two buffered arcs at fixed cross ratio.
  R4  hyperbolic bulk, quenched: sampled networks on the wedge, contracted layer by layer outwards
      as a matrix product state (exact for small wedges, checked against dense contraction).
  R5  one-nat verdicts: does the onset law N* ~ eps^-x survive the quenched average and the curved
      bulk, and what is the grade (how the information scales with size)?
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

DC_ANNEALED_FLAT = 1.0 + math.sqrt(2.0)
GHOST = 60.0          # ghost coupling: fixes boundary spins up to corrections e^-120
LEVY_CLARK = dict(Dc=2.02, err=0.07, nu=1.5, ref="R. Levy, B. K. Clark, arXiv:2108.02225 (2021)")


# ============================================================ R1  exact planar Ising (Kac-Ward)
def logZ_kacward(pos, edges, J):
    """log of sum_s exp(sum_e J_e s_u s_v), s = +-1, for a straight-line planar embedding `pos`.
    Kac-Ward: Z = 2^V prod_e cosh J_e det(I - T)^(1/2), T on directed edges with tanh J e^(i theta/2)."""
    pos = np.asarray(pos, float)
    J = np.asarray(J, float)
    V, E = len(pos), len(edges)
    d = np.array([[u, v] for u, v in edges] + [[v, u] for u, v in edges])
    t = np.tanh(np.concatenate([J, J]))
    vec = pos[d[:, 1]] - pos[d[:, 0]]
    ang = np.arctan2(vec[:, 1], vec[:, 0])
    out = [[] for _ in range(V)]
    for k, u in enumerate(d[:, 0]):
        out[u].append(k)
    rows, cols, vals = [], [], []
    for k in range(2 * E):
        u, v = d[k]
        for k2 in out[v]:
            if d[k2, 1] == u:
                continue
            th = (ang[k2] - ang[k] + math.pi) % (2 * math.pi) - math.pi
            rows.append(k)
            cols.append(k2)
            vals.append(t[k2] * np.exp(0.5j * th))
    Mx = sp.identity(2 * E, dtype=complex, format="csc") - sp.csc_matrix((vals, (rows, cols)), shape=(2 * E, 2 * E))
    lu = spl.splu(Mx)
    ld = np.log(np.abs(lu.U.diagonal())).sum() + np.log(np.abs(lu.L.diagonal())).sum()
    aJ = np.abs(J)
    lc = np.sum(aJ + np.log1p(np.exp(-2 * aJ)) - math.log(2))
    return float(V * math.log(2) + lc + 0.5 * ld)


def _logZ_brute(V, edges, J, fixed=None):
    import itertools
    best = []
    for s in itertools.product((-1, 1), repeat=V):
        e = sum(j * s[u] * s[v] for (u, v), j in zip(edges, J))
        if fixed:
            e += sum(j * s[u] * f for u, f, j in fixed)
        best.append(e)
    best = np.array(best)
    m = best.max()
    return float(m + math.log(np.exp(best - m).sum()))


def _with_ghosts(pos, edges, J, bd, gpos, Jleg, ring, mask, closed):
    """Append one ghost spin per boundary site, coupled by Jleg, ghosts chained with +-GHOST bonds
    (-GHOST where mask changes). Returns log Z(identity) - log Z(swap on mask) = annealed S2."""
    pos = list(pos) + list(gpos)
    g0 = len(pos) - len(gpos)
    edges = list(edges) + [(b, g0 + i) for i, b in enumerate(bd)]
    J = list(J) + [Jleg] * len(bd)
    n = len(bd)
    pairs = [(i, (i + 1) % n) for i in range(n if closed else n - 1)]
    res = []
    for swap in (False, True):
        e2 = edges + [(g0 + a, g0 + b) for a, b in pairs] + [(g0 + a, g0 + b) for a, b in ring]
        J2 = J + [(-GHOST if (swap and mask[a] != mask[b]) else GHOST) for a, b in pairs] + [GHOST] * len(ring)
        res.append(logZ_kacward(pos, e2, J2))
    return res[0] - res[1]


def strip_S2_annealed(W, L, D):
    """Annealed S2 of the left legs of a W x L square strip (legs of dim D at both ends), Kac-Ward.
    Same quantity as emergent_gravity.S2_strip (transfer matrix)."""
    K = math.log(D) / 2
    pos, edges, J = [], [], []
    idx = {}
    for r in range(W):
        for c in range(L):
            idx[r, c] = len(pos)
            pos.append([c, r])
    for r in range(W):
        for c in range(L):
            if c + 1 < L:
                edges.append((idx[r, c], idx[r, c + 1]))
                J.append(K)
            if r + 1 < W:
                edges.append((idx[r, c], idx[r + 1, c]))
                J.append(K)
    # ghost ring around the strip: left column, two corners, right column, two corners (closed loop)
    pos2 = list(pos)
    edges2, J2 = list(edges), list(J)
    ghosts = []
    for r in range(W):
        ghosts.append(len(pos2))
        pos2.append([-1.0, r])
        edges2.append((ghosts[-1], idx[r, 0]))
        J2.append(K)
    ghosts.append(len(pos2))
    pos2.append([-1.0, W])
    ghosts.append(len(pos2))
    pos2.append([float(L), W])
    for r in reversed(range(W)):
        ghosts.append(len(pos2))
        pos2.append([float(L), r])
        edges2.append((ghosts[-1], idx[r, L - 1]))
        J2.append(K)
    ghosts.append(len(pos2))
    pos2.append([float(L), -1.0])
    ghosts.append(len(pos2))
    pos2.append([-1.0, -1.0])
    n = len(ghosts)
    side = [0] * W + [0, 1] + [1] * W + [1, 0]     # 0 = left legs (swapped), 1 = right legs
    res = []
    for swap in (False, True):
        e3, J3 = list(edges2), list(J2)
        for i in range(n):
            a, b = ghosts[i], ghosts[(i + 1) % n]
            e3.append((a, b))
            J3.append(-GHOST if (swap and side[i] != side[(i + 1) % n]) else GHOST)
        res.append(logZ_kacward(pos2, e3, J3))
    return res[0] - res[1]


def binary_tiling(n0, K):
    """Disk of the binary tiling of H^2: ring k has n0 2^k sites; site (k, j) has parent (k-1, j//2)."""
    pos, lay = [], []
    for k in range(K + 1):
        n = n0 * 2 ** k
        rad = 2 ** (0.5 * k) * (k + 1)
        ids = []
        for j in range(n):
            th = 2 * math.pi * (j + 0.5) / n
            ids.append(len(pos))
            pos.append([rad * math.cos(th), rad * math.sin(th)])
        lay.append(ids)
    edges = []
    for k in range(K + 1):
        n = len(lay[k])
        for j in range(n):
            edges.append((lay[k][j], lay[k][(j + 1) % n]))
        if k:
            for j in range(n):
                edges.append((lay[k - 1][j // 2], lay[k][j]))
    return np.array(pos), edges, lay


def wedge_graph(n0, K):
    """Open wedge of the binary tiling (upper half-plane picture): layer k = open chain of n0 2^k sites."""
    pos, lay = [], []
    for k in range(K + 1):
        n = n0 * 2 ** k
        ids = []
        for j in range(n):
            ids.append(len(pos))
            pos.append([(j + 0.5) / n, float(k)])
        lay.append(ids)
    edges = []
    for k in range(K + 1):
        n = len(lay[k])
        for j in range(n - 1):
            edges.append((lay[k][j], lay[k][j + 1]))
        if k:
            for j in range(n):
                edges.append((lay[k - 1][j // 2], lay[k][j]))
    return np.array(pos), edges, lay


def disk_S2(graph, D, mask):
    """Annealed S2 of the boundary legs (dim D) selected by mask, binary-tiling disk."""
    pos, edges, lay = graph
    bd = lay[-1]
    n = len(bd)
    R = np.linalg.norm(pos[bd[0]]) * 1.15
    gpos = [[R * math.cos(2 * math.pi * (j + 0.5) / n), R * math.sin(2 * math.pi * (j + 0.5) / n)] for j in range(n)]
    return _with_ghosts(pos, edges, [math.log(D) / 2] * len(edges), bd, gpos, math.log(D) / 2, [], mask, True)


def wedge_S2(n0, K, D, ell=None):
    """Annealed S2 of the first ell boundary legs of the wedge (default: half)."""
    pos, edges, lay = wedge_graph(n0, K)
    bd = lay[-1]
    n = len(bd)
    ell = n // 2 if ell is None else ell
    gpos = [[(j + 0.5) / n, K + 1.0] for j in range(n)]
    mask = [j < ell for j in range(n)]
    return _with_ghosts(pos, edges, [math.log(D) / 2] * len(edges), bd, gpos, math.log(D) / 2, [], mask, False)


def disk_I2(n0, K, D, f=0.375):
    """Annealed Renyi-2 mutual information of two antipodal arcs, each a fraction f of the boundary
    (cross ratio fixed as the disk grows)."""
    G = binary_tiling(n0, K)
    n = n0 * 2 ** K
    m = int(round(f * n))
    A = np.zeros(n, bool)
    A[:m] = True
    B = np.zeros(n, bool)
    B[n // 2:n // 2 + m] = True
    return disk_S2(G, D, A) + disk_S2(G, D, B) - disk_S2(G, D, A | B)


def r1_validation():
    from .emergent_gravity import S2_strip
    rng = np.random.default_rng(0)
    rows = []
    for L in (3, 4):
        pos = [[i, j] for i in range(L) for j in range(L)]
        edges = [(i * L + j, i * L + j + 1) for i in range(L) for j in range(L - 1)] + \
                [(i * L + j, (i + 1) * L + j) for i in range(L - 1) for j in range(L)]
        J = rng.normal(size=len(edges))
        rows.append(dict(case=f"square {L}x{L}, random signed couplings",
                         kac_ward=logZ_kacward(pos, edges, J), brute=_logZ_brute(L * L, edges, J)))
    # hyperbolic disk n0=3, K=1, half boundary swapped, D = 2.7: brute force with fixed boundary spins
    D = 2.7
    pos, edges, lay = binary_tiling(3, 1)
    bd = lay[-1]
    Kc = math.log(D) / 2
    n = len(bd)
    fixA = [(b, -1 if j < 3 else 1, Kc) for j, b in enumerate(bd)]
    fixI = [(b, 1, Kc) for b in bd]
    Jl = [Kc] * len(edges)
    bf = _logZ_brute(len(pos), edges, Jl, fixI) - _logZ_brute(len(pos), edges, Jl, fixA)
    rows.append(dict(case="binary-tiling disk n0=3 K=1, S2 of 3 legs, D=2.7",
                     kac_ward=disk_S2((pos, edges, lay), D, [j < 3 for j in range(n)]), brute=bf))
    pos, edges, lay = wedge_graph(2, 1)
    bd = lay[-1]
    Jl = [Kc] * len(edges)
    fixA = [(b, -1 if j < 2 else 1, Kc) for j, b in enumerate(bd)]
    fixI = [(b, 1, Kc) for b in bd]
    bf = _logZ_brute(len(pos), edges, Jl, fixI) - _logZ_brute(len(pos), edges, Jl, fixA)
    rows.append(dict(case="wedge n0=2 K=1, S2 of half, D=2.7", kac_ward=wedge_S2(2, 1, D), brute=bf))
    for W, L, D in [(4, 6, 2.0), (6, 18, 3.0), (8, 24, 2.5)]:
        rows.append(dict(case=f"G2 strip W={W} L={L} D={D} vs transfer matrix",
                         kac_ward=strip_S2_annealed(W, L, D), brute=S2_strip(W, L, D)))
    return dict(rows=rows, max_abs_diff=max(abs(r["kac_ward"] - r["brute"]) for r in rows))


# ============================================================ R2  flat quenched (exact contraction)
def _cg(rng, *shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / math.sqrt(2)


def strip_state(W, L, hd, vd, db, rng, lam=None):
    """Sampled complex-Gaussian RTN on a W x L square strip, contracted exactly column by column.
    hd[r, c] = dim of the horizontal bond right of site (r, c); vd[r, c] = dim of the vertical bond
    below it; legs of dim db at both ends; lam(d) = optional Schmidt weights put on each bond.
    Returns the (left legs) x (right legs) state matrix, normalised."""
    psi = np.eye(db ** W, dtype=complex).reshape([db ** W] + [db] * W)
    for c in range(L):
        for r in range(W):
            dl = psi.shape[1 + r]
            dr = db if c == L - 1 else int(hd[r, c])
            du = 1 if r == 0 else int(vd[r - 1, c])
            dd = 1 if r == W - 1 else int(vd[r, c])
            T = _cg(rng, dl, du, dr, dd)
            if lam is not None and c < L - 1:
                T = T * lam(dr)[None, None, :, None]
            if lam is not None and r < W - 1:
                T = T * lam(dd)[None, None, None, :]
            if r == 0:
                psi = np.tensordot(psi, T[:, 0], axes=([1], [0]))
            else:
                psi = np.tensordot(psi, T, axes=([1 + r, psi.ndim - 1], [0, 1]))
            psi = np.moveaxis(psi, psi.ndim - 2, 1 + r)
        psi = psi[..., 0]
        psi /= np.linalg.norm(psi)
    return psi.reshape(db ** W, -1)


def entropies(psi):
    s = np.linalg.svd(psi, compute_uv=False) ** 2
    s = s / s.sum()
    s = s[s > 1e-300]
    return float(-(s * np.log(s)).sum()), float(-math.log((s ** 2).sum()))


FAMILIES = {
    "F1": dict(desc="bond 2 with probability p, else 1", Dt=lambda p: 2.0 ** p),
    "F2": dict(desc="bond 3 with probability p, else 2", Dt=lambda p: 2.0 * 1.5 ** p),
    "F3": dict(desc="every bond 2 with Schmidt weights (1, t)",
               Dt=lambda t: math.exp(-sum(q * math.log(q) for q in (1 / (1 + t * t), t * t / (1 + t * t)) if q > 0))),
}


def _flat_task(a):
    fam, p, W, ns, seed = a
    rng = np.random.default_rng(seed)
    out = []
    lam = (lambda d: np.array([1.0, p])[:d]) if fam == "F3" else None
    for _ in range(ns):
        if fam == "F3":
            hd = vd = np.full((W, W), 2)
        else:
            lo, hi = (1, 2) if fam == "F1" else (2, 3)
            hd = np.where(rng.random((W, W)) < p, hi, lo)
            vd = np.where(rng.random((W, W)) < p, hi, lo)
        out.append(entropies(strip_state(W, W, hd, vd, 2, rng, lam)))
    return a, out


def _pool_map(fn, jobs, procs):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if procs <= 1:
        return [fn(j) for j in jobs]
    from multiprocessing import get_context
    with get_context("fork").Pool(procs) as pool:
        return list(pool.imap_unordered(fn, jobs))


def _slope(W, mean, se):
    """weighted fit S = a + s ln W; returns s, its standard error."""
    x = np.log(np.asarray(W, float))
    w = 1.0 / np.maximum(np.asarray(se), 1e-9) ** 2
    X = np.vstack([np.ones_like(x), x]).T
    A = X.T @ (w[:, None] * X)
    c = np.linalg.solve(A, X.T @ (w * np.asarray(mean)))
    cov = np.linalg.inv(A)
    r = np.asarray(mean) - X @ c
    chi2 = float((w * r * r).sum() / max(1, len(x) - 2))
    return float(c[1]), float(math.sqrt(cov[1, 1] * max(1.0, chi2)))


def r2_flat_quenched(quick=False, procs=4, seed=11):
    plan = {"F1": [0.7, 0.85, 0.92, 0.96, 1.0], "F2": [0.05, 0.15, 0.3], "F3": [0.6, 0.75, 0.9]}
    Ws = {"F1": range(3, 10), "F2": range(3, 9), "F3": range(3, 10)}
    ns = {3: 800, 4: 800, 5: 600, 6: 600, 7: 400, 8: 300, 9: 200}
    if quick:
        plan = {"F1": [0.7, 1.0], "F2": [0.3], "F3": [0.75]}
        Ws = {k: range(3, 6) for k in plan}
        ns = {3: 40, 4: 40, 5: 20}
    jobs = []
    s = seed
    for fam, ps in plan.items():
        for p in ps:
            for W in Ws[fam]:
                for _ in range(4):
                    s += 1
                    jobs.append((fam, p, W, ns[W] // 4, s))
    raw = {}
    for a, out in _pool_map(_flat_task, jobs, procs):
        raw.setdefault((a[0], a[1], a[2]), []).extend(out)
    return analyse_flat(raw)


def analyse_flat(raw):
    rows = []
    for (fam, p, W), v in sorted(raw.items()):
        v = np.array(v)
        rows.append(dict(family=fam, p=p, Dt=FAMILIES[fam]["Dt"](p), W=W, n=len(v),
                         S1=float(v[:, 0].mean()), S1_se=float(v[:, 0].std() / math.sqrt(len(v))),
                         S2=float(v[:, 1].mean()), S2_se=float(v[:, 1].std() / math.sqrt(len(v)))))
    slopes = []
    for fam in FAMILIES:
        for p in sorted({r["p"] for r in rows if r["family"] == fam}):
            rr = [r for r in rows if r["family"] == fam and r["p"] == p and r["W"] >= 4]
            if len(rr) < 2:
                continue
            s1, e1 = _slope([r["W"] for r in rr], [r["S1"] for r in rr], [r["S1_se"] for r in rr])
            s2, e2 = _slope([r["W"] for r in rr], [r["S2"] for r in rr], [r["S2_se"] for r in rr])
            slopes.append(dict(family=fam, p=p, Dt=FAMILIES[fam]["Dt"](p), lnDt=math.log(FAMILIES[fam]["Dt"](p)),
                               dS1_dlnW=s1, se1=e1, dS2_dlnW=s2, se2=e2, Wmax=max(r["W"] for r in rr)))
    # threshold: zero of the slope, linear interpolation in D~ between the bracketing points of each
    # family; error from the slope errors (shift = se / local derivative)
    crit = {}
    for fam in FAMILIES:
        ss = sorted([x for x in slopes if x["family"] == fam], key=lambda x: x["Dt"])
        for a, b in zip(ss, ss[1:]):
            if a["dS1_dlnW"] < 0 <= b["dS1_dlnW"]:
                der = (b["dS1_dlnW"] - a["dS1_dlnW"]) / (b["Dt"] - a["Dt"])
                Dc = a["Dt"] - a["dS1_dlnW"] / der
                err = math.hypot(a["se1"], b["se1"]) / der
                crit[fam] = dict(Dt_c=Dc, err=err, ln_Dt_c=math.log(Dc), between=[a["Dt"], b["Dt"]])
        if fam not in crit and ss:
            crit[fam] = dict(Dt_c=None, all_positive=all(x["dS1_dlnW"] > 0 for x in ss),
                             all_negative=all(x["dS1_dlnW"] < 0 for x in ss), range=[ss[0]["Dt"], ss[-1]["Dt"]])
    # one-nat onset in the quenched flat network: smallest W with I = 2 S1 >= 1 nat
    onset = []
    for fam in FAMILIES:
        for p in sorted({r["p"] for r in rows if r["family"] == fam}):
            rr = sorted([r for r in rows if r["family"] == fam and r["p"] == p], key=lambda r: r["W"])
            Ws = [r["W"] for r in rr if 2 * r["S1"] >= 1.0]
            onset.append(dict(family=fam, p=p, Dt=FAMILIES[fam]["Dt"](p), Wstar=(Ws[0] if Ws else None),
                              I_at_Wmax=2 * rr[-1]["S1"], Wmax=rr[-1]["W"]))
    return dict(families={k: v["desc"] for k, v in FAMILIES.items()}, rows=rows, slopes=slopes, threshold=crit,
                onset=onset, annealed_Dc=DC_ANNEALED_FLAT, levy_clark=LEVY_CLARK)


def strip_profile(W, Lmax, fam, p, rng, db=2):
    """Purification profile: S1 between the left legs and the open bonds after c = 1..Lmax columns
    of a quenched strip of width W. In the disordered phase it decays as exp(-c/xi) with xi = O(1);
    at the threshold xi grows like W (scale invariance); in the geometric phase faster than W."""
    lam = (lambda d: np.array([1.0, p])[:d]) if fam == "F3" else None

    def dim():
        if fam == "F3":
            return 2
        lo, hi = (1, 2) if fam == "F1" else (2, 3)
        return hi if rng.random() < p else lo
    psi = np.eye(db ** W, dtype=complex).reshape([db ** W] + [db] * W)
    prof = []
    for c in range(Lmax):
        vd = [dim() for _ in range(W - 1)]
        for r in range(W):
            dl = psi.shape[1 + r]
            dr = dim()
            du = 1 if r == 0 else vd[r - 1]
            dd = 1 if r == W - 1 else vd[r]
            T = _cg(rng, dl, du, dr, dd)
            if lam is not None:
                T = T * lam(dr)[None, None, :, None]
                if r < W - 1:
                    T = T * lam(dd)[None, None, None, :]
            if r == 0:
                psi = np.tensordot(psi, T[:, 0], axes=([1], [0]))
            else:
                psi = np.tensordot(psi, T, axes=([1 + r, psi.ndim - 1], [0, 1]))
            psi = np.moveaxis(psi, psi.ndim - 2, 1 + r)
        psi = psi[..., 0]
        psi /= np.linalg.norm(psi)
        s = np.linalg.svd(psi.reshape(db ** W, -1), compute_uv=False) ** 2
        s = s[s > 1e-300]
        prof.append(float(-(s * np.log(s)).sum()))
    return prof


def _purif_task(a):
    fam, p, W, ns, seed = a
    rng = np.random.default_rng(seed)
    return a, [strip_profile(W, 4 * W, fam, p, rng) for _ in range(ns)]


def purification_length(mean_profile, W):
    """xi from an exponential fit of the sample-mean profile over columns c in [W, 4W]."""
    m = np.asarray(mean_profile)
    c = np.arange(1, len(m) + 1)
    sel = (c >= W) & (m > 1e-8)
    sl = np.polyfit(c[sel], np.log(m[sel]), 1)[0]
    return float(-1.0 / sl) if sl < 0 else float("inf")


def r2b_purification(quick=False, procs=4, seed=31):
    plan = [("F1", [0.8, 0.85, 0.92, 0.96, 1.0], range(4, 10), 160),
            ("F3", [0.5, 0.6, 0.75, 0.9], range(4, 10), 160),
            ("F2", [0.05, 0.15], range(4, 9), 120)]
    if quick:
        plan = [("F1", [0.85, 1.0], range(4, 6), 8)]
    jobs = []
    s = seed
    for fam, ps, Ws, ns in plan:
        for p in ps:
            for W in Ws:
                for _ in range(4):
                    s += 1
                    jobs.append((fam, p, W, ns // 4, s))
    raw = {}
    for a, out in _pool_map(_purif_task, jobs, procs):
        raw.setdefault((a[0], a[1], a[2]), []).extend(out)
    return analyse_purification(raw)


def analyse_purification(raw, nboot=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for (fam, p, W), P in sorted(raw.items()):
        P = np.array(P)
        xi = purification_length(P.mean(0), W)
        boots = [purification_length(P[rng.integers(0, len(P), len(P))].mean(0), W) for _ in range(nboot)]
        boots = [b for b in boots if np.isfinite(b)]
        rows.append(dict(family=fam, p=p, Dt=FAMILIES[fam]["Dt"](p), W=W, n=len(P), xi=xi,
                         xi_over_W=xi / W, se=float(np.std(boots) / W) if boots else None,
                         mean_profile=P.mean(0).tolist()))
    # trend of xi/W with W: d(xi/W)/dlnW; threshold where it changes sign
    trends = []
    for fam in FAMILIES:
        for p in sorted({r["p"] for r in rows if r["family"] == fam}):
            rr = [r for r in rows if r["family"] == fam and r["p"] == p and np.isfinite(r["xi"]) and r["se"]]
            if len(rr) < 3:
                continue
            s_, e_ = _slope([r["W"] for r in rr], [r["xi_over_W"] for r in rr], [r["se"] for r in rr])
            trends.append(dict(family=fam, p=p, Dt=FAMILIES[fam]["Dt"](p), dxiW_dlnW=s_, se=e_))
    crit = {}
    for fam in FAMILIES:
        ss = sorted([x for x in trends if x["family"] == fam], key=lambda x: x["Dt"])
        for a, b in zip(ss, ss[1:]):
            if a["dxiW_dlnW"] < 0 <= b["dxiW_dlnW"]:
                der = (b["dxiW_dlnW"] - a["dxiW_dlnW"]) / (b["Dt"] - a["Dt"])
                Dc = a["Dt"] - a["dxiW_dlnW"] / der
                crit[fam] = dict(Dt_c=Dc, err=math.hypot(a["se"], b["se"]) / der, between=[a["Dt"], b["Dt"]])
    return dict(rows=rows, trends=trends, threshold=crit)


# ============================================================ R3  hyperbolic, annealed, exact
def _layer_task(a):
    D, Kmax = a
    S = [disk_S2(binary_tiling(4, K), D, [j < 2 * 2 ** K for j in range(4 * 2 ** K)]) for K in range(3, Kmax + 1)]
    return D, S


def r3_hyperbolic_annealed(quick=False, procs=4):
    Kmax = 9 if quick else 15
    Ds = [1.8, 1.86, 1.9, 2.0] if quick else [1.70, 1.74, 1.76, 1.78, 1.80, 1.82, 1.84, 1.86, 1.88, 1.90, 2.0, 2.2, 2.414, 3.0]
    layer = []
    for D, S in sorted(_pool_map(_layer_task, [(D, Kmax) for D in Ds], procs)):
        inc = np.diff(S)
        c = _asymptote(inc)
        layer.append(dict(D=D, S_half=S, increments=inc.tolist(), slope_per_layer=c))
    # threshold: straight line through c(D) where c is clearly positive, extrapolated to zero
    pts = [(r["D"], r["slope_per_layer"]) for r in layer if 0.1 < r["slope_per_layer"] < 0.6]
    Dc = None
    fitc = None
    if len(pts) >= 2:
        x, y = np.array(pts).T
        fitc = np.polyfit(x, y, 1)
        Dc = float(-fitc[1] / fitc[0])
    # wedge (one geodesic) for comparison
    wedge = []
    for D in ([1.8, 2.0] if quick else [1.7, 1.78, 1.85, 2.0, 2.414]):
        S = [wedge_S2(2, K, D) for K in range(3, (9 if quick else 13) + 1)]
        wedge.append(dict(D=D, S_half=S, slope_per_layer=_asymptote(np.diff(S))))
    # grade: single interval of length ell on a large disk
    Kg = 7 if quick else 10
    G = binary_tiling(4, Kg)
    n = 4 * 2 ** Kg
    ells = [2 ** i for i in range(2, Kg + 2)]
    grade = []
    for D in (2.0, 3.0):
        S = [disk_S2(G, D, [j < l for j in range(n)]) for l in ells]
        grade.append(dict(D=D, ell=ells, S2=S, per_doubling=np.diff(S).tolist()))
    # mutual information of buffered antipodal arcs at fixed cross ratio
    mi = []
    for D in ([1.8, 2.0, 2.414] if quick else [1.7, 1.8, 1.85, 1.9, 1.95, 2.0, 2.2, 2.414, 3.0]):
        I = [disk_I2(4, K, D) for K in range(2, (7 if quick else 10) + 1)]
        mi.append(dict(D=D, K=list(range(2, len(I) + 2)), I2=I, I2_last=I[-1]))
    D1 = None
    for a, b in zip(mi, mi[1:]):
        if a["I2_last"] < 1.0 <= b["I2_last"]:
            D1 = a["D"] + (1.0 - a["I2_last"]) * (b["D"] - a["D"]) / (b["I2_last"] - a["I2_last"])
    return dict(graph="binary tiling of H^2, disk with n0=4 (ring k has 4*2^k sites)", layer=layer, Dc=Dc,
                ln_Dc=(math.log(Dc) if Dc else None), linear_fit=(fitc.tolist() if fitc is not None else None),
                wedge=wedge, grade=grade, mutual_information=dict(fraction=0.375, rows=mi, D_one_nat=D1))


def _asymptote(inc):
    """limit of a sequence of increments approaching c + a r^K (Aitken on the last three)."""
    inc = np.asarray(inc, float)
    if len(inc) < 3:
        return float(inc[-1])
    x0, x1, x2 = inc[-3:]
    den = x2 - 2 * x1 + x0
    if abs(den) < 1e-12:
        return float(x2)
    lim = x2 - (x2 - x1) ** 2 / den
    return float(max(lim, 0.0)) if np.isfinite(lim) else float(x2)


# ============================================================ R4  hyperbolic, quenched (MPS)
def _svd_trunc(M, chi, cut=1e-12):
    U, s, Vh = np.linalg.svd(M, full_matrices=False)
    k = max(1, min(chi, int((s > cut * s[0]).sum())))
    return U[:, :k], s[:k], Vh[:k], float((s[k:] ** 2).sum() / (s ** 2).sum())


def _compress(A, chi):
    n = len(A)
    err = 0.0
    for i in range(n - 1):
        a, d, b = A[i].shape
        Q, R = np.linalg.qr(A[i].reshape(a * d, b))
        A[i] = Q.reshape(a, d, -1)
        A[i + 1] = np.tensordot(R, A[i + 1], axes=(1, 0))
    A[-1] /= np.linalg.norm(A[-1])
    for i in range(n - 1, 0, -1):
        a, d, b = A[i].shape
        U, s, Vh, e = _svd_trunc(A[i].reshape(a, d * b), chi)
        err += e
        A[i] = Vh.reshape(-1, d, b)
        s = s / np.linalg.norm(s)
        A[i - 1] = np.tensordot(A[i - 1], U * s[None, :], axes=(2, 0))
    A[0] /= np.linalg.norm(A[0])
    return A, err


def mps_cut_entropy(A, cut):
    """A right-canonical, norm 1: (S1, S2) of the first `cut` sites."""
    C = np.ones((1, 1), complex)
    for i in range(cut):
        M = np.tensordot(C, A[i], axes=(1, 0))
        a, d, b = M.shape
        U, s, Vh = np.linalg.svd(M.reshape(a * d, b), full_matrices=False)
        C = s[:, None] * Vh
    p = s ** 2
    p = p / p.sum()
    p = p[p > 1e-300]
    return float(-(p * np.log(p)).sum()), float(-math.log((p * p).sum()))


def wedge_tensors(n0, K, bond, rng, db=2, lam=None):
    """Random tensors of the wedge; axes (left, parent, right, out), out = child pair or leg.
    lam(d) = optional Schmidt weights, put once on every bulk bond (on its right / child end)."""
    Ts = []
    for k in range(K + 1):
        n = n0 * 2 ** k
        row = []
        for j in range(n):
            dl = 1 if j == 0 else bond("h", k, j - 1)
            dr = 1 if j == n - 1 else bond("h", k, j)
            dp = 1 if k == 0 else bond("p", k, j)
            outs = (db,) if k == K else (bond("p", k + 1, 2 * j), bond("p", k + 1, 2 * j + 1))
            T = _cg(rng, dl, dp, dr, *outs)
            if lam is not None:
                if j < n - 1:
                    T = T * lam(dr)[None, None, :, None] if k == K else T * lam(dr)[None, None, :, None, None]
                if k < K:
                    T = T * lam(outs[0])[None, None, None, :, None] * lam(outs[1])[None, None, None, None, :]
            row.append((T.reshape(dl, dp, dr, -1), outs))
        Ts.append(row)
    return Ts


def wedge_mps(Ts, chi=128):
    """Contract the wedge outwards, layer by layer, as an MPS over the open child bonds."""
    err = 0.0
    A = None
    for k, row in enumerate(Ts):
        if k == 0:
            A = [np.ones((1, 1, 1), complex) for _ in row]
        B = []
        for j, (W, outs) in enumerate(row):
            a, _, b = A[j].shape
            dl, _, dr, _ = W.shape
            X = np.einsum("asb,lsro->alobr", A[j], W).reshape(a * dl, -1, b * dr)
            if len(outs) == 2:
                x, _, y = X.shape
                U, sv, Vh, _ = _svd_trunc(X.reshape(x * outs[0], outs[1] * y), 10 ** 9, 1e-15)
                B.append(U.reshape(x, outs[0], -1))
                B.append((sv[:, None] * Vh).reshape(-1, outs[1], y))
            else:
                B.append(X)
        A, e = _compress(B, chi)
        err += e
    return A, err


def wedge_dense(Ts):
    """Exact boundary state by direct contraction (tiny wedges only; used to check wedge_mps)."""
    psi = None
    for k, row in enumerate(Ts):
        X = np.ones([1] * len(row)) if k == 0 else psi.reshape([W.shape[1] for W, _ in row])
        X = X[..., None]
        for j, (W, outs) in enumerate(row):
            X = np.tensordot(X, W, axes=([j, X.ndim - 1], [1, 0]))
            X = np.moveaxis(X, X.ndim - 1, j)
        X = X[..., 0]
        psi = X.reshape([o for _, outs in row for o in outs])
    return psi.reshape(-1)


def _wedge_task(a):
    fam, p, K, ns, seed, chi = a
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(ns):
        cache = {}

        def bond(kind, k, j):
            key = (kind, k, j)
            if key not in cache:
                cache[key] = 2 if (fam == "F3" or rng.random() < p) else 1
            return cache[key]
        lam = (lambda d: np.array([1.0, p])[:d]) if fam == "F3" else None
        A, err = wedge_mps(wedge_tensors(2, K, bond, rng, lam=lam), chi)
        out.append(list(mps_cut_entropy(A, len(A) // 2)) + [err])
    return a, out


def r4_hyperbolic_quenched(quick=False, procs=4, seed=23):
    rng = np.random.default_rng(seed)
    check = []
    for n0, K in ((2, 1), (2, 2), (3, 2), (1, 3)):
        Ts = wedge_tensors(n0, K, lambda *a: 2, rng)
        psi = wedge_dense(Ts)
        psi = psi / np.linalg.norm(psi)
        n = len(psi).bit_length() - 1
        s = np.linalg.svd(psi.reshape(2 ** (n // 2), -1), compute_uv=False) ** 2
        s = s[s > 1e-300]
        A, _ = wedge_mps(Ts, 4096)
        check.append(dict(n0=n0, K=K, S1_dense=float(-(s * np.log(s)).sum()), S1_mps=mps_cut_entropy(A, len(A) // 2)[0]))
    plan = [("M", 0.3, range(3, 9), 64, 96), ("M", 0.4, range(3, 9), 64, 96), ("M", 0.5, range(3, 9), 64, 96),
            ("M", 0.6, range(3, 9), 64, 96), ("M", 0.7, range(3, 8), 64, 128),
            ("F3", 0.2, range(3, 9), 48, 96), ("F3", 0.3, range(3, 9), 48, 96), ("F3", 0.4, range(3, 8), 48, 96),
            ("F3", 0.5, range(3, 7), 48, 96)]
    if quick:
        plan = [("M", 0.4, range(3, 6), 8, 32), ("M", 0.7, range(3, 6), 8, 32)]
    jobs = []
    s = seed
    for fam, p, Ks, ns, chi in plan:
        for K in Ks:
            for _ in range(4):
                s += 1
                jobs.append((fam, p, K, max(1, ns // 4), s, chi))
    raw = {}
    for a, out in _pool_map(_wedge_task, jobs, procs):
        raw.setdefault((a[0], a[1], a[2]), []).extend(out)
    return analyse_wedge(raw, check)


def analyse_wedge(raw, check=None):
    dt = lambda fam, p: FAMILIES["F3"]["Dt"](p) if fam == "F3" else 2.0 ** p
    rows = []
    for (fam, p, K), v in sorted(raw.items()):
        v = np.array(v)
        rows.append(dict(family=fam, p=p, Dt=dt(fam, p), K=K, boundary_sites=2 * 2 ** K, n=len(v),
                         S1=float(v[:, 0].mean()), S1_se=float(v[:, 0].std() / math.sqrt(len(v))),
                         S2=float(v[:, 1].mean()), S2_se=float(v[:, 1].std() / math.sqrt(len(v))),
                         max_trunc=float(v[:, 2].max())))
    return dict(check_vs_dense=check, rows=rows, **wedge_slopes(rows))


TRUNC_MAX = 0.02   # wedges whose MPS truncation discarded more weight than this are left out of the fits


def wedge_slopes(rows):
    slopes = []
    for fam, p in sorted({(r["family"], r["p"]) for r in rows}):
        rr = [r for r in rows if r["family"] == fam and r["p"] == p and r["K"] >= 4 and r["max_trunc"] <= TRUNC_MAX]
        if len(rr) < 2:
            continue
        x = np.array([r["K"] for r in rr], float)
        y = np.array([r["S1"] for r in rr])
        w = 1 / np.maximum(np.array([r["S1_se"] for r in rr]), 1e-9) ** 2
        X = np.vstack([np.ones_like(x), x]).T
        A = X.T @ (w[:, None] * X)
        c = np.linalg.solve(A, X.T @ (w * y))
        slopes.append(dict(family=fam, p=p, Dt=rr[0]["Dt"], dS1_dK=float(c[1]),
                           se=float(math.sqrt(np.linalg.inv(A)[1, 1])), Kmax=int(x.max())))
    # threshold per ensemble: straight line through the clearly positive slopes, extrapolated to zero
    crit = {}
    for fam in sorted({s_["family"] for s_ in slopes}):
        ss = [x for x in slopes if x["family"] == fam and x["dS1_dK"] > 3 * x["se"]]
        if len(ss) >= 2:
            X = np.array([x["Dt"] for x in ss])
            Y = np.array([x["dS1_dK"] for x in ss])
            w = 1 / np.array([x["se"] for x in ss]) ** 2
            f = np.polyfit(X, Y, 1, w=np.sqrt(w))
            crit[fam] = dict(Dt_c=float(-f[1] / f[0]), fit=f.tolist(), points=len(ss))
    return dict(slopes=slopes, threshold=crit, trunc_max=TRUNC_MAX)


# ============================================================ driver
def run(out="gravity_onset", quick=False, procs=None, only=None):
    """only = list of step names to (re)compute; the other steps are kept from out/results.json."""
    os.makedirs(out, exist_ok=True)
    procs = procs or min(4, os.cpu_count() or 1)
    t0 = time.time()
    res = dict(study="G2b gravity onset: quenched and curved random tensor networks", quick=quick)
    path = os.path.join(out, "results.json")
    if only and os.path.exists(path):
        with open(path) as fh:
            res = json.load(fh)
    for k, f in [("validation", r1_validation),
                 ("hyperbolic_annealed", lambda: r3_hyperbolic_annealed(quick, procs)),
                 ("flat_quenched", lambda: r2_flat_quenched(quick, procs)),
                 ("flat_purification", lambda: r2b_purification(quick, procs)),
                 ("hyperbolic_quenched", lambda: r4_hyperbolic_quenched(quick, procs))]:
        if only and k not in only:
            continue
        t = time.time()
        res[k] = f()
        print(f"{k}: {time.time() - t:.1f} s", flush=True)
        with open(os.path.join(out, "results.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=float)
    res["verdict"] = verdict(res)
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    return res


def verdict(res):
    fq = res["flat_quenched"]["threshold"]
    ha = res["hyperbolic_annealed"]
    hq = res["hyperbolic_quenched"]["threshold"]
    return dict(
        flat_annealed_Dc=DC_ANNEALED_FLAT,
        flat_quenched_Dc=fq,
        hyperbolic_annealed_Dc=ha["Dc"],
        hyperbolic_quenched=hq,
        hyperbolic_one_nat_D=ha["mutual_information"]["D_one_nat"],
    )
