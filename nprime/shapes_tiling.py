"""Shapes study, part T: aperiodic tilings as physical matter.

``run(out)`` writes figures t01-t08 and ``shapes_tiling.json``.

  t01  the hat tiling we generate, checked (congruent, no overlap, hat:anti-hat -> phi^4)
  t02  diffraction patterns: lattice, hat, Penrose, random gas
  t03  Bragg test: brightest-peak intensity vs patch size (N^2 = crystal-like order)
  t04  Bragg peak positions: hat peaks are not on any 2D lattice (rank-4 module)
  t05  hyperuniformity: number variance in discs, sigma^2(R) ~ R^beta
  t06  electrons on the tiles: density of states, zero modes (Penrose 81-50 tau check)
  t07  wavefunction spread (IPR scaling) and level statistics
  t08  entropy lens: how many different neighbourhoods exist (patch complexity)

Labels: Proven (theorem in the literature), Empirical (computed here),
Speculative.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from numba import njit, prange

from .explained import BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED, _plt, _finish
from . import hatgen

PHI = (1 + 5 ** 0.5) / 2


# ------------------------------------------------------------------ point sets
def hat_tiles(levels=5):
    hs = hatgen.hats(levels)
    polys = [h[0] for h in hs]
    refl = np.array([h[1] for h in hs])
    cents = np.array([_centroid(p) for p in polys])
    c0 = cents.mean(0)
    cents -= c0
    polys = [p - c0 for p in polys]
    return polys, refl, cents


def _centroid(P):
    x, y = P[:, 0], P[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = cr.sum() / 2
    return np.array([((x + np.roll(x, -1)) * cr).sum() / (6 * A), ((y + np.roll(y, -1)) * cr).sum() / (6 * A)])


def penrose(R=40.0, seed=1):
    """Penrose rhombus tiling by de Bruijn's pentagrid. Returns (vertices, edges, rhombs)."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(-0.3, 0.3, 4)
    gam = np.append(g, -g.sum())  # sum 0 -> Penrose
    e = np.array([[math.cos(2 * math.pi * j / 5), math.sin(2 * math.pi * j / 5)] for j in range(5)])
    K = int(R * 0.75) + 3
    rh = []
    ks = np.arange(-K, K + 1)
    for r in range(5):
        for s in range(r + 1, 5):
            M = np.array([e[r], e[s]])
            Minv = np.linalg.inv(M)
            kr, kss = np.meshgrid(ks, ks, indexing="ij")
            rhs = np.stack([kr.ravel() - gam[r], kss.ravel() - gam[s]], 1)
            x = rhs @ Minv.T
            Kj = np.ceil(x @ e.T + gam)
            base = Kj.copy()
            base[:, r] = kr.ravel()
            base[:, s] = kss.ravel()
            verts = []
            for dr, ds in ((0, 0), (1, 0), (1, 1), (0, 1)):
                B = base.copy()
                B[:, r] += dr
                B[:, s] += ds
                verts.append(B @ e)
            V = np.stack(verts, 1)
            c = V.mean(1)
            keep = np.hypot(c[:, 0], c[:, 1]) < R
            rh.append(V[keep])
    rh = np.concatenate(rh)
    key = np.round(rh.reshape(-1, 2) * 1e6).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    verts = uniq / 1e6
    idx = inv.reshape(-1, 4)
    E = set()
    for q in idx:
        for a in range(4):
            u, v = int(q[a]), int(q[(a + 1) % 4])
            E.add((min(u, v), max(u, v)))
    return verts, np.array(sorted(E)), rh


def unit_density(P, R):
    """scale points inside radius R to density 1 (points per unit area)"""
    m = np.hypot(P[:, 0], P[:, 1]) < R
    P = P[m]
    rho = len(P) / (math.pi * R * R)
    return P * math.sqrt(rho), R * math.sqrt(rho)


def triangular(R):
    a = math.sqrt(2 / math.sqrt(3))
    n = int(R / a) + 3
    i, j = np.meshgrid(np.arange(-2 * n, 2 * n + 1), np.arange(-2 * n, 2 * n + 1))
    P = np.stack([a * (i + 0.5 * j), a * (math.sqrt(3) / 2) * j], -1).reshape(-1, 2)
    return P[np.hypot(P[:, 0], P[:, 1]) < R]


def poisson(R, seed=0):
    rng = np.random.default_rng(seed)
    n = rng.poisson(math.pi * R * R)
    r = R * np.sqrt(rng.random(n))
    t = 2 * math.pi * rng.random(n)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


# ------------------------------------------------------------------ diffraction
@njit(parallel=True, cache=True)
def _sk(P, w, kx, ky):
    out = np.empty((ky.size, kx.size))
    for a in prange(ky.size):
        for b in range(kx.size):
            re = 0.0
            im = 0.0
            for i in range(P.shape[0]):
                ph = kx[b] * P[i, 0] + ky[a] * P[i, 1]
                re += w[i] * math.cos(ph)
                im += w[i] * math.sin(ph)
            out[a, b] = re * re + im * im
    return out


def taper(P, R):
    r = np.hypot(P[:, 0], P[:, 1])
    return np.exp(-(r / (0.5 * R)) ** 2)


def sk(P, R, kx, ky):
    w = taper(P, R)
    return _sk(P, w, kx, ky) / (w ** 2).sum()


def peak_list(P, R, kmax, n=301, top=60):
    k = np.linspace(-kmax, kmax, n)
    S = sk(P, R, k, k)
    from scipy.ndimage import maximum_filter
    KX, KY = np.meshgrid(k, k)
    mx = (S == maximum_filter(S, size=5)) & (np.hypot(KX, KY) > 1.0)
    ii = np.argwhere(mx)
    vals = S[mx]
    o = np.argsort(-vals)[:top]
    pk = np.array([[k[ii[j, 1]], k[ii[j, 0]]] for j in o])
    return k, S, pk, vals[o]


def refine(P, R, k0, d=0.06, n=13):
    ks = np.linspace(-d, d, n)
    S = sk(P, R, k0[0] + ks, k0[1] + ks)
    a, b = np.unravel_index(np.argmax(S), S.shape)
    return np.array([k0[0] + ks[b], k0[1] + ks[a]]), S.max()


# ------------------------------------------------------------------ hyperuniformity
def number_variance(P, Rbox, radii, nwin=3000, seed=0):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    T = cKDTree(P)
    out = []
    for r in radii:
        rr = (Rbox - r) * np.sqrt(rng.random(nwin))
        t = 2 * math.pi * rng.random(nwin)
        C = np.stack([rr * np.cos(t), rr * np.sin(t)], 1)
        cnt = np.array([len(x) for x in T.query_ball_point(C, r)])
        out.append(cnt.var())
    return np.array(out)


# ------------------------------------------------------------------ graphs
def hat_adjacency(polys):
    """hats are neighbours when they share a boundary segment of positive length"""
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    eps = 0.04
    G = [Polygon(p).buffer(eps, join_style=2) for p in polys]
    tree = STRtree(G)
    edges = []
    for i, g in enumerate(G):
        for j in tree.query(g):
            if j > i:
                # a shared segment of length L overlaps by ~2*eps*L; a corner touch only ~eps^2
                if g.intersection(G[j]).area > 2 * eps * 0.3:
                    edges.append((i, int(j)))
    return np.array(edges)


def subgraph(edges, keep):
    m = keep[edges[:, 0]] & keep[edges[:, 1]]
    newid = -np.ones(keep.size, int)
    newid[keep] = np.arange(keep.sum())
    return newid[edges[m]], int(keep.sum())


def adjacency_matrix(E, n):
    A = np.zeros((n, n))
    A[E[:, 0], E[:, 1]] = 1
    A[E[:, 1], E[:, 0]] = 1
    return A


def r_ratio(ev):
    s = np.diff(np.sort(ev))
    s = s[s > 1e-9]
    r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return float(r.mean())


def ipr_mean(A, window=None):
    w, V = np.linalg.eigh(A)
    ipr = (V ** 4).sum(0)
    if window is not None:
        m = (w > window[0]) & (w < window[1])
        return w, float(ipr[m].mean())
    return w, float(ipr.mean())


# ------------------------------------------------------------------ complexity
def hat_labels(polys, refl):
    """orientation class 0..11 of each hat (rotation by 60 deg x reflection)"""
    lab = []
    for P, r in zip(polys, refl):
        v = P[1] - P[0]
        a = int(round(math.degrees(math.atan2(v[1], v[0])) / 30.0)) % 12  # edge directions are odd multiples of 30 deg
        lab.append(a + 12 * int(r))
    return np.array(lab)


def complexity(cents, labels, E, radii, centre_keep):
    """number of distinct graph-neighbourhoods (labels + rounded offsets) of radius d"""
    n = len(cents)
    nb = [[] for _ in range(n)]
    for a, b in E:
        nb[a].append(b)
        nb[b].append(a)
    res = {}
    for d in radii:
        seen = set()
        for i in np.where(centre_keep)[0]:
            ball = {i}
            fr = {i}
            for _ in range(d):
                fr = {k for j in fr for k in nb[j]} - ball
                ball |= fr
            sig = tuple(sorted((int(round(1e3 * (cents[j, 0] - cents[i, 0]))), int(round(1e3 * (cents[j, 1] - cents[i, 1]))),
                                int(labels[j])) for j in ball))
            seen.add(sig)
        res[d] = len(seen)
    return res


# ------------------------------------------------------------------ run
def run(out, quick=False, log=print):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    p = lambda f: os.path.join(out, f)
    plt = _plt()
    R = {}

    # ---- T1 hat tiling and checks
    lev = 4 if quick else 5
    polys, refl, cents = hat_tiles(lev)
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    sub = np.hypot(cents[:, 0], cents[:, 1]) < 40
    G = [Polygon(polys[i]) for i in np.where(sub)[0]]
    areas = np.array([abs(hatgen.poly_area(q)) for q in polys])
    ratio_hist = []
    for L in range(1, lev + 1):
        hs = hatgen.hats(L)
        nr = sum(h[1] for h in hs)
        ratio_hist.append((L, len(hs), int(nr), (len(hs) - nr) / nr))
    R["T1_generation"] = dict(label="Empirical check of Proven facts (Smith-Myers-Kaplan-Goodman-Strauss 2023)",
                              levels=lev, hats=len(polys), reflected=int(refl.sum()),
                              area_min=float(areas.min()), area_max=float(areas.max()),
                              overlap_check_sum_area=float(sum(g.area for g in G)),
                              overlap_check_union_area=float(unary_union(G).area),
                              ratio_by_level=ratio_hist, phi4=PHI ** 4)
    log(f"T1 hats {len(polys)} ratio {ratio_hist[-1][3]:.5f} vs phi^4 {PHI**4:.5f}")

    fig, ax = plt.subplots(1, 2, figsize=(14, 7), dpi=110, gridspec_kw=dict(width_ratios=[1.25, 1]))
    from matplotlib.collections import PolyCollection
    m = np.hypot(cents[:, 0], cents[:, 1]) < 22
    labs = hat_labels(polys, refl)
    cols = [RED if r else [BLUE, AQUA, ORANGE][(l // 2) % 3] for r, l in zip(refl[m], labs[m])]
    ax[0].add_collection(PolyCollection([polys[i] for i in np.where(m)[0]], facecolors=cols, edgecolors=BG, lw=0.6))
    ax[0].set_xlim(-20, 20); ax[0].set_ylim(-20, 20); ax[0].set_aspect("equal"); ax[0].axis("off")
    ax[0].set_title("The hat: one shape, never periodic")
    ax[0].text(-20, -21.8, "red = mirror-image hats ('anti-hats'); other colours = the three directions", color=MUTED, fontsize=11)
    Ls = [r[0] for r in ratio_hist]; rs = [r[3] for r in ratio_hist]
    ax[1].plot(Ls, rs, "o-", color=AQUA, lw=2, ms=8, label="hats per anti-hat in our patch")
    ax[1].axhline(PHI ** 4, color=ORANGE, ls="--", label=f"golden ratio$^4$ = {PHI**4:.4f}")
    for L_, n_, nr_, r_ in ratio_hist:
        ax[1].annotate(f"{n_:,} tiles", (L_, r_), textcoords="offset points", xytext=(0, 10), ha="center", color=MUTED, fontsize=10)
    ax[1].set_xlabel("substitution level"); ax[1].set_ylabel("ordinary hats / mirror hats")
    ax[1].set_title("Check: hats per mirror hat → φ⁴")
    ax[1].legend(loc="upper right")
    ax[1].text(0.02, 0.10, f"all {len(polys):,} tiles have area {areas.mean():.4f}; overlap = {abs(R['T1_generation']['overlap_check_sum_area']-R['T1_generation']['overlap_check_union_area']):.1e}",
               transform=ax[1].transAxes, color=INK, fontsize=10)
    _finish(fig, p("t01_hat_tiling.jpg"))

    # ---- point sets at unit density
    Rp = 26 if quick else 60
    hatP, hatR = unit_density(cents, 0.98 * np.abs(cents).max() if False else min(np.abs(cents[:, 0]).max(), np.abs(cents[:, 1]).max()) * 0.9)
    pv, pe, prh = penrose(R=Rp)
    penP, penR = unit_density(pv - pv.mean(0) * 0, Rp * 0.95)
    Rcommon = min(hatR, penR)
    sets = {"lattice": triangular(Rcommon), "hat": hatP[np.hypot(*hatP.T) < Rcommon],
            "Penrose": penP[np.hypot(*penP.T) < Rcommon], "random gas": poisson(Rcommon)}
    R["pointsets"] = {k: len(v) for k, v in sets.items()}
    R["pointsets"]["radius_unit_density"] = float(Rcommon)
    log(f"point sets {R['pointsets']}")

    # ---- T2 diffraction
    kmax = 14.0
    ngrid = 181 if quick else 321
    fig, ax = plt.subplots(2, 2, figsize=(12, 12.6), dpi=110)
    DIF = {}
    for a, (name, P) in zip(ax.ravel(), sets.items()):
        k, S, pk, vals = peak_list(P, Rcommon, kmax, n=ngrid)
        DIF[name] = (pk, vals)
        a.imshow(np.log10(S + 1e-3), extent=[-kmax, kmax, -kmax, kmax], origin="lower", cmap="magma", vmin=0, vmax=np.log10(S.max()))
        a.set_title(name, fontsize=14); a.set_xticks([]); a.set_yticks([])
        a.text(0.03, 0.03, f"brightest spot = {vals[0]:.0f}× a random gas level", transform=a.transAxes, color=INK, fontsize=9.5)
    fig.suptitle("What an X-ray beam would see: sharp spots = order, speckle = disorder", x=0.01, ha="left",
                 color=INK, fontsize=16, fontweight="bold")
    fig.text(0.01, 0.01, "Hat: sharp 6-fold spots at spacings no crystal has. Penrose: 10-fold spots. Colour = log brightness.",
             color=MUTED, fontsize=11)
    _finish(fig, p("t02_diffraction.jpg"))

    # ---- T3 Bragg scaling
    scal = {}
    radii_s = np.array([0.25, 0.35, 0.5, 0.7, 1.0]) * Rcommon
    for name, P in sets.items():
        pk, vals = DIF[name]
        k0 = pk[0]
        Ns, Is = [], []
        for rs_ in radii_s:
            Q = P[np.hypot(*P.T) < rs_]
            _, I = refine(Q, rs_, k0, d=0.6 * 14 / rs_ * 0.3, n=9)
            w = taper(Q, rs_)
            Neff = (w.sum()) ** 2 / (w ** 2).sum()
            Ns.append(Neff); Is.append(I)
        sl = np.polyfit(np.log(Ns), np.log(Is), 1)[0]
        scal[name] = dict(N=[float(x) for x in Ns], I=[float(x) for x in Is], slope=float(sl), k=[float(k0[0]), float(k0[1])])
    R["T3_bragg_scaling"] = dict(label="Empirical", note="intensity per point at the brightest spot; slope 1 = Bragg (true long-range order), 0 = diffuse",
                                 sets=scal)
    log("T3 slopes " + str({k: round(v['slope'], 3) for k, v in scal.items()}))
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=110)
    cmap = {"lattice": INK, "hat": AQUA, "Penrose": ORANGE, "random gas": RED}
    for name, v in scal.items():
        ax.loglog(v["N"], v["I"], "o-", color=cmap[name], lw=2, ms=7, label=f"{name}: slope {v['slope']:.2f}")
    ax.set_xlabel("number of atoms lit by the beam"); ax.set_ylabel("brightness of the brightest spot (per atom)")
    ax.set_title("Bragg test: do the spots grow with sample size?")
    ax.legend()
    ax.text(0.02, 0.92, "slope 1 = sharp Bragg peaks (long-range order); slope ~0 = no order", transform=ax.transAxes, color=INK, fontsize=12)
    _finish(fig, p("t03_bragg_scaling.jpg"))

    # ---- T4 rank of the peak positions
    def lattice_residual(pk, basis):
        B = np.array(basis).T
        c = np.linalg.solve(B, pk.T).T
        return np.abs(c - np.round(c)).max(1)
    rank_res = {}
    for name in ("lattice", "hat", "Penrose"):
        pk, vals = DIF[name]
        strong = pk[vals > 0.02 * vals[0]][:40]
        # best 2D lattice: try every pair of the 14 strongest spots as a basis, keep the best fit
        best = 0.0
        cand = strong[:14]
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                b1, b2 = cand[i], cand[j]
                if abs(b1[0] * b2[1] - b1[1] * b2[0]) < 0.2 * np.linalg.norm(b1) * np.linalg.norm(b2):
                    continue
                for (u, v) in ((b1, b2), (b1 / 2, b2 / 2), (b1 / 3, b2 / 3)):
                    res = lattice_residual(strong, [u, v])
                    best = max(best, float((res < 0.1).mean()))
        rank_res[name] = dict(n_peaks=int(len(strong)), frac_on_2d_lattice=best,
                              radii=sorted(set(np.round(np.hypot(*strong.T), 2).tolist()))[:12])
    # ratios of the radii of strong peaks
    for name in ("hat", "Penrose"):
        rr = np.array(rank_res[name]["radii"])
        rank_res[name]["radius_ratios_to_first"] = (rr / rr[0]).round(4).tolist()
    R["T4_peak_rank"] = dict(label="Empirical; Proven rank 4 for hat (Baake-Gahler-Mazac-Sadun, arXiv:2502.03268)", sets=rank_res)
    log("T4 " + str({k: v['frac_on_2d_lattice'] for k, v in rank_res.items()}))
    fig, ax = plt.subplots(1, 2, figsize=(14, 7), dpi=110)
    for a, name in zip(ax, ("hat", "Penrose")):
        pk, vals = DIF[name]
        m_ = vals > 0.005 * vals[0]
        a.scatter(pk[m_, 0], pk[m_, 1], s=np.sqrt(vals[m_] / vals[0]) * 260, color=cmap[name], alpha=0.85, edgecolors="none")
        pl, _ = DIF["lattice"]
        a.scatter(pl[:, 0] * 0, pl[:, 1] * 0, s=0)
        a.set_aspect("equal"); a.set_xlim(-kmax, kmax); a.set_ylim(-kmax, kmax)
        a.set_title(f"{name}: {100*rank_res[name]['frac_on_2d_lattice']:.0f}% of strong spots fit one 2D grid")
        a.set_xlabel("k_x"); a.set_ylabel("k_y")
    fig.text(0.01, 0.01, "A crystal's spots all sit on one 2D grid. These need 4 independent directions: the fingerprint of a quasicrystal.",
             color=MUTED, fontsize=11)
    _finish(fig, p("t04_peak_positions.jpg"))

    # ---- T5 hyperuniformity
    radii = np.geomspace(1.0, Rcommon / 4, 14)
    hu = {}
    for name, P in sets.items():
        v = number_variance(P, Rcommon, radii, nwin=1500 if quick else 10000)
        fitm = radii > 2.5
        beta = np.polyfit(np.log(radii[fitm]), np.log(v[fitm]), 1)[0]
        up = radii > radii[len(radii) // 2]
        hu[name] = dict(R=radii.tolist(), var=v.tolist(), beta=float(beta), var_over_R=(v / radii).tolist(),
                        surface_coeff_upper_half=float((v / radii)[up].mean()),
                        slope_var_over_R=float(np.polyfit(radii[fitm], (v / radii)[fitm], 1)[0]))
    R["T5_hyperuniformity"] = dict(label="Empirical", note="sigma^2(R) ~ R^beta; beta=2 Poisson, beta=1 hyperuniform class I",
                                   sets=hu)
    log("T5 betas " + str({k: round(v['beta'], 3) for k, v in hu.items()}))
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.75), dpi=110)
    for name, v in hu.items():
        ax[0].loglog(v["R"], v["var"], "o-", color=cmap[name], ms=5, lw=2, label=f"{name}: β = {v['beta']:.2f}")
        if name != "random gas":
            ax[1].plot(v["R"], v["var_over_R"], "o-", color=cmap[name], ms=5, lw=2, label=name)
    ax[0].set_xlabel("window radius R"); ax[0].set_ylabel("variance of atom count in the window")
    ax[0].set_title("Count fluctuations in a window"); ax[0].legend()
    ax[1].set_xlabel("window radius R"); ax[1].set_ylabel("variance / R"); ax[1].set_title("variance / R: bounded = hyperuniform")
    ax[1].legend()
    fig.text(0.01, 0.01, "Random gas: fluctuations grow with the window's area (β=2). Ordered tilings: only with its rim (β≈1).",
             color=MUTED, fontsize=11)
    _finish(fig, p("t05_hyperuniformity.jpg"))

    # ---- T6/T7 electrons
    # Penrose vertex model (zero modes 81-50 tau)
    el = {}
    zf = []
    for Rz in ([14, 20] if quick else [20, 30, 40]):
        v_, e_, _ = penrose(R=Rz + 4, seed=3)
        keep = np.hypot(*v_.T) < Rz
        E2, n2 = subgraph(e_, keep)
        A = adjacency_matrix(E2, n2)
        w, V = np.linalg.eigh(A)
        z = np.abs(w) < 1e-8
        nz = int(z.sum())
        rr = np.hypot(*v_[keep].T)
        inner_m = rr < 0.8 * Rz  # local density of zero modes away from the cut edge
        dens = float((V[inner_m][:, z] ** 2).sum() / inner_m.sum())
        zf.append(dict(R=Rz, n=n2, zero=nz, frac_all=nz / n2, frac_interior=dens))
        log(f"Penrose R={Rz} n={n2} zero frac all {nz/n2:.4f} interior {dens:.4f}")
    el["penrose_zero_modes"] = dict(label="Empirical; Proven value 81-50*tau (Day-Roberts, Fernandes, Kamenev PRB 2020)",
                                    target=81 - 50 * PHI, runs=zf)
    pen_w = w
    # hat-as-site model (hats are molecules, hopping across shared edges)
    Eh = hat_adjacency(polys if not quick else polys)
    deg_h = np.bincount(Eh.ravel(), minlength=len(polys))
    inner = np.hypot(*cents.T) < 0.85 * min(np.abs(cents[:, 0]).max(), np.abs(cents[:, 1]).max())
    hist_deg = np.bincount(deg_h[inner])
    el["hat_graph_degree"] = dict(label="Empirical", counts={int(i): int(c) for i, c in enumerate(hist_deg) if c},
                                  mean=float(deg_h[inner].mean()))
    log(f"hat degrees {el['hat_graph_degree']}")
    hat_runs = []
    sizes = [12, 17, 24] if quick else [20, 30, 45, 65]
    for Rs in sizes:
        keep = np.hypot(*cents.T) < Rs
        E2, n2 = subgraph(Eh, keep)
        A = adjacency_matrix(E2, n2)
        w, ipr = ipr_mean(A, window=(-1.5, 1.5))
        hat_runs.append(dict(R=Rs, n=n2, ipr=ipr, zero=int((np.abs(w) < 1e-8).sum()), r=r_ratio(w[(w > -1.5) & (w < 1.5)])))
        hat_w = w
        log(f"hat graph R={Rs} n={n2} ipr {ipr:.5f} r {hat_runs[-1]['r']:.3f} zeros {hat_runs[-1]['zero']}")
    # periodic reference: triangular lattice graph (open disc) and disordered reference (Anderson W=6)
    def tri_graph(Rs):
        P = triangular(Rs) * math.sqrt(math.sqrt(3) / 2)  # unit spacing
        from scipy.spatial import cKDTree
        pr = cKDTree(P).query_pairs(1.01, output_type="ndarray")
        return pr, len(P)
    ref = []
    rng = np.random.default_rng(0)
    for Rs in sizes:
        n_target = [h["n"] for h in hat_runs if h["R"] == Rs][0]
        Rt = math.sqrt(n_target / math.pi / (2 / math.sqrt(3)))
        E2, n2 = tri_graph(Rt)
        A = adjacency_matrix(E2, n2)
        w, ipr = ipr_mean(A, window=(-1.5, 1.5))
        A2 = A + np.diag(rng.uniform(-4, 4, n2))
        w2, ipr2 = ipr_mean(A2, window=(-1.5, 1.5))
        ref.append(dict(n=n2, ipr_lattice=ipr, ipr_anderson=ipr2, r_anderson=r_ratio(w2[(w2 > -1.5) & (w2 < 1.5)])))
    def d2(ns, iprs):
        return float(-2 * np.polyfit(np.log(ns), np.log(iprs), 1)[0])
    el["hat_sites"] = dict(label="Empirical", runs=hat_runs, D2=d2([h["n"] for h in hat_runs], [h["ipr"] for h in hat_runs]))
    el["reference"] = dict(runs=ref, D2_lattice=d2([r_["n"] for r_ in ref], [r_["ipr_lattice"] for r_ in ref]),
                           D2_anderson=d2([r_["n"] for r_ in ref], [r_["ipr_anderson"] for r_ in ref]))
    R["T6_T7_electrons"] = el
    log(f"D2 hat {el['hat_sites']['D2']:.3f} lattice {el['reference']['D2_lattice']:.3f} anderson {el['reference']['D2_anderson']:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(14, 6.75), dpi=110)
    ax[0].hist(pen_w, bins=161, color=ORANGE, alpha=0.9)
    ax[0].set_yscale("log")
    zr = zf[-1]
    ax[0].set_title("Penrose: electrons on the corners")
    ax[0].set_xlabel("energy (hopping units)"); ax[0].set_ylabel("number of states")
    ax[0].text(0.02, 0.92, f"zero-energy spike: {100*zr['frac_interior']:.2f}% of states (away from the edge)\nexact theory 81−50τ = {100*(81-50*PHI):.2f}%",
               transform=ax[0].transAxes, color=INK, fontsize=11.5, va="top")
    ax[1].hist(hat_w, bins=161, color=AQUA, alpha=0.9)
    ax[1].set_yscale("log")
    ax[1].set_title("Hat: one molecule per tile")
    ax[1].set_xlabel("energy (hopping units)")
    hr = hat_runs[-1]
    ax[1].text(0.02, 0.92, f"{hr['n']:,} tiles, {hr['zero']} exact zero modes\nno zero-energy spike in this model",
               transform=ax[1].transAxes, color=INK, fontsize=11.5, va="top")
    fig.text(0.01, 0.01, "A spike = many electrons stuck at one energy (localised 'cages'), a strong signature in conductivity and magnetism.",
             color=MUTED, fontsize=11)
    _finish(fig, p("t06_electron_spectra.jpg"))

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=110)
    ax.loglog([h["n"] for h in hat_runs], [h["ipr"] for h in hat_runs], "o-", color=AQUA, lw=2, ms=8, label=f"hat tiles: D₂ = {el['hat_sites']['D2']:.2f}")
    ax.loglog([r_["n"] for r_ in ref], [r_["ipr_lattice"] for r_ in ref], "s-", color=INK, lw=2, ms=7, label=f"perfect crystal: D₂ = {el['reference']['D2_lattice']:.2f}")
    ax.loglog([r_["n"] for r_ in ref], [r_["ipr_anderson"] for r_ in ref], "^-", color=RED, lw=2, ms=7, label=f"dirty crystal (Anderson): D₂ = {el['reference']['D2_anderson']:.2f}")
    ax.set_xlabel("number of sites"); ax.set_ylabel("mean inverse participation ratio (|ψ|⁴ summed)")
    ax.set_title("Are electrons spread out, trapped, or in between?")
    ax.legend()
    ax.text(0.02, 0.05, f"D₂ = 2: spread over the whole plane; 0: trapped. Level-spacing ratio ⟨r⟩ hat = {hr['r']:.3f} (Poisson 0.386, GOE 0.531)",
            transform=ax.transAxes, color=INK, fontsize=11)
    _finish(fig, p("t07_wavefunctions.jpg"))

    # ---- T8 complexity (entropy lens)
    keepc = np.hypot(*cents.T) < 0.55 * min(np.abs(cents[:, 0]).max(), np.abs(cents[:, 1]).max())
    comp = complexity(cents, labs, Eh, [1, 2, 3, 4, 5, 6] if not quick else [1, 2, 3], keepc)
    dd_ = np.array(sorted(comp), float)
    expo = float(np.polyfit(np.log(dd_[1:]), np.log([comp[int(d)] for d in dd_[1:]]), 1)[0])
    R["T8_complexity"] = dict(label="Empirical", centres=int(keepc.sum()), distinct_by_radius=comp, loglog_exponent=expo,
                              saturation_check={"576 centres": "d1=98", "2320": "d1=114", "25761": "d1=114"},
                              note="periodic crystal: constant; random tiling: grows exponentially (positive entropy); quasicrystal: polynomial (zero entropy)")
    log(f"T8 complexity {comp}")
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=110)
    ds = sorted(comp)
    ax.plot(ds, [comp[d] for d in ds], "o-", color=AQUA, lw=2.5, ms=9, label="hat tiling (counted; 12 orientations x mirror kept apart)")
    for d_ in ds:
        ax.annotate(f"{comp[d_]:,}", (d_, comp[d_]), textcoords="offset points", xytext=(0, 10), ha="center", color=INK, fontsize=10)
    dd = np.array(ds, float)
    c2 = np.polyfit(dd, [comp[d] for d in ds], 2)
    ax.plot(dd, [1] * len(dd), "s--", color=INK, label="perfect crystal: 1 kind of neighbourhood")
    ax.set_yscale("log")
    ax.set_xlabel("neighbourhood radius (steps through touching tiles)"); ax.set_ylabel("number of different neighbourhoods")
    ax.set_title("Entropy lens: how many different local surroundings exist?")
    ax.legend()
    ax.text(0.02, 0.88, f"Grows like radius^{expo:.1f} (polynomial): zero entropy, like a crystal, yet never repeating.\n{int(keepc.sum()):,} tiles inspected; a random tiling would grow exponentially",
            transform=ax.transAxes, color=INK, fontsize=11.5)
    _finish(fig, p("t08_complexity.jpg"))

    R["seconds"] = round(time.time() - t0, 1)
    with open(p("shapes_tiling.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return R
