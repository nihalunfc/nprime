"""Shapes study, part T5b: hyperuniformity of the hat tiling on large patches.

``run(out)`` writes t09-t10 and ``shapes_hu.json``. Number variance sigma^2(R) of
points in random discs, exponent beta from a log-log fit with bootstrap error
bars, for hat patches of 54k, 372k and 2.55M tiles (two decorations), a Penrose
vertex set of similar size, a triangular lattice and a Poisson gas.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from scipy.spatial import cKDTree

from .explained import BG, INK, MUTED, BLUE, ORANGE, AQUA, RED, _plt, _finish
from . import hatgen
from .shapes_tiling import penrose, triangular, poisson


def hat_points(level, deco="centroid"):
    hs = hatgen.hats(level)
    P = np.stack([h[0] for h in hs])  # (n, 13, 2)
    if deco == "centroid":
        x, y = P[..., 0], P[..., 1]
        xr, yr = np.roll(x, -1, 1), np.roll(y, -1, 1)
        cr = x * yr - xr * y
        A = cr.sum(1) / 2
        pts = np.stack([((x + xr) * cr).sum(1) / (6 * A), ((y + yr) * cr).sum(1) / (6 * A)], 1)
    else:  # a marked vertex of each tile (the tip of the hat)
        pts = P[:, 6, :].copy()
    return pts


def inscribed_disc(pts, cell=6.0):
    """largest disc about the patch centre containing no empty grid cell (cells ~3 tiles wide)"""
    c = np.median(pts, 0)
    lo, hi = pts.min(0), pts.max(0)
    nx, ny = (np.ceil((hi - lo) / cell).astype(int) + 1)
    ix = ((pts - lo) / cell).astype(int)
    H = np.zeros((nx, ny), int)
    np.add.at(H, (ix[:, 0], ix[:, 1]), 1)
    gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * cell, lo[1] + (np.arange(ny) + 0.5) * cell, indexing="ij")
    empty = H == 0
    # outside the bounding box counts as empty too
    r_empty = np.hypot(gx[empty] - c[0], gy[empty] - c[1]).min() if empty.any() else np.inf
    r_box = min(c[0] - lo[0], hi[0] - c[0], c[1] - lo[1], hi[1] - c[1])
    return c, 0.95 * (min(r_empty, r_box) - cell)


def to_unit_density(pts, c, R):
    d = pts - c
    m = np.hypot(d[:, 0], d[:, 1]) < R
    d = d[m]
    s = math.sqrt(len(d) / (math.pi * R * R))
    return d * s, R * s


def variance_curve(P, Rbox, radii, nwin, rng, nboot=200, fitmin=5.0):
    T = cKDTree(P)
    counts = []
    for r in radii:
        rr = (Rbox - r) * np.sqrt(rng.random(nwin))
        t = 2 * math.pi * rng.random(nwin)
        C = np.stack([rr * np.cos(t), rr * np.sin(t)], 1)
        counts.append(T.query_ball_point(C, r, return_length=True).astype(float))
    counts = np.array(counts)  # (nr, nwin)
    var = counts.var(1)
    fm = radii >= fitmin
    lr = np.log(radii[fm])
    beta = float(np.polyfit(lr, np.log(var[fm]), 1)[0])
    bs = []
    for _ in range(nboot):
        idx = rng.integers(0, nwin, nwin)
        v = counts[:, idx].var(1)
        bs.append(np.polyfit(lr, np.log(v[fm]), 1)[0])
    bs = np.array(bs)
    lam = var / radii
    return dict(R=radii.tolist(), var=var.tolist(), var_over_R=lam.tolist(), beta=beta,
                beta_lo=float(np.percentile(bs, 2.5)), beta_hi=float(np.percentile(bs, 97.5)),
                beta_se=float(bs.std()), mean_var_over_R_fit=float(lam[fm].mean()),
                ratio_varR_last_to_first_fit=float(lam[fm][-3:].mean() / lam[fm][:3].mean()))


def run(out, quick=False, log=print):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(7)
    levels = [5, 6] if quick else [5, 6, 7]
    nwin = 4000 if quick else 20000
    sets = {}
    for L in levels:
        for deco in ("centroid", "tip"):
            if deco == "tip" and L != levels[-1]:
                continue
            pts = hat_points(L, deco)
            c, R = inscribed_disc(pts)
            P, Ru = to_unit_density(pts, c, R)
            sets[f"hat L{L} {deco}"] = (P, Ru)
            log(f"hat L{L} {deco}: {len(P)} points in disc R={Ru:.1f}")
    Rbig = sets[f"hat L{levels[-1]} centroid"][1]
    v, _, _ = penrose(R=Rbig / 1.105 + 3, seed=5)  # vertex density ~1.23 per unit edge area
    c = np.zeros(2)
    P, Ru = to_unit_density(v, c, np.hypot(*v.T).max() * 0.97)
    sets["Penrose"] = (P, Ru)
    Rmin = min(Ru, Rbig)
    sets["lattice"] = (triangular(Rmin), Rmin)
    sets["random gas"] = (poisson(Rmin, seed=3), Rmin)
    log(f"Penrose {len(P)} points R={Ru:.1f}")
    res = {}
    for name, (P, Ru) in sets.items():
        radii = np.geomspace(2.0, Ru / 5, 18)
        res[name] = variance_curve(P, Ru, radii, nwin, rng, nboot=100 if quick else 200)
        res[name]["n_points"] = int(len(P))
        res[name]["disc_radius"] = float(Ru)
        log(f"{name}: beta {res[name]['beta']:.3f} [{res[name]['beta_lo']:.3f}, {res[name]['beta_hi']:.3f}]  "
            f"var/R mean {res[name]['mean_var_over_R_fit']:.3f} drift {res[name]['ratio_varR_last_to_first_fit']:.2f}")
    R = dict(label="Empirical", method="number variance in random discs (unit density), log-log fit for R>=5, 95% bootstrap over windows",
             windows_per_radius=nwin, sets=res, seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "shapes_hu.json"), "w") as fh:
        json.dump(R, fh, indent=1)

    plt = _plt()
    col = {"random gas": RED, "lattice": INK, "Penrose": ORANGE}
    hc = [BLUE, AQUA, "#7fd4ff", "#b0f0d0"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.75), dpi=110)
    i = 0
    for name, r in res.items():
        cc = col.get(name)
        if cc is None:
            cc = hc[i % len(hc)]; i += 1
        lab = f"{name} ({r['n_points']:,}): β = {r['beta']:.2f} ± {(r['beta_hi']-r['beta_lo'])/2:.2f}"
        ax[0].loglog(r["R"], r["var"], "o-", ms=3.5, lw=1.6, color=cc, label=lab)
        if name != "random gas":
            ax[1].semilogx(r["R"], r["var_over_R"], "o-", ms=3.5, lw=1.6, color=cc, label=name)
    ax[0].set_xlabel("window radius R (unit density)"); ax[0].set_ylabel("variance of the count")
    ax[0].set_title("Bigger patches: still only the rim"); ax[0].legend(fontsize=9)
    ax[1].set_xlabel("window radius R"); ax[1].set_ylabel("variance / R"); ax[1].set_title("variance / R: flat = hyperuniform")
    ax[1].legend(fontsize=9)
    fig.text(0.01, 0.01, "Random gas: β = 2. Crystal and quasicrystals: β = 1. The hat stays at β ≈ 1 up to 1.09 million tiles per disc, with either marking point.",
             color=MUTED, fontsize=11)
    _finish(fig, os.path.join(out, "t09_hyperuniformity_large.jpg"))

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=110)
    names = list(res)
    y = np.arange(len(names))
    b = [res[n]["beta"] for n in names]
    lo = [res[n]["beta"] - res[n]["beta_lo"] for n in names]
    hi = [res[n]["beta_hi"] - res[n]["beta"] for n in names]
    ax.errorbar(b, y, xerr=[lo, hi], fmt="o", color=AQUA, ms=8, capsize=5, lw=2)
    ax.axvline(1, color=INK, ls="--", lw=1); ax.axvline(2, color=RED, ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlabel("fitted exponent β (σ² ∝ R^β), 95% interval")
    ax.set_title("Hyperuniformity exponent with error bars")
    ax.text(1.02, -0.6, "β = 1: hyperuniform", color=INK, fontsize=11)
    ax.text(1.78, -0.6, "β = 2: random", color=RED, fontsize=11)
    _finish(fig, os.path.join(out, "t10_beta_errorbars.jpg"))
    return R
