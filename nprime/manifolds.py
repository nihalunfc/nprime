"""Phase 1b: do the primes live on a low-dimensional or folded manifold?

Tests the idea that prime patterns may be "3D or several folded 3D manifolds".
Each test compares the primes with surrogates that keep what is already known
(the gap distribution, the parity / mod-6 rules) and destroy everything else,
so any extra structure must show as a difference from the surrogates.

M1  Correlation dimension (Grassberger-Procaccia) of Takens delay embeddings of
    normalised gaps d_n = g_n / ln p_n, embedding dimension m = 1..8.
    A deterministic system on a k-dimensional manifold saturates at D2 ~ k;
    an i.i.d. sequence keeps D2 ~ m.
M2  Nonlinear prediction (simplex projection, Sugihara-May): predict d_{n+1}
    from its nearest neighbours in delay space. Skill rho on a manifold is
    near 1; for noise near 0.
M3  Persistent homology (Vietoris-Rips, ripser) of 3D delay clouds: total H1
    persistence (loops) against shuffled surrogates.
M4  TwoNN intrinsic dimension (Facco et al. 2017) of delay clouds, m = 2..10.
M5  The folded manifold that does exist: primes on the residue torus
    Z/a x Z/b x Z/c (CRT). Occupancy, Dirichlet uniformity on the unit cells,
    and the Lemke Oliver-Soundararajan bias of consecutive residues.
M6  Sanity checks for the 3D viewers: Jacobi's four-square count r4(p) = 8(p+1)
    (quaternion shells), Gaussian prime counts.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

from .sieve import primes_between, simple_sieve

LO = 10**9
WIDTH = 2 * 10**7


def gap_series(lo=LO, width=WIDTH):
    p = primes_between(lo, lo + width).astype(np.int64)
    g = np.diff(p)
    d = g / np.log(p[:-1])
    return p, g, d


def embed(x, m, tau=1):
    n = len(x) - (m - 1) * tau
    return np.stack([x[i * tau: i * tau + n] for i in range(m)], axis=1)


def _surrogates(g, logp, rng):
    """Shuffled gaps: same gap histogram, order destroyed."""
    s = rng.permutation(g)
    return s / logp


def _mod6_surrogate(g, logp, rng):
    """Markov-1 surrogate: keeps the joint law of (g_n mod 6) transitions and the
    gap histogram within each class, destroys everything else."""
    cls = g % 6
    out = np.empty_like(g)
    out[0] = g[0]
    pools = {c: rng.permutation(g[cls == c]) for c in (0, 2, 4)}
    idx = {c: 0 for c in (0, 2, 4)}
    # transition matrix of residue classes
    T = np.zeros((6, 6))
    np.add.at(T, (cls[:-1], cls[1:]), 1)
    T = T / np.maximum(T.sum(1, keepdims=True), 1)
    c = cls[0]
    for i in range(1, len(g)):
        c = rng.choice(6, p=T[c]) if T[c].sum() > 0 else c
        pool = pools.get(c)
        if pool is None or len(pool) == 0:
            c = 0
            pool = pools[0]
        out[i] = pool[idx[c] % len(pool)]
        idx[c] += 1
    return out / logp


def corr_dim(X, rs, n_ref=1500, rng=None):
    rng = rng or np.random.default_rng(0)
    tree = cKDTree(X)
    ref = X[rng.choice(len(X), min(n_ref, len(X)), replace=False)]
    C = np.array([np.mean(tree.query_ball_point(ref, r, p=np.inf, return_length=True) - 1) / len(X)
                  for r in rs])
    lr, lc = np.log(rs), np.log(np.maximum(C, 1e-300))
    slope = np.polyfit(lr, lc, 1)[0]
    return float(slope), C


def m1_corr_dim(d, d_shuf, d_mark, ms=range(1, 9), n=200_000):
    rs = np.geomspace(0.35, 1.6, 9)
    out = {"r_range": [rs[0], rs[-1]], "metric": "Chebyshev (max norm)", "points": n, "m": [], "D2_primes": [],
           "D2_shuffled": [], "D2_mod6_markov": []}
    for m in ms:
        out["m"].append(m)
        for key, x in (("D2_primes", d), ("D2_shuffled", d_shuf), ("D2_mod6_markov", d_mark)):
            X = embed(x[:n + m], m)[:n]
            # tiny jitter breaks ties from the even-integer lattice of gaps
            X = X + np.random.default_rng(m).uniform(-0.048, 0.048, X.shape)
            out[key].append(round(corr_dim(X, rs)[0], 3))
    return out


def simplex_skill(x, m, n_lib=150_000, n_pred=20_000, k=None):
    k = k or m + 1
    X = embed(x, m)
    y = x[m:]
    X = X[:len(y)]
    lib, ylib = X[:n_lib], y[:n_lib]
    tst, ytst = X[n_lib:n_lib + n_pred], y[n_lib:n_lib + n_pred]
    jit = np.random.default_rng(1).uniform(-1e-3, 1e-3, lib.shape)
    tree = cKDTree(lib + jit)
    dist, ind = tree.query(tst, k=k)
    w = np.exp(-dist / np.maximum(dist[:, :1], 1e-12))
    pred = (w * ylib[ind]).sum(1) / w.sum(1)
    return float(np.corrcoef(pred, ytst)[0, 1])


def m2_prediction(d, d_shuf, d_mark, ms=(1, 2, 3, 4, 6, 8)):
    return {"m": list(ms),
            "rho_primes": [round(simplex_skill(d, m), 4) for m in ms],
            "rho_shuffled": [round(simplex_skill(d_shuf, m), 4) for m in ms],
            "rho_mod6_markov": [round(simplex_skill(d_mark, m), 4) for m in ms]}


def _h1_total(X):
    from ripser import ripser
    dg = ripser(X, maxdim=1)["dgms"][1]
    return float(np.sum(dg[:, 1] - dg[:, 0])) if len(dg) else 0.0, int(len(dg))


def m3_homology(d, g, logp, rng, n=1200, reps=20):
    try:
        import ripser  # noqa: F401
    except ImportError:
        return {"skipped": "ripser not installed (pip install ripser)"}
    jit = lambda X: X + rng.uniform(-0.048, 0.048, X.shape)
    starts = rng.integers(0, len(d) - n - 3, reps)
    prim = [_h1_total(jit(embed(d[s:s + n + 2], 3)[:n]))[0] for s in starts]
    sur = [_h1_total(jit(embed(_surrogates(g[s:s + n + 2], logp[s:s + n + 2], rng), 3)[:n]))[0] for s in starts]
    t = stats.mannwhitneyu(prim, sur)
    return {"points_per_cloud": n, "clouds": reps, "H1_total_persistence_primes_mean": float(np.mean(prim)),
            "H1_total_persistence_shuffled_mean": float(np.mean(sur)), "mann_whitney_p": float(t.pvalue)}


def twonn(X):
    tree = cKDTree(X)
    dist, _ = tree.query(X, k=3)
    r1, r2 = dist[:, 1], dist[:, 2]
    ok = r1 > 0
    mu = np.sort(r2[ok] / r1[ok])
    F = np.arange(1, len(mu) + 1) / len(mu)   # empirical CDF over all points
    keep = int(0.9 * len(mu))                  # then discard the 10% largest ratios (Facco et al. 2017)
    mu, F = mu[:keep], F[:keep]
    x, y = np.log(mu), -np.log(1 - F + 1e-12)
    return float((x @ y) / (x @ x))


def m4_twonn(d, d_shuf, ms=(2, 3, 4, 6, 8, 10), n=40_000):
    j = lambda X: X + np.random.default_rng(3).uniform(-0.048, 0.048, X.shape)
    return {"m": list(ms),
            "ID_primes": [round(twonn(j(embed(d[:n + m], m)[:n])), 2) for m in ms],
            "ID_shuffled": [round(twonn(j(embed(d_shuf[:n + m], m)[:n])), 2) for m in ms]}


def m5_residue_torus(X=10**8, mods=(5, 6, 7)):
    p = simple_sieve(X).astype(np.int64)
    M = int(np.prod(mods))
    cnt = np.bincount(p % M, minlength=M)
    units = np.array([math.gcd(r, M) == 1 for r in range(M)])
    nonunit_primes = int(cnt[~units].sum())
    u = cnt[units]
    chi2 = stats.chisquare(u)
    # consecutive residues mod 10 (Lemke Oliver-Soundararajan 2016)
    q = p[p > 5] % 10
    T = np.zeros((10, 10), np.int64)
    np.add.at(T, (q[:-1], q[1:]), 1)
    T = T[np.ix_([1, 3, 7, 9], [1, 3, 7, 9])]
    rep = float(np.trace(T) / T.sum())
    return {"X": X, "torus": list(mods), "cells": M, "unit_cells": int(units.sum()),
            "primes_on_non_unit_cells": nonunit_primes, "non_unit_primes_list": [int(r) for r in p[(~units)[p % M]]],
            "unit_cell_min": int(u.min()), "unit_cell_max": int(u.max()), "unit_cell_rel_spread": float((u.max() - u.min()) / u.mean()),
            "dirichlet_chi2_p": float(chi2.pvalue),
            "consecutive_last_digit_matrix_1379": T.tolist(), "same_last_digit_fraction": rep}


def m6_sanity(P=2000):
    # r4(p) = 8(p+1) by brute force for small primes; Gaussian primes count in a box
    ps = simple_sieve(P)
    ok = True
    R = int(math.isqrt(P)) + 1
    v = np.arange(-R, R + 1)
    a, b, c, dd = np.meshgrid(v, v, v, v, indexing="ij", sparse=True)
    N = (a * a + b * b + c * c + dd * dd).ravel()
    r4 = np.bincount(N[N <= P], minlength=P + 1)
    bad = [int(q) for q in ps[ps <= P] if r4[q] != 8 * (q + 1)]
    ok = not bad
    return {"jacobi_r4_checked_primes_upto": P, "all_match_8(p+1)": ok, "mismatches": bad}


def run_all(log=print, quick=False):
    t0 = time.time()
    rng = np.random.default_rng(2026)
    width = WIDTH // 10 if quick else WIDTH
    p, g, d = gap_series(LO, width)
    logp = np.log(p[:-1])
    d_shuf = _surrogates(g, logp, rng)
    d_mark = _mod6_surrogate(g, logp, rng)
    log(f"manifolds: {len(p):,} primes in [{LO:.0e}, {LO + width:.0e}]")
    n = 20_000 if quick else 60_000
    res = {"window": [LO, LO + width], "primes": int(len(p))}
    res["M1_correlation_dimension"] = m1_corr_dim(d, d_shuf, d_mark, n=n, ms=range(1, 5) if quick else range(1, 9))
    log("  M1 done")
    res["M2_prediction"] = m2_prediction(d, d_shuf, d_mark) if not quick else {}
    log("  M2 done")
    res["M3_persistent_homology"] = m3_homology(d, g, logp, rng, reps=5 if quick else 20)
    log("  M3 done")
    res["M4_twonn"] = m4_twonn(d, d_shuf)
    log("  M4 done")
    res["M5_residue_torus"] = m5_residue_torus(10**7 if quick else 10**8)
    log("  M5 done")
    res["M6_sanity"] = m6_sanity()
    res["seconds"] = round(time.time() - t0, 1)
    return res


def figure(res, path):
    from .atlas import _plt, _save, S1, S2, S3, INK2
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    M1 = res["M1_correlation_dimension"]
    ax[0].plot(M1["m"], M1["m"], color=INK2, lw=1, ls=":", label="D2 = m (pure noise)")
    ax[0].plot(M1["m"], M1["D2_primes"], "o-", color=S1, label="prime gaps")
    ax[0].plot(M1["m"], M1["D2_shuffled"], "s--", color=S2, label="shuffled gaps")
    ax[0].plot(M1["m"], M1["D2_mod6_markov"], "^--", color=S3, label="mod-6 Markov surrogate")
    ax[0].set(xlabel="embedding dimension m", ylabel="correlation dimension D2", title="M1  No saturation")
    ax[0].legend(fontsize=7)
    M2 = res.get("M2_prediction") or {}
    if M2:
        ax[1].plot(M2["m"], M2["rho_primes"], "o-", color=S1, label="prime gaps")
        ax[1].plot(M2["m"], M2["rho_shuffled"], "s--", color=S2, label="shuffled")
        ax[1].plot(M2["m"], M2["rho_mod6_markov"], "^--", color=S3, label="mod-6 Markov")
        ax[1].axhline(0, color=INK2, lw=0.8)
        ax[1].set(xlabel="embedding dimension m", ylabel="prediction skill ρ", title="M2  Next gap is barely predictable")
        ax[1].legend(fontsize=7)
    M4 = res["M4_twonn"]
    ax[2].plot(M4["m"], M4["m"], color=INK2, lw=1, ls=":")
    ax[2].plot(M4["m"], M4["ID_primes"], "o-", color=S1, label="prime gaps")
    ax[2].plot(M4["m"], M4["ID_shuffled"], "s--", color=S2, label="shuffled")
    ax[2].set(xlabel="embedding dimension m", ylabel="TwoNN intrinsic dimension", title="M4  Fills the space")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, path, caption="Normalised gaps d = g/ln p of primes in [1e9, 1e9+2e7]. A low-dimensional manifold "
                             "would make D2 and the intrinsic dimension level off and prediction skill approach 1.")
