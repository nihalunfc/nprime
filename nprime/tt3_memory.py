"""Study TT, test TT3: hidden and long memory.

H3a/H3b  hidden readouts Y = f(X) of random finite Markov chains: the full-state relaxation price
         ln N_T(Y) <= D(p0 || pi) and the visible-only form ln N_T(Y) <= D(q0 || f pi).
H3c      a visible counter driven through k hidden states per step: ceiling with the true Sigma and
         with the visible Markov estimate Sigma_vis = (n+ - n-) ln(n+/n-).
H3d      heavy-tailed renewal counter (Pareto tail alpha, steps +-1, forward probability 0.8):
         growth exponent of N_T in T. One random time per path, t ~ U(0, T), and the Kraskov
         (KSG, k = 4) estimator of I(t; K_t) on (t, K + U), U ~ U(0, 1) (exact for integer K).

Run: python -m nprime.tt3_memory --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from numba import njit
from scipy.linalg import expm
from scipy.spatial import cKDTree
from scipy.special import digamma

from .tt_common import ceiling, counter_NT, kl, mi_rows, stationary


# ------------------------------------------------------------------ H3a, H3b
def hidden_case(rng):
    d = int(rng.integers(3, 7))
    W = np.exp(rng.normal(0, 1.2, (d, d)))
    if rng.random() < 0.5:  # sparse
        W *= rng.random((d, d)) < 0.6
        for i in range(d):
            W[i, (i + 1) % d] = max(W[i, (i + 1) % d], 0.3)
    np.fill_diagonal(W, 0)
    m = int(rng.integers(2, min(4, d)))
    f = np.concatenate([np.arange(m), rng.integers(0, m, d - m)])
    rng.shuffle(f)
    p0 = rng.dirichlet(np.full(d, 0.3))
    pi = stationary(W)
    L = W.T.copy(); np.fill_diagonal(L, 0); L -= np.diag(W.sum(1))
    ev = np.sort(-np.linalg.eigvals(L).real); g = ev[ev > 1e-9][0]
    T = float(rng.choice([0.3, 1, 3, 10])) / g
    M = 200
    E = expm(L * T / M); p = expm(L * T / M / 2) @ p0
    rows = []
    for _ in range(M):
        rows.append(np.clip(p, 0, None)); p = E @ p
    rows = np.array(rows)
    F = np.zeros((d, m)); F[np.arange(d), f] = 1
    yrows = rows @ F
    lnY = mi_rows(yrows); lnX = mi_rows(rows)
    return dict(d=d, m=m, lnNT_Y=lnY, lnNT_X=lnX, D_full=kl(p0, pi), D_vis=kl(p0 @ F, pi @ F))


# ------------------------------------------------------------------ H3c
def hidden_ring_counter(k, a, b, T, M=200):
    """k-state ring (k >= 2), visible counter on the edge (k-1) -> 0 (+1) and 0 -> (k-1) (-1)."""
    d = k
    W = np.zeros((d, d)); C = np.zeros((d, d), int)
    for i in range(d):
        W[i, (i + 1) % d] = a; W[(i + 1) % d, i] = b
    C[d - 1, 0] = 1; C[0, d - 1] = -1
    NT, S = counter_NT(W, C, T, M=M)
    pi = stationary(W)
    nplus, nminus = pi[d - 1] * a * T, pi[0] * b * T
    Svis = (nplus - nminus) * math.log(nplus / nminus) if nplus > 0 and nminus > 0 else 0.0
    return dict(k=k, a=a, b=b, T=T, NT=NT, Sigma=S, Sigma_vis=Svis,
                margin_true=ceiling(S) - NT, margin_vis=ceiling(Svis) - NT)


# ------------------------------------------------------------------ H3d
@njit(cache=True)
def renewal_K(alpha, ts, pfwd, seed):
    np.random.seed(seed)
    out = np.empty(len(ts), np.int64)
    for n in range(len(ts)):
        t = 0.0
        K = 0
        T = ts[n]
        while True:
            u = np.random.random()
            t += u ** (-1.0 / alpha) - 1.0
            if t > T:
                break
            K += 1 if np.random.random() < pfwd else -1
        out[n] = K
    return out


def ksg_mi(x, y, k=4):
    """Kraskov-Stoegbauer-Grassberger estimator (algorithm 1), max-norm, nats."""
    n = len(x)
    # copula (rank) transform: MI is invariant, and both axes get the same scale
    x = (np.argsort(np.argsort(x, kind="stable"), kind="stable") + 0.5) / n
    y = (np.argsort(np.argsort(y, kind="stable"), kind="stable") + 0.5) / n
    xy = np.column_stack([x, y])
    tree = cKDTree(xy)
    dist, _ = tree.query(xy, k=k + 1, p=np.inf)
    eps = dist[:, -1] - 1e-12
    tx = cKDTree(x[:, None]); ty = cKDTree(y[:, None])
    nx = tx.query_ball_point(x[:, None], eps, p=np.inf, return_length=True) - 1
    ny = ty.query_ball_point(y[:, None], eps, p=np.inf, return_length=True) - 1
    return float(digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


def renewal_NT(alpha, T, n, seed):
    rng = np.random.default_rng(seed)
    ts = rng.uniform(0, T, n)
    K = renewal_K(alpha, ts, 0.8, seed)
    y = K + rng.uniform(0, 1, n)
    return math.exp(ksg_mi(ts / T, y))


def predicted_exponent(a):
    return 0.0 if a < 1 else (1 - 1 / a if a < 2 else 0.5)


def run(out, quick=False, log=print, seed=41):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    R = {"test": "TT3 hidden and long memory"}
    hc = [hidden_case(rng) for _ in range(60 if quick else 600)]
    R["hidden"] = dict(n=len(hc),
                       viol_full=int(sum(h["lnNT_Y"] > h["D_full"] + 1e-9 for h in hc)),
                       viol_vis=int(sum(h["lnNT_Y"] > h["D_vis"] + 1e-9 for h in hc)),
                       worst_vis=max(hc, key=lambda h: h["lnNT_Y"] - h["D_vis"]),
                       max_excess_vis=max(h["lnNT_Y"] - h["D_vis"] for h in hc))
    R["H3a_pass"] = R["hidden"]["viol_full"] == 0
    R["H3b_pass"] = R["hidden"]["viol_vis"] >= 1
    log(f"H3a/b: {R['hidden']['viol_full']} full, {R['hidden']['viol_vis']} visible violations ({time.time()-t0:.0f}s)")
    rc = []
    for k in ([2, 3] if quick else [2, 3, 4, 6, 8]):
        for A in ([0.5, 2] if quick else [0.2, 0.5, 1, 2, 4, 8]):  # per-substep affinity ln(a/b)
            a, b = math.exp(A / 2), math.exp(-A / 2)
            for T in ([10] if quick else [3, 10, 40]):
                if (a + b) * T > 150:
                    T = 150 / (a + b)
                rc.append(hidden_ring_counter(k, a, b, T))
    R["hidden_counter"] = rc
    R["H3c_true_violations"] = int(sum(r["margin_true"] < -1e-6 for r in rc))
    R["H3c_vis_violations"] = int(sum(r["margin_vis"] < -1e-6 for r in rc))
    R["H3c_pass"] = R["H3c_true_violations"] == 0 and R["H3c_vis_violations"] >= 1
    log(f"H3c: true {R['H3c_true_violations']}, visible {R['H3c_vis_violations']} of {len(rc)} ({time.time()-t0:.0f}s)")
    ren = []
    Ts = [1e2, 1e3, 1e4] if quick else [1e2, 1e3, 1e4, 1e5]
    n = 20000 if quick else 200000
    alphas = [0.5, 0.8, 1.3, 1.6, 3.0]
    for al in alphas:
        vals = []
        for T in Ts:
            vals.append(renewal_NT(al, T, n, seed=int(1000 * al + math.log10(T))))
            log(f"  alpha {al} T {T:.0e} N_T {vals[-1]:.3f} ({time.time()-t0:.0f}s)")
        lnT = np.log(Ts); lnN = np.log(vals)
        # exponent of N_T: slope of ln N_T vs ln T over the upper three lengths
        slope = float(np.polyfit(lnT[-3:], lnN[-3:], 1)[0])
        ren.append(dict(alpha=al, T=Ts, NT=vals, exponent=slope, predicted=predicted_exponent(al),
                        ok=abs(slope - predicted_exponent(al)) <= 0.07))
    R["renewal"] = ren
    R["H3d_pass"] = all(r["ok"] for r in ren)
    R["seconds"] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "TT3_memory.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    log(json.dumps({k: R[k] for k in R if k.startswith("H3")}))
    for r in ren:
        log(f"alpha {r['alpha']}: exponent {r['exponent']:.3f} vs {r['predicted']:.3f}")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_out")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.quick)
