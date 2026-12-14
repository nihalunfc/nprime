"""Study CP: is the sharp counting ceiling N_T <= F0 + sqrt(Sigma/4pi) true? (Conjecture C2')

Headline computations (a few minutes on 4 cores):
  gauss      Gaussian (drift-diffusion) class N(Pe), Pe = J^2 T / D <= Sigma (TUR): margin and share.
  counter    The equilibrium counterexample (4 states, detailed balance, Sigma = 0):
             rigorous lower/upper bounds from nprime.cp_cert, an independent dense matrix-exponential
             route, a T scan, the (x0, x_t) decomposition, the variance/kurtosis profile and the
             same-variance Gaussian.
  mixture    Frozen-environment lemma check: a Brownian counter run at a random speed S (fixed over
             [0, T]) never beats F0 (data processing), whatever the law of S.
Sweep (nprime.cp_sweep), climbs (nprime.cp_climb) and the ball-arithmetic relaxation check
(nprime.cp_relax_arb) are separate long runs; their outputs are summarised here if present.

Run: python -m nprime.cp_run --out docs/results [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from scipy.linalg import expm
from scipy.special import xlogy

from nprime.cp_cert import F0, certified, stationary

HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.path.join(HERE, "..", "docs", "results", "CP_counterexample_net.json")


# ------------------------------------------------------------------ Gaussian class
def gauss_N(Pe, nq=3000, dens=60):
    """exp I(t; v t + sqrt(t) Z), t ~ U(0,1); Pe = 2 v^2 (D = 1/2, T = 1)."""
    v = math.sqrt(Pe / 2)
    ug, wg = np.polynomial.legendre.leggauss(nq)
    ug = (ug + 1) / 2; wg = wg / 2
    t = ug ** 2
    lo, hi = min(0, v) - 14, max(0, v) + 14
    xs = np.linspace(lo, hi, int(dens * (hi - lo)))
    dx = xs[1] - xs[0]
    P = np.empty_like(xs)
    for k in range(0, len(xs), 2000):
        X = xs[k:k + 2000, None]
        P[k:k + 2000] = (2 * ug * wg * np.exp(-(X - v * t) ** 2 / (2 * t)) / np.sqrt(2 * np.pi * t)).sum(1)
    P = np.maximum(P, 1e-300)
    h = -(P * np.log(P)).sum() * dx
    return math.exp(h - (0.5 * math.log(2 * math.pi * math.e) - 0.5))


def exp_gauss(quick=False):
    Pes = [0.0] + list(np.logspace(-3, 4, 15 if quick else 36))
    rows = []
    for Pe in Pes:
        N = gauss_N(Pe, nq=1500 if quick else 3000)
        c = F0 + math.sqrt(Pe / (4 * math.pi))
        rows.append(dict(Pe=float(Pe), N=N, ceiling=c, margin=c - N,
                         share=(4 * math.pi * (N - F0) ** 2 / Pe if Pe > 0 and N > F0 else 0.0),
                         excess=N - math.sqrt(Pe / (4 * math.pi))))
    small = [r for r in rows if 0.02 < r["Pe"] < 1]
    return dict(rows=rows, N_at_0=rows[0]["N"], min_margin_Pe_gt_0=min(r["margin"] for r in rows[1:]),
                max_share=max(r["share"] for r in rows),
                slope_small_Pe=float(np.median([(r["N"] - F0) / r["Pe"] for r in small])) if small else None,
                excess_large_Pe=rows[-1]["excess"])


# ------------------------------------------------------------------ counterexample
def load_net():
    d = json.load(open(NET))
    return [tuple(e) for e in d["edges"]]


def dense_NT(E, T, M=800, K=90, readouts=("xK", "K", "x")):
    d = max(max(e[0], e[1]) for e in E) + 1
    n = d * (2 * K + 1)
    idx = lambda x, k: x * (2 * K + 1) + (k + K)
    G = np.zeros((n, n))
    for (i, j, w, c) in E:
        for k in range(-K, K + 1):
            if -K <= k + c <= K:
                G[idx(i, k), idx(j, k + c)] += w
            G[idx(i, k), idx(i, k)] -= w
    Wm = np.zeros((d, d))
    for i, j, w, c in E:
        Wm[i, j] += w
    pi = stationary(Wm)
    p = np.zeros(n)
    for x in range(d):
        p[idx(x, 0)] = pi[x]
    step, half = expm(G * T / M), expm(G * T / M / 2)
    p = p @ half
    rows = []
    for _ in range(M):
        rows.append(np.clip(p, 0, None)); p = p @ step
    R = np.array(rows).reshape(M, d, 2 * K + 1)
    out = {"mass_min": float(R.sum((1, 2)).min())}
    for ro in readouts:
        Q = R.reshape(M, -1) if ro == "xK" else (R.sum(1) if ro == "K" else R.sum(2))
        mix = Q.mean(0)
        out[ro] = math.exp(-xlogy(mix, mix).sum() + xlogy(Q, Q).sum(1).mean())
    return out


def exp_counter(quick=False):
    E = load_net()
    d = max(max(e[0], e[1]) for e in E) + 1
    Wm = np.zeros((d, d))
    for i, j, w, c in E:
        Wm[i, j] += w
    pi = stationary(Wm)
    R = {"network": {"rates_out_of_row": Wm.tolist(), "edges": E, "pi": pi.tolist(),
                     "detailed_balance_max_violation": float(max(abs(pi[i] * Wm[i, j] - pi[j] * Wm[j, i])
                                                                 for i in range(d) for j in range(d)))}}
    Mc = 512 if quick else 2048
    for ro, T in [("xK", 1.0), ("K", 2.0)]:
        r = certified(None, None, T, Mc, edges=E, readout=ro)
        R[f"{ro}_T{T:g}"] = dict(M=Mc, N_lower=r["Ngrid"], N_upper=r["Nup"], Sigma=r["Sigma"], F0=F0,
                                 excess_lower=r["Ngrid"] - F0, violates=bool(r["Ngrid"] > F0))
    R["dense_T1"] = dense_NT(E, 1.0, M=200 if quick else 1600)
    R["dense_T2"] = dense_NT(E, 2.0, M=200 if quick else 1600)
    Ts = [0.25, 0.5, 1, 1.7, 2, 2.6, 4, 8] if not quick else [0.5, 1, 2, 4]
    scan = []
    for T in Ts:
        row = dict(T=T)
        for ro in ["xK", "K"]:
            row[ro] = certified(None, None, T, 256 if quick else 512, edges=E, readout=ro)["Ngrid"]
        if T not in (1, 2):
            scan.append(row); continue
        cond = condx = 0.0
        for x0 in range(d):
            st = np.zeros(d); st[x0] = 1
            cond += pi[x0] * certified(None, None, T, 256 if quick else 1024, edges=E, readout="xK", start=st)["Igrid"]
            condx += pi[x0] * certified(None, None, T, 256 if quick else 1024, edges=E, readout="x", start=st)["Igrid"]
        row.update(x0_x_K=math.exp(cond), pair=math.exp(condx), K_given_pair=math.exp(cond - condx))
        scan.append(row)
    R["T_scan_lower_bounds"] = scan
    # variance / kurtosis profile and the same-variance Gaussian
    K = 120; T = 2.0; M = 200 if quick else 400
    n = d * (2 * K + 1)
    idx = lambda x, k: x * (2 * K + 1) + (k + K)
    G = np.zeros((n, n))
    for (i, j, w, c) in E:
        for k in range(-K, K + 1):
            if -K <= k + c <= K:
                G[idx(i, k), idx(j, k + c)] += w
            G[idx(i, k), idx(i, k)] -= w
    p0 = np.zeros(n)
    for x in range(d):
        p0[idx(x, 0)] = pi[x]
    kv = np.arange(-K, K + 1)
    prof = []
    for t in [0.001, 0.01, 0.1, 0.3, 1, 2, 4, 8]:
        q = np.clip(p0 @ expm(G * t), 0, None).reshape(d, -1).sum(0)
        v = float((q * kv ** 2).sum())
        prof.append(dict(t=t, var_over_t=v / t, kurtosis=float((q * kv ** 4).sum() / v ** 2), P0=float(q[K])))
    R["profile"] = prof
    step, half = expm(G * T / M), expm(G * T / M / 2)
    p = p0 @ half; V = []; rows = []
    for _ in range(M):
        q = np.clip(p, 0, None).reshape(d, -1).sum(0); rows.append(q); V.append((q * kv ** 2).sum()); p = p @ step
    V = np.array(V); Q = np.array(rows); mix = Q.mean(0)
    lat = math.exp(-xlogy(mix, mix).sum() + xlogy(Q, Q).sum(1).mean())
    xs = np.linspace(-6 * math.sqrt(V.max()), 6 * math.sqrt(V.max()), 8001); dx = xs[1] - xs[0]
    Pg = np.exp(-xs[None, :] ** 2 / (2 * V[:, None])) / np.sqrt(2 * np.pi * V[:, None]); mg = Pg.mean(0)
    gs = math.exp(-(xlogy(mg, mg).sum() * dx) - (0.5 * np.log(2 * np.pi * np.e * V)).mean())
    R["same_variance_gaussian_T2"] = dict(lattice_K=lat, gaussian_same_variance=gs,
                                          var_over_t_nonincreasing=bool(np.all(np.diff(V / ((np.arange(M) + 0.5) * T / M)) <= 1e-9)))
    return R


# ------------------------------------------------------------------ frozen environment lemma
def exp_mixture(quick=False):
    """Brownian counter with random frozen speed S: X = sqrt(S t) Z. ln|X| = ln|sqrt t Z| + ln S / 2 is a
    garbling of |B_t| by independent noise, so I(t; X) <= I(t; B_t) = ln F0 for every law of S."""
    rng = np.random.default_rng(5)
    out = []
    ug, wg = np.polynomial.legendre.leggauss(800); ug = (ug + 1) / 2; wg = wg / 2; t = ug ** 2
    for trial in range(4 if quick else 12):
        k = rng.integers(2, 5)
        S = rng.lognormal(0, 2, size=k); w = rng.dirichlet(np.ones(k))
        xs = np.linspace(-14 * math.sqrt(S.max()), 14 * math.sqrt(S.max()), 20001); dx = xs[1] - xs[0]
        P = np.zeros_like(xs); Hc = 0.0
        for s, ww in zip(S, w):
            for k0 in range(0, len(xs), 4000):
                X = xs[k0:k0 + 4000, None]
                P[k0:k0 + 4000] += ww * (2 * ug * wg * np.exp(-X ** 2 / (2 * s * t)) / np.sqrt(2 * np.pi * s * t)).sum(1)
        # h(X|t) = E_t h(mixture of N(0, s t)) = h(mixture of N(0, s)) + (1/2) E ln t
        ys = np.linspace(-14 * math.sqrt(S.max()), 14 * math.sqrt(S.max()), 20001); dy = ys[1] - ys[0]
        q = sum(ww * np.exp(-ys ** 2 / (2 * s)) / np.sqrt(2 * np.pi * s) for s, ww in zip(S, w))
        Hc = -(xlogy(q, q).sum() * dy) - 0.5
        P = np.maximum(P, 1e-300)
        I = -(P * np.log(P)).sum() * dx - Hc
        out.append(dict(speeds=S.tolist(), weights=w.tolist(), N=math.exp(I)))
    return dict(cases=out, max_N=max(o["N"] for o in out), F0=F0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    R = {"F0": F0, "statement": "C2': N_T <= F0 + sqrt(Sigma/4pi), every T, steady start, t ~ U[0,T]"}
    R["gauss"] = exp_gauss(a.quick); print("gauss", {k: v for k, v in R["gauss"].items() if k != "rows"}, flush=True)
    R["mixture"] = exp_mixture(a.quick); print("mixture max", R["mixture"]["max_N"], flush=True)
    R["counter"] = exp_counter(a.quick)
    print(json.dumps({k: v for k, v in R["counter"].items() if k in ("xK_T1", "K_T2", "dense_T1", "dense_T2", "same_variance_gaussian_T2")}, indent=1))
    name = "CP_ceiling_quick.json" if a.quick else "CP_ceiling.json"
    json.dump(R, open(os.path.join(a.out, name), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
