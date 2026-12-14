"""Study NR: new routes to test the entropy-time theory (pre-registration docs/research/TIME_ROUTES_PREREG.md).

NR1  timing error certifies instants: for t uniform on M grid points of [0, T] and ANY estimator,
     N_T >= T / sqrt(2 pi e (MSE + Delta^2/12)). Checked exactly with the posterior-mean decoder
     (best MSE) and a naive decoder, on drift counters and random relaxations.
NR2  Mpemba test of the relaxation price: Arrhenius networks started hot or warm, relaxed in a
     cold bath; does the time count follow mean_t D(p_t||pi) or the starting distance?

Run: python -m nprime.time_routes --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from scipy.linalg import expm
from scipy.special import xlogy

from .qdot_clock import model_counter_NT


def ent_rows(P):
    return -xlogy(P, P).sum(1)


def mi_rows(P):
    pm = P.mean(0)
    return float(-xlogy(pm, pm).sum() - ent_rows(P).mean())


def kl(p, q):
    m = p > 1e-300
    return float((p[m] * np.log(p[m] / q[m])).sum())


def stationary(W):
    L = W.T - np.diag(W.sum(1))
    w, v = np.linalg.eig(L)
    pi = np.abs(np.real(v[:, np.argmin(np.abs(w))]))
    return pi / pi.sum()


# ======================================================================= NR1
def certified(P, xhat=None):
    """P: rows p(x | t_m), m = 0..M-1 equally likely. Returns exact ln N_T, the certified lower
    bound from the posterior-mean decoder, and from a supplied decoder xhat(x) -> index estimate."""
    M = len(P)
    lnNT = mi_rows(P)
    px = P.mean(0)
    m = np.arange(M)[:, None]
    post = P / (M * np.where(px > 0, px, 1))  # p(m | x), columns sum to 1 where px>0
    mu = (post * m).sum(0)
    var = (post * m ** 2).sum(0) - mu ** 2
    mse = float((px * var).sum())
    bound = lambda e: max(0.0, math.log(M) - 0.5 * math.log(2 * math.pi * math.e * (e + 1 / 12)))
    out = dict(lnNT=lnNT, NT=math.exp(lnNT), mse_opt=mse, lnNT_lb_opt=bound(mse))
    if xhat is not None:
        e2 = float(((xhat[None, :] - m) ** 2 * P).sum() / M)
        out.update(mse_naive=e2, lnNT_lb_naive=bound(e2))
    return out


def nr1(quick=False, log=print):
    rows = []
    # (a) 2-state ring counters
    Mgrid = 60 if quick else 120
    for T in ([20, 80] if quick else [20, 80, 160, 320]):
        for aff in ([1, 4] if quick else [1, 2, 4, 8]):
            a, b = math.exp(aff / 4), math.exp(-aff / 4)  # 2-state ring: affinity per cycle = aff
            # Deviation from the registration: a single-state counter (Skellam), the T -> large
            # limit of the 2-state ring with the same drift and diffusion (stated in TIME_ROUTES.md).
            rows_, Kv = _skellam_rows(a, b, T, Mgrid)
            J = a - b
            Delta = T / Mgrid
            xhat = Kv / (J * Delta) - 0.5
            r = certified(rows_, xhat)
            r.update(kind="counter", T=T, affinity=aff)
            rows.append(r)
    # (b) random relaxations
    rng = np.random.default_rng(20261214)
    for k in range(60 if quick else 400):
        d = int(rng.integers(3, 7))
        W = np.exp(rng.normal(0, 1, (d, d))); np.fill_diagonal(W, 0)
        W *= float(rng.choice([0.2, 1, 5]))
        L = W.T - np.diag(W.sum(1))
        p0 = rng.dirichlet(np.full(d, 0.3))
        T = float(rng.choice([1, 5, 20])); Mg = 200
        E = expm(L * (T / Mg)); p = expm(L * (T / (2 * Mg))) @ p0
        P = []
        for _ in range(Mg):
            P.append(p.copy()); p = E @ p
        r = certified(np.clip(np.array(P), 0, None))
        r.update(kind="relaxation", d=d, T=T, D0=kl(p0, stationary(W)))
        rows.append(r)
    # supplementary (post hoc, not registered): sharp starts and wide rate spreads, so that
    # relaxations reach N_T >= 2 (the registered sample rarely does)
    for k in range(40 if quick else 300):
        d = int(rng.integers(4, 9))
        W = np.exp(rng.normal(0, 2.5, (d, d))); np.fill_diagonal(W, 0)
        L = W.T - np.diag(W.sum(1))
        p0 = np.eye(d)[int(rng.integers(d))]
        ev = np.sort(np.real(np.linalg.eigvals(L)))
        T = float(np.clip(3 / max(-ev[-2], 1e-6), 0.1, 1e4)); Mg = 200
        ts = np.geomspace(T * 1e-4, T, Mg) if rng.random() < 0.5 else (np.arange(Mg) + 0.5) * T / Mg
        P = np.array([expm(L * t) @ p0 for t in ts])
        r = certified(np.clip(P, 0, None))
        r.update(kind="relaxation_sharp", d=d, T=T, D0=kl(p0, stationary(W)), log_grid=bool(ts[1] / ts[0] > 1.01 and ts[2] - ts[1] != ts[1] - ts[0]))
        rows.append(r)
    R = {"rows": rows}
    for kind in ("counter", "relaxation", "relaxation_sharp"):
        rs = [r for r in rows if r["kind"] == kind]
        R[kind] = dict(n=len(rs),
                       violations=sum(r["lnNT_lb_opt"] > r["lnNT"] + 1e-9 for r in rs)
                       + sum(r.get("lnNT_lb_naive", 0) > r["lnNT"] + 1e-9 for r in rs))
        sel = [r for r in rs if r["NT"] >= (3 if kind == "counter" else 2)]
        R[kind]["max_ratio_lb_over_exact"] = float(max(math.exp(r["lnNT_lb_opt"]) / r["NT"] for r in rs))
        R[kind]["n_selected"] = len(sel)
        if sel:
            R[kind]["median_recovery_opt"] = float(np.median([math.exp(r["lnNT_lb_opt"]) / r["NT"] for r in sel]))
            R[kind]["min_recovery_opt"] = float(np.min([math.exp(r["lnNT_lb_opt"]) / r["NT"] for r in sel]))
            if kind == "counter":
                R[kind]["median_recovery_naive"] = float(np.median([math.exp(r["lnNT_lb_naive"]) / r["NT"] for r in sel]))
        log(f"NR1 {kind}: {R[kind]}")
    return R


def _skellam_rows(a, b, T, M):
    """Single-state counter (+1 at rate a, -1 at rate b): exact p(K | t_m), t_m = (m+1/2) T/M."""
    from scipy.stats import skellam
    ts = (np.arange(M) + 0.5) * T / M
    kmax = int((a + b) * T + 12 * math.sqrt((a + b) * T) + 10)
    Kv = np.arange(-kmax, kmax + 1)
    P = np.array([skellam.pmf(Kv, a * t, b * t) for t in ts])
    return P, Kv


# ======================================================================= NR2
def arrhenius(rng, d):
    E = rng.normal(0, 1, d)
    W = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            if j == i + 1 or rng.random() < 0.6:
                B = max(E[i], E[j]) + rng.exponential(1.0)
                W[i, j] = B; W[j, i] = B
    return E, W


def rates(E, Bar, Tb):
    d = len(E); K = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            if Bar[i, j] > 0:
                K[i, j] = math.exp(-(Bar[i, j] - E[i]) / Tb)
    return K


def boltz(E, T):
    w = np.exp(-(E - E.min()) / T); return w / w.sum()


def nr2(quick=False, log=print):
    rng = np.random.default_rng(20261214)
    rows = []
    n = 200 if quick else 2000
    for k in range(n):
        d = int(rng.integers(3, 7))
        E, Bar = arrhenius(rng, d)
        Tb = float(rng.uniform(0.3, 1.0)); Tw = Tb * float(rng.uniform(1.2, 3)); Th = Tw * float(rng.uniform(1.2, 5))
        K = rates(E, Bar, Tb)
        L = K.T - np.diag(K.sum(1))
        ev = np.sort(np.real(np.linalg.eigvals(L)))
        lam2 = -ev[-2]
        if not lam2 > 1e-8:
            continue  # frozen network (rates underflow); counted as skipped
        pi = boltz(E, Tb)
        T = 5 / lam2; Mg = 240
        Et = expm(L * (T / Mg)); half = expm(L * (T / (2 * Mg)))
        res = {}
        for name, Tstart in (("hot", Th), ("warm", Tw)):
            p0 = boltz(E, Tstart); p = half @ p0; P = []
            for _ in range(Mg):
                P.append(p.copy()); p = Et @ p
            P = np.clip(np.array(P), 0, None); P /= P.sum(1, keepdims=True)
            Dt = np.array([kl(q, pi) for q in P])
            res[name] = dict(lnNT=mi_rows(P), meanD=float(Dt.mean()), D0=kl(p0, pi), Dt=Dt)
        h, w = res["hot"], res["warm"]
        mpemba = bool(h["D0"] > w["D0"] and np.any(h["Dt"] < w["Dt"] - 1e-12))
        rows.append(dict(d=d, Tb=Tb, Tw=Tw, Th=Th, mpemba=mpemba,
                         lnNT_hot=h["lnNT"], lnNT_warm=w["lnNT"], meanD_hot=h["meanD"], meanD_warm=w["meanD"],
                         D0_hot=h["D0"], D0_warm=w["D0"],
                         viol=int(h["lnNT"] > h["meanD"] + 1e-9) + int(w["lnNT"] > w["meanD"] + 1e-9)))
    mp = [r for r in rows if r["mpemba"]]; nm = [r for r in rows if not r["mpemba"]]
    inv = lambda rs: sum(r["lnNT_hot"] < r["lnNT_warm"] for r in rs)
    sgn = lambda x: (x > 0) - (x < 0)
    agree_meanD = sum(sgn(r["lnNT_hot"] - r["lnNT_warm"]) == sgn(r["meanD_hot"] - r["meanD_warm"]) for r in rows)
    agree_D0 = sum(sgn(r["lnNT_hot"] - r["lnNT_warm"]) == sgn(r["D0_hot"] - r["D0_warm"]) for r in rows)
    R = dict(n=len(rows), skipped_frozen=n - len(rows), violations=sum(r["viol"] for r in rows), n_mpemba=len(mp),
             inversions_mpemba=inv(mp), inversions_non_mpemba=inv(nm),
             frac_inv_mpemba=inv(mp) / max(len(mp), 1), frac_inv_non=inv(nm) / max(len(nm), 1),
             agree_meanD=agree_meanD / len(rows), agree_D0=agree_D0 / len(rows),
             rows=rows)
    log(f"NR2: {({k: v for k, v in R.items() if k != 'rows'})}")
    return R


def run(out, quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {"study": "NR new routes", "quick": quick, "NR1": nr1(quick, log), "NR2": nr2(quick, log)}
    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "NR_time_routes.json"), "w") as f:
        json.dump(R, f, indent=1)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.quick)
