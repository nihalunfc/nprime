"""Study DM, the DEAD model (Decentralised, Evolving, Adaptive, self-Determining).

Pre-registration: docs/research/DEAD_MODEL_PREREG.md (committed before any run).

Model A  agents tracking a changing world, centralised hub (C) vs local rules (D), same
         measurement budget of b nats per site per tick.
Model B  a universe of local rules: all 256 elementary cellular automata on a closed ring
         (exact retrodiction), light-cone retrodiction in a reversible rule, open vs closed.
Model C  a universe of patches, each with its own Friedmann law (separate universe): replicator
         identity, Buchert variance term, average deceleration, retrodiction through collapse.

Run: python -m nprime.dead_model --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

# =============================================================== Model A: agents
def noise_var(b):
    """Gaussian measurement with b nats about a unit-variance value: 0.5 ln(1+1/v) = b."""
    return 1.0 / math.expm1(2 * b)


def riccati(F, Q, H, R, it=4000):
    """Steady Kalman gain for x' = F x + w, y = H x + e."""
    n = F.shape[0]
    P = np.eye(n)
    for _ in range(it):
        Pp = F @ P @ F.T + Q
        S = H @ Pp @ H.T + R
        K = Pp @ H.T @ np.linalg.inv(S)
        Pn = (np.eye(n) - K @ H) @ Pp
        if np.max(np.abs(Pn - P)) < 1e-13:
            P = Pn
            break
        P = Pn
    Pp = F @ P @ F.T + Q
    S = H @ Pp @ H.T + R
    return Pp @ H.T @ np.linalg.inv(S)


class World:
    def __init__(self, N, rho, tau, R, rng, tau_l=None):
        self.N, self.rho, self.R, self.rng = N, rho, R, rng
        self.ag = math.exp(-1 / tau)
        self.al = math.exp(-1 / (tau_l or tau))
        self.g = rng.standard_normal(R) * math.sqrt(rho)
        self.l = rng.standard_normal((R, N)) * math.sqrt(1 - rho)

    def step(self):
        r = self.rng
        self.g = self.ag * self.g + math.sqrt(self.rho * (1 - self.ag ** 2)) * r.standard_normal(self.R)
        self.l = self.al * self.l + math.sqrt((1 - self.rho) * (1 - self.al ** 2)) * r.standard_normal((self.R, self.N))

    @property
    def theta(self):
        return self.g[:, None] + self.l


class Central:
    """Exact Kalman filter of the full model at a hub (mean mode + deviation modes), action
    delayed by ceil(log2 N) ticks (tree up and down), predicted forward over the delay."""

    def __init__(self, w: World, v, delay=None):
        N, rho = w.N, w.rho
        self.w, self.v = w, v
        F = np.diag([w.ag, w.al])
        Q = np.diag([rho * (1 - w.ag ** 2), (1 - rho) * (1 - w.al ** 2) / N])
        self.F = F
        self.Km = riccati(F, Q, np.array([[1.0, 1.0]]), np.array([[v / N]]))[:, 0]
        self.Kd = riccati(np.array([[w.al]]), np.array([[(1 - rho) * (1 - w.al ** 2)]]),
                          np.array([[1.0]]), np.array([[v]]))[0, 0]
        self.m = np.zeros((w.R, 2))
        self.d = np.zeros((w.R, N))
        self.delay = int(math.ceil(math.log2(N))) if delay is None else delay
        self.hist = []
        self.up = np.ones(w.R, bool)  # hub up

    def update(self, y, alive=None):
        w = self.w
        if alive is None:
            yb = y.mean(1)
            r = y - yb[:, None]
            mask = None
        else:
            na = np.maximum(alive.sum(1), 1)
            yb = (y * alive).sum(1) / na
            r = (y - yb[:, None]) * alive
            mask = alive
        mp = self.m @ self.F.T
        innov = yb - mp.sum(1)
        mn = mp + innov[:, None] * self.Km[None, :]
        dp = w.al * self.d
        dn = dp + self.Kd * (r - dp) if mask is None else dp + self.Kd * (r - dp) * mask
        up = self.up[:, None]
        self.m = np.where(up, mn, mp)
        self.d = np.where(up, dn, dp)
        self.hist.append((self.m.copy(), self.d.copy(), self.up.copy()))
        if len(self.hist) > self.delay + 1:
            self.hist.pop(0)

    def action(self):
        w = self.w
        m, d, up = self.hist[0]
        k = len(self.hist) - 1
        return (w.ag ** k) * m[:, 0:1] + (w.al ** k) * (m[:, 1:2] + d)

    def state(self):
        return np.concatenate([self.m, self.d], 1)


class Decentral:
    """Each site: 2-state Kalman (g, l_i) on its own measurement, then diffusion of its g
    estimate with ring neighbours' estimates from the previous tick. Action immediate."""

    def __init__(self, w: World, v, wmix=0.7, radius=2, c=1.0):
        rho = w.rho
        self.w, self.v = w, v
        F = np.diag([w.ag, w.al])
        Q = np.diag([rho * (1 - w.ag ** 2), (1 - rho) * (1 - w.al ** 2)])
        K = riccati(F, Q, np.array([[1.0, 1.0]]), np.array([[v]]))[:, 0]
        self.K = np.array([c * K[0], K[1] + (1 - c) * K[0]])
        self.wmix, self.radius = wmix, radius
        self.gh = np.zeros((w.R, w.N))
        self.lh = np.zeros((w.R, w.N))

    def neigh_mean(self, x, alive=None):
        r = self.radius
        if alive is None:
            s = np.zeros_like(x)
            for k in range(1, r + 1):
                s += np.roll(x, k, 1) + np.roll(x, -k, 1)
            return s / (2 * r)
        s = np.zeros_like(x); n = np.zeros_like(x)
        for k in range(1, r + 1):
            for sh in (k, -k):
                s += np.roll(x * alive, sh, 1); n += np.roll(alive.astype(float), sh, 1)
        return np.where(n > 0, s / np.maximum(n, 1), x)

    def update(self, y, alive=None):
        w = self.w
        prev = self.gh
        gp = w.ag * self.gh
        lp = w.al * self.lh
        innov = y - gp - lp
        if alive is not None:
            innov = innov * alive
        g1 = gp + self.K[0] * innov
        l1 = lp + self.K[1] * innov
        nb = self.neigh_mean(w.ag * prev, alive)
        self.gh = (1 - self.wmix) * g1 + self.wmix * nb
        self.lh = l1

    def action(self):
        return self.gh + self.lh

    def state(self):
        return np.concatenate([self.gh, self.lh], 1)


class Hybrid:
    """Polycentric: each site keeps its own fast local filter (zero delay) and blends its estimate
    of the global part with the hub's delayed, forward-predicted global estimate."""

    def __init__(self, w, v, wmix=0.7, radius=1, c=1.0):
        self.w = w
        self.hub = Central(w, v)
        self.loc = Decentral(w, v, wmix=0.0, radius=1, c=c)
        self.wmix = wmix

    def update(self, y, alive=None):
        self.hub.update(y, alive)
        self.loc.update(y, alive)
        m, d, up = self.hub.hist[0]
        k = len(self.hub.hist) - 1
        ghub = (self.w.ag ** k) * m[:, 0:1]
        self.loc.gh = (1 - self.wmix) * self.loc.gh + self.wmix * ghub

    def action(self):
        return self.loc.action()

    def state(self):
        return self.loc.state()


def run(arch, N, rho, tau, b, R, T, rng, shock=None, t0=None, faults=None, dparams=None,
        record=None, burn=150):
    """Simulate; returns per-tick mean squared error (R-avg) and optional records."""
    w = World(N, rho, tau, R, rng)
    v = noise_var(b)
    if arch == "C":
        ag = Central(w, v)
    elif arch == "H":
        ag = Hybrid(w, v, **(dparams or {}))
    else:
        ag = Decentral(w, v, **(dparams or {}))
    faults = faults or {}
    alive = None
    if faults.get("dead_frac"):
        alive = rng.random((R, N)) >= faults["dead_frac"]
    stuck = None
    if faults.get("stuck"):
        stuck = np.zeros(N, bool); stuck[rng.choice(N, faults["stuck"], replace=False)] = True
    outage = np.zeros(R, int)
    errs, errs_local, recs = [], [], []
    for t in range(burn + T):
        if shock is not None and t == burn + t0:
            if shock == "global":
                w.g = w.g + 3.0
            else:
                w.l[:, : N // 8] += 3.0
        w.step()
        y = w.theta + math.sqrt(v) * rng.standard_normal((R, N))
        if stuck is not None:
            y[:, stuck] = 5.0
        if arch in "CH" and faults.get("hub_p"):
            start = (outage == 0) & (rng.random(R) < faults["hub_p"] / faults["hub_len"])
            outage = np.where(start, rng.geometric(1 / faults["hub_len"], R), np.maximum(outage - 1, 0))
            (ag if arch == "C" else ag.hub).up = outage == 0
        ag.update(y, alive)
        a = ag.action()
        if alive is not None:
            a = np.where(alive, a, 0.0)  # dead agents do not act
        e = (a - w.theta) ** 2
        if t >= burn:
            errs.append(e.mean())
            errs_local.append(e[:, : max(N // 8, 1)].mean())
            if record == "readout":
                recs.append(np.stack([a.mean(1), a.std(1)], 1))
            elif record == "theta":
                recs.append(np.stack([w.theta.mean(1), w.theta.std(1)], 1))
    out = {"err": np.array(errs), "err_local": np.array(errs_local)}
    if record:
        out["rec"] = np.array(recs)  # (T, R, 2)
    out["final_state"] = ag.state()
    out["world"] = w
    return out


def tune_D(N, rho, tau, b, rng, R=40, T=300):
    best = None
    for wm in (0.0, 0.3, 0.5, 0.7, 0.85, 0.95):
        for rad in (1, 2, 4, 8):
            if 2 * rad >= N:
                continue
            for c in (1.0, 0.5, 0.25):
                if wm == 0.0 and (rad > 1 or c < 1):
                    continue
                e = run("D", N, rho, tau, b, R, T, rng, dparams=dict(wmix=wm, radius=rad, c=c))["err"].mean()
                if best is None or e < best[0]:
                    best = (e, dict(wmix=wm, radius=rad, c=c))
    return best[1]


def tune_H(N, rho, tau, b, rng, R=40, T=300):
    best = None
    for wm in (0.0, 0.3, 0.5, 0.7, 0.9):
        for c in (1.0, 0.5, 0.25):
            e = run("H", N, rho, tau, b, R, T, rng, dparams=dict(wmix=wm, c=c))["err"].mean()
            if best is None or e < best[0]:
                best = (e, dict(wmix=wm, c=c))
    return best[1]


def recovery_time(curve, base):
    ex = curve - base
    k0 = int(np.argmax(ex))
    pk = ex[k0]
    if pk <= 0:
        return 0.0
    below = np.where(ex[k0:] < pk / math.e)[0]
    return float(below[0]) if len(below) else float(len(ex) - k0)


def gauss_lnNT(rec, m, rng, nmc=400):
    """ln N_T = mean_t KL(p_t || pbar) for the readout over a window of m ticks, Gaussian fit
    per tick (across runs), mixture KL by Monte Carlo."""
    from scipy.stats import multivariate_normal as mvn
    mus, covs = [], []
    for t in range(m):
        x = rec[t]
        mus.append(x.mean(0)); covs.append(np.cov(x.T) + 1e-9 * np.eye(x.shape[1]))
    tot = 0.0
    for t in range(m):
        xs = rng.multivariate_normal(mus[t], covs[t], nmc)
        lp = mvn.logpdf(xs, mus[t], covs[t])
        mix = np.logaddexp.reduce(np.stack([mvn.logpdf(xs, mus[s], covs[s]) for s in range(m)]), 0) - math.log(m)
        tot += float(np.mean(lp - mix))
    return tot / m


def collective_info(X):
    """Gaussian collective information -0.5 ln det(corr) of samples X (n, N)."""
    C = np.corrcoef(X.T)
    s, ld = np.linalg.slogdet(C)
    return float(-0.5 * ld)


def ridge_r2(Xtr, ytr, Xte, yte, lam=1e-2):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    A = (Xtr - mu) / sd; B = (Xte - mu) / sd
    ym = ytr.mean()
    w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (ytr - ym))
    pred = B @ w + ym
    return float(1 - np.mean((yte - pred) ** 2) / np.var(yte))


def model_A(quick, rng, log):
    res = {}
    Ns = [16, 64, 256] if quick else [16, 64, 256, 1024]
    rhos = [0.1, 0.5, 0.9]
    bs = [0.1, 0.5, 2.0]
    taus = [5, 20]
    R, T = (30, 300) if quick else (60, 600)
    grid = []
    tuned = {}
    for N in Ns:
        for rho in rhos:
            for tau in taus:
                for b in bs:
                    Rn = max(8, R * 64 // N) if N > 64 else R
                    dp = tune_D(N, rho, tau, b, rng, R=max(8, 2400 // N), T=250)
                    tuned[f"{N}_{rho}_{tau}_{b}"] = dp
                    eC = run("C", N, rho, tau, b, Rn, T, rng)["err"].mean()
                    eD = run("D", N, rho, tau, b, Rn, T, rng, dparams=dp)["err"].mean()
                    hp = tune_H(N, rho, tau, b, rng, R=max(8, 2400 // N), T=250)
                    tuned[f"H{N}_{rho}_{tau}_{b}"] = hp
                    eH = run("H", N, rho, tau, b, Rn, T, rng, dparams=hp)["err"].mean()
                    # centralised with zero delay (what a hub would do if messages were instant)
                    w = World(N, rho, tau, 1, rng)
                    grid.append(dict(N=N, rho=rho, tau=tau, b=b, errC=eC, errD=eD, errH=eH, dparams=dp, hparams=hp,
                                     delayC=int(math.ceil(math.log2(N))),
                                     msgsC=2 * N, hub_load=2 * N, msgsD=2 * dp["radius"] * N, node_loadD=2 * dp["radius"]))
                    log(f"A grid N={N} rho={rho} tau={tau} b={b}: C {eC:.4f} D {eD:.4f} H {eH:.4f}")
    res["grid"] = grid
    # zero-delay hub reference (information advantage alone)
    ref = []
    for N in Ns:
        for rho in rhos:
            w0 = World(N, rho, 20, R, rng)
            outC = []
            for dly in (0, int(math.ceil(math.log2(N)))):
                rr = np.random.default_rng(7)
                w = World(N, rho, 20, R, rr); v = noise_var(0.5)
                c = Central(w, v, delay=dly); es = []
                for t in range(150 + T):
                    w.step(); y = w.theta + math.sqrt(v) * rr.standard_normal((R, N))
                    c.update(y); a = c.action()
                    if t >= 150: es.append(((a - w.theta) ** 2).mean())
                outC.append(float(np.mean(es)))
            ref.append(dict(N=N, rho=rho, errC_nodelay=outC[0], errC_delay=outC[1]))
    res["hub_delay_cost"] = ref

    # crossover: how slow must the world be (tau, in hop times) for the hub to win?
    cross = []
    for N in (16, 64, 256):
        for rho in (0.5, 0.9):
            for tau in (20, 80, 320, 1280):
                Rn = max(8, R * 64 // max(N, 64))
                dp = tune_D(N, rho, tau, 0.5, rng, R=max(8, 2400 // N), T=250)
                hp = tune_H(N, rho, tau, 0.5, rng, R=max(8, 2400 // N), T=250)
                TT = min(max(T, 2 * tau), 1500)
                bu = min(3 * tau, 1500)
                eC = run("C", N, rho, tau, 0.5, Rn, TT, rng, burn=bu)["err"].mean()
                eD = run("D", N, rho, tau, 0.5, Rn, TT, rng, dparams=dp, burn=bu)["err"].mean()
                eH = run("H", N, rho, tau, 0.5, Rn, TT, rng, dparams=hp, burn=bu)["err"].mean()
                cross.append(dict(N=N, rho=rho, tau=tau, errC=eC, errD=eD, errH=eH))
                log(f"A cross N={N} rho={rho} tau={tau}: C {eC:.4f} D {eD:.4f} H {eH:.4f}")
    res["crossover"] = cross

    # shocks, robustness, time count at tau=20, b=0.5
    sh = []
    for N in Ns:
        for rho in (0.1, 0.5, 0.9):
            dp = tuned[f"{N}_{rho}_20_0.5"]
            Rn = max(16, (R * 2) * 64 // max(N, 64))
            row = dict(N=N, rho=rho)
            hp = tuned[f"H{N}_{rho}_20_0.5"]
            for arch in "CDH":
                dpa = hp if arch == "H" else dp
                base = run(arch, N, rho, 20, 0.5, Rn, 200, rng, dparams=dpa)
                for kind in ("global", "local"):
                    o = run(arch, N, rho, 20, 0.5, Rn, 120, rng, shock=kind, t0=20, dparams=dpa, record="readout")
                    curve = (o["err"] if kind == "global" else o["err_local"])[20:]
                    bse = base["err"].mean() if kind == "global" else base["err_local"].mean()
                    row[f"rec_{kind}_{arch}"] = recovery_time(curve, bse)
                    ex = np.maximum(curve - bse, 0)
                    row[f"recint_{kind}_{arch}"] = float(ex.sum() / max(ex.max(), 1e-12))
                    if kind == "global":
                        row[f"lnNT_{arch}"] = gauss_lnNT(o["rec"][20:60], 40, rng)
                        nb = run(arch, N, rho, 20, 0.5, Rn, 120, rng, dparams=dpa, record="readout")
                        row[f"lnNT0_{arch}"] = gauss_lnNT(nb["rec"][20:60], 40, rng)
                # robustness
                e0 = base["err"].mean()
                if arch in "CH":
                    eo = run(arch, N, rho, 20, 0.5, Rn, 400, rng, faults=dict(hub_p=0.05, hub_len=20), dparams=dpa)["err"].mean()
                    row[f"hub_outage_rise_{arch}"] = eo - e0
                ed = run(arch, N, rho, 20, 0.5, Rn, 200, rng, faults=dict(dead_frac=0.1), dparams=dpa)["err"].mean()
                row[f"dead10_rise_{arch}"] = ed - e0
                es_ = run(arch, N, rho, 20, 0.5, Rn, 200, rng, faults=dict(stuck=max(1, N // 32)), dparams=dpa)["err"].mean()
                row[f"stuck_rise_{arch}"] = es_ - e0
                row[f"base_{arch}"] = e0
            # world's own time count after the shock (reference)
            o = run("C", N, rho, 20, 0.5, Rn, 120, rng, shock="global", t0=20, record="theta")
            row["lnNT_world"] = gauss_lnNT(o["rec"][20:60], 40, rng)
            sh.append(row)
            log(f"A shocks N={N} rho={rho}: {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})}")
    res["shocks"] = sh

    # retrodiction at N=64
    retro = []
    N = 64
    for rho in (0.5, 0.9):
        dp = tuned[f"{N}_{rho}_20_0.5"]
        Rr = 1500 if quick else 3000
        T0 = 200
        out = {}
        for arch in "CDH":
            w = World(N, rho, 20, Rr, rng); v = noise_var(0.5)
            ag = Central(w, v) if arch == "C" else (Hybrid(w, v, **tuned[f"H{N}_{rho}_20_0.5"]) if arch == "H" else Decentral(w, v, **dp))
            gh = []
            for t in range(T0):
                w.step(); y = w.theta + math.sqrt(v) * rng.standard_normal((Rr, N))
                ag.update(y); gh.append(w.g.copy())
            X = ag.state(); gh = np.array(gh)
            ntr = int(0.67 * Rr)
            r2 = []
            for k in range(0, 61, 2):
                yk = gh[T0 - 1 - k]
                r2.append(ridge_r2(X[:ntr], yk[:ntr], X[ntr:], yk[ntr:]))
            out[arch] = r2
            # world itself as reference: present theta of all sites
        out["lags"] = list(range(0, 61, 2))
        # exact reference: AR(1) memory of g alone, R^2 = ag^(2k) (best possible from g(t))
        out["g_self"] = [math.exp(-2 * k / 20) for k in out["lags"]]
        def horizon(r):
            for k, x in zip(out["lags"], r):
                if x < 0.5:
                    return k
            return out["lags"][-1]
        out["horizonC"], out["horizonD"], out["horizonH"] = horizon(out["C"]), horizon(out["D"]), horizon(out["H"])
        out["rho"] = rho
        retro.append(out)
        log(f"A retro rho={rho}: horizon C {out['horizonC']} D {out['horizonD']}")
    res["retro"] = retro

    # collective information vs N (one-nat test)
    ci = []
    for N in (2, 4, 8, 16, 32, 64):
        for arch in "CD":
            dp = tune_D(max(N, 8), 0.5, 20, 0.5, rng, R=20, T=200) if arch == "D" and N >= 8 else dict(wmix=0.5, radius=1, c=1.0)
            if 2 * dp["radius"] >= N:
                dp = dict(dp, radius=max(1, (N - 1) // 2))
            w = World(N, 0.5, 20, 40, rng); v = noise_var(0.5)
            ag = Central(w, v) if arch == "C" else Decentral(w, v, **dp)
            A = []
            for t in range(150 + 400):
                w.step(); y = w.theta + math.sqrt(v) * rng.standard_normal((40, N))
                ag.update(y)
                if t >= 150 and t % 5 == 0:
                    A.append(ag.action())
            A = np.concatenate(A, 0)
            ci.append(dict(N=N, arch=arch, C=collective_info(A)))
        W = World(N, 0.5, 20, 4000, rng)
        ci.append(dict(N=N, arch="world", C=collective_info(W.theta)))
    res["collective"] = ci
    return res


# =============================================================== Model B: cellular automata
def eca_step(states, rule, L):
    """states: int array of ring configurations (bit i = cell i)."""
    l = ((states << 1) | (states >> (L - 1))) & ((1 << L) - 1)  # left neighbour value at i is bit i-1
    r = ((states >> 1) | ((states & 1) << (L - 1)))
    out = np.zeros_like(states)
    for k in range(8):
        if (rule >> k) & 1:
            a = (k >> 2) & 1; b = (k >> 1) & 1; c = k & 1
            ml = l if a else ~l; mc = states if b else ~states; mr = r if c else ~r
            out |= ml & mc & mr
    return out & ((1 << L) - 1)


def retro_info(rule, L, tmax):
    n = 1 << L
    x = np.arange(n, dtype=np.int64)
    info = [float(L * math.log(2))]
    for t in range(1, tmax + 1):
        x = eca_step(x, rule, L)
        cnt = np.bincount(x, minlength=n)
        p = cnt[cnt > 0] / n
        info.append(float(-(p * np.log(p)).sum()))  # I(x0; xt) = H(xt) for deterministic map
    return [v / (L * math.log(2)) for v in info]


def second_order_rule(rule, L, x0, xm1, T):
    """Fredkin second-order reversible version: x_{t+1} = f(x_t) XOR x_{t-1}."""
    xs = [xm1, x0]
    for _ in range(T):
        xs.append(eca_step(xs[-1], rule, L) ^ xs[-2])
    return xs


def gf2_in_span(rows, target):
    """Is target (int bitmask) in the GF(2) span of rows (list of int bitmasks)?"""
    basis = {}
    for r in rows:
        x = r
        while x:
            h = x.bit_length() - 1
            if h in basis:
                x ^= basis[h]
            else:
                basis[h] = x
                break
    x = target
    while x:
        h = x.bit_length() - 1
        if h not in basis:
            return False
        x ^= basis[h]
    return True


def local_retro(rule=150, L=64, T=24, rng=None):
    """Second-order reversible linear rule (150 or 90, x_{t+1} = f(x_t) XOR x_{t-1}) is linear
    over GF(2), so recoverability is exact: is the central initial cell x_0[c] a GF(2) linear
    function of a window of radius r in the two present layers (x_t, x_{t-1})? Variables:
    x_0 (bits 0..L-1) and x_-1 (bits L..2L-1)."""
    assert rule in (90, 150)
    c = L // 2
    prev = [1 << (L + i) for i in range(L)]  # x_-1
    cur = [1 << i for i in range(L)]          # x_0
    layers = {0: cur, -1: prev}
    for t in range(1, T + 1):
        nxt = []
        for i in range(L):
            v = cur[(i - 1) % L] ^ cur[(i + 1) % L]
            if rule == 150:
                v ^= cur[i]
            nxt.append(v ^ prev[i])
        prev, cur = cur, nxt
        layers[t] = cur
    out = {}
    for t in [x for x in (1, 2, 4, 6, 8, 12, 16, 20, 24) if x <= T]:
        rmin = None
        for r in range(0, L // 2):
            rows = [layers[t][(c + j) % L] for j in range(-r, r + 1)] + [layers[t - 1][(c + j) % L] for j in range(-r, r + 1)]
            if gf2_in_span(rows, 1 << c):
                rmin = r
                break
        out[str(t)] = rmin
    return out


def open_vs_closed(rule=150, L=24, T=200, R=4000, flux=(0, 1, 2, 4), rng=None):
    """Second-order reversible rule on a ring (closed) or with `flux` edge cells replaced by
    fresh random bits each tick (open, exchanging with a bath). Interior retrodiction: can the
    present interior state tell the initial interior state? Measured as the fraction of
    initial interior bits recovered by exact inverse dynamics run on the interior alone (the
    data an inside observer has), plus the coarse entropy (block entropy of the present)."""
    out = {}
    for f in flux:
        x = rng.integers(0, 2, (R, L)); xm = rng.integers(0, 2, (R, L))
        # low-entropy start: left half zeros (a 'past hypothesis')
        x[:, : L // 2] = 0; xm[:, : L // 2] = 0
        init = x.copy(); initm = xm.copy()
        hist_ent = []
        recov = []
        cur, prev = x.copy(), xm.copy()
        for t in range(1, T + 1):
            l = np.roll(cur, 1, 1); r = np.roll(cur, -1, 1)
            k = (l << 2) | (cur << 1) | r
            fx = (rule >> k) & 1
            nxt = fx ^ prev
            if f:
                nxt[:, :f] = rng.integers(0, 2, (R, f))  # bath replaces edge cells (open)
            prev, cur = cur, nxt
            if t in (1, 2, 5, 10, 20, 50, 100, 200):
                # invert using interior only: x_{t-1} = f(x_t) XOR x_{t+1} run backwards on the ring
                a, b = cur.copy(), prev.copy()  # (x_t, x_{t-1}) -> go back to (x_0, x_-1)
                for _ in range(t):
                    l = np.roll(b, 1, 1); r = np.roll(b, -1, 1)
                    k = (l << 2) | (b << 1) | r
                    older = ((rule >> k) & 1) ^ a
                    a, b = b, older
                # a is reconstructed x_0
                acc = float((a == init).mean())
                # block entropy of present (left half, blocks of 4)
                blk = cur[:, : L // 2].reshape(R, -1, 4) @ np.array([8, 4, 2, 1])
                cnt = np.bincount(blk.ravel(), minlength=16) / blk.size
                cnt = cnt[cnt > 0]
                recov.append(dict(t=t, recovered=acc, left_block_entropy_bits=float(-(cnt * np.log2(cnt)).sum())))
        out[str(f)] = recov
    return out


def model_B(quick, rng, log):
    L = 14 if quick else 16
    tmax = 12
    res = {"L": L, "rules": {}}
    for rule in range(256):
        res["rules"][rule] = retro_info(rule, L, tmax)
    bij = [r for r in range(256) if abs(res["rules"][r][1] - 1) < 1e-12]
    res["bijective_on_ring"] = bij
    log(f"B rules bijective on L={L}: {bij}")
    for r in (30, 45, 90, 110, 150, 184, 0, 8, 32, 128, 232, 204):
        log(f"B rule {r}: R(1)={res['rules'][r][1]:.3f} R(8)={res['rules'][r][8]:.3f} R(12)={res['rules'][r][12]:.3f}")
    res["local_light_cone"] = {"150": local_retro(150), "90": local_retro(90)}
    log(f"B light cone, smallest window radius that recovers x0[c]: {res['local_light_cone']}")
    res["open_closed"] = open_vs_closed(150, L=24, T=200, R=2000 if quick else 4000, rng=rng)
    res["open_closed_rule90"] = open_vs_closed(90, L=24, T=200, R=2000 if quick else 4000, rng=rng)
    return res


# =============================================================== Model C: Friedmann patches
def dust_patch(Om, t_grid):
    """Exact dust solution with H0=1 at a=1 for a patch of matter density Om (curvature 1-Om).
    Returns a(t), H(t) on t_grid (time since big bang, units 1/H0 of that patch...)."""
    raise NotImplementedError


def patch_evolve(delta_i, ai=1e-3, H_i=None, tmax=None, n=4000):
    """Patches of dust, each its own Friedmann universe, all starting at the same time t_i with
    the same expansion rate H_i (growing-mode-free toy: density contrast delta_i at a_i).
    Integrate a'' = -(4 pi G/3) rho a = -(1/2) H_i^2 (1+delta) a_i^3 / a^2 (units 8piG/3 rho_bg=H_i^2)."""
    k = len(delta_i)
    if H_i is None:
        H_i = 1.0
    # units: H_i = 1 at t_i; background (delta=0) is flat EdS.
    a = np.full(k, ai); adot = np.full(k, ai * H_i)
    M = 0.5 * H_i ** 2 * ai ** 3 * (1 + delta_i)  # GM-like constant: a'' = -M / a^2
    t_i = 2 / (3 * H_i)
    ts = [t_i]; As = [a.copy()]; Ad = [adot.copy()]
    alive = np.ones(k, bool)
    t = t_i
    # integrate in log time
    tend = t_i * (tmax or 1e6)
    lts = np.linspace(math.log(t_i), math.log(tend), n)
    from scipy.integrate import solve_ivp
    def f(t, y):
        a = np.maximum(y[:k], 1e-12); v = y[k:]
        return np.concatenate([v, -M / a ** 2])
    def ev(t, y):
        return np.min(y[:k]) - ai * 1e-2
    sol = solve_ivp(f, (t_i, tend), np.concatenate([a, adot]), t_eval=np.exp(lts), rtol=1e-10, atol=1e-14, method="DOP853")
    return sol.t, sol.y[:k], sol.y[k:], M


def model_C(quick, rng, log):
    from scipy.integrate import solve_ivp
    res = {}
    # analytic setup: each patch obeys adot^2 = 2M/a - kappa (energy), kappa = curvature
    # Use parametric exact solutions to avoid collapse singularity.
    def patch_exact(M, kappa, t):
        """a(t) for a'' = -M/a^2 with adot^2 = 2M/a - kappa, starting from a=0 at t=0."""
        if abs(kappa) < 1e-14:
            a = (4.5 * M * t ** 2) ** (1 / 3)
            return a, 2 / (3 * t), np.zeros_like(t, bool)
        if kappa > 0:  # closed: a = M/k (1-cos e), t = M/k^1.5 (e - sin e)
            from scipy.optimize import brentq
            A = M / kappa; B = M / kappa ** 1.5
            out_a = np.empty_like(t); out_H = np.empty_like(t); coll = np.zeros_like(t, bool)
            for j, tt in enumerate(t):
                if tt >= 2 * math.pi * B:
                    out_a[j] = 0.0; out_H[j] = np.nan; coll[j] = True; continue
                e = brentq(lambda e: B * (e - math.sin(e)) - tt, 0, 2 * math.pi)
                out_a[j] = A * (1 - math.cos(e))
                out_H[j] = (A * math.sin(e) / (B * (1 - math.cos(e)))) / out_a[j] if out_a[j] > 0 else np.nan
                if e > math.pi * 1.999:
                    coll[j] = True
            return out_a, out_H, coll
        kk = -kappa
        A = M / kk; B = M / kk ** 1.5
        from scipy.optimize import brentq
        out_a = np.empty_like(t); out_H = np.empty_like(t)
        for j, tt in enumerate(t):
            e = brentq(lambda e: B * (math.sinh(e) - e) - tt, 0, 60)
            out_a[j] = A * (math.cosh(e) - 1)
            out_H[j] = (A * math.sinh(e) / (B * (math.cosh(e) - 1))) / out_a[j]
        return out_a, out_H, np.zeros_like(t, bool)

    def retro_frac(kap, a_now, coll, nb=16):
        qs = np.quantile(kap, np.linspace(0, 1, nb + 1)[1:-1]); kb = np.digitize(kap, qs)
        dens = np.where(coll, np.nan, 1 / np.maximum(a_now, 1e-300) ** 3)
        sb = np.full(len(kap), -1)
        live = ~coll
        if live.sum() > nb:
            q2 = np.quantile(dens[live], np.linspace(0, 1, 4 * nb + 1)[1:-1]); sb[live] = np.digitize(dens[live], q2)
        J = {}
        for x, y in zip(kb, sb):
            J[(x, y)] = J.get((x, y), 0) + 1
        n = len(kap); px = np.bincount(kb) / n
        py = {}
        for (x, y), c in J.items():
            py[y] = py.get(y, 0) + c / n
        I = sum(c / n * math.log((c / n) / (px[x] * py[y])) for (x, y), c in J.items())
        H = -sum(p * math.log(p) for p in px if p > 0)
        return float(I / H)

    # ensemble: unit mass per patch at early time (same comoving mass), curvature kappa_i ~ N(0, s)
    nP = 200 if quick else 600
    t = np.geomspace(1e-3, 30, 300)
    rows = []
    for s in (0.05, 0.3, 1.0, 2.0):
        kap = rng.normal(0, s, nP)
        M = np.ones(nP)
        A = np.zeros((nP, len(t))); H = np.zeros((nP, len(t))); C = np.zeros((nP, len(t)), bool)
        for i in range(nP):
            A[i], H[i], C[i] = patch_exact(M[i], kap[i], t)
        V = A ** 3
        live = ~C & (V > 0)
        Vl = np.where(live, V, 0.0)
        vtot = Vl.sum(0)
        v = Vl / vtot
        theta = np.where(live, 3 * H, 0.0)
        th_mean = (v * theta).sum(0)
        # replicator identity check: dv/dt vs v (theta - <theta>) by finite differences in log t
        lt = np.log(t)
        dv = np.gradient(v, lt, axis=1) / t
        rep = v * (theta - th_mean)
        m = live.all(0)
        idx = np.where(m)[0][5:-5]
        err = float(np.max(np.abs(dv[:, idx] - rep[:, idx])) / np.max(np.abs(rep[:, idx]))) if len(idx) else float("nan")
        # effective scale factor a_D = vtot^(1/3); deceleration q_D
        aD = vtot ** (1 / 3)
        HD = np.gradient(np.log(aD), t)
        qD = -1 - np.gradient(HD, t) / HD ** 2
        varth = (v * (theta - th_mean) ** 2).sum(0)
        # Fisher/Price check: d<theta>/dt = <dtheta/dt> + Var(theta)
        dth = np.gradient(theta, lt, axis=1) / t
        lhs = np.gradient(th_mean, lt) / t
        rhs = (v * dth).sum(0) + varth
        perr = float(np.nanmax(np.abs(lhs[idx] - rhs[idx])) / np.nanmax(np.abs(lhs[idx]))) if len(idx) else float("nan")
        coll_frac = C[:, -1].mean()
        # retrodiction: from present density (1/a^3 per unit mass) can we tell kappa? exact for
        # live patches (monotone map at fixed t); collapsed ones all map to the same state.
        rows.append(dict(sigma_kappa=s, replicator_rel_err=err, price_rel_err=perr,
                         min_qD=float(np.nanmin(qD[10:-10])), qD_end=float(qD[-12]),
                         collapsed_frac_end=float(coll_frac),
                         retro_info_frac=retro_frac(kap, A[:, -1], C[:, -1]),
                         var_theta_end=float(varth[-12])))
        log(f"C sigma={s}: {rows[-1]}")
    res["ensembles"] = rows
    # validation: two-region toy (one collapsing, one underdense), where acceleration is known
    # to be possible (Rasanen 2006). Mass ratio m_under/m_over varied.
    two = []
    for kneg in (1.0, 5.0, 20.0):
        for mu in (0.01, 0.1, 1.0):
            t2 = np.linspace(0.05, 2 * math.pi * 0.999, 2000)
            a1, H1, c1 = patch_exact(1.0, 1.0, t2)
            a2, H2, c2 = patch_exact(mu, -kneg, t2)
            V = np.stack([a1 ** 3, mu * 0 + a2 ** 3 * 1.0])  # volumes per unit comoving size
            vt = V.sum(0)
            aD = vt ** (1 / 3)
            HD = np.gradient(np.log(aD), t2)
            qD = -1 - np.gradient(HD, t2) / HD ** 2
            ok = slice(20, -40)
            two.append(dict(k_under=kneg, mass_ratio=mu, min_qD=float(np.nanmin(qD[ok])),
                            accelerates=bool(np.nanmin(qD[ok]) < 0)))
    res["two_region_check"] = two
    log(f"C two-region toy: {[(r['k_under'], r['mass_ratio'], round(r['min_qD'], 3)) for r in two]}")
    # closed vs open universe basis: Omega_k from data (Planck 2018 + BAO, Planck VI eq. 47)
    res["omega_k_planck_bao"] = dict(value=0.0007, sigma=0.0019, source="Planck 2018 VI (TT,TE,EE+lowE+lensing+BAO)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="BCDA")
    ap.add_argument("--seed", type=int, default=20261214)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    logf = open(os.path.join(a.out, "DM_log.txt"), "a")
    def log(s):
        line = f"[{time.time() - t0:7.1f}s] {s}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()
    res = {"seed": a.seed, "quick": a.quick}
    if "B" in a.only:
        res["B"] = model_B(a.quick, rng, log)
    if "C" in a.only:
        res["C"] = model_C(a.quick, rng, log)
    if "D" in a.only:
        res["D"] = model_D(a.quick, rng, log)
    if "A" in a.only:
        res["A"] = model_A(a.quick, rng, log)
    fn = os.path.join(a.out, f"DM_dead_model_{a.only}.json")
    json.dump(res, open(fn, "w"), indent=1, default=float)
    log(f"wrote {fn}")



# =============================================================== Model D: do macros govern the future?
def cw_chain(N, beta, h=0.0):
    """Curie-Weiss kinetic Ising, random-sequential Glauber, lumped on k = number of up spins.
    One tick = N single-spin updates. Returns stationary pi(k) and tick kernel T(k -> k')."""
    from scipy.special import gammaln
    k = np.arange(N + 1)
    m = (2 * k - N)
    P = np.zeros((N + 1, N + 1))
    for kk in range(N + 1):
        # pick a spin uniformly; field on it from the others (J=1/N)
        mu = (kk / N)  # prob picked spin is up
        if kk > 0:  # up spin, others magnetisation m-1
            f = beta * ((m[kk] - 1) / N) + h
            p_down = 1 / (1 + math.exp(2 * f))  # Glauber prob to be down
            P[kk, kk - 1] += mu * p_down
        if kk < N:
            f = beta * ((m[kk] + 1) / N) + h
            p_up = 1 / (1 + math.exp(-2 * f))
            P[kk, kk + 1] += (1 - mu) * p_up
        P[kk, kk] = 1 - P[kk].sum()
    T = np.linalg.matrix_power(P, N)
    logw = gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1) + beta * m ** 2 / (2 * N) + h * m
    pi = np.exp(logw - logw.max()); pi /= pi.sum()
    return k, pi, T


def mi_joint(J):
    J = J / J.sum()
    px = J.sum(1, keepdims=True); py = J.sum(0, keepdims=True)
    m = J > 0
    return float((J[m] * np.log(J[m] / (px @ py)[m])).sum())


def cw_measures(N, beta):
    from scipy.special import gammaln
    k, pi, T = cw_chain(N, beta)
    # collective information (one-nat test): KL(P || prod of marginals) = N ln2 - H(P)
    logmult = gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1)
    H = float(-(pi * (np.log(np.maximum(pi, 1e-300)) - logmult)).sum())
    Cinfo = N * math.log(2) - H
    # Psi = I(V_t; V_t+1) - N * I(x_i,t; V_t+1)
    J = pi[:, None] * T
    Ivv = mi_joint(J)
    # joint (x_i, k_t): P(x_i=1, k) = pi(k) k/N
    Px = np.stack([pi * (1 - k / N), pi * (k / N)])  # (2, N+1)
    Jx = Px @ T  # (2, N+1): P(x_i, k_{t+1})
    Ixv = mi_joint(Jx)
    psi = Ivv - N * Ixv
    # causal-emergence style: effective information under a uniform intervention on the macro
    EI_macro = mi_joint(T / (N + 1))
    # micro is lumpable: knowing every spin adds nothing about the macro future
    return dict(N=N, beta=beta, C=Cinfo, I_VV=Ivv, I_xV=Ixv, psi=psi, EI_macro=EI_macro)


def ising2d_psi(L, beta, rng, sweeps=4000, burn=500, nbins=None):
    """2D Ising (local rules only), checkerboard Metropolis; plug-in Psi with macro = |m| binned."""
    s = rng.choice([-1, 1], (L, L)).astype(np.int8)
    ii, jj = np.indices((L, L)); cb = ((ii + jj) % 2).astype(bool)
    Ms, X, full = [], [], []
    for t in range(burn + sweeps):
        for col in (cb, ~cb):
            nb = np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1)
            dE = 2 * s * nb
            acc = (rng.random((L, L)) < np.exp(-beta * dE)) & col
            s = np.where(acc, -s, s)
        if t >= burn:
            Ms.append(s.mean()); X.append(s[0, :8].copy()); full.append(s.ravel().astype(np.float32))
    Ms = np.array(Ms); X = np.array(X)
    nb_ = nbins or 12
    edges = np.quantile(Ms, np.linspace(0, 1, nb_ + 1)[1:-1])
    V = np.digitize(Ms, edges)
    def mi(a, b):
        J = np.zeros((a.max() + 1, b.max() + 1))
        np.add.at(J, (a, b), 1)
        return mi_joint(J)
    Ivv = mi(V[:-1], V[1:])
    Ixv = np.mean([mi(((X[:-1, j] + 1) // 2).astype(int), V[1:]) for j in range(8)])
    # shuffle-bias correction for the plug-in estimates
    perm = rng.permutation(len(V) - 1)
    bias_vv = mi(V[:-1][perm], V[1:])
    bias_xv = np.mean([mi(((X[:-1, j][perm] + 1) // 2).astype(int), V[1:]) for j in range(8)])
    # informational closure: does the micro state add to the macro's own prediction of the next macro?
    F = np.array(full)
    n = len(Ms) - 1; ntr = int(0.6 * n)
    def feats(i0, i1, micro):
        m = Ms[i0:i1][:, None]
        base = np.concatenate([m, m ** 2, np.abs(m), m ** 3], 1)
        return np.concatenate([base, F[i0:i1]], 1) if micro else base
    y = Ms[1:]
    r2_macro = ridge_r2(feats(0, ntr, False), y[:ntr], feats(ntr, n, False), y[ntr:], lam=1e-4)
    r2_micro = ridge_r2(feats(0, ntr, True), y[:ntr], feats(ntr, n, True), y[ntr:], lam=1e-2)
    return dict(L=L, beta=beta, r2_macro=r2_macro, r2_macro_plus_micro=r2_micro, I_VV=Ivv - bias_vv, I_xV=Ixv - bias_xv,
                psi=(Ivv - bias_vv) - L * L * (Ixv - bias_xv), absm=float(np.abs(Ms).mean()))


def cw_micro_EI(N, beta):
    """Hoel effective information of micro (2^N states) and macro (N+1 states) one-tick kernels
    of the Curie-Weiss chain, each under a uniform (max-entropy) intervention."""
    S = 1 << N
    states = np.arange(S)
    bits = ((states[:, None] >> np.arange(N)) & 1)
    spins = 2 * bits - 1
    Msum = spins.sum(1)
    P = np.zeros((S, S))
    for i in range(N):
        si = spins[:, i]
        f = beta * (Msum - si) / N
        p_up = 1 / (1 + np.exp(-2 * f))
        up = states | (1 << i); dn = states & ~(1 << i)
        P[states, up] += p_up / N
        P[states, dn] += (1 - p_up) / N
    T = np.linalg.matrix_power(P, N)
    EI_micro = mi_joint(T / S)
    k, pi, Tm = cw_chain(N, beta)
    EI_macro = mi_joint(Tm / (N + 1))
    return dict(N=N, beta=beta, EI_micro=EI_micro, EI_macro=EI_macro,
                eff_micro=EI_micro / (N * math.log(2)), eff_macro=EI_macro / math.log(N + 1),
                CE=EI_macro - EI_micro)


def model_D(quick, rng, log):
    res = {"cw": [], "ising2d": [], "causal_emergence": []}
    for N in (4, 6, 8, 10):
        for beta in (0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0):
            r = cw_micro_EI(N, beta)
            res["causal_emergence"].append(r)
        log("D CE N=%d: " % N + " ".join(f"b{r['beta']}:{r['CE']:+.3f}" for r in res["causal_emergence"] if r["N"] == N))
    for N in (8, 16, 32, 64, 128):
        for beta in np.round(np.arange(0.2, 2.01, 0.05), 3):
            res["cw"].append(cw_measures(N, float(beta)))
    # summary: beta where C crosses 1 nat, where psi crosses 0
    summ = []
    for N in (8, 16, 32, 64, 128):
        rows = [r for r in res["cw"] if r["N"] == N]
        bc = next((r["beta"] for r in rows if r["C"] >= 1), None)
        bp = next((r["beta"] for r in rows if r["psi"] > 0), None)
        pmax = max(rows, key=lambda r: r["psi"])
        summ.append(dict(N=N, beta_one_nat=bc, beta_psi_pos=bp, psi_max=pmax["psi"], beta_psi_max=pmax["beta"]))
        log(f"D CW N={N}: one-nat at beta={bc}, psi>0 from beta={bp}, max psi {pmax['psi']:.4f} at {pmax['beta']}")
    res["cw_summary"] = summ
    Ls = (8, 16) if quick else (8, 16, 24)
    for L in Ls:
        for beta in (0.30, 0.38, 0.42, 0.44, 0.46, 0.50, 0.60):
            r = ising2d_psi(L, beta, rng, sweeps=1500 if quick else 6000)
            res["ising2d"].append(r)
            log(f"D Ising2D L={L} beta={beta}: psi {r['psi']:.4f} I_VV {r['I_VV']:.3f} |m| {r['absm']:.3f} R2 macro {r['r2_macro']:.3f} +micro {r['r2_macro_plus_micro']:.3f}")
    return res


if __name__ == "__main__":
    main()
