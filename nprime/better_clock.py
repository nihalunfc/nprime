"""Study BC1: designing a better clock with the time-count theory (simulation part).

Pre-registration: docs/research/BETTER_CLOCK_PREREG.md (commit 7d2ca55, 20:04 UTC 14 Dec 2026).

Two clocks are compared by the theory's count N_T = exp I(t; X_t) and its counting ceiling
N_T <= F0 + sqrt(Sigma/4 pi):

* Q, a coherent escapement (the ring-clock type of Meier et al., Nature Physics 2025): one excitation
  hops coherently along a chain of d sites; the ring is closed only by a dissipative link that
  ticks forward (rate gamma, site d -> 1, K -> K+1) or backward (rate gamma e^-sigma, 1 -> d, K -> K-1).
* C, a classical ring of d states with forward rate 1 and backward rate e^(-sigma/d) on every link.

After every tick the clock is in a pure, known state (site 1 or site d), so the process is
semi-Markov with two reset types. The joint law of (K, site) at time t is computed exactly in
discrete time (step dt) by a damped FFT over time and a DFT over the counting field.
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

F0 = 1.14218


def ent(p, axis=None):
    p = np.asarray(p, float)
    return -xlogy(p, p).sum(axis=axis)


def mi_rows(P):
    P = np.clip(np.asarray(P, float), 0, None)
    P = P / P.sum(1, keepdims=True)
    return float(ent(P.mean(0)) - np.mean(ent(P, axis=1)))


# ---------------------------------------------------------------- single-tick kernels

def couplings(d, kind):
    k = np.arange(1, d)
    if kind == "kraw":
        return np.sqrt(k * (d - k)) / 2.0
    if kind == "uniform":
        return np.full(d - 1, 0.5)
    raise ValueError(kind)


def kernels_quantum(d, sigma, gamma, kappa=0.0, J="kraw", dt=0.01, nsteps=400000, tol=1e-11, Jk=None):
    """Return dict with f[a][b] (prob. of first jump of type b in step m, from reset a),
    g[a] (site populations, no jump yet, shape (nsteps+1, d))."""
    if Jk is None:
        Jk = couplings(d, J)
    H = np.zeros((d, d), complex)
    H[np.arange(d - 1), np.arange(1, d)] = Jk
    H += H.conj().T
    gb = gamma * math.exp(-sigma)
    rate = np.zeros(d); rate[d - 1] += gamma; rate[0] += gb
    Heff = H - 0.5j * np.diag(rate)
    out = {"f": [[None, None], [None, None]], "g": [None, None]}
    if kappa == 0.0:
        w, V = np.linalg.eig(Heff)
        Vi = np.linalg.inv(V)
        for a, start in enumerate([0, d - 1]):
            c0 = Vi[:, start]
            chunks = []
            m0 = 0
            while m0 <= nsteps:
                ts = (m0 + np.arange(min(8192, nsteps + 1 - m0))) * dt
                psi = (np.exp(-1j * np.outer(ts, w)) * c0[None, :]) @ V.T
                pops = np.abs(psi) ** 2
                chunks.append(pops)
                m0 += len(ts)
                if pops[-1].sum() < tol:
                    break
            g = np.concatenate(chunks)
            S = g.sum(1)
            cut = np.nonzero(S < tol)[0]
            if len(cut):
                g = g[: cut[0] + 1]
            out["g"][a] = g
    else:
        # vectorised rho (row-major): drho = -i(Heff rho - rho Heff^dag) + kappa (diag - offdiag) part
        I = np.eye(d)
        Lsup = -1j * (np.kron(Heff, I) - np.kron(I, Heff.conj()))
        off = np.ones((d, d)) - np.eye(d)
        Lsup = Lsup - kappa * np.diag(off.ravel())
        w, V = np.linalg.eig(Lsup)
        Vi = np.linalg.inv(V)
        idx = np.arange(d) * (d + 1)
        Vd = V[idx]                       # rows of V on the diagonal entries
        for a, start in enumerate([0, d - 1]):
            c0 = Vi[:, start * (d + 1)]
            chunks = []
            m0 = 0
            while m0 <= nsteps:
                ts = (m0 + np.arange(min(4096, nsteps + 1 - m0))) * dt
                E = np.exp(np.outer(ts, w)) * c0[None, :]
                pops = (E @ Vd.T).real
                chunks.append(pops)
                m0 += len(ts)
                if pops[-1].sum() < tol:
                    break
            g = np.concatenate(chunks)
            S = g.sum(1)
            cut = np.nonzero(S < tol)[0]
            if len(cut):
                g = g[: cut[0] + 1]
            out["g"][a] = g
    for a in range(2):
        g = out["g"][a]
        S = g.sum(1)
        ftot = np.maximum(S[:-1] - S[1:], 0.0)
        rf = gamma * g[:, d - 1]; rb = gb * g[:, 0]
        wf = 0.5 * (rf[:-1] + rf[1:]); wb = 0.5 * (rb[:-1] + rb[1:])
        frac = np.where(wf + wb > 0, wf / np.maximum(wf + wb, 1e-300), 1.0)
        out["f"][a][0] = np.concatenate([[0.0], ftot * frac])
        out["f"][a][1] = np.concatenate([[0.0], ftot * (1 - frac)])
    out["dt"] = dt; out["d"] = d; out["sigma"] = sigma
    return out


def kernels_classical(d, sigma, dt=0.05, nsteps=40000, tol=1e-13):
    kb = math.exp(-sigma / d)
    L = np.zeros((d, d))   # column generator, tick link removed (loss)
    for i in range(d - 1):
        L[i + 1, i] += 1.0; L[i, i] -= 1.0
        L[i, i + 1] += kb; L[i + 1, i + 1] -= kb
    L[d - 1, d - 1] -= 1.0      # forward tick d -> 1
    L[0, 0] -= kb               # backward tick 1 -> d
    U = expm(L * dt)
    out = {"f": [[None, None], [None, None]], "g": [None, None]}
    for a, start in enumerate([0, d - 1]):
        p = np.zeros(d); p[start] = 1.0
        pops = [p.copy()]
        for m in range(nsteps):
            p = U @ p
            pops.append(p.copy())
            if m > 50 and p.sum() < tol:
                break
        g = np.array(pops)
        out["g"][a] = g
        S = g.sum(1)
        ftot = np.maximum(S[:-1] - S[1:], 0.0)
        rf = g[:, d - 1]; rb = kb * g[:, 0]
        wf = 0.5 * (rf[:-1] + rf[1:]); wb = 0.5 * (rb[:-1] + rb[1:])
        frac = np.where(wf + wb > 0, wf / np.maximum(wf + wb, 1e-300), 1.0)
        out["f"][a][0] = np.concatenate([[0.0], ftot * frac])
        out["f"][a][1] = np.concatenate([[0.0], ftot * (1 - frac)])
    out["dt"] = dt; out["d"] = d; out["sigma"] = sigma
    return out


def tick_stats(kern):
    """Forward-only renewal precision R0 = mu^2/var of the first-jump time from site 1."""
    f = kern["f"][0][0] + kern["f"][0][1]
    t = np.arange(len(f)) * kern["dt"]
    w = f.sum()
    mu = (t * f).sum() / w
    var = ((t - mu) ** 2 * f).sum() / w
    pb = kern["f"][0][1].sum() / max(w, 1e-300)
    return dict(mu=float(mu), var=float(var), R0=float(mu * mu / var), p_back=float(pb),
                missing=float(1 - w))


def nojump_super(d, sigma, gamma, kappa=0.0, J="kraw", Jk=None):
    """No-jump generator on vec(rho) (row-major) and the jump-rate vectors."""
    if Jk is None:
        Jk = couplings(d, J)
    H = np.zeros((d, d), complex)
    H[np.arange(d - 1), np.arange(1, d)] = Jk
    H += H.conj().T
    gb = gamma * math.exp(-sigma)
    rate = np.zeros(d); rate[d - 1] += gamma; rate[0] += gb
    Heff = H - 0.5j * np.diag(rate)
    I = np.eye(d)
    L = -1j * (np.kron(Heff, I) - np.kron(I, Heff.conj()))
    if kappa:
        off = np.ones((d, d)) - np.eye(d)
        L = L - kappa * np.diag(off.ravel())
    return L


def tick_moments(d, sigma, gamma, kappa=0.0, J="kraw", Jk=None, classical=False):
    """Exact mean, variance and backward probability of the first jump from site 1."""
    if classical:
        kb = math.exp(-sigma / d)
        L = np.zeros((d, d))
        for i in range(d - 1):
            L[i + 1, i] += 1.0; L[i, i] -= 1.0
            L[i, i + 1] += kb; L[i + 1, i + 1] -= kb
        L[d - 1, d - 1] -= 1.0; L[0, 0] -= kb
        r0 = np.zeros(d); r0[0] = 1
        tr = np.ones(d); idx1, idxd, gb, gf = 0, d - 1, kb, 1.0
    else:
        L = nojump_super(d, sigma, gamma, kappa, J, Jk)
        r0 = np.zeros(d * d, complex); r0[0] = 1
        tr = np.zeros(d * d); tr[np.arange(d) * (d + 1)] = 1
        idx1, idxd, gb, gf = 0, (d - 1) * (d + 1), gamma * math.exp(-sigma), gamma
    x1 = np.linalg.solve(L, r0)
    x2 = np.linalg.solve(L, x1)
    m1 = float(-(tr @ x1).real); m2 = float(2 * (tr @ x2).real)
    pback = float(-(gb * x1[idx1]).real)
    var = m2 - m1 * m1
    return dict(mu=m1, var=var, R0=m1 * m1 / var, p_back=pback)


def _laplace_F(d, sigma, gamma, kappa, Jk, s, classical=False):
    """F[a][b](s) = E[e^{-s tau}; first jump of type b | reset a] (exact)."""
    if classical:
        kb = math.exp(-sigma / d)
        L = np.zeros((d, d))
        for i in range(d - 1):
            L[i + 1, i] += 1.0; L[i, i] -= 1.0
            L[i, i + 1] += kb; L[i + 1, i + 1] -= kb
        L[d - 1, d - 1] -= 1.0; L[0, 0] -= kb
        starts = [0, d - 1]; i1, idd, gf, gb = 0, d - 1, 1.0, kb
        r0s = [np.eye(d)[i] for i in starts]
        A = L - s * np.eye(d)
    else:
        L = nojump_super(d, sigma, gamma, kappa, Jk=Jk)
        i1, idd, gf, gb = 0, (d - 1) * (d + 1), gamma, gamma * math.exp(-sigma)
        r0s = []
        for st in (0, d - 1):
            r = np.zeros(d * d, complex); r[st * (d + 1)] = 1; r0s.append(r)
        A = L - s * np.eye(d * d)
    X = np.linalg.solve(A, np.stack(r0s, 1))
    F = np.empty((2, 2))
    for a in range(2):
        F[a, 0] = float(-(gf * X[idd, a]).real)
        F[a, 1] = float(-(gb * X[i1, a]).real)
    return F


def counter_law(d, sigma, gamma=None, kappa=0.0, Jk=None, classical=False, h=0.02):
    """Exact asymptotic drift J and diffusion D of the tick counter (Markov-renewal large deviations:
    s(chi) solves rho(F(s) diag(e^chi, e^-chi)) = 1); returns J, D and R = J / 2D."""
    def rho(s, chi):
        F = _laplace_F(d, sigma, gamma, kappa, Jk, s, classical)
        M = F * np.array([math.exp(chi), math.exp(-chi)])[None, :]
        return float(np.max(np.abs(np.linalg.eigvals(M))))

    def s_of(chi):
        from scipy.optimize import brentq
        f = lambda s: rho(s, chi) - 1.0
        f0 = f(0.0)
        if f0 == 0:
            return 0.0
        step = 1e-8
        sgn = 1.0 if f0 > 0 else -1.0     # rho decreases in s: root lies at s > 0 if rho(0) > 1
        for _ in range(60):
            x = sgn * step
            if (f(x) > 0) != (f0 > 0):
                break
            step *= 2
        else:
            raise RuntimeError("no bracket")
        lo, hi = (0.0, x) if x > 0 else (x, 0.0)
        return brentq(f, lo, hi, xtol=1e-15, rtol=1e-14, maxiter=200)
    sp = [s_of(c) for c in (-2 * h, -h, 0.0, h, 2 * h)]
    J = (-sp[4] + 8 * sp[3] - 8 * sp[1] + sp[0]) / (12 * h)
    D2 = (-sp[4] + 16 * sp[3] - 30 * sp[2] + 16 * sp[1] - sp[0]) / (12 * h * h)
    D = D2 / 2
    return dict(J=J, D=D, R=J / (2 * D))


# ---------------------------------------------------------------- exact counter law

def joint_law(kern, nsteps_run, M=3000, full=False, Klo=-8, Khi=None, damp=30.0):
    """P[m, K] (and P[m, K, j] if full) at M uniform sample times on (0, T], T = nsteps_run*dt."""
    d = kern["d"]
    Npad = 1 << int(math.ceil(math.log2(2 * nsteps_run + 2)))
    c = damp / Npad
    r = np.exp(-c * np.arange(Npad))

    def ft(x):
        y = np.zeros(Npad); n = min(len(x), Npad); y[:n] = x[:n]
        return np.fft.fft(y * r)

    F = [[ft(kern["f"][a][b]) for b in range(2)] for a in range(2)]
    if full:
        G = [np.fft.fft(np.pad(kern["g"][a][:Npad], ((0, max(0, Npad - len(kern["g"][a]))), (0, 0)))
                        * r[:, None], axis=0) for a in range(2)]
    else:
        G = [ft(kern["g"][a].sum(1)) for a in range(2)]
    mean_rate = 1.0 / tick_stats(kern)["mu"]
    if Khi is None:
        Khi = int(nsteps_run * kern["dt"] * mean_rate * 1.15 + 12 * math.sqrt(nsteps_run * kern["dt"] * mean_rate + 1) + 10)
    NK = 1 << int(math.ceil(math.log2(Khi - Klo + 1)))
    samp = np.round(np.linspace(nsteps_run / M, nsteps_run, M)).astype(int)
    shape = (NK, M, d) if full else (NK, M)
    store = np.zeros(shape, complex)
    for k in range(NK):
        chi = 2 * math.pi * k / NK
        ep, em = np.exp(1j * chi), np.exp(-1j * chi)
        M00 = F[0][0] * ep; M01 = F[0][1] * em; M10 = F[1][0] * ep; M11 = F[1][1] * em
        det = (1 - M00) * (1 - M11) - M01 * M10
        Q0 = (1 - M11) / det; Q1 = M01 / det
        if full:
            pw = Q0[:, None] * G[0] + Q1[:, None] * G[1]
            pt = np.fft.ifft(pw, axis=0)[samp] / r[samp][:, None]
        else:
            pt = np.fft.ifft(Q0 * G[0] + Q1 * G[1])[samp] / r[samp]
        store[k] = pt
    # p_chi = sum_K P_K e^{i chi K}  ->  P_K = (1/NK) sum_k p_chi_k e^{-i chi_k K}
    P = np.fft.fft(store, axis=0).real / NK
    Ks = np.arange(NK); Ks = np.where(Ks > NK + Klo - 1, Ks - NK, Ks)   # wrap negatives
    order = np.argsort(Ks)
    P = P[order]; Ks = Ks[order]
    P = np.moveaxis(P, 0, 1)   # (M, NK[, d])
    return dict(P=np.clip(P, 0, None), K=Ks, t=samp * kern["dt"], raw_mass=float(P.sum() / M))


def analyse(kern, nsteps_run, M=3000, full=False):
    law = joint_law(kern, nsteps_run, M=M, full=full)
    P, K = law["P"], law["K"]
    sigma = kern["sigma"]
    Pk = P.sum(2) if full else P
    mass = Pk.sum(1)
    EK = (Pk * K[None, :]).sum(1) / mass
    VK = (Pk * K[None, :] ** 2).sum(1) / mass - EK ** 2
    res = dict(T=float(law["t"][-1]), mass_min=float(mass.min()), mass_max=float(mass.max()),
               EK=float(EK[-1]))
    res["NT_counter"] = math.exp(mi_rows(Pk))
    # entropy: sigma E[K] + Shannon of final (K[, site]) law (start is a pure state)
    last = P[-1] / P[-1].sum()
    res["Sigma"] = float(sigma * EK[-1] + ent(last))
    if full:
        res["NT_full"] = math.exp(mi_rows(P.reshape(P.shape[0], -1)))
    n2 = len(EK) // 2
    tt = law["t"]
    J = (EK[-1] - EK[n2]) / (tt[-1] - tt[n2]); D = 0.5 * (VK[-1] - VK[n2]) / (tt[-1] - tt[n2])
    res["J"] = float(J); res["D"] = float(D); res["R"] = float(J / (2 * D)) if D > 0 else float("inf")
    res["ceiling"] = F0 + math.sqrt(res["Sigma"] / (4 * math.pi))
    res["share"] = 4 * math.pi * max(res["NT_counter"] - F0, 0) ** 2 / res["Sigma"]
    return res



# ---------------------------------------------------------------- design (couplings, gamma)

def build_opt(x, d):
    """Coupling profile of the opt family: first three and last four links free, bulk through
    five knots (log scale); last entry log gamma."""
    J = np.empty(d - 1)
    J[:3] = x[:3]; J[-4:] = x[8:12]
    nb = d - 1 - 7
    if nb > 0:
        J[3:d - 5] = np.interp(np.linspace(0, 1, nb), np.linspace(0, 1, 5), x[3:8])
    return np.exp(J), math.exp(x[12])


def optimise_couplings(ds=(8, 16, 24, 32, 48, 64), sigma=12.0, log=print):
    from scipy.optimize import minimize

    def obj(x, d):
        Jk, g = build_opt(x, d)
        try:
            r = tick_moments(d, sigma, g, Jk=Jk)["R0"]
        except Exception:
            return 10.0
        return 10.0 if (not np.isfinite(r) or r <= 0) else -math.log(r)
    x = np.r_[np.log(np.full(12, 0.5)), math.log(1.3)]
    res_all = {}
    for d in ds:
        r1 = minimize(obj, x, args=(d,), method="Nelder-Mead",
                      options=dict(maxiter=3000 if d < 48 else 800, xatol=1e-4, fatol=1e-6))
        r2 = minimize(obj, r1.x, args=(d,), method="L-BFGS-B", options=dict(maxiter=200))
        r = r2 if r2.fun < r1.fun else r1
        if d > 8:
            x = r.x
        Jk, g = build_opt(r.x, d)
        res_all[str(d)] = dict(x=r.x.tolist(), J=Jk.tolist(), gamma=g, R0=math.exp(-r.fun))
        log(f"opt d={d} R0={math.exp(-r.fun):.1f}")
    return res_all


def coupling_set(d, family, opt):
    if family in ("kraw", "uniform"):
        return couplings(d, family)
    return np.array(opt[str(d)]["J"])


def best_gamma(d, sigma, family="kraw", opt=None, kappa=0.0, grid=None):
    Jk = coupling_set(d, family, opt)
    if grid is None:
        g0 = opt[str(d)]["gamma"] if family == "opt" else math.sqrt(d) / 2
        grid = g0 * np.logspace(-1, 1, 41)
    best = None
    for g in grid:
        try:
            st = tick_moments(d, sigma, float(g), kappa=kappa, Jk=Jk)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(st["R0"]) and (best is None or st["R0"] > best[1]["R0"]):
            best = (float(g), st)
    return best[0], best[1], Jk


def dt_for(d):
    return 0.005 if d >= 48 else 0.01


def classical_R(d, sigma):
    return d * math.tanh(sigma / (2 * d))


def qclock(d, sigma, family, opt, n_ticks, kappa=0.0, M=3000, full=False, dt=None):
    g, st, Jk = best_gamma(d, sigma, family, opt, kappa)
    if dt is None:
        if n_ticks < 100:
            dt = dt_for(d)
        else:
            dt = 0.04 if family == "opt" else 0.02
    steps = int(n_ticks * st["mu"] / dt)
    k = kernels_quantum(d, sigma, g, kappa=kappa, Jk=Jk, dt=dt, nsteps=steps + 2, tol=1e-14)
    res = analyse(k, steps, M=M, full=full)
    res.update(gamma=g, tick=st, n_ticks=n_ticks)
    return res, k, st


def cclock(d, sigma, n_ticks, M=3000, full=False, dt=0.05):
    k = kernels_classical(d, sigma, dt=dt, nsteps=10 ** 7, tol=1e-14)
    period = d / (1 - math.exp(-sigma / d))
    steps = int(n_ticks * period / dt)
    if steps > 600000:
        dt2 = dt * steps / 600000
        k = kernels_classical(d, sigma, dt=dt2, nsteps=10 ** 7, tol=1e-14)
        steps = 600000
    res = analyse(k, steps, M=M, full=full)
    res.update(R_exact=classical_R(d, sigma), n_ticks=n_ticks)
    return res


def _job(args):
    """One exact run; results are cached in cache_dir so an interrupted study resumes."""
    kind, kw, path = args
    if path and os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    try:
        from threadpoolctl import threadpool_limits
        lim = threadpool_limits(1)
    except ImportError:
        lim = None
    t0 = time.time()
    kw = dict(kw)
    if kind == "q":
        res, _, _ = qclock(**kw)
    else:
        res = cclock(**kw)
    res["seconds"] = time.time() - t0
    if path:
        with open(path + ".part", "w") as fh:
            json.dump(res, fh, default=float)
        os.replace(path + ".part", path)
    return res


def law_R(d, sigma, family, opt):
    g, st, Jk = best_gamma(d, sigma, family, opt)
    try:
        cl = counter_law(d, sigma, g, Jk=Jk)
        return cl["R"], g, st, "exact"
    except Exception:
        return st["R0"], g, st, "R0"


def run(out, quick=False, log=print, opt=None, procs=4):
    from multiprocessing import Pool
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {"prereg": "docs/research/BETTER_CLOCK_PREREG.md (commit 7d2ca55; amendments A1 7cda136, A2 1176797)"}
    if opt is None:
        opt = optimise_couplings(log=log)
    R["opt_couplings"] = opt
    nt = 60 if quick else 200
    fams = ["kraw", "opt"]
    kaps = [0, 0.01, 0.03, 0.1, 0.3, 1, 3]
    ns = [1, 2, 3, 5, 8, 13, 20, 35, 60, 100, 170, 300, 500, 800]
    jobs = {("H1", "classical"): ("c", dict(d=16, sigma=6.0, n_ticks=nt))}
    for fam in fams:
        jobs[("H1", fam)] = ("q", dict(d=16, sigma=6.0, family=fam, opt=opt, n_ticks=nt))
        for kap in kaps[1:]:
            jobs[("H4", fam, kap)] = ("q", dict(d=16, sigma=6.0, family=fam, opt=opt, n_ticks=nt, kappa=float(kap), M=2000))
        jobs[("H5", fam)] = ("q", dict(d=16, sigma=8.0, family=fam, opt=opt, n_ticks=5, M=3000, full=True))
        R0 = best_gamma(16, 8.0, fam, opt)[1]["R0"]
        for n in ns:
            if (quick and n > 300) or n > max(25 * R0, 300):
                break
            jobs[("H6", fam, n)] = ("q", dict(d=16, sigma=8.0, family=fam, opt=opt, n_ticks=n,
                                              M=3000 if n <= 500 else 4000, full=n <= 300))
    keys = list(jobs)
    cache = os.path.join(out, "runs")
    os.makedirs(cache, exist_ok=True)
    args = [(jobs[k][0], {kk: vv for kk, vv in jobs[k][1].items()},
             os.path.join(cache, "_".join(map(str, k)) + ".json")) for k in keys]
    # big runs first
    order = sorted(range(len(keys)), key=lambda i: -(keys[i][0] == "H6") * (keys[i][-1] if keys[i][0] == "H6" else 0))
    log(f"{len(keys)} exact runs on {procs} processes (cache {cache})")
    with Pool(procs) as pool:
        res_list = pool.map(_job, [args[i] for i in order], chunksize=1)
    results = {keys[i]: r for i, r in zip(order, res_list)}
    log(f"runs done ({time.time()-t0:.0f}s)")
    # H1
    c = results[("H1", "classical")]
    R["H1"] = {"classical": c}
    for fam in fams:
        q = results[("H1", fam)]
        q["pass_"] = bool(q["share"] >= 2 and c["share"] <= 1)
        R["H1"][fam] = q
        log(f"H1 {fam}: share {q['share']:.3f} NT {q['NT_counter']:.2f} ceiling {q['ceiling']:.2f}; classical {c['share']:.3f}")
    # H2 / H7 (tick moments; sigma = 12, backward ticks negligible)
    rows = []
    for d in ([8, 16] if quick else [8, 16, 32, 64]):
        row = dict(d=d, R_classical=classical_R(d, 12.0))
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(None)
        except ImportError:
            pass
        for fam in ["kraw", "uniform", "opt"]:
            if fam == "opt" and str(d) not in opt:
                continue
            g, st, _ = best_gamma(d, 12.0, fam, opt)
            row[f"R_{fam}"] = st["R0"]; row[f"gamma_{fam}"] = g
        rows.append(row)
        log(f"H2 {row}")
    h2 = {"rows": rows}
    for fam in ["kraw", "uniform", "opt"]:
        dd = np.array([r["d"] for r in rows if f"R_{fam}" in r], float)
        rr = np.array([r[f"R_{fam}"] for r in rows if f"R_{fam}" in r], float)
        h2[f"exponent_{fam}"] = float(np.polyfit(np.log(dd), np.log(rr), 1)[0])
    h2["pass_kraw"] = bool(0.7 <= h2["exponent_kraw"] <= 1.6 and all(r["R_classical"] <= 6.0 for r in rows))
    h2["descriptive_opt_in_band"] = bool(0.7 <= h2["exponent_opt"] <= 1.6)
    R["H2"] = h2
    r32 = [r for r in rows if r["d"] == 32]
    if r32:
        R["H7"] = dict(R_uniform=r32[0]["R_uniform"], R_kraw=r32[0]["R_kraw"],
                       pass_=bool(r32[0]["R_uniform"] < r32[0]["R_kraw"]))
    # H3 fixed budget: count from the exact asymptotic counter law N = F0 + sqrt(n R / 2 pi), n = budget/sigma
    budget = 2000.0
    sig_q = [1, 2, 3, 4, 6, 8, 11, 15, 20]
    sig_c = [0.25, 0.5, 1, 2, 4, 8]
    h3 = {}
    for fam in fams:
        h3[fam] = {}
        for d in ([8, 16] if quick else [8, 16, 32]):
            dq = []
            for s_ in sig_q:
                Rq, g, st, how = law_R(d, float(s_), fam, opt)
                NTb = F0 + math.sqrt(max(budget / s_ * Rq, 0) / (2 * math.pi))
                dq.append(dict(sigma=s_, R=Rq, how=how, gamma=g, NT_budget=NTb,
                               share_budget=4 * math.pi * (NTb - F0) ** 2 / budget))
            iq = int(np.argmax([x["NT_budget"] for x in dq]))
            h3[fam][str(d)] = dict(rows=dq, sigma_star=sig_q[iq], interior=bool(0 < iq < len(sig_q) - 1))
            log(f"H3 {fam} d={d}: sigma*={sig_q[iq]} " + " ".join(f"{x['sigma']}:{x['NT_budget']:.1f}" for x in dq))
        ks = [k for k in h3[fam]]
        stars = [h3[fam][k]["sigma_star"] for k in ks]
        h3[fam]["pass_q"] = bool(all(h3[fam][k]["interior"] for k in ks) and all(np.diff(stars) >= 0))
    hc = {}
    for d in ([8, 16] if quick else [8, 16, 32]):
        dc = [dict(sigma=s_, R=classical_R(d, s_), NT_budget=F0 + math.sqrt(budget / s_ * classical_R(d, s_) / (2 * math.pi)))
              for s_ in sig_c]
        ic = int(np.argmax([x["NT_budget"] for x in dc]))
        hc[str(d)] = dict(rows=dc, sigma_star=sig_c[ic])
    R["H3"] = dict(quantum=h3, classical=hc, budget=budget,
                   classical_smallest=bool(all(hc[k]["sigma_star"] == sig_c[0] for k in hc)))
    for fam in fams:
        R["H3"][f"pass_{fam}"] = bool(h3[fam]["pass_q"] and R["H3"]["classical_smallest"])
    # H4
    R["H4"] = {}
    for fam in fams:
        rows = []
        for kap in kaps:
            res = results[("H1", fam)] if kap == 0 else results[("H4", fam, kap)]
            rows.append(dict(kappa=kap, share=res["share"], NT=res["NT_counter"], R=res["R"], gamma=res["gamma"]))
        sh = [r["share"] for r in rows]
        R["H4"][fam] = dict(rows=rows, pass_=bool(all(np.diff(sh) <= 1e-9) and sh[-1] < 1))
        log(f"H4 {fam}: " + " ".join(f"{r['kappa']}:{r['share']:.3f}" for r in rows))
    # H5 / H6
    R["H5"] = {}; R["H6"] = {}
    for fam in fams:
        early = results[("H5", fam)]
        Rr = early["tick"]["R0"]
        curve = []
        for n in ns:
            if ("H6", fam, n) not in results:
                break
            res = results[("H6", fam, n)]
            row = dict(n=n, NT_counter=res["NT_counter"], R=res["R"], share=res["share"], ceiling=res["ceiling"])
            if "NT_full" in res:
                row["NT_full"] = res["NT_full"]
            curve.append(row)
        ratio_early = early["NT_full"] / early["NT_counter"]
        late = [r for r in curve if "NT_full" in r and math.sqrt(r["n"] / Rr) > 2]
        R["H5"][fam] = dict(R0=Rr, ratio_early=ratio_early, NT_full_early=early["NT_full"],
                            NT_counter_early=early["NT_counter"], late=late[:1], late_available=bool(late),
                            pass_=bool(ratio_early >= 3 and late and late[0]["NT_full"] / late[0]["NT_counter"] < 1.3))
        nn = np.array([r["n"] for r in curve], float); Ns = np.array([r["NT_counter"] for r in curve])
        loc = np.diff(np.log(Ns)) / np.diff(np.log(nn)); mid = np.sqrt(nn[1:] * nn[:-1])
        ee = loc[mid < Rr / 10]; le = loc[mid > 3 * Rr]
        big = curve[-1]
        ratio = big["NT_counter"] / (F0 + math.sqrt(big["n"] * Rr / (2 * math.pi)))
        R["H6"][fam] = dict(curve=curve, R0=Rr, local_exponents=loc.tolist(), mid_n=mid.tolist(),
                            early=ee.tolist(), late=le.tolist(), ratio_to_law=ratio, n_max=big["n"],
                            pass_=bool(len(ee) and ee.min() >= 0.8 and len(le) and le.min() >= 0.4
                                       and le.max() <= 0.6 and big["n"] > 3 * Rr and 0.85 <= ratio <= 1.15))
        log(f"H5 {fam}: early ratio {ratio_early:.2f}; H6 exps {np.round(loc, 2).tolist()} ratio {ratio:.3f}")
    R["runtime_s"] = time.time() - t0
    with open(os.path.join(out, "BC1_better_clock_sim.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    return R


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bc1_out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--couplings", help="JSON of optimised couplings (skip the optimisation)")
    a = ap.parse_args(argv)
    opt = None
    if a.couplings:
        with open(a.couplings) as fh:
            opt = json.load(fh)
    run(a.out, quick=a.quick, opt=opt, procs=a.procs, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
