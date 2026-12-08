"""Study Q1c: the entropy price of making a distinguishable instant.

Study Q1 counts time as N_T = exp I(t; X_t), the number of instants a system can tell apart.
Here we ask what each additional instant costs in entropy.

  P1  steady clocks. In the long-history (Gaussian) regime a clock whose readout is a current
      with law N(Jt, 2Dt) has N_T = F(lam), lam^2 = J^2 T / 2D, where
          F(lam) = exp I(s; Y),  s ~ U[0, 1],  Y | s ~ N(lam s, s)
      is one universal function (F(0) = 1.14218, the unbiased-counter constant of Q1;
      F(lam) = lam / sqrt(2 pi) + O(1)). The unified thermodynamic-kinetic uncertainty relation
      (Vo, Van Vu, Hasegawa 2022) gives lam^2 <= Sigma^2 / (4 A f(Sigma/2A)^2), f = inverse of
      x tanh x, with equality for the uniformly biased walk. Hence the exact price frontier
          Sigma >= Sigma*(N_T, A) = 2 A u artanh(u),   u = F^-1(N_T) / sqrt(A),
      and over all activities Sigma >= 2 F^-1(N_T)^2 ~ 4 pi N_T^2.
  P2  transient clocks (relaxation, e.g. an hourglass). The finite-time TUR for arbitrary
      initial states (Liu, Gong, Ueda 2020) with the Clarke-Barron asymptotics gives
      N_T <= sqrt(e / 4 pi) exp(E_t ln Sigma_t / 2) <= sqrt(e Sigma_T / 4 pi): the constant can
      drop from 4 pi to 4 pi / e at most. Exact hourglass clocks are computed.
  P3  reset (Landauer). Returning a clock read at a random instant to its start dissipates at
      least H(Xbar) = ln N_T + E_t H(X_t) >= ln N_T nats; equal for complete records and for
      the minimum erasure of Page-Wootters records (von Neumann entropy = E = ln N_T).

Every number in the Q1c section ("The price of making an instant") of the paper comes from `run()`; `--quick` is a small version for CI.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, xlogy

from .quantity import _mi_rows, counter_NT, hb, record_NT_classical, record_NT_quantum, skellam_fft

FOUR_PI = 4 * math.pi


# ----------------------------------------------------------------------------- the universal function
def F(lam, G=1500, Ny=None):
    """N_T of the Gaussian clock Y_s ~ N(lam s, s), s uniform on [0, 1] (Gauss-Legendre in sqrt s)."""
    lam = float(lam)
    v, w = np.polynomial.legendre.leggauss(G)
    v, w = (v + 1) / 2, w / 2
    s, ws = v * v, w * 2 * v
    Ny = Ny or int(8001 + 16 * lam)
    y = np.linspace(-8.5, lam + 9.5, Ny)
    dy = y[1] - y[0]
    pbar = np.zeros_like(y)
    for si, wi in zip(s, ws):
        pbar += wi * np.exp(-(y - lam * si) ** 2 / (2 * si)) / math.sqrt(2 * math.pi * si)
    Hy = float(-(xlogy(pbar, pbar)).sum() * dy)
    Hc = 0.5 * math.log(2 * math.pi * math.e) - 0.5      # E_s 1/2 ln(2 pi e s), E ln s = -1
    return math.exp(Hy - Hc)


_TABLE = {}


def _table(lmax=None):
    """F on a grid of lam up to lmax (cached, extended on demand), for fast inversion."""
    top = float(lmax or 40.0)
    if "lam" not in _TABLE or _TABLE["lam"][-1] < top:
        lam = np.linspace(0, min(top, 10), 51)
        if top > 10:
            lam = np.concatenate([lam, np.arange(10.5, min(top, 40) + 0.5, 0.5)])
        if top > 40:
            lam = np.concatenate([lam, np.geomspace(41, top, max(4, int(25 * math.log(top / 41)) + 2))])
        old = dict(zip(_TABLE.get("lam", []), _TABLE.get("F", [])))
        _TABLE["lam"] = lam
        _TABLE["F"] = np.array([old.get(l, None) or F(l) for l in lam])
    return _TABLE["lam"], _TABLE["F"]


def F_inv(N, **kw):
    """Inverse of F: interpolation on the cached table, then a secant step on F itself."""
    lam, Fv = _table(math.sqrt(2 * math.pi) * N + 10)
    if N <= Fv[0]:
        return 0.0
    from scipy.interpolate import PchipInterpolator
    return float(PchipInterpolator(Fv, lam)(N))


def frontier(N, A, **kw):
    """Least entropy production (nats) for N_T = N with activity A (steady clocks, Gaussian regime)."""
    lam = F_inv(N, **kw)
    u = lam / math.sqrt(A)
    if u >= 1:
        return math.inf
    return 2 * A * u * math.atanh(u) if u > 0 else 0.0


def tkur(S, A):
    """Vo-Van Vu-Hasegawa bound on precision: S^2 / (4 A f(S / 2A)^2), f^-1(x) = x tanh x."""
    y = S / (2 * A)
    x = brentq(lambda x: x * math.tanh(x) - y, 0, 50 + y)
    return S * S / (4 * A * x * x)


# ----------------------------------------------------------------------------- P1 steady clocks
def exp_universal(quick=False):
    lams = [0, 0.5, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50] + ([] if quick else [100, 200])
    Fl = [dict(lam=l, F=F(l), lin=l / math.sqrt(2 * math.pi)) for l in lams]
    for r in Fl:
        r["offset"] = r["F"] - r["lin"]
    Ns = [1.2, 1.5, 2, 3, 4, 5, 10, 20, 30, 100] if not quick else [1.5, 2, 3, 10]
    price = []
    for N in Ns:
        lam = F_inv(N)
        d = 1e-3 * N
        marg = (2 * F_inv(N + d) ** 2 - 2 * F_inv(N - d) ** 2) / (2 * d)
        price.append(dict(N=N, lam=lam, Sigma_min=2 * lam * lam, asym=FOUR_PI * N * N, marginal=marg,
                          landauer=math.log(N), A_min=lam * lam))
    return dict(F=Fl, price=price, F0=F(0.0))


def exp_walks(quick=False):
    """Exact lattice walks against the frontier: N_T, Sigma, the TKUR value and F(sqrt(TKUR))."""
    us = [0.02, 0.1, 0.3, 0.6, 0.9]
    As = [30, 100, 1000] if quick else [30, 100, 300, 1000, 3000, 10000]
    rows = []
    for u in us:
        a, b = (1 + u) / 2, (1 - u) / 2
        for A in As:
            S = (a - b) * A * math.log(a / b)
            nt = counter_NT(a, b, A, G=800 if quick else 1500)
            C = tkur(S, A)
            rows.append(dict(u=u, A=A, Sigma=S, NT=nt, tkur=C, lam2=u * u * A, F_bound=F(math.sqrt(C)),
                             frontier=frontier(nt, A) if nt > 1.15 else 0.0))
    return rows


def _ring_generator(kp, km):
    d = len(kp)
    L = np.zeros((d, d))
    for i in range(d):
        L[(i + 1) % d, i] += kp[i]
        L[i, i] -= kp[i]
        L[(i - 1) % d, i] += km[i]
        L[i, i] -= km[i]
    w, v = np.linalg.eig(L)
    pi = np.real(v[:, np.argmin(abs(w))])
    pi = pi / pi.sum()
    return L, pi


def ring_clock(kp, km, T, G=300):
    """Exact N_T of a ring clock (any rates) that keeps its internal state and its winding count,
    started in its steady state; with its entropy production and activity over [0, T]."""
    kp, km = np.asarray(kp, float), np.asarray(km, float)
    d = len(kp)
    L, pi = _ring_generator(kp, km)
    flux = [pi[i] * kp[i] - pi[(i + 1) % d] * km[(i + 1) % d] for i in range(d)]
    J = flux[0]
    sig = sum(f * math.log(pi[i] * kp[i] / (pi[(i + 1) % d] * km[(i + 1) % d])) for i, f in enumerate(flux))
    act = float(sum(pi[i] * (kp[i] + km[i]) for i in range(d)))
    wid = 12 * math.sqrt(act * T + 1) + 20
    nmax, nmin = int(max(0, J * T) + wid), int(min(0, J * T) - wid)
    M = 1 << int(math.ceil(math.log2(nmax - nmin + 8)))
    th = 2 * np.pi * np.arange(M) / M
    ts = (np.arange(G) + 0.5) / G * T
    Ps = np.zeros((M, G, d), complex)
    for m, t_ in enumerate(th):
        Lt = L.astype(complex)
        Lt[0, d - 1] = kp[d - 1] * np.exp(1j * t_)       # crossing edge d-1 -> 0 counts +1
        Lt[d - 1, 0] = km[0] * np.exp(-1j * t_)
        w, V = np.linalg.eig(Lt)
        c = np.linalg.solve(V, pi.astype(complex))
        Ps[m] = (np.exp(np.outer(ts, w)) * c) @ V.T
    p = np.fft.fft(Ps, axis=0).real / M
    ns = np.arange(nmin, nmax + 1)
    P = np.clip(p[ns % M], 0, None).transpose(1, 0, 2).reshape(G, -1)
    return dict(NT=math.exp(_mi_rows(P)), Sigma=sig * T, A=act * T, J=J, d=d)


def exp_rings(quick=False, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    trials = 4 if quick else 14
    while len(rows) < trials * 3:
        d = int(rng.integers(2, 6))
        kp, km = rng.uniform(0.2, 2, d), rng.uniform(0.05, 1.5, d)
        L, pi = _ring_generator(kp, km)
        aff = abs(math.log(np.prod(kp) / np.prod(km)))
        if aff < 0.3:
            continue
        for T in ([50, 300] if quick else [50, 300, 1500]):
            r = ring_clock(kp, km, T, G=200 if quick else 300)
            if not r["NT"] >= 1.2:          # also drops a failed (nan) evaluation
                continue
            fr = frontier(r["NT"], r["A"])
            r.update(frontier=fr, ratio=r["Sigma"] / fr, ratio_inf=r["Sigma"] / (2 * F_inv(r["NT"]) ** 2))
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------- P2 relaxation clocks
def hourglass(n0, a, kT, G=1500):
    """n0 two-level particles, rate 1 out, e^-a back, all in at t = 0; the clock reads how many
    are out at a uniform instant in [0, kT]. Exact N_T (binomial rows), total entropy production
    (relative-entropy decrease, includes the system's own entropy) and activity."""
    T = kT
    qinf = 1 / (1 + math.exp(-a))
    kap = 1 + math.exp(-a)
    ts = (np.arange(G) + 0.5) / G * T
    q = qinf * (1 - np.exp(-kap * ts))
    n = np.arange(n0 + 1)
    lb = gammaln(n0 + 1) - gammaln(n + 1) - gammaln(n0 - n + 1)
    P = np.exp(lb[None, :] + xlogy(n[None, :], q[:, None]) + xlogy(n0 - n[None, :], 1 - q[:, None]))
    qT = qinf * (1 - math.exp(-kap * T))

    def D(x):
        return xlogy(x, x / qinf) + xlogy(1 - x, (1 - x) / (1 - qinf))
    S = n0 * (D(0.0) - D(qT))
    tt = np.linspace(0, T, 4001)
    qq = qinf * (1 - np.exp(-kap * tt))
    A = n0 * float(np.trapezoid((1 - qq) + math.exp(-a) * qq, tt))
    return dict(n0=n0, a=a, kT=kT, NT=math.exp(_mi_rows(P)), Sigma=float(S), A=A)


def hourglass_constant(a, T, G=20000):
    """Sigma / N_T^2 for an hourglass as n0 -> infinity (Clarke-Barron with binomial Fisher information)."""
    qinf = 1 / (1 + math.exp(-a))
    kap = 1 + math.exp(-a)
    t = (np.arange(G) + 0.5) / G * T
    q = qinf * (1 - np.exp(-kap * t))
    dq = qinf * kap * np.exp(-kap * t)
    lnN2 = 2 * math.log(T) + float(np.mean(np.log(dq * dq / (q * (1 - q))))) - math.log(2 * math.pi * math.e)
    qT = qinf * (1 - math.exp(-kap * T))
    S = -math.log(1 - qinf) - (xlogy(qT, qT / qinf) + xlogy(1 - qT, (1 - qT) / (1 - qinf)))
    return S / math.exp(lnN2)


def exp_relaxation(quick=False):
    grid = []
    for n0 in ([100, 1000] if quick else [100, 1000, 10000]):
        for a in [0.0, 1.0, 3.0]:
            for kT in [0.3, 1.0, 3.0]:
                r = hourglass(n0, a, kT, G=600 if quick else 1500)
                lam = F_inv(r["NT"])
                r["ratio_inf"] = r["Sigma"] / (2 * lam * lam)
                grid.append(r)
    consts = []
    for a in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]:
        c, T = min((hourglass_constant(a, T), T) for T in np.geomspace(0.01, 10, 120 if quick else 300))
        consts.append(dict(a=a, c=c, T=float(T)))
    # cheapest second instant among hourglasses
    best = None
    for n0 in ([20, 40] if quick else [8, 12, 16, 20, 25, 30, 40, 50, 60, 80]):
        for a in [0.0, 0.5, 1.0, 2.0]:
            for kT in np.geomspace(0.1, 5, 12 if quick else 30):
                r = hourglass(n0, a, kT, G=400 if quick else 800)
                if r["NT"] >= 2 and (best is None or r["Sigma"] < best["Sigma"]):
                    best = r
    return dict(grid=grid, constants=consts, best_second=best,
                bound_constant=FOUR_PI / math.e, steady_constant=FOUR_PI)


# ----------------------------------------------------------------------------- P3 reset / Landauer
def counter_reset(u, A, G=1500):
    a, b = (1 + u) / 2, (1 - u) / 2
    t = (np.arange(G) + 0.5) / G * A
    s = math.sqrt(A)
    P = np.array([skellam_fft(a, b, tt, int(-9 * s - 15), int(u * A + 9 * s + 15)) for tt in t])
    P = P / P.sum(1, keepdims=True)
    m = P.mean(0)
    Hbar = float(-(xlogy(m, m)).sum())
    return dict(u=u, A=A, Sigma=(a - b) * A * math.log(a / b), NT=math.exp(_mi_rows(P)), reset=Hbar)


def exp_reset(quick=False):
    rows = []
    for (u, A) in ([(0.1, 1e4), (0.3, 1e4)] if quick else [(0.1, 1e4), (0.3, 1e4), (0.3, 1e5), (0.9, 1e4)]):
        r = counter_reset(u, A)
        r.update(kind="optimal counter", lnNT=math.log(r["NT"]))
        rows.append(r)
    N = 1000
    for p in [0.1, 0.5, 1.0]:
        nt = record_NT_classical(N, p) if p < 1 else N + 1
        rows.append(dict(kind="classical records", N=N, p=p, NT=nt, lnNT=math.log(nt),
                         reset=math.log(nt) + N * hb(p) / 2, Sigma=None))
    for p in [0.1, 0.5]:
        nt = record_NT_quantum(300, p)
        rows.append(dict(kind="quantum records (coherent erasure)", N=300, p=p, NT=nt, lnNT=math.log(nt),
                         reset=math.log(nt), Sigma=None))
    x = 26
    for n in [10, 100, 1000]:
        rows.append(dict(kind="entropic-time cavity", n=n, NT=n + 1, lnNT=math.log(n + 1),
                         reset=n * math.log(x), Sigma=None))
    return rows


# ----------------------------------------------------------------------------- figure
def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.1))
    Ns = np.geomspace(1.16, 60, 40)
    fr = np.array([2 * F_inv(n) ** 2 for n in Ns])
    a = ax[0]
    a.plot(Ns, fr, color="k", lw=2, label=r"steady frontier $2F^{-1}(N_T)^2$")
    a.plot(Ns, FOUR_PI * Ns ** 2, ":", color="k", lw=1, label=r"$4\pi N_T^2$")
    a.plot(Ns, FOUR_PI / math.e * Ns ** 2, "--", color=GREY, lw=1, label=r"transient bound $(4\pi/e)N_T^2$")
    a.plot(Ns, np.log(Ns), color=GREEN, lw=2, label=r"Landauer reset $\ln N_T$")
    for r in res["walks"]:
        a.plot(r["NT"], r["Sigma"], "o", ms=3.5, color=BLUE, alpha=.8)
    for r in res["rings"]:
        a.plot(r["NT"], r["Sigma"], "s", ms=3.5, color=ORANGE, alpha=.8)
    for r in res["relaxation"]["grid"]:
        a.plot(r["NT"], r["Sigma"], "^", ms=3.5, color=RED, alpha=.8)
    a.plot([], [], "o", color=BLUE, label="biased walks (exact)")
    a.plot([], [], "s", color=ORANGE, label="random ring clocks (exact)")
    a.plot([], [], "^", color=RED, label="hourglasses (exact)")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1.1, 70); a.set_ylim(0.3, 3e5)
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    a.set_xticks([1.2, 2, 5, 10, 20, 50]); a.xaxis.set_major_formatter(ScalarFormatter())
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel(r"distinguishable instants $N_T$"); a.set_ylabel(r"entropy produced $\Sigma/k_B$")
    a.legend(fontsize=7, loc="upper left"); a.set_title("(a) the price of time", fontsize=10)
    b = ax[1]
    for r in res["walks"]:
        if r["frontier"] > 0 and math.isfinite(r["frontier"]):
            b.plot(r["A"], r["Sigma"] / r["frontier"], "o", color=BLUE, ms=4)
    for r in res["rings"]:
        b.plot(r["A"], r["ratio"], "s", color=ORANGE, ms=4)
    b.axhline(1, color="k", lw=1)
    b.set_xscale("log"); b.set_xlabel(r"activity $A$ (jumps)"); b.set_ylabel(r"$\Sigma/\Sigma^*(N_T,A)$")
    b.set_title("(b) exact clocks against the frontier", fontsize=10)
    c = ax[2]
    pr = res["universal"]["price"]
    xs = [p["N"] for p in pr]
    c.plot(xs, [p["marginal"] for p in pr], "o-", color="k", label=r"running: $d\Sigma^*/dN_T$")
    c.plot(xs, [8 * math.pi * x for x in xs], ":", color="k", label=r"$8\pi N_T$")
    c.plot(xs, [1 / x for x in xs], "o-", color=GREEN, label=r"reset: $d\ln N_T/dN_T = 1/N_T$")
    c.set_xscale("log"); c.set_yscale("log"); c.set_xlabel(r"$N_T$")
    c.xaxis.set_major_formatter(ScalarFormatter()); c.xaxis.set_minor_formatter(NullFormatter()); c.set_ylabel("nats per extra instant")
    c.legend(fontsize=7); c.set_title("(c) marginal price of one more instant", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------------- driver
def run(out="instant_price", quick=False, log=print, fig_path=None):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = dict(study="Q1c entropy price of making an instant", quick=quick)
    res["universal"] = exp_universal(quick); log(f"universal F done {time.time()-t0:.0f}s")
    res["walks"] = exp_walks(quick); log(f"walks done {time.time()-t0:.0f}s")
    res["rings"] = exp_rings(quick); log(f"rings done {time.time()-t0:.0f}s")
    res["relaxation"] = exp_relaxation(quick); log(f"relaxation done {time.time()-t0:.0f}s")
    res["reset"] = exp_reset(quick); log(f"reset done {time.time()-t0:.0f}s")
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    figure(res, fig_path or os.path.join(out, "fig_price.pdf"))
    return res


# ----------------------------------------------------------------------------- paper inputs
def write_tex(res, paper_dir):
    """price_numbers.tex for the Q1 paper (v1.3 section "The price of making an instant") and figs/fig7_making.pdf."""
    os.makedirs(os.path.join(paper_dir, "figs"), exist_ok=True)
    figure(res, os.path.join(paper_dir, "figs", "fig7_making.pdf"))
    U = res["universal"]
    pr = {round(p["N"], 3): p for p in U["price"]}
    offs = [r["offset"] for r in U["F"] if r["lam"] >= 50]
    walks = res["walks"]
    dev = max(abs(r["NT"] / r["F_bound"] - 1) for r in walks)
    over = max(r["NT"] / r["F_bound"] - 1 for r in walks)
    rings = res["rings"]
    rel = res["relaxation"]
    cmin = min(c["c"] for c in rel["constants"])
    b2 = rel["best_second"]
    rs = [r for r in res["reset"] if r["kind"] == "optimal counter"][0]
    m = {
        "FzeroP": f"{U['F0']:.5f}",
        "FOffset": f"{np.mean(offs):.2f}",
        "PriceOneHalf": f"{pr[1.5]['Sigma_min']:.1f}",
        "PriceTwo": f"{pr[2]['Sigma_min']:.1f}",
        "PriceThree": f"{pr[3]['Sigma_min']:.1f}",
        "PriceTen": f"{pr[10]['Sigma_min']:.0f}",
        "MargTen": f"{pr[10]['marginal']:.0f}",
        "WalkDev": f"{100 * dev:.1f}",
        "WalkOver": f"{100 * max(over, 0):.2f}",
        "RingCount": str(len(rings)),
        "RingMin": f"{min(r['ratio'] for r in rings):.3f}",
        "RingMax": f"{max(r['ratio'] for r in rings):.2f}",
        "HourConst": f"{cmin:.1f}",
        "HourTwo": f"{b2['Sigma']:.1f}",
        "HourTwoN": str(b2["n0"]),
        "HourTwoNT": f"{b2['NT']:.3f}",
        "HourMinRatio": f"{min(r['ratio_inf'] for r in rel['grid']):.2f}",
        "ResetCounterNT": f"{rs['NT']:.1f}",
        "ResetCounter": f"{rs['reset']:.2f}",
        "ResetCounterSigma": f"{rs['Sigma']:.0f}",
        "ResetCounterLn": f"{rs['lnNT']:.2f}",
    }
    with open(os.path.join(paper_dir, "price_numbers.tex"), "w") as f:
        f.write("% generated by nprime.instant_price.write_tex -- do not edit\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return m
