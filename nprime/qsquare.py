"""Study Q1d: why the ideal quantum clock squares the prime clock constant.

Study Q1 found three constants that look related:

* primes (and every maximum-entropy gap law):  N_T / pi(N) -> e^{gamma - 1};
* the ideal d-level quantum clock read by the canonical phase measurement:
  ln N_T = 2(H_d - 1) - ln d, so N_T / d -> e^{2(gamma - 1)}.

This module checks the common origin and the two open items of the quantum-clock section.

Q1  Common origin. Q_d = H_d - 1 is the subentropy of the maximally mixed d-level state
    (Jozsa-Robb-Wootters 1994) and the mean entropy of the partition of a circle by d uniform
    random ticks. Three clocks are built from it, exactly at every d:
        random-tick clock (classical, maximally random ticks):  E ln N_T = Q_d
        Haar-random quantum clock (phase reading):              E ln N_T = ln d - Q_d -> 1 - gamma
        ideal quantum clock (phase reading):                      ln N_T = 2 Q_d - ln d
    and Q_d - ln d -> gamma - 1, the prime constant. The ideal clock's loss against Holevo is
    exactly twice the random-tick loss, ln d - ln N_T = 2 (ln d - Q_d).
Q2  Optimal reading. For the ideal clock every measurement can be taken covariant with rank-one
    seeds (Davies). Then the phase reading is optimal for a given d if and only if the
    inequality  Phi(b) <= sum_k lam_k |b_k|^2  holds for all unit b, with the exact multipliers
    lam_k = H_k + H_{d-1-k} - ln d. Equivalently, a log-Sobolev inequality
        D(|B|^2 || F_d) <= E(b) = sum_{j<k} |b_k - b_j|^2 / (k - j),
    where B(theta) = sum_k b_k e^{ik theta}, F_d is the Fejer density of the flat clock and E is a
    Dirichlet form on the energy ladder. Proven for d = 2; checked numerically here.
Q3  Quantum price of an instant. For counters with ticks of accuracy R and entropy sigma per
    tick, R <= C (e^{a sigma} - 1) implies Sigma >= (1/a) N ln N (1 + o(1)), and clocks with
    R >= c e^{a sigma} reach it. Exact renewal-counter numbers are computed here.

`nprime qsquare --out DIR [--quick] [--paper DIR]` writes results.json, figure and numbers.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from scipy.special import gammainc

GAMMA = 0.5772156649015329


def H(n: int) -> float:
    return float(sum(1.0 / k for k in range(1, n + 1)))


def Q(d: int) -> float:
    """Subentropy of I/d in nats: H_d - 1."""
    return H(d) - 1.0


# ----------------------------------------------------------------------------- Q1 common origin
def ideal_lnNT(d: int) -> float:
    return 2 * Q(d) - math.log(d)


def phase_mi(c, M=None) -> float:
    """I(t; theta) of a d-level clock with amplitudes c (complex) and the canonical phase reading."""
    c = np.asarray(c, complex)
    d = len(c)
    M = M or max(2048, 64 * d)
    f = np.abs(np.fft.fft(c, M)) ** 2
    f = f / f.mean()
    return float(np.mean(np.where(f > 0, f * np.log(np.maximum(f, 1e-300)), 0.0)))


def random_tick_entropy(d: int, samples: int, rng) -> tuple[float, float]:
    """Mean and s.e. of ln N_T for a clock whose d ticks are uniform on the circle."""
    u = np.sort(rng.random((samples, d)), axis=1)
    L = np.diff(np.concatenate([u, u[:, :1] + 1.0], axis=1), axis=1)
    h = -(L * np.log(L)).sum(1)
    return float(h.mean()), float(h.std() / math.sqrt(samples))


def haar_clock(d: int, samples: int, rng) -> tuple[float, float]:
    v = np.array([phase_mi(rng.normal(size=d) + 1j * rng.normal(size=d)) for _ in range(samples)])
    return float(v.mean()), float(v.std() / math.sqrt(samples))


def exp_origin(quick=False, seed=1):
    rng = np.random.default_rng(seed)
    ds = [2, 4, 16, 64] if quick else [2, 3, 4, 8, 16, 64, 256, 1024]
    rows = []
    for d in ds:
        rt, rts = random_tick_entropy(d, 20000 if quick else 200000, rng)
        hs = 100 if quick else (2000 if d <= 64 else 400)
        hc, hcs = haar_clock(d, hs, rng)
        rows.append(dict(d=d, Q=Q(d), lnd=math.log(d), ideal=ideal_lnNT(d), ideal_quad=phase_mi(np.ones(d)),
                         random_tick=rt, random_tick_se=rts, haar=hc, haar_se=hcs, haar_formula=math.log(d) - Q(d)))
    return dict(rows=rows, limits=dict(prime=GAMMA - 1, haar=1 - GAMMA, ideal_ratio=2 * (GAMMA - 1)))


# ----------------------------------------------------------------------------- Q2 optimal reading
def lam_closed(d: int) -> np.ndarray:
    return np.array([H(k) + H(d - 1 - k) - math.log(d) for k in range(d)])


def Phi(b, M):
    f = np.abs(np.fft.fft(b, M)) ** 2
    n = f.mean()
    return float(np.mean(np.where(f > 0, f * np.log(np.maximum(f, 1e-300) / n), 0.0)))


def lam_numeric(d: int, eps=1e-6) -> np.ndarray:
    M = 256 * d
    u = np.ones(d) / d
    out = []
    for k in range(d):
        p, q = u.copy(), u.copy()
        p[k] += eps
        q[k] -= eps
        out.append((Phi(np.sqrt(p), M) - Phi(np.sqrt(q), M)) / (2 * eps))
    return np.array(out)


def dirichlet(b) -> float:
    d = len(b)
    k = np.arange(d)
    D = np.abs(b[:, None] - b[None, :]) ** 2
    W = np.where(k[:, None] != k[None, :], 1.0 / np.maximum(np.abs(k[:, None] - k[None, :]), 1), 0.0)
    return float((D * W).sum() / 2)


def rel_entropy_to_fejer(b, M=None) -> float:
    b = np.asarray(b, complex)
    d = len(b)
    M = M or 64 * d
    th = (np.arange(M) + 0.5) / M * 2 * np.pi           # midpoints: F_d vanishes at the roots of unity
    E = np.exp(1j * np.outer(th, np.arange(d)))
    f = np.abs(E @ (b / np.linalg.norm(b))) ** 2
    F = np.abs(E.sum(1)) ** 2 / d
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(f > 0, f * np.log(f / F), 0.0)
    return float(r.mean())


def _margin_val(b, lam, M):
    B = np.fft.ifft(b, M) * M
    f = np.abs(B) ** 2
    n = f.mean()
    L = np.log(np.maximum(f, 1e-300) / n)
    v = np.mean(f * L) - np.sum(lam * np.abs(b) ** 2)
    g = np.fft.fft(L * B)[: len(b)] / M * 2 - 2 * lam * b
    return v, g


def max_margin(d: int, starts=30, steps=1500, seed=0) -> float:
    """max over unit b of Phi(b) - sum lam_k |b_k|^2 (<= 0 iff the phase reading is optimal)."""
    lam = lam_closed(d)
    M = 64 * d
    rng = np.random.default_rng(seed)
    best = -np.inf
    for s in range(starts):
        b = rng.normal(size=d) + 1j * rng.normal(size=d)
        if s % 3 == 0:
            b = np.sin(np.pi * (np.arange(d) + 1) / (d + 1)) + 0.1 * b
        b /= np.linalg.norm(b)
        m = 0
        for _ in range(steps):
            _, g = _margin_val(b, lam, M)
            g = g - np.real(np.vdot(b, g)) * b
            m = 0.9 * m + g
            b = b + 0.02 * m
            b /= np.linalg.norm(b)
        best = max(best, _margin_val(b, lam, M)[0])
    return float(best)


def covariant_povm_search(d: int, K: int, seed: int, steps=3000, near=False) -> float:
    """Best I(t; x, theta) over covariant POVMs with K rank-one seeds (columns of A unit vectors)."""
    rng = np.random.default_rng(seed)
    M = max(256, 64 * d)
    A = rng.normal(size=(K, d)) + 1j * rng.normal(size=(K, d))
    if near:
        A = 0.3 * A
        A[0] += 3
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    m = np.zeros_like(A)
    v = np.zeros(A.shape)

    def info(A):
        B = np.fft.ifft(A, M, axis=1) * M
        f = np.abs(B) ** 2
        n = f.mean(1, keepdims=True)
        L = np.log(np.maximum(f, 1e-300) / np.maximum(n, 1e-300))
        return (f * L).mean() * A.shape[0] / d, np.fft.fft(L * B, axis=1)[:, :d] / M * 2 / d

    for s in range(steps):
        _, G = info(A)
        G = G - np.real(np.sum(np.conj(A) * G, 0, keepdims=True)) * A
        m = 0.9 * m + 0.1 * G
        v = 0.999 * v + 0.001 * np.abs(G) ** 2
        A = A + 0.05 * (0.98 ** (s / 100)) * m / (np.sqrt(v / (1 - 0.999 ** (s + 1))) + 1e-9)
        A /= np.linalg.norm(A, axis=0, keepdims=True)
    return float(info(A)[0])


def exp_optimal(quick=False):
    ds_lam = [2, 3, 4, 6, 8] if quick else [2, 3, 4, 6, 8, 12, 16]
    lam_err = max(float(np.max(np.abs(lam_numeric(d) - lam_closed(d)))) for d in ds_lam)
    ds_m = [2, 3, 4, 8] if quick else [2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
    margins = {d: max_margin(d, starts=6 if quick else 30, steps=800 if quick else 1500) for d in ds_m}
    ds_p = [2, 3, 4] if quick else [2, 3, 4, 5, 6, 8]
    povm = {}
    for d in ds_p:
        best = max(covariant_povm_search(d, K, sd, steps=1200 if quick else 3000, near=bool(sd % 2))
                   for sd in range(2 if quick else 8) for K in (d, 2 * d))
        povm[d] = dict(search=best, closed=ideal_lnNT(d), excess=best - ideal_lnNT(d))
    # d = 2 analytic: Phi = <(1 + r cos)ln(1 + r cos)>, increasing in r, = 1 - ln 2 at r = 1
    r = np.linspace(0, 1, 201)
    th = (np.arange(4096) + 0.5) / 4096 * 2 * np.pi
    d2 = [float(np.mean((1 + x * np.cos(th)) * np.log(1 + x * np.cos(th)))) for x in r]
    return dict(lam_max_err=lam_err, margins=margins, povm=povm,
                d2_monotone=bool(np.all(np.diff(d2) >= -1e-12)), d2_end=d2[-1], d2_bound=1 - math.log(2))


# ----------------------------------------------------------------------------- Q3 quantum price
def NT_renewal(n: int, R: float, G=4000) -> float:
    """N_T of a counter with n renewal ticks of Gamma(shape R, mean 1) law, t uniform on [0, n]."""
    t = (np.arange(G) + 0.5) / G * n
    k = np.arange(n + 2)
    cdf = np.where(k[None, :] == 0, 1.0, gammainc(np.maximum(k[None, :], 1) * R, R * t[:, None]))
    P = cdf[:, :-1] - cdf[:, 1:]
    P[:, -1] = cdf[:, -2]
    P = np.clip(P, 0, None)
    P /= P.sum(1, keepdims=True)
    pr = P.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        I = np.sum(np.where(P > 0, P * np.log(P / pr), 0.0)) / G
    return math.exp(I)


def min_price(N: int) -> dict:
    """min over (n, R) of n ln R subject to N_T(n, R) >= N: a * Sigma for clocks with R = e^{a sigma}."""
    best = dict(aSigma=float("inf"))
    for n in sorted({max(1, N - 1), N, N + 1} | {int(N * f) for f in (1.1, 1.25, 1.5, 2, 3, 4, 6)}):
        lo, hi = 0.0, 40.0
        if NT_renewal(n, math.exp(hi)) < N:
            continue
        for _ in range(40):
            mid = (lo + hi) / 2
            if NT_renewal(n, math.exp(mid)) >= N:
                hi = mid
            else:
                lo = mid
        if n * hi < best["aSigma"]:
            best = dict(aSigma=n * hi, n=n, lnR=hi)
    best["N"] = N
    best["ratio_NlnN"] = best["aSigma"] / (N * math.log(N))
    return best


def exp_price(quick=False):
    Ns = [2, 4, 8] if quick else [2, 4, 8, 16, 32, 64]
    rows = [min_price(N) for N in Ns]
    meier_a = 1.31 / 4.0   # Meier et al. 2025: precision ~ n^1.31 with entropy per tick 4 ln n
    for r in rows:
        r["classical_4piN2"] = 4 * math.pi * r["N"] ** 2
        r["landauer"] = math.log(r["N"])
        r["meier_Sigma"] = r["aSigma"] / meier_a
    return dict(rows=rows, meier_a=meier_a)


# ----------------------------------------------------------------------------- figure, tex, run
def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    rows = res["origin"]["rows"]
    d = np.array([r["d"] for r in rows])
    a = ax[0]
    a.plot(d, [r["Q"] - r["lnd"] for r in rows], "k-", lw=1.2, label=r"$Q_d-\ln d$")
    a.errorbar(d, [r["random_tick"] - r["lnd"] for r in rows], yerr=[r["random_tick_se"] for r in rows],
               fmt="o", color="C0", ms=4, label="random ticks: $\\ln(N_T/d)$")
    a.plot(d, [r["ideal"] - r["lnd"] for r in rows], "s", color="C3", ms=4, label="ideal quantum: $\\ln(N_T/d)$")
    a.plot(d, [2 * (r["Q"] - r["lnd"]) for r in rows], "r--", lw=1, label=r"$2(Q_d-\ln d)$")
    a.errorbar(d, [r["haar"] for r in rows], yerr=[r["haar_se"] for r in rows], fmt="^", color="C2", ms=4,
               label="Haar quantum: $\\ln N_T$")
    a.plot(d, [r["haar_formula"] for r in rows], "g:", lw=1)
    for y, lab in ((GAMMA - 1, r"$\gamma-1$"), (2 * (GAMMA - 1), r"$2(\gamma-1)$"), (1 - GAMMA, r"$1-\gamma$")):
        a.axhline(y, color="0.6", lw=0.6)
        a.text(d[-1] * 1.15, y, lab, va="center", fontsize=8)
    a.set_xscale("log")
    a.set_xlabel("$d$")
    a.set_title("(a) one constant, three clocks")
    a.legend(fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.62))
    a = ax[1]
    ms = res["optimal"]["margins"]
    a.plot([int(k) for k in ms], [max(v, 1e-9) for v in ms.values()], "o-", color="C0", ms=4,
           label=r"$\max_b[\Phi(b)-\sum\lambda_k|b_k|^2]$")
    a.axhline(1.6e-6, color="0.5", ls=":", lw=0.8)
    a.text(2.1, 2.4e-6, "maximiser = flat state (quadrature error)", fontsize=7, color="0.4")
    a.set_yscale("log")
    a.set_xscale("log")
    a.set_xticks([2, 4, 8, 16, 32])
    a.set_xticklabels(["2", "4", "8", "16", "32"])
    a.minorticks_off()
    a.set_ylim(1e-9, 1e-2)
    a.set_xlabel("$d$")
    a.set_title("(b) phase reading: largest margin found")
    a.legend(fontsize=7)
    a = ax[2]
    pr = res["price"]["rows"]
    N = np.array([r["N"] for r in pr], float)
    Ng = np.geomspace(2, N[-1] * 1.5, 100)
    a.loglog(Ng, 4 * np.pi * Ng ** 2, "k-", lw=1, label=r"classical frontier $4\pi N^2$")
    a.loglog(N, [r["aSigma"] for r in pr], "o", color="C3", ms=4, label=r"exponential clocks: $a\,\Sigma$")
    a.loglog(Ng, Ng * np.log(Ng), "r--", lw=1, label=r"$N\ln N$")
    a.loglog(Ng, np.log(Ng), "g:", lw=1, label=r"Landauer floor $\ln N$")
    a.set_xlabel(r"instants $N_T$")
    a.set_ylabel("entropy (nats)")
    a.set_title("(c) the quantum price of an instant")
    a.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=160)
    plt.close(fig)


def write_tex(res, paper_dir):
    o = res["optimal"]
    pr = {r["N"]: r for r in res["price"]["rows"]}
    big = max(pr)
    dmax = max(int(k) for k in o["margins"])
    marg = max(o["margins"].values())
    pmax = max(int(k) for k in o["povm"])
    pex = max(v["excess"] for v in o["povm"].values())
    lines = [
        "% generated by `nprime qsquare --paper` from docs/results/Q1d_quantum_square.json",
        f"\\providecommand{{\\QSdMax}}{{{dmax}}}",
        f"\\providecommand{{\\QSMargin}}{{{_sci(marg)}}}",
        f"\\providecommand{{\\QSPovmD}}{{{pmax}}}",
        f"\\providecommand{{\\QSPovmExcess}}{{{_sci(pex)}}}",
        f"\\providecommand{{\\QSLamErr}}{{{_sci(o['lam_max_err'])}}}",
        f"\\providecommand{{\\QSPriceN}}{{{big}}}",
        f"\\providecommand{{\\QSPriceRatio}}{{{pr[big]['ratio_NlnN']:.2f}}}",
        f"\\providecommand{{\\QSPriceRatioSixteen}}{{{pr.get(16, pr[big])['ratio_NlnN']:.2f}}}",
        f"\\providecommand{{\\QSMeierA}}{{{res['price']['meier_a']:.2f}}}",
        f"\\providecommand{{\\QSMeierInv}}{{{1 / res['price']['meier_a']:.1f}}}",
    ]
    os.makedirs(os.path.join(paper_dir, "figs"), exist_ok=True)
    with open(os.path.join(paper_dir, "qsquare_numbers.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    figure(res, os.path.join(paper_dir, "figs", "fig_qsquare"))
    return os.path.join(paper_dir, "qsquare_numbers.tex")


def _sci(x: float) -> str:
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return f"{m:.1f}\\times10^{{{e}}}"


def run(out="qsquare", quick=False, log=print, paper=None):
    t0 = time.time()
    res = dict(study="Q1d quantum square", quick=quick)
    res["origin"] = exp_origin(quick)
    log(f"origin done {time.time() - t0:.0f} s")
    res["optimal"] = exp_optimal(quick)
    log(f"optimal reading done {time.time() - t0:.0f} s")
    res["price"] = exp_price(quick)
    log(f"price done {time.time() - t0:.0f} s")
    res["seconds"] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    figure(res, os.path.join(out, "fig_qsquare"))
    if paper:
        log(write_tex(res, paper))
    return res
