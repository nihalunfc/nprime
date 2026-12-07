"""Figures for study B1 (Bose and Saha counting in the integers). ``nprime bosesaha`` calls ``make``."""
from __future__ import annotations

import math
import os

import numpy as np

from .bosesaha import PR, condensed_mean, fd_fit, fit_c

BLUE, ORANGE, GREEN, RED, INK, MUTED = "#338ced", "#e76624", "#00a888", "#eb6263", "#1d1d1f", "#8a8a8e"
C2 = 0.6601618158468695739  # twin-prime constant; N_k(x) ~ (1/(4 C2)) Y log Y in the condensed phase


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#e6e6e9",
                         "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2})
    return plt


def _mark(fig, ax):
    fig.text(0.995, 0.005, "N Prime · nihalsulaiman.com", ha="right", va="bottom", fontsize=6, color=MUTED, alpha=0.6)


def make(raw, R, E, sdat, out):
    plt = _style()
    os.makedirs(out, exist_ok=True)
    xs = sorted(raw)
    X = xs[-1]
    S = raw[X]
    N = S["N"].astype(float)
    L = math.log(math.log(X))
    c = fit_c(N, X, int(2 * L) + 7)
    files = []

    # b01 Bose-Einstein occupancy at the Hagedorn point
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ps = np.array(PR, float)
    m = S["sumnu"].sum(0) / (X - 1)
    m2 = S["sumnu2"].sum(0) / (X - 1)
    var = m2 - m ** 2
    pp = np.linspace(2, 100, 300)
    ax[0].loglog(pp, 1 / (pp - 1), color=MUTED, lw=1.5, label="Bose–Einstein  1/(p−1)")
    ax[0].loglog(ps, m, "o", color=BLUE, ms=6, label=f"mean exponent of p, n ≤ {X:.0e}")
    ax[0].set_xlabel("prime p (energy level log p)"); ax[0].set_ylabel("mean occupation ⟨ν_p⟩")
    ax[0].legend(fontsize=8); ax[0].set_title("Occupation of each prime level", fontsize=10)
    ax[1].loglog(pp, (1 / (pp - 1)) * (1 + 1 / (pp - 1)), color=MUTED, lw=1.5, label="bosons  n̄(1+n̄)")
    ax[1].loglog(pp, 1 / (pp - 1), color=MUTED, lw=1, ls=":", label="classical (Poisson)  n̄")
    ax[1].loglog(ps, var, "o", color=ORANGE, ms=6, label="variance of ν_p (data)")
    ax[1].set_xlabel("prime p"); ax[1].set_ylabel("variance"); ax[1].legend(fontsize=8)
    ax[1].set_title("Fluctuations are bosonic (bunched)", fontsize=10)
    _mark(fig, ax[0]); fig.tight_layout(); f = os.path.join(out, "b01_bose_occupancy.png"); fig.savefig(f); plt.close(fig); files.append(f)

    # b02 condensation into p = 2
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ks = np.array([k for k in range(1, 40) if N[k] >= 100])
    nu2 = S["sumnu"][ks, 0] / N[ks]
    odd = (S["hj"][ks] * np.arange(S["hj"].shape[1])).sum(1) / N[ks]
    ax.plot(ks, nu2, "-o", color=BLUE, ms=5, label="factors of 2 (ground level)")
    ax.plot(ks, odd, "-s", color=ORANGE, ms=5, label="odd prime factors (excited levels)")
    ax.axvline(2 * L, color=RED, lw=1.2, ls="--")
    ax.text(2 * L + 0.2, ax.get_ylim()[1] * 0.92 if False else max(nu2) * 0.9, f"k = 2 log log x = {2*L:.2f}", color=RED, fontsize=9)
    ax.set_xlabel("k = Ω(n), number of prime factors with multiplicity")
    ax.set_ylabel(f"mean count among n ≤ {X:.0e} with Ω(n) = k")
    ax.set_title("Integers with many prime factors condense into powers of 2", fontsize=10)
    ax.legend(fontsize=9)
    _mark(fig, ax); fig.tight_layout(); f = os.path.join(out, "b02_condensation.png"); fig.savefig(f); plt.close(fig); files.append(f)

    # b03 excited-level occupation vs the condensed-phase law 2/(p-2)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for p, col, mk in [(3, BLUE, "o"), (5, ORANGE, "s"), (7, GREEN, "^")]:
        t = PR.index(p)
        ax.plot(ks, S["sumnu"][ks, t] / N[ks], mk, color=col, ms=5, label=f"p = {p} (data)")
        kk = ks[ks >= 2 * L]
        ax.plot(kk, [condensed_mean(p, X / 2 ** k, c) for k in kk], "-", color=col, lw=1.4)
        ax.axhline(2 / (p - 2), color=col, lw=1, ls=":")
        ax.text(ks[0] + 0.1, 2 / (p - 2) + 0.03, f"2/(p−2) = {2/(p-2):.3g}", color=col, fontsize=8)
    ax.axvline(2 * L, color=RED, lw=1.2, ls="--")
    ax.set_xlabel("k = Ω(n)"); ax.set_ylabel("mean exponent of p")
    ax.set_title("Excited levels saturate: Bose–Einstein law with fugacity 2 (lines: theory)", fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    _mark(fig, ax); fig.tight_layout(); f = os.path.join(out, "b03_excited_levels.png"); fig.savefig(f); plt.close(fig); files.append(f)

    # b04 data collapse in Y = x / 2^k
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    cols = [BLUE, ORANGE, GREEN, RED, "#7a5af5", "#444", "#b0892b", MUTED]
    for j, x in enumerate(xs):
        Sx = raw[x]; Nx = Sx["N"].astype(float); Lx = math.log(math.log(x))
        kx = np.array([k for k in range(1, 40) if Nx[k] >= 200 and k >= 2 * Lx + 4])
        ax.semilogx(x / 2.0 ** kx, Sx["sumnu"][kx, 1] / Nx[kx], "o", ms=4, color=cols[j % len(cols)], label=f"x = {x:.3g}")
    Yg = np.logspace(1.5, 12, 200)
    ax.semilogx(Yg, [condensed_mean(3, y, c) for y in Yg], color=INK, lw=1.2, label=f"theory (c = {c:.2f} fitted on counts)")
    ax.axhline(2, color=MUTED, ls=":", lw=1); ax.text(Yg[-1], 2.02, "limit 2", ha="right", fontsize=8, color=MUTED)
    ax.set_xlabel("Y = x / 2^k  (the only scale left)"); ax.set_ylabel("mean exponent of 3, given Ω(n) = k")
    ax.set_title("Deep in the condensed phase, all x fall on one curve of Y = x/2^k", fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    _mark(fig, ax); fig.tight_layout(); f = os.path.join(out, "b04_collapse.png"); fig.savefig(f); plt.close(fig); files.append(f)

    # b05 Saha ladder of the integers
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    kr = np.array([k for k in range(1, 40) if N[k + 1] >= 50])
    ax.plot(kr, N[kr + 1] / N[kr], "o", color=BLUE, ms=6, label="N_{k+1}(x) / N_k(x)  (data)")
    kk = np.linspace(1, kr[-1], 200)
    ax.plot(kk, L / kk, color=ORANGE, lw=1.4, label="thermal (Poisson) ratio  log log x / k")
    kc = kr[kr >= 2 * L]
    from .bosesaha import A_shape
    th = [A_shape(X / 2 ** (k + 1), c) / A_shape(X / 2 ** k, c) for k in kc]
    ax.plot(kc, th, color=GREEN, lw=1.6, label="condensed: A(Y/2)/A(Y), A ~ Y(log Y + 2 log 2 log log Y + c)/(4C₂)")
    ax.axhline(0.5, color=MUTED, ls=":", lw=1); ax.text(kr[-1], 0.52, "Boltzmann factor of the ground level = ½", ha="right", fontsize=8, color=MUTED)
    ax.axvline(2 * L, color=RED, lw=1.2, ls="--")
    ax.set_ylim(0, 2); ax.set_xlabel("ionisation stage k = Ω(n)"); ax.set_ylabel("population ratio of stage k+1 to k")
    ax.set_title(f"A Saha ladder for the integers (n ≤ {X:.0e})", fontsize=10)
    ax.legend(fontsize=8)
    _mark(fig, ax); fig.tight_layout(); f = os.path.join(out, "b05_saha_ladder.png"); fig.savefig(f); plt.close(fig); files.append(f)

    # b06 Fermi sea of squarefree integers
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    seq = ["#cfe3fb", "#9fc6f5", "#6fa9ee", "#338ced", "#1f6cc0", "#155192", "#0c3767"]
    kk = [k for k in range(2, 10) if S["Nsq"][k] >= 500][:7]
    for j, k in enumerate(kk):
        f_ = S["occsq"][k] / S["Nsq"][k]
        fit = fd_fit(PR, f_)
        ax.semilogx(ps, f_, "o", ms=4, color=seq[j])
        if fit:
            ax.semilogx(pp, 1 / ((pp / fit["P"]) ** fit["beta"] + 1), color=seq[j], lw=1.2,
                        label=f"ω = {k}: μ = log {fit['P']:.2g}, β = {fit['beta']:.2f}")
    ax.set_xlabel("prime p (energy log p)"); ax.set_ylabel("P(p divides n)")
    ax.set_title("Squarefree integers fill a Fermi sea (dots: data, lines: Fermi–Dirac fit)", fontsize=10)
    ax.legend(fontsize=7)
    _mark(fig, ax); fig.tight_layout(); f = os.path.join(out, "b06_fermi_sea.png"); fig.savefig(f); plt.close(fig); files.append(f)

    if "B4" in R:
        B = R["B4"]; rows = B["rows"]
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        j = np.array([r["j"] for r in rows]); ex = np.array([r["exact"] for r in rows]); be = np.array([r["BE"] for r in rows])
        ax.semilogy(j, be, color=MUTED, lw=1.5, label=f"Bose–Einstein 1/(e^(βj) − 1), β = π/√(6n) = {B['beta']:.4f}")
        ax.semilogy(j, ex, "o", ms=3.5, color=GREEN, label=f"exact mean count of part j, partitions of n = {B['n']}")
        ax.set_xlabel("part size j (energy level)"); ax.set_ylabel("mean number of parts equal to j")
        ax.set_title("Bose's counting is partition counting (Auluck–Kothari 1946)", fontsize=10)
        ax.legend(fontsize=8)
        _mark(fig, ax); fig.tight_layout(); f = os.path.join(out, "b07_partitions.png"); fig.savefig(f); plt.close(fig); files.append(f)

    if sdat is not None:
        # s01 NIST tests
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
        from .bosesaha import _isprime
        A = sdat["A"]
        keys = np.unique(A[:, 1]).astype(int)
        v = np.array([A[A[:, 1] == q, 2].mean() for q in keys])
        alk = {3, 11, 19, 29, 37, 47, 55, 69, 79, 87}
        for q, val in zip(keys, v):
            if q in alk:
                ax[0].bar(q, val, color=RED, width=0.8)
            else:
                ax[0].bar(q, val, color=BLUE if _isprime(int(q)) else "#c9c9ce", width=0.8)
        ax[0].set_xlabel("electrons in the ion before ionisation"); ax[0].set_ylabel("mean log-energy residual")
        ax[0].set_title("NIST: 5,584 energies. Red = one past a closed shell", fontsize=10)
        from matplotlib.patches import Patch
        ax[0].legend(handles=[Patch(color=RED, label="alkali-like (7 of 10 are prime)"), Patch(color=BLUE, label="other prime counts"),
                              Patch(color="#c9c9ce", label="composite counts")], fontsize=7)
        d = np.arange(1, 10)
        ax[1].bar(d - 0.18, sdat["obsd"], width=0.36, color=BLUE, label="NIST ionisation energies")
        ax[1].bar(d + 0.18, sdat["ben"], width=0.36, color="#c9c9ce", label="Benford log10(1+1/d)")
        ax[1].set_xlabel("first digit"); ax[1].set_ylabel("share"); ax[1].legend(fontsize=8)
        ax[1].set_title("First digits follow Benford (not a prime effect)", fontsize=10)
        _mark(fig, ax[0]); fig.tight_layout(); f = os.path.join(out, "s01_nist_tests.png"); fig.savefig(f); plt.close(fig); files.append(f)
    return files
