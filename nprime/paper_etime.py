"""Figures for the paper "Entropy-based time in a minimal cavity universe" (Nihal Vellaramkallingal Sulaiman).

``nprime etime-paper --out docs/paper/entropic-time/figs`` writes four vector PDFs in a light,
journal style (no watermark, no labels) from the same simulations as ``nprime etime``.
About 1.5 minutes.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import entropic_time as E
from . import entropic_next as X

C1, C2, C3, C4, K = "#1f77b4", "#d95f02", "#1b9e77", "#c2185b", "#222222"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "axes.linewidth": 0.7, "lines.linewidth": 1.3, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
    return plt


def _panel(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def fig1(path, D1, A1):
    """(a) history vs state entropy; (b) entropic-time spread vs n; (c) closed-form sharpness."""
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35))
    ax = axs[0]
    S, Pp = E.entropies(E.complete_graph(26), 0, 60)
    S8, P8 = E.entropies(E.cavity(8), 0, 60)
    t = np.arange(61)
    ax.plot(t, Pp, color=C1, label=r"history, $x=26$")
    ax.plot(t, S, color=C1, ls="--", label=r"state, $x=26$")
    ax.plot(t, P8, color=C2, label=r"history, $8^3$ lattice")
    ax.plot(t, S8, color=C2, ls="--", label=r"state, $8^3$ lattice")
    ax.set_xlabel("time units $n$"); ax.set_ylabel(r"entropy $/k_B$")
    ax.legend(loc="upper left"); _panel(ax, "(a)")
    ax = axs[1]
    n = np.array([r["n"] for r in D1["rows"]])
    ax.loglog(n, [r["rel_sd_tau"] for r in D1["rows"]], "o", ms=3, color=C2, label=r"entropic time $\tau$")
    ax.loglog(n, [r["rel_sd_coord"] for r in D1["rows"]], "^", ms=3, color=C1, label="Poisson clock")
    var = next(r for r in A1["rows"] if r["L"] == 6)["variance_per_event"]
    ax.loglog(n, np.sqrt(var / n) / D1["entropy_rate"], color=K, lw=0.9, label=r"$\sigma/(h\sqrt{n})$, Eq. (7)")
    ax.set_xlabel("events $n$"); ax.set_ylabel("relative spread")
    ax.legend(loc="upper right"); _panel(ax, "(b)")
    ax = axs[2]
    L = [r["sites"] for r in A1["rows"]]
    ax.semilogx(L, [r["spread_ratio"] for r in A1["rows"]], "o-", ms=3, color=C2, label=r"$\sigma/h$ (cubic cavity)")
    ax.axhline(1, color=C1, ls="--", lw=0.9, label="Poisson clock")
    ax.set_ylim(0, 1.1); ax.set_xlabel("number of places $x+1$"); ax.set_ylabel(r"spread $\times\sqrt{n}$")
    ax.legend(loc="center right"); _panel(ax, "(c)")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path); plt.close(fig)


def fig2(path, D2sims, D2):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axs[0]
    for (e, c) in ((0.05, C1), (0.1, C2), (0.2, C3)):
        A = D2sims[e]
        r = next(q for q in D2["rows"] if q["drive"] == e)
        ax.hist(A, bins=np.linspace(-8, 16, 97), histtype="step", density=True, color=c,
                label=rf"$e={e}$: $\sigma={r['entropy_production']:.4f}$")
    ax.axvline(0, color=K, lw=0.6)
    ax.set_xlabel(r"$a=\ln[P(\omega)/P(\tilde\omega)]$, $n=400$"); ax.set_ylabel("density")
    ax.legend(loc="upper right"); _panel(ax, "(a)")
    ax = axs[1]
    for (e, c) in ((0.05, C1), (0.1, C2), (0.2, C3)):
        xa, ya = D2sims[(e, "ft")]
        ax.plot(xa, ya, "o", ms=3, color=c, label=rf"$e={e}$")
    ax.plot([0, 6], [0, 6], color=K, ls="--", lw=0.8, label="slope 1")
    ax.set_xlabel("$a$"); ax.set_ylabel(r"$\ln[P(a)/P(-a)]$")
    ax.legend(loc="upper left"); _panel(ax, "(b)")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(path); plt.close(fig)


def fig3(path, D3c, G1):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35))
    ax = axs[0]
    for c, (name, S) in zip((C1, C2, C3, C4), D3c["curves"].items()):
        ax.plot(S, "o-", ms=2, color=c, label=name.replace("baker map", "baker").replace("cat map ", "cat "))
    ax.axhline(D3c["top"], color=K, ls=":", lw=0.7)
    ax.set_xlabel("steps"); ax.set_ylabel(r"coarse-grained entropy $/k_B$")
    ax.legend(loc="upper left", fontsize=6.5); _panel(ax, "(a)")
    ax = axs[1]
    sp = np.array(G1["largest"]["spectrum"])
    i = np.arange(1, len(sp) + 1)
    ax.plot(i, sp, "o", ms=2, color=C2, label=r"$\lambda_i$")
    ax.plot(i, -sp[::-1], "x", ms=2.5, color=C1, label=r"$-\lambda_{4N+1-i}$")
    ax.axhline(0, color=K, lw=0.5)
    ax.set_xlabel("index $i$"); ax.set_ylabel("Lyapunov exponent")
    ax.legend(loc="upper right"); _panel(ax, "(b)")
    ax = axs[2]
    nn = np.array([r["n"] for r in G1["rows"]]); h = np.array([r["h_ks"] for r in G1["rows"]])
    ax.plot(nn, h / nn, "o-", ms=3, color=C3, label=r"$h_{KS}/N$, $\rho=0.4$")
    d = [r["density"] for r in G1["density_rows"]]
    ax2 = ax.twiny()
    ax2.plot(d, [r["h_per_particle"] for r in G1["density_rows"]], "s--", ms=3, color=C4, label=r"$h_{KS}/N$ vs $\rho$, $N=12$")
    ax2.set_xlabel(r"density $\rho$", color=C4); ax2.tick_params(axis="x", colors=C4, labelsize=7)
    ax.set_xlabel("particles $N$"); ax.set_ylabel(r"$h_{KS}$ per particle")
    ax.set_ylim(0, 4)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.5); _panel(ax, "(c)")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(path); plt.close(fig)


def fig4(path, A2, Q1):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axs[0]
    for r, c in zip([q for q in A2["rows"] if q["x"] in (2, 4, 8)], (C1, C2, C3)):
        n = np.arange(1, len(r["coherent_curve"]) + 1)
        ax.plot(n, r["coherent_curve"], color=c, label=rf"no records, $d={r['x'] + 1}$")
        ax.axhline(r["ln_x_plus_1"], color=c, lw=0.5, ls=":")
    n = np.arange(1, 41)
    ax.plot(n, np.log(n + 1), color=K, ls="--", label=r"records: $\ln(N+1)$")
    ax.set_xlabel("ticks $N$"); ax.set_ylabel(r"$E(\Psi)/k_B$")
    ax.set_ylim(0, 5.2)
    ax.legend(loc="upper left", ncol=2, fontsize=6.8); _panel(ax, "(a)")
    ax = axs[1]
    for r, c in zip(Q1["rows"], (C1, C2, C3, C4)):
        e = np.array(r["eps"], float); e[e == 0] = 3e-4
        ax.semilogx(e, r["distinguishable_ticks"], "o-", ms=3, color=c, label=f"$M={r['M']}$")
    ax.axhline(Q1["N"] + 1, color=K, ls="--", lw=0.8)
    ax.set_xlabel(r"record strength $\varepsilon$ (left point: $\varepsilon=0$)"); ax.set_ylabel(r"$e^{E}$ (distinguishable ticks)")
    ax.legend(loc="center left"); _panel(ax, "(b)")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(path); plt.close(fig)


def run(out, log=print):
    os.makedirs(out, exist_ok=True)
    J = lambda n: os.path.join(out, n)
    log("D1"); D1, _ = E.d1_no_clock()
    A1 = X.a1_closed_form()
    fig1(J("fig1_history_clock.pdf"), D1, A1)
    log("D2"); D2, B = E.d2_direction()
    fig2(J("fig2_direction.pdf"), B["sims"], D2)
    log("D3/G1"); _, D3c = E.d3_chaos()
    G1 = X.g1_gas(log=log)
    fig3(J("fig3_chaos_gas.pdf"), D3c, G1)
    log("A2/Q1"); A2 = X.a2_quantum_any_x(); Q1 = X.q1_many_body(log=log)
    fig4(J("fig4_quantum.pdf"), A2, Q1)
    return dict(D1=D1, A1=A1, D2=D2, G1=G1, A2=A2, Q1=Q1)
