"""Figures and number macros for the paper "The entropy deficit of prime gaps: the Hardy-Littlewood limit
in the even-gap normalisation, a three-point model of its slow approach, and exact counts to 10^30"
(Nihal Vellaramkallingal Sulaiman).

``nprime gapentropy-paper --results docs/results/T1c_gap_entropy.json --out docs/paper/gap-entropy``
writes figs/*.pdf and numbers.tex from the stored results (seconds; the windows themselves come from
``nprime gapentropy``, about 25 minutes on 4 cores).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from . import gapentropy as ge

LN2 = math.log(2)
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
    ax.text(-0.15, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def _hgeo(m):
    """Entropy (nats) of the geometric law on {1,2,...} with mean m."""
    return m * math.log(m) - (m - 1) * math.log(m - 1)


def kerr_model_curve(Ls, plist, Dn):
    """First-order model in the all-integer normalisation, minus kappa (nats)."""
    kappa = Dn + math.log(2)
    out = []
    for L in Ls:
        gmax = int(60 * L) + 200
        gmax += gmax % 2
        s = ge.singular_even(gmax, plist)
        g = np.arange(2, gmax + 1, 2)
        P = s[g] * np.exp(-g / L); P /= P.sum()
        mu = float((g * P).sum())
        out.append(ge.deficit(P, g.astype(float)) + _hgeo(mu) - _hgeo(mu / 2) - kappa)
    return np.array(out)


def run(results="docs/results/T1c_gap_entropy.json", out="docs/paper/gap-entropy"):
    R = json.load(open(results))
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    plt = _plt()
    Dn = float(R["D"]["nats"]); Db = Dn / LN2
    lo, hi = R["low_windows"], R["windows"]

    # ---------------- Fig 1: deficit vs x
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axs[0]
    k_lo = [r["k"] for r in lo]; k_hi = [r["k"] for r in hi]
    ax.plot(k_lo, [r["deficit_bits"] for r in lo], "o", color=K, ms=3.5, label="primes (exact sieve)")
    ax.errorbar(k_hi, [r["deficit_bits"] for r in hi], yerr=[2 * r["se_bits"] for r in hi], fmt="s", color=K, ms=3.5,
                capsize=1.5, label="primes (sieve + BPSW)")
    kk = k_lo + k_hi
    ax.plot(kk, [r["refined_model_bits"] for r in lo + hi], "-", color=C3, label="three-point model (no fit)")
    ax.plot(kk, [r["first_order_model_bits"] for r in lo + hi], "--", color=C1, label="first-order HL model")
    ax.axhline(Db, color=C2, lw=1, ls=":")
    ax.text(4.2, Db - 0.0035, r"$D=0.10041\ldots$ bits", color=C2, fontsize=8)
    ax.set_xlabel(r"window $[10^k,10^k+W)$, $k$"); ax.set_ylabel(r"deficit $\Delta$ (bits per gap)")
    ax.set_ylim(0.06, 0.105); ax.legend(loc="lower right", fontsize=6.8)
    _panel(ax, "(a)")
    ax = axs[1]
    res = [(r["deficit_bits"] - r["refined_model_bits"]) * 1e3 for r in hi]
    res1 = [(r["deficit_bits"] - r["first_order_model_bits"]) * 1e3 for r in hi]
    ax.errorbar(k_hi, res, yerr=[2e3 * r["se_bits"] for r in hi], fmt="s", color=C3, ms=3.5, capsize=1.5,
                label="primes − three-point model")
    ax.plot(k_hi, res1, "^", color=C1, ms=4, label="primes − first-order model")
    ax.axhline(0, color=K, lw=0.6)
    ax.set_xlabel(r"$k$"); ax.set_ylabel(r"residual ($10^{-3}$ bits)")
    ax.legend(loc="upper left", fontsize=6.8)
    _panel(ax, "(b)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "figs", "fig1_deficit.pdf")); plt.close(fig)

    # ---------------- Fig 2: approach of the first-order model, and the all-integer normalisation
    plist = ge._sieve(10**7)
    mf = R["model_first"]
    L = np.array([r["L"] for r in mf], float); gap = Dn - np.array([r["deficit_nats"] for r in mf])
    m = L >= 1000
    a, b = np.linalg.lstsq(np.vstack([np.log(L[m]) / L[m], 1 / L[m]]).T, gap[m], rcond=None)[0]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axs[0]
    ax.loglog(L, gap / LN2, "o", color=C1, ms=3, label=r"$D-\Delta_1(L)$")
    ax.loglog(L[m], (a * np.log(L[m]) + b) / L[m] / LN2, "-", color=K, lw=0.9,
              label=rf"v1.0 fit $({a:.3f}\ln L{b:+.2f})/L$ (see Fig. 4)")
    ax.axvspan(math.log(1e4), math.log(1e30), color=C2, alpha=0.12, lw=0)
    ax.text(12, 3e-5, "range of\nthe data", color=C2, fontsize=7.5)
    ax.set_xlabel(r"scale $L$ (mean gap)"); ax.set_ylabel("distance to the limit (bits)")
    ax.legend(fontsize=7)
    _panel(ax, "(a)")
    ax = axs[1]
    Ls = np.unique(np.round(np.logspace(np.log10(15), 5, 40)))
    kc = kerr_model_curve(Ls, plist, Dn)
    ax.semilogx(Ls, kc * 1e3, "-", color=C1, label="first-order model")
    kerr = [(r["kerr_normalisation_nats"] - (Dn + LN2)) * 1e3 for r in lo + hi]
    mus = [r["mean_gap"] for r in lo + hi]
    ax.semilogx(mus[:len(lo)], kerr[:len(lo)], "o", color=K, ms=3.2, label=r"primes, $10^4\ldots10^{17}$")
    ax.errorbar(mus[len(lo):], kerr[len(lo):], yerr=[2e3 * r["se_bits"] * LN2 for r in hi], fmt="s", color=C4, ms=3.2,
                capsize=1.5, label=r"primes, $10^{18}\ldots10^{30}$")
    ax.axhline(0, color=C2, lw=0.9, ls=":")
    ax.text(1.2e4, 0.4, r"$\kappa=D+\ln 2$", color=C2, fontsize=8)
    ax.set_ylim(-4, 12)
    ax.set_xlabel(r"mean gap $\approx\ln x$"); ax.set_ylabel(r"all-integer deficit $-\,\kappa$ ($10^{-3}$ nats)")
    ax.legend(fontsize=6.8, loc="upper right")
    _panel(ax, "(b)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "figs", "fig2_approach.pdf")); plt.close(fig)
    imin = int(np.argmin(kc))

    # ---------------- Fig 3: three-point correction
    G = np.array(R["three_point_A"]["g"]); A = np.array(R["three_point_A"]["A"])
    sel = G >= 20
    c1, c0 = np.polyfit(np.log(G[sel]), (A - G)[sel], 1)
    w30 = [r for r in hi if r["k"] == 30][0]
    hist = np.zeros(4096)
    for g, c in w30["hist"].items():
        hist[int(g)] = c
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axs[0]
    ax.semilogx(G, A - G, ".", color=C3, ms=2)
    gg = np.logspace(math.log10(20), math.log10(G.max()), 50)
    ax.semilogx(gg, c0 + c1 * np.log(gg), "-", color=K, lw=0.9, label=rf"${c0:.2f}{c1:+.3f}\,\ln g$")
    ax.set_xlabel(r"gap $g$"); ax.set_ylabel(r"$A(g)-g$")
    ax.legend(fontsize=7.5)
    _panel(ax, "(a)")
    ax = axs[1]
    x = 1e30; W = w30["window"]
    s2 = np.array(ge.singular_even(int(G.max()), plist))[G]
    Pr = np.zeros(G.size)
    for j in range(8):
        Lt = math.log(x + (j + 0.5) * W / 8); Pr += s2 * np.exp(-A / Lt) / Lt ** 2
    Pr /= Pr.sum()
    def first_order_same_mean(mu):
        lo_, hi_ = 0.3 * mu, 3 * mu
        for _ in range(70):
            Lf = 0.5 * (lo_ + hi_); P1 = s2 * np.exp(-G / Lf); P1 /= P1.sum()
            lo_, hi_ = (Lf, hi_) if (G * P1).sum() < mu else (lo_, Lf)
        return P1
    Pa = hist[G] / hist.sum()
    P1a = first_order_same_mean(w30["mean_gap"]); P1r = first_order_same_mean(float((G * Pr).sum()))
    keep = (G <= 400)
    ax.plot(G[keep], (Pa / P1a)[keep], ".", color=K, ms=2.2, label=r"primes near $10^{30}$")
    ax.plot(G[keep], (Pr / P1r)[keep], "-", color=C3, lw=1.2, label="three-point model")
    ax.axhline(1, color=C1, lw=0.8, ls="--", label="first-order model")
    ax.set_ylim(0.8, 1.2)
    ax.set_xlabel(r"gap $g$"); ax.set_ylabel("frequency / first-order model, same mean")
    ax.legend(fontsize=7)
    _panel(ax, "(b)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "figs", "fig3_threepoint.pdf")); plt.close(fig)

    # ---------------- numbers
    w = {r["k"]: r for r in hi}
    chi2 = sum(((r["deficit_bits"] - r["refined_model_bits"]) / r["se_bits"]) ** 2 for r in hi)
    chi2_1 = sum(((r["deficit_bits"] - r["first_order_model_bits"]) / r["se_bits"]) ** 2 for r in hi)
    N = dict(
        Dnats=R["D"]["nats"][:32], Dbits=R["D"]["bits"][:32],
        fitA=f"{a:.3f}", fitB=f"{b:.2f}", tpslope=f"{c1:.3f}", tpint=f"{c0:.2f}",
        chiref=f"{chi2:.1f}", chifirst=f"{chi2_1:.0f}", nwin=str(len(hi)),
        kerrmin=f"{Ls[imin]:.0f}", kerrminx=f"{Ls[imin] / math.log(10):.0f}", kerrmindepth=f"{-kc[imin] * 1e3:.1f}", kerrminbits=f"{-kc[imin] * 1e3 / LN2:.1f}",
        gapsthirty=f"{w[30]['gaps']:,}".replace(",", "{,}"), defthirty=f"{w[30]['deficit_bits']:.4f}",
        totalgaps=f"{sum(r['gaps'] for r in hi) / 1e6:.0f}",
    )
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        for k_, v in N.items():
            f.write(f"\\newcommand{{\\num{k_}}}{{{v}}}\n")
    # table rows
    rows = []
    for r in lo:
        rows.append(f"$10^{{{r['k']}}}$ & {r['window']:.0e} & {r['gaps']:,} & {r['mean_gap']:.2f} & {r['deficit_bits']:.4f} & --- & "
                    f"{r['first_order_model_bits']:.4f} & {r['refined_model_bits']:.4f} & {r['kerr_normalisation_nats']:.4f}\\\\")
    rows.append("\\midrule")
    for r in hi:
        rows.append(f"$10^{{{r['k']}}}$ & 1e+09 & {r['gaps']:,} & {r['mean_gap']:.2f} & {r['deficit_bits']:.5f} & {r['se_bits']:.5f} & "
                    f"{r['first_order_model_bits']:.5f} & {r['refined_model_bits']:.5f} & {r['kerr_normalisation_nats']:.5f}\\\\")
    with open(os.path.join(out, "table.tex"), "w") as f:
        body = "\n".join(x.replace("e+0", "e") for x in rows).replace(",", "{,}")
        f.write("\\begin{tabular}{lrrrrrrrr}\n\\toprule\n$x$ & $W$ & gaps & mean & $\\Delta$ (bits) & s.e. & first-order & "
                "three-point & $\\Delta_{\\rm all}$ (nats)\\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")
    return N


if __name__ == "__main__":
    print(run())
