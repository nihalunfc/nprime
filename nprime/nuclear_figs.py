"""Figures for ``nprime zetanuclear`` (study Z1). Same palette and watermark as the gallery."""
from __future__ import annotations

import os

import numpy as np

from .explained import _plt, _finish, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from . import nuclear as Z

YELLOW = "#e5b53b"
CLS = {"Poisson": MUTED, "GOE": BLUE, "GUE": ORANGE}
EDGES = np.linspace(0, 3.5, 36)
MID = 0.5 * (EDGES[1:] + EDGES[:-1])


def _surmise(s, b):
    return np.exp(Z.surmise_logpdf(s, b))


def _density(h):
    h = np.asarray(h, float)
    return h / h.sum() / np.diff(EDGES)


def _theory_curves(ax, s):
    ax.plot(s, np.exp(-s), color=CLS["Poisson"], lw=2, ls="--", label="Poisson (no correlation)")
    ax.plot(s, _surmise(s, 1), color=CLS["GOE"], lw=2.4, label="GOE (time-reversal symmetric)")
    ax.plot(s, _surmise(s, 2), color=CLS["GUE"], lw=2.4, label="GUE (no time-reversal symmetry)")


def fig_spacing(R, path):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), dpi=110, sharey=True)
    s = np.linspace(0.001, 3.5, 400)
    z = R["zeros"]["1e22"]
    p = R["pooled_clean"]
    for ax, h, lab, n in [(axs[0], z["hist"], "Riemann zeros near zero #10²²", z["n"] - 1),
                          (axs[1], p["hist"], f"Neutron resonances, {p['n_nuclei']} complete-looking nuclei pooled", p["n_spacings"])]:
        ax.bar(MID, _density(h), width=np.diff(EDGES) * 0.92, color=INK, alpha=0.28, label=f"data ({n:,} spacings)")
        _theory_curves(ax, s)
        ax.set_xlabel("spacing s (in units of the local mean spacing)")
        ax.set_xlim(0, 3.5)
        ax.set_title(lab, fontsize=15)
        ax.legend(loc="upper right", fontsize=10.5)
    axs[0].set_ylabel("probability density P(s)")
    zb, pb = z["beta"], p["beta"]
    axs[0].text(2.0, 0.55, f"fitted β = {zb[0]:.2f}\n(GUE = 2)", color=ORANGE, fontsize=13)
    axs[1].text(2.0, 0.55, f"fitted β = {pb[0]:.2f}\n(GOE = 1)", color=BLUE, fontsize=13)
    fig.text(0.5, 0.005, "Zeros: A. Odlyzko's tables. Resonances: ENDF/B-VIII.1, JENDL-5, JEFF-4.0 (s-wave, even-even targets). "
             "Curves: Wigner-type surmises.", ha="center", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(fig, path)


def _ls(R):
    return np.array(R["L"])


def fig_long_range(R, path):
    plt = _plt()
    L = _ls(R)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.4), dpi=110)
    Lt = np.linspace(0.3, L.max(), 300)
    for ax, key, title, ylab in [(axs[0], "sigma2", "Number variance Σ²(L)", "variance of the count in a window of L levels"),
                                 (axs[1], "delta3", "Spectral rigidity Δ₃(L)", "mean squared deviation of the staircase from a line")]:
        if key == "sigma2":
            ax.plot(Lt, Lt, color=MUTED, ls="--", lw=1.6, label="Poisson")
            ax.plot(Lt, Z.sigma2_theory(Lt, 1), color=BLUE, lw=2.3, label="GOE")
            ax.plot(Lt, Z.sigma2_theory(Lt, 2), color=ORANGE, lw=2.3, label="GUE")
        else:
            Lq = np.linspace(0.5, L.max(), 60)
            ax.plot(Lq, Lq / 15, color=MUTED, ls="--", lw=1.6, label="Poisson")
            ax.plot(Lq, Z.delta3_theory(Lq, 1), color=BLUE, lw=2.3, label="GOE")
            ax.plot(Lq, Z.delta3_theory(Lq, 2), color=ORANGE, lw=2.3, label="GUE")
        for lab, col, mk in [("low", YELLOW, "o"), ("1e22", RED, "s")]:
            z = R["zeros"][lab]
            nm = "first 100,000 zeros" if lab == "low" else "10,000 zeros near #10²²"
            ax.plot(L, z[key], mk, color=col, ms=6.5, label=f"Riemann zeros, {nm}")
        u = R["nuclei"].get("U238")
        if u:
            Lu = np.array([float(k) for k in u[key]])
            ax.plot(Lu, [u[key][k] for k in u[key]], "D", color=AQUA, ms=7, label=f"U-238 + n, {u['n_levels']} s-wave resonances")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("window length L (mean spacings)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=15)
        ax.grid(color=FAINT, lw=0.6)
    axs[0].legend(fontsize=10, loc="upper left")
    fig.text(0.5, 0.005, "The zeros follow GUE until L of order a few dozen, then level off (Berry 1985: the shortest prime orbit "
             "takes over). U-238 follows GOE at short range and drifts up where weak levels are missing.",
             ha="center", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(fig, path)


def fig_beta(R, path):
    plt = _plt()
    nuc = R["nuclei"]
    names = sorted(nuc, key=lambda k: nuc[k]["beta"])
    fig, ax = plt.subplots(figsize=(15, 7.2), dpi=110)
    for i, k in enumerate(names):
        a = nuc[k]
        col = BLUE if a["p"]["GOE"]["llr"] > 0.05 else (MUTED if a["p"]["Poisson"]["llr"] > 0.05 else INK)
        ax.plot([a["beta_lo"], a["beta_hi"]], [i, i], color=col, lw=3, solid_capstyle="round")
        ax.plot([a["beta"]], [i], "o", color=col, ms=7, mfc=col if a["clean"] else "none", mew=2)
        ax.plot([a["low_half"]["beta"]], [i], "|", color=YELLOW, ms=13, mew=2.4)
    zi = len(names) + 1
    for j, lab in enumerate(["low", "1e12", "1e21", "1e22"]):
        z = R["zeros"][lab]
        b = z["beta"]
        ax.plot([b[1], b[2]], [zi + j, zi + j], color=ORANGE, lw=3)
        ax.plot([b[0]], [zi + j], "s", color=ORANGE, ms=7)
    ylabels = [f"{k[:-3]}-{int(k[-3:])}  ({nuc[k]['n_levels']})" for k in names]
    ylabels += [""] + ["zeros 1 to 10⁵", "zeros near #10¹²", "zeros near #10²¹", "zeros near #10²²"]
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=10)
    for b, lab, col in [(0, "Poisson", MUTED), (1, "GOE", BLUE), (2, "GUE", ORANGE)]:
        ax.axvline(b, color=col, lw=1.2, ls=":")
        ax.text(b, len(ylabels) + 0.1, lab, color=col, ha="center", fontsize=12)
    ax.set_xlim(-0.1, 3)
    ax.set_xlabel("fitted level-repulsion index β (P(s) ∝ s^β at small s); bar = 68% interval")
    ax.set_title("Every nucleus sits at or below GOE; every block of zeros sits on GUE", fontsize=15)
    ax.plot([], [], "o-", color=BLUE, label="nucleus: GOE not rejected (calibrated, p > 0.05)")
    ax.plot([], [], "o-", color=MUTED, label="nucleus: only Poisson not rejected")
    ax.plot([], [], "o-", color=INK, label="nucleus: between GOE and Poisson")
    ax.plot([], [], "|", color=YELLOW, ms=13, mew=2.4, label="nucleus: lower-energy half only")
    ax.plot([], [], "o", color=MUTED, mfc="none", mew=2, label="hollow: level density drifts > 25% (levels missing)")
    ax.plot([], [], "s-", color=ORANGE, label="Riemann zeros")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    _finish(fig, path)


def fig_height(R, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=110)
    hb = R["zeros_height"]
    h = [b["height"] for b in hb] + [R["zeros"][k]["height"] for k in ("1e12", "1e21", "1e22")]
    r = [b["r"] for b in hb] + [R["zeros"][k]["r"] for k in ("1e12", "1e21", "1e22")]
    ax.semilogx(h, r, "o-", color=ORANGE, ms=7, lw=1.8, label="Riemann zeros (10,000 per point)")
    for b, lab, col in [(1, "GOE 0.5307", BLUE), (2, "GUE 0.5996", ORANGE)]:
        ax.axhline(Z.R_RATIO[b], color=col, ls=":", lw=1.4)
        ax.text(h[0], Z.R_RATIO[b] + 0.002, lab, color=col, fontsize=11)
    sd = R.get("r_sd_gue_10k", 0.0025)
    ax.fill_between([min(h) / 2, max(h) * 2], Z.R_RATIO[2] - 2 * sd, Z.R_RATIO[2] + 2 * sd, color=ORANGE, alpha=0.12,
                    label="GUE ± 2 s.d. for 10,000 levels")
    ax.set_xlim(min(h) / 2, max(h) * 2)
    ax.set_xlabel("height T of the zeros on the critical line")
    ax.set_ylabel("mean gap ratio ⟨r⟩ (needs no unfolding)")
    ax.set_title("Low zeros are more rigid than GUE; the excess fades with height", fontsize=15)
    ax.legend(loc="upper right", fontsize=10.5)
    ax.grid(color=FAINT, lw=0.6)
    fig.tight_layout()
    _finish(fig, path)


def fig_power(R, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=110)
    P = R["power"]
    n = [p["n"] for p in P]
    for k, lab, col in [("llr", "spacing likelihood ratio (short range)", ORANGE), ("r", "gap ratio ⟨r⟩", AQUA),
                        ("d3", "rigidity Δ₃ (long range)", BLUE)]:
        ax.semilogx(n, [100 * p[k] for p in P], "o-", color=col, lw=2.2, ms=7, label=lab)
    nuc = R["nuclei"]
    for k in nuc:
        ax.axvline(nuc[k]["n_levels"], color=FAINT, lw=1)
    ax.axhline(95, color=MUTED, ls=":", lw=1.2)
    ax.text(n[0], 96, "95% correct", color=MUTED, fontsize=11)
    ax.set_xlabel("number of levels in one sequence (grey lines: the nuclear sequences used here)")
    ax.set_ylabel("% of sequences classified correctly")
    ax.set_ylim(45, 101)
    ax.set_title("How many levels it takes to tell GOE from GUE (perfect data)", fontsize=15)
    ax.legend(loc="lower right", fontsize=10.5)
    ax.grid(color=FAINT, lw=0.6)
    fig.tight_layout()
    _finish(fig, path)


def fig_imperfect(R, path):
    plt = _plt()
    G = R["imperfect"]["grid"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), dpi=110)
    misses = sorted({g["miss"] for g in G})
    cols = [BLUE, AQUA, YELLOW, RED]
    for c, m in zip(cols, misses):
        gg = [g for g in G if g["miss"] == m]
        axs[0].plot([g["merge"] for g in gg], [g["beta"] for g in gg], "o-", color=c, lw=2, label=f"GOE, {int(100 * m)}% of levels missed")
        axs[1].plot([g["merge"] for g in gg], [g["r"] for g in gg], "o-", color=c, lw=2, label=f"GOE, {int(100 * m)}% missed")
    gue = R["imperfect"]["gue"]
    for ax, k in [(axs[0], "beta"), (axs[1], "r")]:
        ax.axhline(gue[k], color=ORANGE, lw=2, ls="--", label="perfect GUE")
        ax.set_xlabel("pairs closer than this merge into one (mean spacings)")
        ax.grid(color=FAINT, lw=0.6)
    axs[0].set_ylabel("fitted β")
    axs[1].set_ylabel("mean gap ratio ⟨r⟩")
    axs[0].set_title("Unresolved doublets push GOE up to GUE", fontsize=15)
    axs[1].set_title("…in the gap ratio too", fontsize=15)
    q = R["nuclei"].get("Pu240")
    if q:
        r4 = q["quartiles"][3]
        axs[1].plot([0.02], [r4["r"]], "*", color=RED, ms=16)
        axs[1].annotate(f"Pu-240 + n, ENDF/B-VIII.1, top quarter\n({r4['E'][0] / 1e3:.1f}–{r4['E'][1] / 1e3:.1f} keV): r = {r4['r']:.3f}",
                        xy=(0.02, r4["r"]), xytext=(0.06, r4["r"] - 0.035), color=RED, fontsize=11,
                        arrowprops=dict(arrowstyle="->", color=RED))
        axs[1].set_ylim(top=max(axs[1].get_ylim()[1], r4["r"] + 0.01))
    axs[0].legend(fontsize=10, loc="upper left")
    fig.text(0.5, 0.005, "Missing weak levels push toward Poisson; merging close pairs pushes toward GUE. "
             "The two can cancel, so short-range statistics alone cannot certify GOE or GUE in real data.",
             ha="center", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(fig, path)


def fig_widths(R, path):
    plt = _plt()
    nuc = R["nuclei"]
    names = sorted(nuc, key=lambda k: nuc[k]["pt"]["0.1"]["nu"])
    fig, ax = plt.subplots(figsize=(13, 6.8), dpi=110)
    for i, k in enumerate(names):
        p = nuc[k]["pt"]["0.1"]
        ax.plot([p["lo"], p["hi"]], [i, i], color=AQUA, lw=3)
        ax.plot([p["nu"]], [i], "o", color=AQUA, ms=7)
    pp = R["pooled_clean"]["pt"]["0.1"]
    i = len(names) + 1
    ax.plot([pp["lo"], pp["hi"]], [i, i], color=INK, lw=4)
    ax.plot([pp["nu"]], [i], "D", color=INK, ms=8)
    ax.set_yticks(list(range(len(names))) + [i], [f"{k[:-3]}-{int(k[-3:])}" for k in names] + ["complete-looking, pooled"], fontsize=10)
    ax.axvline(1, color=BLUE, ls=":", lw=1.4)
    ax.axvline(2, color=ORANGE, ls=":", lw=1.4)
    ax.text(1, i + 1.4, "GOE: ν = 1", color=BLUE, ha="center")
    ax.text(2, i + 1.4, "GUE: ν = 2", color=ORANGE, ha="center")
    ax.set_xlim(0.2, 4.1)
    ax.set_xlabel("χ² degrees of freedom ν of the reduced neutron widths (fit above 0.1 × mean)")
    ax.set_title("Second test of time-reversal symmetry: Porter–Thomas width distributions", fontsize=15)
    fig.tight_layout()
    _finish(fig, path)


def all_figures(R, out):
    os.makedirs(out, exist_ok=True)
    fig_spacing(R, os.path.join(out, "zn01_spacing.jpg"))
    fig_long_range(R, os.path.join(out, "zn02_long_range.jpg"))
    fig_beta(R, os.path.join(out, "zn03_beta.jpg"))
    fig_height(R, os.path.join(out, "zn04_height.jpg"))
    fig_power(R, os.path.join(out, "zn05_power.jpg"))
    fig_imperfect(R, os.path.join(out, "zn06_imperfect.jpg"))
    fig_widths(R, os.path.join(out, "zn07_widths.jpg"))
    if "ensdf" in R:
        fig_ensdf(R, os.path.join(out, "zn08_lowlying.jpg"))


def fig_ensdf(R, path):
    plt = _plt()
    E = R["ensdf"]
    fig, axs = plt.subplots(1, len(E), figsize=(16, 5.8), dpi=110, sharey=True)
    s = np.linspace(0.001, 3.5, 400)
    for ax, (k, v) in zip(np.atleast_1d(axs), E.items()):
        ax.bar(MID, _density(v["hist"]), width=np.diff(EDGES) * 0.92, color=INK, alpha=0.28,
               label=f"{v['nuclei']} nuclei, {v['spacings']:,} spacings")
        _theory_curves(ax, s)
        ax.set_xlim(0, 3.5)
        ax.set_title(k[0].upper() + k[1:], fontsize=13)
        ax.set_xlabel("spacing s")
        sim = v["sim"]
        ax.text(1.6, 0.62, f"⟨r⟩ = {v['r']:.3f}\nPoisson {sim['0']['r'][0]:.3f}\nGOE {sim['1']['r'][0]:.3f}\nGUE {sim['2']['r'][0]:.3f}",
                color=INK, fontsize=11.5, va="top")
        ax.legend(loc="upper right", fontsize=9.5)
    np.atleast_1d(axs)[0].set_ylabel("probability density P(s)")
    fig.text(0.5, 0.005, "Low-lying levels of even-even nuclei with Z ≥ 50 from ENSDF (as distributed with TALYS): firm J^π only, "
             "up to each scheme's completeness cut-off; shape class from E(4⁺)/E(2⁺).", ha="center", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(fig, path)
