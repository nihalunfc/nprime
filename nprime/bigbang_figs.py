"""Figures for study BB1 (entropy-time account of the cosmos)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import bigbang as B
from . import cosmo as C

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 160})
    return plt


def fig_time(R, out):
    plt = _plt()
    Om, h = 0.3138, 0.6736
    Or = C.OMEGA_R_H2 / h**2
    H0 = 100 * h * 1e3 / B.MPC
    lna = np.linspace(math.log(B.T_CMB / 1e12), 8, 4000)
    a = np.exp(lna)
    E = np.sqrt(Om * a**-3 + Or * a**-4 + (1 - Om - Or))
    N = B.N_GAMMA0 * a**-3 * 4 * math.pi / 3 * (B.C_MS / (H0 * E)) ** 3
    f = np.sqrt(N)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax[0].plot(np.log10(a), np.log10(f), color=BLUE)
    ax[0].axvline(0, color=GREY, ls=":"); ax[0].text(0.15, 31, "today", color=GREY, fontsize=8)
    ax[0].axvline(-math.log10(1090.9), color=GREY, ls=":")
    ax[0].text(-3.1, 31, "CMB\nreleased", color=GREY, fontsize=8, ha="right")
    ax[0].set_xlabel("log10 scale factor a"); ax[0].set_ylabel("log10 instants per e-fold")
    ax[0].set_title("Where the universe's instants are")
    cum = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(lna))])
    tot = R["time_count"]["total_counter_all_time"]
    ax[1].plot(np.log10(a), cum / tot, color=ORANGE)
    ax[1].axvline(0, color=GREY, ls=":")
    ax[1].axhline(R["time_count"]["past_fraction_of_all_time"], color=GREEN, ls="--")
    ax[1].text(-11.5, R["time_count"]["past_fraction_of_all_time"] + 0.03,
               f"{100 * R['time_count']['past_fraction_of_all_time']:.0f}% already counted", color=GREEN)
    ax[1].set_xlabel("log10 scale factor a"); ax[1].set_ylabel("share of all instants")
    ax[1].set_title("A finite count in both directions")
    fig.tight_layout(); fig.savefig(out / "bb1_time_count.png"); fig.savefig(out / "bb1_time_count.pdf")
    plt.close(fig)


def fig_w(R, chains, out, combo="BAO+CMB+DESY5"):
    plt = _plt()
    z = np.linspace(0, 2.5, 200)
    a = 1 / (1 + z)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for m, col, lab in (("w0wa", RED, "free w0wa (can be phantom)"), ("thaw", BLUE, "thawing, w >= -1"),
                        ("erde", GREEN, "entropic relaxation (erde)")):
        ch = chains[f"{combo}|{m}"]
        idx = np.random.default_rng(0).choice(len(ch), 300, replace=False)
        W = np.array([B.w_de(m, ch[i], a[::-1])[0][::-1] for i in idx])
        lo, mid, hi = np.percentile(W, [16, 50, 84], axis=0)
        ax[0].fill_between(z, lo, hi, color=col, alpha=0.25)
        ax[0].plot(z, mid, color=col, label=lab)
    ax[0].axhline(-1, color="k", lw=0.8)
    ax[0].set_ylim(-2.0, -0.4); ax[0].set_xlabel("redshift z"); ax[0].set_ylabel("dark-energy w(z), 68% band")
    ax[0].legend(fontsize=8, frameon=False); ax[0].set_title(combo)
    names = list(R["T2"]["per_combo"])
    x = np.arange(len(names))
    d_th = [R["fits"][c]["thaw"]["dchi2_vs_w0wa"] for c in names]
    d_er = [R["fits"][c]["erde"]["dchi2_vs_w0wa"] for c in names]
    d_l = [R["fits"][c]["lcdm"]["dchi2_vs_w0wa"] for c in names]
    ax[1].bar(x - 0.25, d_l, 0.25, color=GREY, label="Lambda")
    ax[1].bar(x, d_th, 0.25, color=BLUE, label="thawing")
    ax[1].bar(x + 0.25, d_er, 0.25, color=GREEN, label="erde")
    ax[1].axhline(4, color=ORANGE, ls="--"); ax[1].axhline(9, color=RED, ls="--")
    ax[1].text(-0.4, 4.2, "pass bar 4", color=ORANGE, fontsize=8); ax[1].text(-0.4, 9.2, "fail bar 9", color=RED, fontsize=8)
    ax[1].set_xticks(x, [n.replace("BAO+CMB", "B+C") for n in names], fontsize=8)
    ax[1].set_ylabel("chi2 minus free w0wa"); ax[1].legend(fontsize=8, frameon=False)
    ax[1].set_title("Test T2: is a phantom phase needed?")
    fig.tight_layout(); fig.savefig(out / "bb1_dark_energy.png"); fig.savefig(out / "bb1_dark_energy.pdf")
    plt.close(fig)


def fig_rar(R, out):
    plt = _plt()
    _, d = B.run_rar()
    gb, go = d[:, 0], d[:, 2]
    x = np.linspace(-12.5, -8.3, 300)
    g = 10**x
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(gb, go, s=2, color=GREY, alpha=0.4, label="SPARC, 2693 points")
    a2 = R["T4_rar"]["predictions"]["cH0/2pi (H0=67.4)"]
    ax.plot(x, np.log10(g / (1 - np.exp(-np.sqrt(g / a2)))), color=GREEN, label="a0 = cH0/2pi (no fit)")
    av = R["T4_rar"]["predictions"]["cH0/6 (H0=67.4)"]
    ax.plot(x, np.log10(g + np.sqrt(av * g)), color=RED, ls="--", label="Verlinde point mass, a0 = cH0/6")
    ax.plot(x, x, color="k", lw=0.8, label="Newton, no dark matter")
    ax.set_xlabel("log10 g_baryons (m/s^2)"); ax.set_ylabel("log10 g_observed (m/s^2)")
    ax.legend(fontsize=8, frameon=False); ax.set_title("Test T4: the galaxy acceleration scale")
    fig.tight_layout(); fig.savefig(out / "bb1_rar.png"); fig.savefig(out / "bb1_rar.pdf")
    plt.close(fig)


def fig_peaks(R, out):
    plt = _plt()
    s = R["T5_peaks"]["spectra"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.errorbar(s["ell"], s["Dl"], s["err"], fmt=".", color="k", ms=3, label="Planck 2018 TT (binned)")
    ax.plot(s["ell"], s["lcdm"], color=BLUE, label=f"with cold dark matter, chi2 = {R['T5_peaks']['lcdm']['chi2']:.0f}")
    ax.plot(s["ell"], s["no_cdm"], color=RED, label=f"no dark matter (best fit), chi2 = {R['T5_peaks']['no_cdm']['chi2']:.0f}")
    ax.set_xlabel("multipole l"); ax.set_ylabel("D_l (muK^2)"); ax.legend(fontsize=8, frameon=False)
    ax.set_title(f"Test T5: CMB peaks need dark matter ({R['T5_peaks']['n_bins']} bins)")
    fig.tight_layout(); fig.savefig(out / "bb1_cmb_peaks.png"); fig.savefig(out / "bb1_cmb_peaks.pdf")
    plt.close(fig)


def fig_firas(R, out):
    plt = _plt()
    d = np.loadtxt(B.fetch("firas.txt"))
    f = R["T6_firas"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.errorbar(d[:, 0], d[:, 2], d[:, 3], fmt="o", ms=3, color="k", label="FIRAS residual from a 2.725 K black body")
    ax.axhline(0, color=GREY)
    ax.set_xlabel("frequency (1/cm)"); ax.set_ylabel("residual (kJy/sr)")
    ax.set_title(f"Test T6: the first record is kept. mu = {f['mu']:.1e} +- {f['mu_err']:.1e}, "
                 f"y = {f['y']:.1e} +- {f['y_err']:.1e}", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out / "bb1_firas.png"); fig.savefig(out / "bb1_firas.pdf")
    plt.close(fig)


def make(results, chains, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    R = json.loads(Path(results).read_text())
    fig_time(R, out); fig_rar(R, out); fig_firas(R, out)
    if "T5_peaks" in R:
        fig_peaks(R, out)
    if chains and "fits" in R:
        fig_w(R, dict(np.load(chains)), out)
    return sorted(p.name for p in out.glob("*.png"))
