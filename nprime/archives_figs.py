"""Figures for study K2 (records law in ice cores). Reads K2_archives.json."""
from __future__ import annotations

import json
import math
import os

import numpy as np

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "legend.frameon": False, "lines.linewidth": 2})


def make(results: str, out: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .archives_theory import closed_form
    _style(plt)
    r = json.load(open(results))
    os.makedirs(out, exist_ok=True)
    made = []

    # 1. theory: four regimes
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    T = np.geomspace(100, 60000, 60)
    ax.plot(T, T, color=INK2, lw=1, ls=":", label="every layer distinct")
    ax.plot(T, [closed_form("R", t, 5.0) for t in T], color=BLUE, label="indexed record, σ = 5 yr")
    ax.plot(T, [closed_form("C", t, 0.05) for t in T], color=ORANGE, label="counted layers, σ² = 0.05 t")
    ax.plot(T, [closed_form("H", t, (0.05, 0.75)) for t in T], color=AQUA, label="persistent errors, σ ∝ t^0.75")
    ax.plot(T, [closed_form("S", t, 0.02) for t in T], color=YELLOW, label="rate error, σ = 2% of age")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("length of record T (years)"); ax.set_ylabel("distinguishable instants N_T")
    ax.set_title("How the time count grows, by kind of dating error", fontsize=9, loc="left")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(out, f"k2_regimes.{ext}"); fig.savefig(p, dpi=200); made.append(p)
    plt.close(fig)

    # 2. independent counts: WD minus GICC at volcanic ties
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.2, 1]})
    for key, col, lab in (("tie_gicc21", BLUE, "WD2014 − GICC21"), ("tie_gicc05", ORANGE, "WD2014 − GICC05")):
        s = r["P1"][key]["series"]
        ax[0].plot(np.array(s["t"]) / 1000, s["D"], "o-", color=col, ms=3.5, lw=1, label=lab)
    ax[0].axhline(0, color=INK2, lw=0.8)
    ax[0].set_xlabel("age (ka b2k)"); ax[0].set_ylabel("age difference at tie (years)")
    ax[0].set_title("Holocene: two independent layer counts", fontsize=9, loc="left")
    ax[0].legend(fontsize=7)
    s = r["P1"]["ngrip_wdc_glacial"]["series"]
    ax[1].plot(np.array(s["t"]) / 1000, s["D"], "o-", color=AQUA, ms=3, lw=1, label="WD2014 − GICC05 (NGRIP)")
    ax[1].axhline(0, color=INK2, lw=0.8)
    ax[1].set_xlabel("age (ka b2k)")
    ax[1].set_title("Glacial, 11.7–31 ka", fontsize=9, loc="left")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(out, f"k2_ties.{ext}"); fig.savefig(p, dpi=200); made.append(p)
    plt.close(fig)

    # 3. time count of real chronologies
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    Tm = np.geomspace(1000, 60000, 30)
    ax.plot(Tm, Tm, color=INK2, lw=1, ls=":", label="every layer distinct (records law, p = 1)")
    P2 = r["P2"]
    ax.plot(P2["T"], P2["N_T"], "o-", color=BLUE, ms=4, label="Holocene, from independent counts")
    ax.plot(P2["T"], r["P2_exponent"]["N_T"], "o--", color=BLUE, ms=3, lw=1.2, label="same, fitted error exponent")
    g = r["P2_glacial_q"]
    ax.plot(g["T"], g["N_T"], "s-", color=AQUA, ms=3.5, lw=1.5, label="glacial error rate, extended")
    ax.plot(r["P3"]["T"], r["P3"]["N_T"], "^-", color=ORANGE, ms=4, lw=1.5, label="GICC05, from reported MCE")
    ax.plot(r["P3_wd2014"]["T"], r["P3_wd2014"]["N_T"], "v-", color=YELLOW, ms=4, lw=1.5, label="WD2014, from reported 2σ")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("length of record T (years)"); ax.set_ylabel("distinguishable instants N_T")
    ax.set_title("Time count of real ice-core chronologies", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(out, f"k2_timecount.{ext}"); fig.savefig(p, dpi=200); made.append(p)
    plt.close(fig)

    # 4. degradation: uncertain-layer rate vs annual layer thickness
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    P5 = r["P5"]
    lam = np.array(P5["lambda_m"]) * 100; rate = np.array(P5["rate"]); mid = np.array(P5["mid"])
    h = mid < 11700
    ax.scatter(lam[h], rate[h], color=BLUE, s=22, label="GICC05 Holocene (NGRIP λ)", zorder=3, edgecolor="white", linewidth=0.8)
    ax.scatter(lam[~h], rate[~h], color=ORANGE, s=22, label="GICC05 glacial", zorder=3, edgecolor="white", linewidth=0.8)
    W = r["P5_wd2014"]
    ax.scatter(np.array(W["lambda_m"]) * 100, W["rate"], color=AQUA, marker="s", s=16, label="WD2014 (2σ/2 per kyr)", zorder=3, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("annual layer thickness λ (cm of ice)"); ax.set_ylabel("error added per year counted")
    ax.set_title("Thinner layers, more counting error", fontsize=9, loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(out, f"k2_thinning.{ext}"); fig.savefig(p, dpi=200); made.append(p)
    plt.close(fig)
    return made


def numbers_tex(results: str, checks: str, out: str) -> str:
    """Write the LaTeX macros the K2 paper uses (every number comes from the JSON files)."""
    r = json.load(open(results)); c = json.load(open(checks))
    P1 = r["P1"]
    def f(x, d=3):
        return f"{x:.{d}g}"

    def pf(x):
        m_, e_ = f"{x:.0e}".split("e")
        return f"{m_}\\times10^{{{int(e_)}}}"
    m = {
        "qHol": f(P1["tie_gicc05"]["q"]), "qHolLo": f(P1["tie_gicc05"]["q_ci95"][0], 2), "qHolHi": f(P1["tie_gicc05"]["q_ci95"][1], 2),
        "LRHol": f"{P1['tie_gicc05']['LR']:.1f}", "pHol": pf(P1['tie_gicc05']['p']),
        "qTwo": f(P1["tie_gicc21"]["q"], 2), "pTwo": pf(P1['tie_gicc21']['p']),
        "qGla": f(P1["ngrip_wdc_glacial"]["q"], 2), "qGlaLo": f(P1["ngrip_wdc_glacial"]["q_ci95"][0], 2), "qGlaHi": f(P1["ngrip_wdc_glacial"]["q_ci95"][1], 2),
        "LRGla": f"{P1['ngrip_wdc_glacial']['LR']:.1f}", "pGla": pf(P1['ngrip_wdc_glacial']['p']),
        "nGla": str(P1["ngrip_wdc_glacial"]["n_ties"]),
        "aHol": f"{P1['tie_gicc05']['exponent']['a']:.2f}", "aHolLo": f"{P1['tie_gicc05']['exponent']['a_ci95'][0]:.1f}", "aHolHi": f"{P1['tie_gicc05']['exponent']['a_ci95'][1]:.1f}",
        "aTwo": f"{P1['tie_gicc21']['exponent']['a']:.2f}",
        "aGla": f"{P1['ngrip_wdc_glacial']['exponent']['a']:.2f}", "aGlaLo": f"{P1['ngrip_wdc_glacial']['exponent']['a_ci95'][0]:.2f}", "aGlaHi": f"{P1['ngrip_wdc_glacial']['exponent']['a_ci95'][1]:.1f}",
        "dAICGla": f"{P1['ngrip_wdc_glacial']['exponent']['aic_rw'] - P1['ngrip_wdc_glacial']['exponent']['aic_free']:.0f}",
        "slopeTwo": f"{r['P2']['slope']:.3f}", "NTHol": f"{r['P2']['N_T'][-1]:.0f}", "NTHolExp": f"{r['P2_exponent']['N_T'][-1]:.0f}",
        "NTGla": f"{r['P2_glacial_q']['N_T'][-1]:.0f}",
        "mceSlope": f"{r['P3']['mce_slope_1_60ka']:.2f}", "NTmcePeak": f"{max(r['P3']['N_T']):.0f}", "NTmceSixty": f"{r['P3']['N_T'][-1]:.0f}",
        "NTwd": f"{r['P3_wd2014']['N_T'][-1]:.0f}",
        "rmsDet": f"{r['P4']['rms_detrended']:.1f}", "rmsRaw": f"{r['P4']['rms_raw']:.1f}", "rmsRep": f"{r['P4']['rms_reported_sigma']:.1f}",
        "rmsDetG": f"{r['P4_glacial']['rms_detrended']:.0f}", "rmsRepG": f"{r['P4_glacial']['rms_reported_sigma']:.0f}",
        "rhoAll": f"{r['P5']['rho']:.2f}", "rhoHol": f"{r['P5']['rho_holocene']:.2f}", "rhoGla": f"{r['P5']['rho_glacial']:.2f}", "rhoWD": f"{r['P5_wd2014']['rho']:.2f}",
        "fpr": f"{100 * max(c['false_positive_rate_drift_only'].values()):.1f}",
        "smoothPass": f"{round(100 * c['smooth_rate_error_passes_P1'])}",
        "mcNT": f"{c['mc_vs_exact']['N_T_mc']:.1f}", "exNT": f"{c['mc_vs_exact']['N_T_exact']:.1f}", "clNT": f"{c['mc_vs_exact']['closed']:.1f}",
    }
    an = {a["spacing"]: a["exact"] for a in r["theory"]["anchors"]}
    m.update({"anchNone": f"{an[60000]:.0f}", "anchTwo": f"{an[2000]:.0f}", "anchHalf": f"{an[500]:.0f}"})
    s = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "numbers.tex")
    open(p, "w").write(s)
    return p
