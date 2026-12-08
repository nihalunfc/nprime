"""Figures for study S2 (``nprime singularity``). Same palette and watermark as the gallery."""
from __future__ import annotations

import math
import os

import numpy as np

from . import explained as X
from .explained import MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from . import singularity as S

INK = X.INK
PAPER = False


def _plt():
    plt = X._plt()
    if PAPER:
        plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                             "text.color": "#1a1a1a", "axes.labelcolor": "#1a1a1a", "axes.edgecolor": "#555555",
                             "xtick.color": "#333333", "ytick.color": "#333333"})
    return plt


def _finish(fig, path):
    if PAPER:
        path = os.path.splitext(path)[0] + ".pdf"
        fig.savefig(path, format="pdf", bbox_inches="tight")
        _plt().close(fig)
        return path
    return X._finish(fig, path)

YELLOW = "#e5b53b"
KIND_COL = {"matter": BLUE, "black hole": RED}


def _short(name):
    return (name.replace("Neutron star", "NS").replace(" (Sirius B)", "\n(Sirius B)")
            .replace("Black hole, ", "BH ").replace(" (298 K)", ""))


def fig_ladder(R, out):
    """Entropy per baryon against mean density: the V that answers 'densest = most ordered?'."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 8), dpi=110)
    # degenerate-gas curves: entropy per baryon falls as density rises (Pauli blocking), fixed T
    for T, ls in ((1e7, "-"), (1e9, "--")):
        r1 = np.geomspace(1e5, 1e14, 120)
        r2 = np.geomspace(1e16, 3e18, 60)
        s1 = [S.fermi_entropy_per_particle(r / (2 * S.m_u), S.m_e, T)[0] / 2 for r in r1]
        s2 = [S.fermi_entropy_per_particle(r / S.m_n, S.m_n, T)[0] for r in r2]
        lab = f"degenerate electrons / neutrons, T = 1e{int(round(math.log10(T)))} K"
        ax.plot(r1, s1, color=AQUA, lw=1.4, ls=ls, alpha=0.85, label=lab)
        ax.plot(r2, s2, color=AQUA, lw=1.4, ls=ls, alpha=0.85)
    for r in R["ladder"]:
        col = KIND_COL[r["kind"]]
        ax.scatter(r["rho_mean"], r["S_per_baryon"], s=90, color=col, zorder=3, edgecolor=INK, lw=0.6)
        off = {"1 kg of water": (-8, -14), "White dwarf\n(Sirius B)": (6, 6)}.get(_short(r["name"]), (7, 4))
        ax.annotate(_short(r["name"]), (r["rho_mean"], r["S_per_baryon"]), fontsize=9, color=INK,
                    xytext=off, textcoords="offset points", ha="right" if off[0] < 0 else "left")
    U = R["universe"]
    ax.scatter(U["rho_crit"] * 0.315, U["S_per_baryon"], s=110, marker="*", color=YELLOW, zorder=3)
    ax.annotate("universe today\n(CMB + neutrinos)", (U["rho_crit"] * 0.315, U["S_per_baryon"]), fontsize=9,
                xytext=(7, -18), textcoords="offset points")
    ax.axvline(R["lqc"]["rho_c_kg_m3"], color=ORANGE, ls=":", lw=1.5)
    ax.text(R["lqc"]["rho_c_kg_m3"], 1e-4, " LQC density cap\n 0.41 ρ_Planck", color=ORANGE, fontsize=9, ha="right")
    ax.axvline(2.7e17, color=MUTED, ls=":", lw=1)
    ax.text(2.7e17, 3e27, "nuclear\ndensity ", color=MUTED, fontsize=9, ha="right")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-28, 1e100); ax.set_ylim(1e-7, 1e32)
    ax.set_xlabel("mean density inside the object (kg/m³; a black hole: mass / horizon volume)")
    ax.set_ylabel("entropy per baryon (k_B)")
    ax.set_title("1. Squeezing matter orders it, until a horizon forms")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    p = os.path.join(out, "sg01_ladder.jpg")
    _finish(fig, p)
    return p


def fig_order_plane(R, out):
    """Density (compactness) and order (decades below the maximum entropy) are separate axes."""
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 7.5), dpi=110, sharey=True,
                                 gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.04))
    seen_bh = False
    for r in R["ladder"]:
        C = r["compactness"]
        a = ax if C < 0.05 else bx
        a.scatter(C, r["order_depth"], s=90, color=KIND_COL[r["kind"]], edgecolor=INK, lw=0.6, zorder=3)
        if r["kind"] == "black hole":
            if not seen_bh:
                a.annotate("every black hole:\nmaximum entropy, zero order\n(only spin can hold order)", (C, 0),
                           fontsize=9, xytext=(-10, 18), textcoords="offset points", ha="right")
                seen_bh = True
            continue
        off = (-8, 3) if a is bx else ((7, -14) if "Sirius" in r["name"] else (7, 3))
        a.annotate(_short(r["name"]).replace("NS ", "neutron star ").replace("\n", " "), (C, r["order_depth"]),
                   fontsize=9, xytext=off, textcoords="offset points", ha="right" if a is bx else "left")
    for d in R["neutron_stars"]:
        bx.plot([d["C_16"], d["C_84"]], [24.4, 24.4], color=AQUA, alpha=0.45, lw=3)
    bx.text(0.2, 26.4, "measured neutron stars\n(NICER, GW170817), 68%", color=AQUA, fontsize=8.5)
    for x, lab, col in ((1 / 3, "photon sphere 1/3", MUTED), (4 / 9, "Buchdahl 4/9: no static star beyond", ORANGE),
                        (0.5, "horizon 1/2", RED)):
        bx.axvline(x, color=col, ls="--", lw=1.2)
        bx.text(x - 0.004, 27.5, lab, color=col, fontsize=9, rotation=90, va="top", ha="right")
    ax.set_xscale("log"); ax.set_xlim(1e-27, 0.05)
    bx.set_xlim(0.1, 0.52); bx.tick_params(left=False)
    ax.set_ylim(-1.5, 28)
    ax.set_xlabel("density axis: compactness GM/(Rc²), log scale")
    bx.set_xlabel("compactness, linear scale")
    ax.set_ylabel("order axis: order depth log10(S_max / S)")
    fig.suptitle("2. Density and order are different things: the boundary is the horizon", x=0.12, ha="left",
                 fontsize=16, fontweight="bold", color=INK)
    p = os.path.join(out, "sg02_order_plane.jpg")
    _finish(fig, p)
    return p


def fig_neutron_stars(R, ns, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=110)
    bins = np.linspace(0.05, 0.5, 120)
    cols = [BLUE, AQUA, ORANGE, YELLOW, MUTED, INK]
    for d, col in zip(ns, cols):
        ax.hist(d["samples_C"], bins=bins, histtype="step", lw=1.8, color=col, density=True, label=d["name"])
    b = R["ns_bounds"]
    for x, lab, col in ((b["photon_sphere"], "photon sphere", MUTED), (b["causal_limit"], "causal limit", AQUA),
                        (b["buchdahl"], "Buchdahl", ORANGE), (b["horizon"], "black hole", RED)):
        ax.axvline(x, color=col, ls="--", lw=1.2)
        ax.text(x, ax.get_ylim()[1] * 0.95, " " + lab, color=col, fontsize=9, rotation=90, va="top")
    ax.set_xlabel("compactness GM/(Rc²) from published mass and radius")
    ax.set_ylabel("probability density")
    ax.set_title("3. The densest measured stars sit at about 0.2: far from every bound")
    ax.legend(fontsize=8.5, loc="upper right", frameon=False)
    p = os.path.join(out, "sg03_neutron_stars.jpg")
    _finish(fig, p)
    return p


def fig_gwtc(R, out):
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.5), dpi=110)
    ev = [e for e in R["gwtc_events"] if not e["has_neutron_star"]]
    m = np.array([e["m1"] + e["m2"] for e in ev])
    r = np.array([e["area_ratio"] for e in ev])
    r5 = np.array([e["area_ratio_5"] for e in ev])
    ax.scatter(m, r, s=22, color=BLUE, label="median per event")
    ax.axhline(1, color=RED, ls="--", lw=1.4)
    ax.text(m.min(), 1.01, "Hawking's area law: the ratio can never drop below 1", color=RED, fontsize=9, va="bottom")
    ax.set_xscale("log"); ax.set_xlabel("total mass (M_sun)")
    ax.set_xticks([10, 20, 50, 100, 200]); ax.set_xticklabels(["10", "20", "50", "100", "200"])
    ax.set_ylim(0.9, 1.8)
    ax.set_ylabel("remnant horizon area / sum of initial areas")
    ax.set_title(f"4a. {len(ev)} black-hole mergers (GWTC-4)")
    e = np.array([x["E_rad_frac"] for x in ev]) * 100
    emax = np.array([x["E_rad_max_frac"] for x in ev]) * 100
    bx.scatter(emax, e, s=22, color=ORANGE)
    lim = max(emax.max(), e.max()) * 1.05
    bx.plot([0, lim], [0, lim], color=RED, ls="--", lw=1.4)
    bx.text(lim * 0.35, lim * 0.42, "Hawking's limit", color=RED, rotation=33, fontsize=9)
    bx.set_xlabel("most energy the area law allows to radiate (% of Mc²)")
    bx.set_ylabel("energy radiated as gravitational waves (% of Mc²)")
    bx.set_title("4b. Every merger radiates less than the limit")
    p = os.path.join(out, "sg04_gwtc_area.jpg")
    _finish(fig, p)
    return p


def fig_bkl(R, out):
    plt = _plt()
    B = R["bkl"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.5), dpi=110)
    run = max(B["runs"], key=lambda r: r["epochs"])
    u = np.array(run["u"])
    n = np.arange(len(u))
    ax.plot(n, u, "o-", color=BLUE, ms=6, label="Einstein's equations (Bianchi IX), measured u")
    pred = [S.bkl_map(x) for x in u[:-1]]
    ax.scatter(n[1:], pred, s=110, facecolor="none", edgecolor=ORANGE, lw=1.6, label="BKL map u→u−1 or 1/(u−1)")
    ax.set_yscale("log")
    ax.set_xlabel("Kasner epoch number (approaching the singularity →)")
    ax.set_ylabel("Kasner parameter u")
    ax.set_title(f"5a. Toward the singularity: the continued-fraction map\n(largest error {B['ode_max_rel_err']:.1e} in {B['ode_transitions']} bounces)", fontsize=13)
    ax.legend(fontsize=9, frameon=False)
    k = np.arange(1, len(B["era_len_emp"]) + 1)
    bx.bar(k, B["era_len_emp"], color=BLUE, alpha=0.8, label=f"era lengths, {B['eras']:,} eras of the map")
    bx.plot(k, B["era_len_gauss_kuzmin"], "o", color=ORANGE, ms=8, label="Gauss-Kuzmin law −log2(1−1/(k+1)²)")
    bx.set_yscale("log")
    bx.set_xlabel("epochs per era k (= continued-fraction digit)")
    bx.set_ylabel("probability")
    bx.set_title(f"5b. Era lengths follow Gauss-Kuzmin;\nchaos rate π²/(6 ln 2) = {B['lyapunov_exact']:.3f} per era", fontsize=13)
    bx.legend(fontsize=9, frameon=False)
    p = os.path.join(out, "sg05_bkl.jpg")
    _finish(fig, p)
    return p


def fig_lqc(R, out):
    plt = _plt()
    Q = R["lqc"]
    t = np.array(Q["t"]); rho = np.array(Q["rho"]); rcl = np.array(Q["rho_classical"])
    fig, ax = plt.subplots(figsize=(12, 6), dpi=110)
    ax.plot(t, np.where(np.isfinite(rcl), rcl, np.nan), color=RED, lw=2, ls="--", label="classical GR: density → ∞ at t = 0")
    ax.plot(t, rho, color=AQUA, lw=2.5, label="loop quantum cosmology: bounce at ρ_c")
    ax.axhline(Q["rho_c_over_rho_Pl"], color=ORANGE, ls=":", lw=1.2)
    ax.text(t[0], Q["rho_c_over_rho_Pl"] * 1.04, f"ρ_c = √3/(32π²γ³) ρ_Pl = {Q['rho_c_over_rho_Pl']:.3f} ρ_Pl",
            color=ORANGE, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("time (Planck times)"); ax.set_ylabel("density (Planck units)")
    ax.set_title("6. A model where the singularity is replaced by a bounce (massless scalar field)")
    ax.legend(fontsize=10, frameon=False)
    p = os.path.join(out, "sg06_lqc_bounce.jpg")
    _finish(fig, p)
    return p


def paper_figs(R, ns, out):
    """Same figures, light background, vector PDF, no watermark (docs/paper/singularity/figs)."""
    global PAPER, INK
    os.makedirs(out, exist_ok=True)
    PAPER, INK = True, "#1a1a1a"
    try:
        return make_all(R, ns, out)
    finally:
        PAPER, INK = False, X.INK


def make_all(R, ns, out):
    return [fig_ladder(R, out), fig_order_plane(R, out), fig_neutron_stars(R, ns, out), fig_gwtc(R, out),
            fig_bkl(R, out), fig_lqc(R, out)]
