"""Figures and numbers.tex for the R1 paper (relativity of entropy and the time count)."""
from __future__ import annotations

import json
import math
import os

import numpy as np

S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2 = "#191919", "#666666"


def _style(plt):
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
                         "legend.frameon": False, "legend.fontsize": 7.5})


def figures(R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)

    # ---------------- figure 1: reparametrisation, free-energy price, gravity wells
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
    a = R["R1_reparam"]["cases"]
    aT = [c["aT"] for c in a]
    ax[0].plot(aT, [c["lnNT_proper"] for c in a], "o-", color=S1, ms=5, label="uniform in proper time")
    ax[0].plot(aT, [c["lnNT_coord"] for c in a], "s-", color=S2, ms=5, label="uniform in coordinate time")
    ax[0].plot(aT, [c["lnNT_proper"] / c["sup_q_over_p"] for c in a], ":", color=INK2, lw=1.2,
               label="sandwich lower edge")
    ax[0].axhline(a[0]["capacity_hi"], color=S3, lw=1.5, ls="--", label="capacity (invariant)")
    ax[0].set_xlabel("acceleration x window, aT")
    ax[0].set_ylabel(r"$\ln N_T$ (nats)")
    ax[0].set_title("(a) same clock, two observers", fontsize=9, loc="left")
    ax[0].set_ylim(0.6, 1.65)
    ax[0].legend(loc="lower left")

    lad = R["R2_free_energy"]["ladder"]
    T = [r["T"] for r in lad]
    ax[1].loglog(T, [r["lnNT"] for r in lad], "o-", color=S1, ms=5, label=r"$\ln N_T$")
    ax[1].loglog(T, [r["bound"] for r in lad], "s--", color=S2, ms=5, label=r"$\beta\langle F-F_{\rm eq}\rangle$")
    ax[1].set_xlabel("window T (relaxation units)")
    ax[1].set_ylabel("nats")
    ax[1].set_title("(b) the free-energy price of an instant", fontsize=9, loc="left")
    ax[1].legend(loc="lower left")

    g = R["R3_gravity"]["rows"]
    lap = [r["lapse"] for r in g]
    for key, col, mk, lab in [("A_local_lab", S1, "o", "A: same local lab"),
                              ("B_tolman_from_infinity", S3, "^", "B: Tolman bath, energy from infinity"),
                              ("C_tolman_local_drive", S2, "s", "C: Tolman bath, fixed local drive")]:
        ax[2].plot(lap, [r[key]["NT"] for r in g], mk + "-", color=col, ms=5, label=lab)
    ax[2].set_xlabel(r"lapse $\sqrt{g_{00}}$ (1 = far away)")
    ax[2].set_ylabel(r"$N_T$ per Killing-time window")
    ax[2].set_title("(c) clocks down a gravity well", fontsize=9, loc="left")
    ax[2].invert_xaxis()
    ax[2].set_ylim(1.0, 4.9)
    ax[2].legend(loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, "figs", f"r1_transform.{ext}"), dpi=200)
    plt.close(fig)

    # ---------------- figure 2: horizon entropy, accelerated memory, covariant second law
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
    lt = R["R5_lattice"]["intervals"][-1]
    x = np.array(lt["x"])
    ax[0].plot(x, lt["beta_bw"], color=S2, lw=2.5, label=r"Bisognano-Wichmann $2\pi x(\ell-x)/\ell$")
    ax[0].plot(x, lt["beta_lattice_allrange"], "o", color=S1, ms=3.2, label="lattice, exact")
    ax[0].plot(x, lt["beta_lattice"], "-", color=INK2, lw=1, label="nearest-neighbour term only")
    ax[0].set_xlabel(f"distance from the horizon, sites (interval $\\ell={lt['ell']}$)")
    ax[0].set_ylabel(r"local inverse temperature $\beta(x)$")
    ax[0].set_title("(a) entropy at a horizon is thermal", fontsize=9, loc="left")
    ax[0].legend(loc="lower center")

    m = R["R6_memory"]["rows"][1:]
    xs = [r["a_over_omega"] for r in m]
    ax[1].semilogx(xs, [r["lnNT_with_both_wedges"] for r in m], "--", color=S3, label="memory incl. hidden wedge")
    ax[1].semilogx(xs, [r["lnNT_with_Rob"] for r in m], "-", color=S1, label="accelerated memory")
    ax[1].semilogx(xs, [r["minus_S_A_given_I"] for r in m], ":", color=S2, label=r"entanglement part $-S(A|B)$")
    ax[1].semilogx(xs, [r["lnNT_alone"] for r in m], "-", color=INK2, lw=1, label="clock alone")
    ax[1].set_xlabel(r"acceleration $a/\omega c$")
    ax[1].set_ylabel(r"$\ln N_T$ (nats)")
    ax[1].set_title("(b) an accelerated memory loses instants", fontsize=9, loc="left")
    ax[1].legend(loc="lower left", bbox_to_anchor=(0.0, 0.06))

    sl = R["R7_slices"]["slices"]
    for v, col in [("0.0", S1), ("0.6", S3), ("-0.6", S4), ("0.9", S2)]:
        ax[2].plot(sl[v]["t0"], sl[v]["S"], color=col, label=f"slices tilted v = {v}")
    ax[2].set_xlabel(r"slice label $t_0$")
    ax[2].set_ylabel("total entropy on the slice")
    ax[2].set_title("(c) every foliation sees the arrow", fontsize=9, loc="left")
    ax[2].legend(loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, "figs", f"r2_horizons.{ext}"), dpi=200)
    plt.close(fig)


def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def numbers(R, out):
    a = R["R1_reparam"]
    b = R["R2_free_energy"]
    g = R["R3_gravity"]
    u = R["R4_unruh"]
    l5 = R["R5_lattice"]
    m = R["R6_memory"]
    s = R["R7_slices"]
    last = a["cases"][-1]
    rows = {r["lapse"]: r for r in g["rows"]}
    det = {round(r["a_over_omega"], 2): r for r in u["detector"]}
    big = l5["intervals"][-1]
    small = l5["intervals"][0]
    pr = {p["N"]: p for p in u["prices"]}
    accg = u["accelerations"][0]
    near = min(m["rows"][1:], key=lambda r: abs(r["a_over_omega"] - 10))
    D = {
        "RepAT": f"{last['aT']:g}", "RepProper": f"{last['lnNT_proper']:.3f}", "RepCoord": f"{last['lnNT_coord']:.3f}",
        "RepCap": f"{last['capacity_hi']:.3f}", "RepSup": f"{last['sup_p_over_q']:.2f}",
        "RepInertialDiff": f"{a['inertial']['abs_diff']:.0e}" if a['inertial']['abs_diff'] > 0 else "0",
        "FeN": str(b["n_random"]), "FeGap": sci(b['min_gap_free_energy_bound']),
        "FeTightMed": f"{b['median_tightness']:.2f}", "FeTightMax": f"{b['max_tightness']:.2f}",
        "FeStat": sci(abs(b['stationary']['lnNT']), 0),
        "FeQubitFive": f"{b['qubit'][-1]['lnNT']:.3f}", "FeQubitFiveB": f"{b['qubit'][-1]['bound']:.3f}",
        "GrA": f"{rows[0.5]['A_local_lab']['NT']:.2f}", "GrB": f"{rows[0.5]['B_tolman_from_infinity']['NT']:.2f}",
        "GrC": f"{rows[0.5]['C_tolman_local_drive']['NT']:.2f}", "GrOne": f"{rows[1.0]['A_local_lab']['NT']:.2f}",
        "GrAdeep": f"{rows[0.05]['A_local_lab']['NT']:.2f}", "GrCdeep": f"{rows[0.05]['C_tolman_local_drive']['NT']:.2f}",
        "GrLab": sci(g['real']['lab_1m_fractional_rate'], 2),
        "GrGPS": sci(g['real']['gps_vs_ground_fractional'], 2),
        "GrNS": f"{g['real']['neutron_star_lapse_1.4Msun_12km']:.2f}",
        "UnGround": f"{det[6.28]['NT_from_ground']:.3f}", "UnGroundB": f"{math.exp(det[6.28]['free_energy_bound']):.3f}",
        "UnExc": f"{det[6.28]['lnNT_from_excited']:.3f}", "UnExcB": f"{det[6.28]['bound_from_excited']:.3f}",
        "UnColdGround": sci(det[0.5]['lnNT_from_ground'], 0),
        "UnTg": sci(accg['T_U_K'], 1),
        "UnPriceTwo": f"{pr[2]['counter_frontier_nats']:.1f}", "UnPriceThree": f"{pr[3]['counter_frontier_nats']:.1f}",
        "UnPriceTen": f"{pr[10]['counter_frontier_nats']:.0f}",
        "UnAreaTwo": f"{pr[2]['area_counter_LP2']:.0f}", "UnAreaLand": f"{pr[2]['area_landauer_LP2']:.2f}",
        "DsT": sci(u['de_sitter']['T_dS_K'], 1),
        "DsS": sci(u['de_sitter']['S_dS'], 1),
        "DsCap": sci(u['de_sitter']['counter_cap_sqrt_S_over_4pi'], 1),
        "BwEll": str(big["ell"]), "BwDev": sci(big['mean_rel_dev_middle_allrange'], 1),
        "BwDevSmall": sci(small['mean_rel_dev_middle_allrange'], 1),
        "BwEllSmall": str(small["ell"]),
        "BwNN": f"{100 * big['mean_rel_dev_middle']:.1f}", "BwSlope": f"{l5['S_log_slope']:.3f}",
        "BwEdge": f"{big['edge_ratio_allrange']:.4f}",
        "MemInf": f"{m['limit_infinite_acc_lnNT']:.3f}", "MemTen": f"{near['lnNT_with_Rob']:.3f}",
        "MemTenEnt": f"{near['minus_S_A_given_I']:.3f}", "MemTenX": f"{near['a_over_omega']:.1f}",
        "SlNowZero": f"{s['entropy_now_same_event']['0.0']:.4f}", "SlNowPlus": f"{s['entropy_now_same_event']['0.9']:.4f}",
        "SlNowMinus": f"{s['entropy_now_same_event']['-0.9']:.4f}",
    }
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write("% generated by nprime relativity-paper; do not edit\n")
        for k, v in D.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return D


def run(results, out):
    with open(results) as f:
        R = json.load(f)
    os.makedirs(out, exist_ok=True)
    figures(R, out)
    return numbers(R, out)
