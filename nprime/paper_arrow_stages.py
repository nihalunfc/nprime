"""Figures and numbers.tex for the study G5 paper ("Does the arrow of time emerge in stages?")."""
from __future__ import annotations

import json
import math
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8f98", "#22262e"


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.grid": True, "grid.color": "#e3e5e8", "grid.linewidth": 0.6, "legend.frameon": False,
                         "lines.linewidth": 2.0, "savefig.dpi": 200})


def _fmt(x, d=3):
    if x is None:
        return "--"
    if abs(x) >= 1e4 or (abs(x) < 1e-3 and x != 0):
        m, e = f"{x:.{max(d - 1, 1)}e}".split("e")
        return f"{m}\\times10^{{{int(e)}}}"
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", "{,}")
    if abs(x) >= 100:
        return f"{x:.0f}"
    return f"{x:.{d}g}"


def numbers(r):
    e1 = r["E1_ledger"]
    L = e1["levels"]
    k = list(L)
    e2 = r["E2_parts_whole"]
    e3 = r["E3_kuramoto"]
    e4 = r["E4_cycle_bound"]
    d = r["E5_data"]
    ec = d["ecoli"]
    he = d["heart"]["summary"]
    ki = d["kinesin"]
    m = {}
    m["ArrowNinety"] = _fmt(r["arrow90"], 4)
    m["LedEdges"] = _fmt(e1["budget_edges_per_time"])
    m["LedStatesC"] = _fmt(e1["states_continuous_per_time"])
    m["LedStatesD"] = _fmt(e1["states_discrete_per_time"])
    m["LedPos"] = _fmt(L[k[1]]["rate_per_time"])
    m["LedBin"] = _fmt(max(L[k[2]]["rate_per_time"], 0.0), 2)
    m["LedExact"] = _fmt(e1["exact_check_states"], 2)
    m["OnStatesOne"] = _fmt(L[k[0]]["onset_1nat_steps"])
    m["OnStatesNinety"] = _fmt(L[k[0]]["onset_90_steps"])
    m["OnPosOne"] = _fmt(L[k[1]]["onset_1nat_steps"])
    m["OnPosNinety"] = _fmt(L[k[1]]["onset_90_steps"])
    m["RotClosed"] = _fmt(e2["single"]["sigma_closed"], 6)
    m["RotSpec"] = _fmt(e2["single"]["sigma_spectral"], 6)
    m["QOne"] = _fmt(e2["onset_quality"]["w_over_gamma_1nat"])
    m["QNinety"] = _fmt(e2["onset_quality"]["w_over_gamma_90"])
    mods = e2["modules"]
    m["ModSynZero"] = _fmt(abs(mods[0]["synergy"]), 2)
    m["ModRedTen"] = _fmt(mods[-1]["sum_parts"] / mods[-1]["whole"])
    m["ModCollTen"] = _fmt(mods[-1]["collective"] / mods[-1]["whole"])
    m["ModCollZero"] = _fmt(mods[0]["collective"] / mods[0]["whole"])
    m["KurN"] = str(e3["N"])
    m["KurBudget"] = _fmt(e3["budget_per_cycle"])
    m["KurSingle"] = _fmt(e3["single_cell_arrow_per_cycle"])
    m["KurDecisive"] = _fmt(e3["K_single_decisive"])
    top = e3["identical"][-1]
    m["KurTopRed"] = _fmt(top["redundancy"])
    m["KurTopSingle"] = _fmt(top["single_arrow_per_cycle"])
    two = [x for x in e3["identical"] if abs(x["K_over_Kc"] - 2.0) < 1e-9][0]
    m["KurTwoRed"] = _fmt(two["redundancy"])
    m["KurCapLow"] = _fmt(e3["spread"][0]["captured"])
    m["KurCapHigh"] = _fmt(e3["spread"][-1]["captured"], 4)
    m["RingTrials"] = f"{e4['trials']:,}".replace(",", "{,}")
    m["RingWorst"] = _fmt(e4["max_ratio_to_bound"], 10)
    a = [x["a_per_step"] for x in ki]
    dirs = [x["direction_per_step"] for x in ki if x["direction_per_step"]]
    m["KinN"] = str(len(ki))
    m["KinALo"], m["KinAHi"] = _fmt(min(a), 2), _fmt(max(a), 2)
    m["KinDLo"], m["KinDHi"] = _fmt(min(dirs), 2), _fmt(max(dirs), 2)
    m["KinOnLo"], m["KinOnHi"] = _fmt(3.285 / max(a), 2), _fmt(3.285 / min(a), 2)
    m["KinFracLo"], m["KinFracHi"] = _fmt(min(a) / 20, 2), _fmt(max(a) / 20, 2)
    aa = [x["a_per_cycle"] for x in ec]
    ar = [x["a_renewal"] for x in ec]
    m["EcN"] = str(len(ec))
    m["EcCycles"] = f"{sum(x['cycles'] for x in ec):,}".replace(",", "{,}")
    m["EcLin"] = f"{sum(x['lineages'] for x in ec):,}".replace(",", "{,}")
    m["EcALo"], m["EcAHi"] = _fmt(min(aa), 3), _fmt(max(aa), 3)
    m["EcRLo"], m["EcRHi"] = _fmt(min(ar), 3), _fmt(max(ar), 3)
    on = [x["onset_90_min"] for x in ec]
    m["EcOnLo"], m["EcOnHi"] = _fmt(min(on), 2), _fmt(max(on), 2)
    onc = [x["onset_90_cycles"] for x in ec]
    m["EcOnCLo"], m["EcOnCHi"] = _fmt(100 * min(onc), 2), _fmt(100 * max(onc), 2)
    sig8 = sum(1 for x in ec if x["collective_significant"][-1])
    m["EcSigEight"] = str(sig8)
    ratio8 = [x["A_n"][-1] / x["A_n_shuffled"][-1] for x in ec]
    m["EcGainLo"], m["EcGainHi"] = _fmt(min(ratio8), 3), _fmt(max(ratio8), 3)
    best = max(ec, key=lambda x: x["collective_A_n"][-1])
    m["EcBestSet"] = best["set"].replace("&", "\\&")
    m["EcBestColl"] = _fmt(best["collective_A_n"][-1], 3)
    m["EcBestReal"] = _fmt(best["A_n"][-1], 3)
    m["EcBestNull"] = _fmt(best["A_n_shuffled"][-1], 3)
    lag1 = [x["lag_corr"][0] for x in ec]
    m["EcLagLo"], m["EcLagHi"] = _fmt(min(lag1), 2), _fmt(max(lag1), 2)
    m["EcFrac"] = _fmt(max(aa) / (2.7e10 * 20), 2)
    m["HeN"] = str(r["E5_data"]["heart"]["subjects"])
    m["HeT"] = _fmt(he["T_s"]["median"], 3)
    m["HeCV"] = _fmt(he["cv"]["median"], 2)
    m["HeA"] = _fmt(he["a_per_beat"]["median"], 3)
    m["HeALo"], m["HeAHi"] = _fmt(he["a_per_beat"]["q10"], 3), _fmt(he["a_per_beat"]["q90"], 3)
    m["HeLocal"] = _fmt(he["a_local"]["median"], 3)
    m["HeLocalLo"], m["HeLocalHi"] = _fmt(he["a_local"]["q10"], 3), _fmt(he["a_local"]["q90"], 3)
    m["HeAcc"] = _fmt(he["A_cum_median"][-1], 3)
    m["HeAccNull"] = _fmt(he["A_cum_shuffled_median"][-1], 3)
    m["HeDay"] = _fmt(he["a_n_median"][-1], 2)
    m["HeNmax"] = str(he["ns"][-1])
    m["HeOn"] = _fmt(1000 * he["onset_90_s"]["median"], 2)
    m["HeFrac"] = _fmt(he["visible_fraction"]["median"], 2)
    lines = ["% generated by nprime arrow-stages-paper; do not edit"]
    for k_, v in m.items():
        lines.append(f"\\newcommand{{\\{k_}}}{{\\ensuremath{{{v}}}}}" if any(c in v for c in "\\^{") else f"\\newcommand{{\\{k_}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def make(results="docs/results/G5_arrow_stages.json", out="docs/paper/arrow-stages"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    r = json.load(open(results))
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write(numbers(r))

    # ---- Fig 1: ledger in the motor model + cycle bound
    e1 = r["E1_ledger"]
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.1))
    cols = [BLUE, ORANGE, GREEN]
    for (name, L), c in zip(e1["levels"].items(), cols):
        ax[0].plot(L["n"], L["A"], "-o", color=c, ms=4, label=name)
    ax[0].axhline(3.285, color=GREY, lw=1, ls="--")
    ax[0].axhline(1.0, color=GREY, lw=1, ls=":")
    ax[0].text(0.6, 3.4, "90 % arrow, 3.285 nats", color=INK, fontsize=7)
    ax[0].text(0.6, 1.1, "one nat", color=INK, fontsize=7)
    ax[0].set_xlabel("frames observed, n")
    ax[0].set_ylabel("path arrow A(n), nats")
    ax[0].set_title("(a) same motor, three readouts", fontsize=9, loc="left")
    ax[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    names = ["reactions", "states", "states\nsampled", "position", "binary"]
    vals = [e1["budget_edges_per_time"], e1["states_continuous_per_time"], e1["states_discrete_per_time"],
            list(e1["levels"].values())[1]["rate_per_time"], max(list(e1["levels"].values())[2]["rate_per_time"], 0)]
    ax[1].bar(range(5), vals, color=[INK, BLUE, BLUE, ORANGE, GREEN], width=0.62)
    for i, v in enumerate(vals):
        ax[1].text(i, v + 0.05, f"{v:.2f}" if v > 0.01 else "~0", ha="center", fontsize=7, color=INK)
    ax[1].set_xticks(range(5), names, fontsize=7)
    ax[1].set_ylabel("arrow per unit time, nats")
    ax[1].set_title("(b) one budget, each level keeps less", fontsize=9, loc="left")
    e4 = r["E4_cycle_bound"]
    s = e4["sample"]
    ax[2].scatter([x["bound"] for x in s], [x["a"] for x in s], s=9, color=BLUE, alpha=0.6, label="random rings")
    u = e4["uniform"]
    ax[2].scatter([x["bound"] for x in u], [x["a"] for x in u], s=16, color=ORANGE, marker="s", label="uniform rings")
    lim = [1e-3, 40]
    ax[2].plot(lim, lim, color=INK, lw=1)
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].set_xlim(*lim)
    ax[2].set_ylim(1e-4, 40)
    ax[2].set_xlabel("2n tanh(A/2n)")
    ax[2].set_ylabel("rhythm arrow per cycle a")
    ax[2].set_title("(c) the cycle bound", fontsize=9, loc="left")
    ax[2].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, "figs", f"g5_ledger.{ext}"))
    plt.close(fig)

    # ---- Fig 2: parts and whole
    e2 = r["E2_parts_whole"]
    e3 = r["E3_kuramoto"]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.1))
    kap = [x["kappa"] for x in e2["modules"]]
    kx = [max(k, 0.1) for k in kap]
    ax[0].plot(kx, [x["whole"] for x in e2["modules"]], "-o", color=INK, ms=4, label="whole (6 species)")
    ax[0].plot(kx, [x["sum_parts"] for x in e2["modules"]], "-o", color=ORANGE, ms=4, label="sum of the 3 modules")
    ax[0].plot(kx, [x["collective"] for x in e2["modules"]], "-o", color=BLUE, ms=4, label="collective (summed) pair")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_ylim(60, 1500)
    ax[0].text(0.12, 75, "any single species: 0 at every coupling (exact)", fontsize=7, color=INK)
    ax[0].set_xlabel("coupling between modules (0 plotted at 0.1)")
    ax[0].set_ylabel("arrow per unit time, nats")
    ax[0].set_title("(a) linear chemical oscillators", fontsize=9, loc="left")
    ax[0].legend(fontsize=7, loc="upper right")
    K = [x["K_over_Kc"] for x in e3["identical"]]
    ax[1].plot(K, [x["single_arrow_per_cycle"] for x in e3["identical"]], "-o", color=BLUE, ms=4, label="one cell's own phase")
    ax[1].axhline(e3["budget_per_cycle"], color=INK, lw=1.2, ls="--")
    ax[1].text(0.05, e3["budget_per_cycle"] * 1.12, f"whole tissue = collective phase = {e3['budget_per_cycle']:.0f} nats", fontsize=7, color=INK)
    ax[1].axhline(3.285, color=GREY, lw=1, ls=":")
    ax[1].text(3.2, 3.6, "3.285", fontsize=7, color=INK)
    ax[1].axvline(1.0, color=GREY, lw=1)
    ax[1].set_yscale("log")
    ax[1].set_ylim(1, 400)
    ax[1].set_xlabel("coupling K / K_c  (K_c = 2D)")
    ax[1].set_ylabel("rhythm arrow per cycle, nats")
    ax[1].set_title(f"(b) {e3['N']} noisy coupled cells", fontsize=9, loc="left")
    ax[1].legend(fontsize=7, loc="center right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, "figs", f"g5_parts.{ext}"))
    plt.close(fig)

    # ---- Fig 3: data, accumulation and budgets
    d = r["E5_data"]
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.3))
    for i, x in enumerate(d["ecoli"]):
        lab = "E. coli lineages (8 sets)" if i == 0 else None
        labn = "same cycles shuffled" if i == 0 else None
        ax[0].plot(x["ns"], x["A_n"], "-", color=GREEN, lw=1.4, alpha=0.9, label=lab)
        ax[0].plot(x["ns"], x["A_n_shuffled"], ":", color=GREEN, lw=1.2, alpha=0.9, label=labn)
    he = d["heart"]["summary"]
    ax[0].plot(he["ns"], he["A_cum_median"], "-o", color=RED, ms=3.5, label="human heart (median of 54)")
    ax[0].plot(he["ns"], he["A_cum_shuffled_median"], ":", color=RED, lw=1.4, label="same beats shuffled")
    ki = d["kinesin"]
    am = float(np.median([k["a_per_step"] for k in ki]))
    ns = np.array([1, 3, 10, 30, 100])
    ax[0].plot(ns, am * ns, "-", color=BLUE, label="kinesin (renewal, median)")
    ax[0].axhline(3.285, color=GREY, lw=1, ls="--")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("cycles observed (steps, divisions, beats)")
    ax[0].set_ylabel("rhythm arrow accumulated, nats")
    ax[0].set_title("(a) accumulation: renewal, error-corrected, controlled", fontsize=9, loc="left")
    ax[0].legend(fontsize=6.5, loc="upper left")
    # budget vs visible per cycle
    pts = [("one ATP (reaction seen)", 20, 20, INK)]
    pts += [(None, 20, k["a_per_step"], BLUE) for k in ki]
    pts += [(None, 2.7e10 * 20, x["a_per_cycle"], GREEN) for x in d["ecoli"]]
    rows = d["heart"]["rows"]
    pts += [(None, x["budget_kT_per_beat"], x["a_per_beat"], RED) for x in rows]
    for lab, b, a, c in pts:
        ax[1].scatter([b], [a], s=14, color=c, alpha=0.75)
    xs = np.logspace(0, 23, 10)
    ax[1].plot(xs, xs, color=INK, lw=1)
    ax[1].text(2e5, 3e3, "ledger line:\narrow = budget", fontsize=7, color=INK)
    for t, x, y, c in [("molecule", 8, 60, INK), ("motor", 20, 0.15, BLUE), ("cell", 5e11, 600, GREEN), ("organism", 1e22, 300, RED)]:
        ax[1].text(x, y, t, fontsize=7.5, color=INK, ha="center")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlim(1, 1e24)
    ax[1].set_ylim(0.1, 1e6)
    ax[1].set_xlabel("energy budget per cycle, k_B T")
    ax[1].set_ylabel("rhythm arrow per cycle, nats")
    ax[1].set_title("(b) one budget, a shrinking visible share", fontsize=9, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, "figs", f"g5_data.{ext}"))
    plt.close(fig)
    return os.path.join(out, "numbers.tex")
