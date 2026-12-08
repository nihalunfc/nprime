"""Figures and a numbers summary for study G2b (quenched and curved random tensor networks)."""
from __future__ import annotations

import json
import math
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777", "#8a5cc2"
FAM_COL = {"F1": BLUE, "F2": ORANGE, "F3": GREEN}
FAM_LAB = {"F1": "F1: bonds 2 or 1 (diluted)", "F2": "F2: bonds 3 or 2", "F3": "F3: bonds 2, weights (1, t)"}


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 10, "legend.frameon": False, "legend.fontsize": 7.5})


def fig_threshold(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
    # (a) flat quenched: does the entropy of a fixed-shape network grow or shrink with size?
    a = ax[0]
    fq = r["flat_quenched"]
    for fam in ("F1", "F3", "F2"):
        tt = sorted([x for x in fq["slopes"] if x["family"] == fam], key=lambda x: x["Dt"])
        if tt:
            a.errorbar([x["Dt"] for x in tt], [x["dS1_dlnW"] for x in tt], [x["se1"] for x in tt],
                       color=FAM_COL[fam], marker="o", ms=4, lw=1.2, capsize=2, label=FAM_LAB[fam])
    a.set_ylabel(r"$dS/d\ln W$, W x W network (nats)")
    a.axhline(0, color=GREY, lw=0.8)
    lc = r["flat_quenched"]["levy_clark"]
    a.axvspan(lc["Dc"] - lc["err"], lc["Dc"] + lc["err"], color=GREY, alpha=0.15, lw=0)
    a.text(lc["Dc"], a.get_ylim()[0] * 0.95, "Levy-Clark\n2.02(7)", ha="center", va="bottom", fontsize=7, color=GREY)
    a.axvline(1 + math.sqrt(2), color=RED, lw=1, ls="--")
    a.text(1 + math.sqrt(2) - 0.01, a.get_ylim()[0] * 0.9, "annealed\n1+√2", ha="right", va="bottom", fontsize=7, color=RED)
    a.set_xlabel(r"bond dimension $\tilde D=\exp\langle \ln D\rangle$")
    a.set_title("(a) flat bulk, sampled (quenched) networks")
    a.legend(loc="upper left")
    # (b) hyperbolic annealed: slope per layer
    a = ax[1]
    h = r["hyperbolic_annealed"]
    L = [x for x in h["layer"] if x["D"] <= 2.2]
    a.plot([x["D"] for x in L], [x["slope_per_layer"] for x in L], "o", color=PURPLE, ms=4, label="exact (Kac-Ward), disk")
    if h["linear_fit"]:
        xs = np.linspace(h["Dc"], 2.0, 50)
        a.plot(xs, np.polyval(h["linear_fit"], xs), color=PURPLE, lw=1, alpha=0.7)
        a.axvline(h["Dc"], color=PURPLE, lw=0.8, ls=":")
        a.text(h["Dc"] + 0.01, 0.45, f"$D_c^{{hyp}}$ = {h['Dc']:.3f}", fontsize=8, color=PURPLE)
    a.axvline(1 + math.sqrt(2), color=RED, lw=1, ls="--")
    a.set_xlabel("bond dimension D")
    a.set_ylabel("entropy added per layer (nats)")
    a.set_title("(b) hyperbolic bulk, averaged (annealed)")
    a.legend(loc="lower right")
    # (c) hyperbolic quenched: slope dS/dK
    a = ax[2]
    hq = r["hyperbolic_quenched"]
    for fam, col, lab in (("M", BLUE, "diluted: bonds 2 or 1"), ("F3", GREEN, "uniform: bonds 2, weights (1, t)")):
        ss = sorted([x for x in hq["slopes"] if x.get("family", "M") == fam], key=lambda x: x["Dt"])
        if ss:
            a.errorbar([x["Dt"] for x in ss], [x["dS1_dK"] for x in ss], [x["se"] for x in ss], color=col,
                       marker="o", ms=4, lw=1.2, capsize=2, label=lab)
    a.axhline(0, color=GREY, lw=0.8)
    if h["Dc"]:
        a.axvline(h["Dc"], color=PURPLE, lw=0.8, ls=":", label="annealed threshold")
    a.set_xlabel(r"bond dimension $\tilde D$")
    a.set_ylabel("entropy added per layer (nats)")
    a.set_title("(c) hyperbolic bulk, sampled (quenched)")
    a.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_grade(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
    a = ax[0]
    rows = r["flat_quenched"]["rows"]
    for fam, p, col in (("F1", 0.7, GREY), ("F1", 0.92, BLUE), ("F1", 1.0, GREEN), ("F2", 0.3, ORANGE)):
        rr = sorted([x for x in rows if x["family"] == fam and x["p"] == p], key=lambda x: x["W"])
        if rr:
            a.errorbar([x["W"] for x in rr], [2 * x["S1"] for x in rr], [2 * x["S1_se"] for x in rr], color=col,
                       marker="o", ms=4, lw=1.2, capsize=2, label=f"$\\tilde D$ = {rr[0]['Dt']:.2f}")
    a.axhline(1, color=RED, lw=0.8, ls="--")
    a.text(8.9, 0.93, "one nat", color=RED, fontsize=7, ha="right", va="top")
    a.set_xlabel("boundary size W (square W x W network)")
    a.set_ylabel("information between the two ends, 2S (nats)")
    a.set_title("(a) flat: grows with size")
    a.legend(loc="upper left")
    a = ax[1]
    for g, col in zip(r["hyperbolic_annealed"]["grade"], (BLUE, ORANGE)):
        ell = np.array(g["ell"])
        a.plot(np.log2(ell), g["S2"], "o-", color=col, ms=4, lw=1.2, label=f"D = {g['D']:g}")
    a.set_xlabel(r"$\log_2$ of interval length $\ell$")
    a.set_ylabel(r"$S_2(\ell)$ (nats)")
    a.set_title("(b) hyperbolic: entropy is log of size")
    a.legend(loc="upper left")
    a = ax[2]
    mi = r["hyperbolic_annealed"]["mutual_information"]
    cols = plt.cm.viridis(np.linspace(0.0, 0.9, len(mi["rows"])))
    for row, col in zip(mi["rows"], cols):
        n = [4 * 2 ** k for k in row["K"]]
        a.plot(n, row["I2"], "o-", color=col, ms=3, lw=1, label=f"D = {row['D']:g}")
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_ylim(0.01, 60)
    a.axhline(1, color=RED, lw=0.8, ls="--")
    a.set_xlabel("boundary sites n (two arcs of 3n/8, fixed shape)")
    a.set_ylabel(r"mutual information $I_2$ (nats)")
    a.set_title("(c) hyperbolic: information saturates")
    a.legend(loc="upper right", ncol=2, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def summary(r):
    v = r["verdict"]
    return v


def build(results, out):
    with open(results) as fh:
        r = json.load(fh)
    os.makedirs(out, exist_ok=True)
    fig_threshold(r, os.path.join(out, "g2b_threshold.png"))
    fig_grade(r, os.path.join(out, "g2b_grade.png"))
    with open(os.path.join(out, "g2b_summary.json"), "w") as fh:
        json.dump(summary(r), fh, indent=1)
    return out
