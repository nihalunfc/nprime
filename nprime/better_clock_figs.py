"""Figures for study BC1 (better clock). Usage: python -m nprime.better_clock_figs --res DIR --out FIGDIR"""
from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

F0 = 1.14218
BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(os.path.join(a.res, "BC1_better_clock_sim.json")))
    D = json.load(open(os.path.join(a.res, "BC1_better_clock_data.json")))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: count vs ceiling (H1) and count curve (H6)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for fam, col, lab in [("opt", BLUE, "coherent escapement (tuned)"), ("kraw", ORANGE, "coherent, perfect-transfer couplings")]:
        c = S["H6"][fam]["curve"]
        n = np.array([r["n"] for r in c]); N = np.array([r["NT_counter"] for r in c])
        ceil = np.array([r["ceiling"] for r in c])
        ax[0].loglog(n, N, "o-", color=col, label=lab + ": count")
        if fam == "opt":
            ax[0].loglog(n, ceil, "--", color=GREY, label="classical ceiling F0+√(Σ/4π)")
            Nf = [r.get("NT_full") for r in c]
            m = [x is not None for x in Nf]
            ax[0].loglog(n[m], np.array(Nf, dtype=object)[m].astype(float), "s:", color=GREEN, label="full-state (vernier) reading")
            R0 = S["H6"][fam]["R0"]
            ax[0].loglog(n, F0 + np.sqrt(n * R0 / (2 * math.pi)), color=BLUE, alpha=0.3, lw=4, label="law F0+√(nR/2π)")
    ax[0].set_xlabel("ticks n"); ax[0].set_ylabel("instants told apart N_T"); ax[0].legend(fontsize=7.5)
    ax[0].set_title("16 sites, 8 nats per tick")
    # share bars H1
    labs = ["classical ring", "coherent, perfect-transfer", "coherent, tuned"]
    sh = [S["H1"]["classical"]["share"], S["H1"]["kraw"]["share"], S["H1"]["opt"]["share"]]
    ax[1].bar(labs, sh, color=[GREY, ORANGE, BLUE])
    ax[1].axhline(1, color=RED, ls="--"); ax[1].text(2.4, 1.05, "ceiling", color=RED, ha="right")
    for i, v in enumerate(sh):
        ax[1].text(i, v * 1.05 + 0.1, f"{v:.2f}", ha="center")
    ax[1].set_ylim(0, max(sh) * 1.18)
    ax[1].set_ylabel("share of the ceiling 4π(N_T−F0)²/Σ"); ax[1].set_title("200 ticks, 16 sites, 6 nats per tick")
    ax[1].tick_params(axis="x", labelsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "bc1_ceiling.png"), dpi=150); plt.close(fig)

    # Fig 2: budget (H3) + dephasing (H4)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    cols = {"8": GREEN, "16": BLUE, "32": ORANGE}
    for d, col in cols.items():
        if d in S["H3"]["quantum"]["opt"]:
            r = S["H3"]["quantum"]["opt"][d]["rows"]
            ax[0].plot([x["sigma"] for x in r], [x["NT_budget"] for x in r], "o-", color=col, label=f"coherent, {d} sites")
        if d in S["H3"]["classical"]:
            r = S["H3"]["classical"][d]["rows"]
            ax[0].plot([x["sigma"] for x in r], [x["NT_budget"] for x in r], "s--", color=col, alpha=0.6, label=f"classical, {d} states")
    ax[0].axhline(F0 + math.sqrt(2000 / (4 * math.pi)), color=RED, ls=":", label="classical ceiling")
    ax[0].set_xscale("log"); ax[0].set_xlabel("entropy per tick σ (nats)"); ax[0].set_ylabel("N_T for a budget of 2000 nats")
    ax[0].legend(fontsize=7); ax[0].set_title("How much to spend per tick")
    for fam, col in [("opt", BLUE), ("kraw", ORANGE)]:
        r = S["H4"][fam]["rows"]
        k = np.array([x["kappa"] for x in r]); s = np.array([x["share"] for x in r])
        ax[1].plot(np.where(k == 0, 3e-3, k), s, "o-", color=col, label={"opt": "tuned", "kraw": "perfect-transfer"}[fam])
    ax[1].axhline(1, color=RED, ls="--"); ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("dephasing rate κ (κ=0 drawn at 0.003)"); ax[1].set_ylabel("share of the ceiling")
    ax[1].legend(fontsize=8); ax[1].set_title("Coherence is the resource")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "bc1_budget.png"), dpi=150); plt.close(fig)

    # Fig 3: data
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    names = {"cs5071a": "caesium 5071A", "gps": "GPS 1 PPS", "ocxo": "quartz OCXO"}
    for cid, col in [("cs5071a", BLUE), ("gps", GREEN), ("ocxo", ORANGE)]:
        c = D["D3"]["by_clock"][cid]
        ax[0].loglog(c["NT_curve"]["T"], c["NT_curve"]["NT"], "o-", ms=3, color=col, label=names[cid])
    T = np.logspace(1, 5.2, 10)
    ax[0].loglog(T, 3e9 * T / 10, ":", color=GREY, label="slope 1 (record law)")
    ax[0].loglog(T, 3e9 * np.sqrt(T / 10), "--", color=GREY, label="slope ½ (counter law)")
    ax[0].set_xlabel("horizon T (s)"); ax[0].set_ylabel("N_T"); ax[0].legend(fontsize=7.5)
    ax[0].set_title("Real clocks (vs H-maser)")
    labs, vals, cl = [], [], []
    for key, short, long_ in [("D1", "ocxo", "cs5071a"), ("D2", "ocxo", "gps")]:
        for nm in (short, long_, "steered"):
            labs.append(("steered\n" + names[long_].split()[0]) if nm == "steered" else names[nm].replace(" ", "\n"))
            vals.append(D[key]["NT"][nm]); cl.append(RED if nm == "steered" else GREY)
    ax[1].bar(range(len(vals)), vals, color=cl); ax[1].set_yscale("log")
    ax[1].set_xticks(range(len(vals))); ax[1].set_xticklabels(labs, fontsize=7)
    ax[1].set_ylabel(f"N_T over {int(D['T_horizon'])} s"); ax[1].set_title("Steering: GPS helps, caesium does not")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "bc1_data.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
