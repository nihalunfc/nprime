"""Figures for study SE1 (sleep across thalamus/neocortex; cells to tissue in cultures).

    python -m nprime.sleep_emergence_figs RESULTS.json OUTDIR
"""
import datetime
import json
import os
import sys

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a"


def figs(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # ---- figure 1: sleep
    rows = [r for r in res.get("sleep_sessions", []) if "states" in r and "wake" in r["states"] and "nrem" in r["states"]]
    if rows:
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
        for j, (ds, col, name) in enumerate((("000056", BLUE, "thalamus + cortex (mouse)"),
                                             ("000041", ORANGE, "frontal neocortex shanks (rat)"))):
            rr = [r for r in rows if r["dataset"] == ds]
            for r in rr:
                ax[j].plot([0, 1], [r["states"]["wake"]["C_brain_net"], r["states"]["nrem"]["C_brain_net"]],
                           "-o", color=col, alpha=0.6, ms=3)
            ax[j].axhline(1, color=RED, ls="--", lw=1)
            ax[j].text(0.5, 1.02, "one nat (emergent)", color=RED, ha="center", va="bottom", fontsize=8)
            ax[j].set_xticks([0, 1], ["awake", "NREM"])
            ax[j].set_xlim(-0.3, 1.3)
            ax[j].set_ylim(-0.05, 1.15)
            ax[j].set_ylabel("collective information C (nats)")
            ax[j].set_title(f"{name}\n{len(rr)} sessions", fontsize=10)
        for r in rows:
            g = r.get("grade", {})
            if "nrem" in g:
                p = np.array(g["nrem"]["points"], float)
                col = BLUE if r["dataset"] == "000056" else ORANGE
                ax[2].plot(p[:, 0], p[:, 1], ".", color=col, alpha=0.35, ms=3)
                xs = np.linspace(0, max(p[:, 0]), 10)
                ax[2].plot(xs, g["nrem"]["a"] + g["nrem"]["k"] * xs, "-", color=col, alpha=0.35, lw=0.8)
        ax[2].axhline(1, color=RED, ls="--", lw=1)
        ax[2].set_xlabel("units used (subsamples)")
        ax[2].set_ylabel("C in NREM (nats)")
        ax[2].set_title("S7: does C grow with the number of units?", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "se1_sleep.png"), dpi=160)
        fig.savefig(os.path.join(out, "se1_sleep.pdf"))
        plt.close(fig)
    # ---- figure 2: cultures
    cv = res.get("culture_verdicts")
    if cv:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        cols = [BLUE, ORANGE, GREEN, "#9b59b6", "#c49a00", "#555555", RED]
        for i, (c, v) in enumerate(sorted(cv["cultures"].items())):
            ax[0].plot(v["days"], v["C_within_median"], "-o", ms=2.5, lw=1, color=cols[i % 7], label=f"culture {c}")
            ax[1].plot(v["days"], v["C_tissue"], "-o", ms=2.5, lw=1, color=cols[i % 7])
        for a, t in zip(ax, ("inside a tile (median of tiles)", "whole tissue (tiles as parts)")):
            a.axhline(1, color=RED, ls="--", lw=1)
            a.set_xlabel("days since first recording")
            a.set_title(t, fontsize=10)
        ax[0].set_ylabel("collective information C (nats)")
        ax[0].legend(fontsize=7, frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "se1_cultures.png"), dpi=160)
        fig.savefig(os.path.join(out, "se1_cultures.pdf"))
        plt.close(fig)


if __name__ == "__main__":
    figs(json.load(open(sys.argv[1])), sys.argv[2])
