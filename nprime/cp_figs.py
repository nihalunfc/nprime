"""Figures for study CP (counting ceiling). Run: python -m nprime.cp_figs docs/results/CP_ceiling.json OUTDIR"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"


def main(src, out):
    R = json.load(open(src))
    os.makedirs(out, exist_ok=True)
    F0 = R["F0"]
    # fig 1: the counterexample, count against T
    sc = R["counter"]["T_scan_lower_bounds"]
    T = [r["T"] for r in sc]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(T, [r["xK"] for r in sc], "o-", color=ORANGE, label="readout (state, K)")
    ax.plot(T, [r["K"] for r in sc], "s-", color=BLUE, label="readout K alone")
    ax.axhline(F0, color=RED, lw=1.5, ls="--", label=f"conjectured ceiling F0 = {F0} (Σ = 0)")
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.set_xlabel("length of history T"); ax.set_ylabel("time count N_T (rigorous lower bound)")
    ax.set_title("An equilibrium counter beats the sharp ceiling")
    ax.legend(frameon=False, fontsize=9); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"cp1_counterexample.{ext}"), dpi=200)
    plt.close(fig)
    # fig 2: shape, not scale
    pr = R["counter"]["profile"]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    ax[0].plot([p["t"] for p in pr], [p["kurtosis"] for p in pr], "o-", color=GREEN)
    ax[0].axhline(3, color=GREY, ls=":"); ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("t"); ax[0].set_ylabel("kurtosis of K_t"); ax[0].set_title("shape changes (intermittency)")
    ax[1].plot([p["t"] for p in pr], [p["var_over_t"] for p in pr], "o-", color=BLUE)
    ax[1].set_xscale("log"); ax[1].set_xlabel("t"); ax[1].set_ylabel("Var K_t / t"); ax[1].set_title("scale is sub-diffusive")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"cp2_shape.{ext}"), dpi=200)
    plt.close(fig)
    # fig 3: Gaussian class
    g = [r for r in R["gauss"]["rows"] if r["Pe"] > 0]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot([r["Pe"] for r in g], [r["N"] for r in g], "-", color=BLUE, lw=2, label="drift-diffusion counter N(Pe)")
    ax.plot([r["Pe"] for r in g], [r["ceiling"] for r in g], "--", color=RED, label="ceiling F0 + sqrt(Pe/4π)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Péclet number Pe = J²T/D (≤ Σ by the TUR)")
    ax.set_ylabel("time count N_T"); ax.set_title("Gaussian counters stay inside the ceiling")
    ax.legend(frameon=False, fontsize=9); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"cp3_gaussian.{ext}"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
