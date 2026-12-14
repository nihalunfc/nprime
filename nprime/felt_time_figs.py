"""Figures for study FT. python -m nprime.felt_time_figs --d1 PATH --json FT.json --out DIR"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nprime.felt_time import load_d1, fixations

BLUE, ORANGE, GREEN, RED, INK, GRID = "#338ced", "#e76624", "#00a888", "#eb6263", "#222222", "#dddddd"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    R = json.load(open(a.json))
    pp = R["D1"]["per_participant"]
    subs = sorted(pp, key=lambda k: pp[k]["pc"])
    # fig1: per-participant ratios
    fig, ax = plt.subplots(figsize=(7, 4.0))
    x = np.arange(len(subs))
    for key, col, lab, mk in (("pc", BLUE, "watching ÷ one picture", "o"),
                              ("ac", ORANGE, "scrolling ÷ one picture", "s"),
                              ("ap", GREEN, "scrolling ÷ watching", "^")):
        ax.scatter(x, [np.exp(pp[s][key]) for s in subs], s=36, color=col, marker=mk, label=lab,
                   edgecolor="white", linewidth=1, zorder=3)
    ax.axhline(1, color=INK, lw=1)
    ax.set_xticks(x, [str(s) for s in subs], fontsize=7)
    ax.set_xlabel("participant (sorted)")
    ax.set_ylabel("felt-duration ratio, same clock time")
    ax.set_title("A stream of pictures feels shorter than one picture (22 of 23)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    save(fig, a.out, "ft1_ratios")
    # fig2: E/T against picture count
    d = load_d1(a.d1)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for cond, col, mk in (("constant", INK, "o"), ("passive", BLUE, "o"), ("active", ORANGE, "s")):
        g = d[d.session_type == cond]
        jit = np.random.default_rng(1).normal(0, 0.03, len(g)) if cond == "constant" else 0
        ax.scatter(g.Npic * np.exp(jit), g.E / g["T"], s=12, alpha=0.45, color=col, marker=mk,
                   label={"constant": "one picture", "passive": "watching", "active": "scrolling"}[cond])
    ph = R["D1_post_hoc"]["PH2_pooled"]
    n = np.linspace(1, 20, 50)
    c0 = np.exp(np.mean(d.lnE - d.lnT) - ph["beta_N"] * np.mean(d.lnN))
    ax.plot(n, c0 * n ** ph["beta_N"], color=RED, lw=2,
            label=f"fit  N^{ph['beta_N']:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("time count of the picture stream, N_pic = e^H")
    ax.set_ylabel("felt ÷ clock duration")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("More distinct instants shown, less time felt", fontsize=10)
    save(fig, a.out, "ft2_count_law")
    # fig3: compression vs fixation change and recognition change
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
    dl = [pp[s]["ap"] for s in subs]
    df = [pp[s]["dlnF"] for s in subs]
    dr = [pp[s]["dR"] for s in subs]
    axs[0].scatter(df, np.exp(dl), color=GREEN, s=30, edgecolor="white", zorder=3)
    axs[0].set_xlabel("Δ ln fixations (scrolling − watching)")
    axs[0].set_ylabel("felt ratio scrolling ÷ watching")
    axs[0].set_title(f"ρ = {R['D1']['H4']['c_rho']:.2f} (predicted > 0)", fontsize=9)
    axs[1].scatter(dr, np.exp(dl), color=BLUE, s=30, edgecolor="white", zorder=3)
    axs[1].set_xlabel("Δ recognition (scrolling − watching)")
    axs[1].set_title(f"ρ = {R['D1']['H4']['b_rho']:.2f} (p = {R['D1']['H4']['b_p_one_sided']:.2f})", fontsize=9)
    for ax in axs:
        ax.axhline(1, color=INK, lw=0.8)
    save(fig, a.out, "ft3_retained")
    # fig4: D2 slopes
    d2 = R.get("D2", {})
    ex = [k for k in sorted(d2) if k.startswith("Exp")]
    if ex:
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        vals = [100 * d2[k]["slope_per_item"] for k in ex]
        ax.barh(range(len(ex)), vals, color=[BLUE if v < 0 else ORANGE for v in vals], height=0.6)
        ax.set_yticks(range(len(ex)), [d2[k]["name"] for k in ex], fontsize=8)
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlabel("% change in reproduced duration per extra item held")
        ax.invert_yaxis()
        save(fig, a.out, "ft4_load")


if __name__ == "__main__":
    main()
