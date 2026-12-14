"""Figures for study DM (the DEAD model). python -m nprime.dead_model_figs --a A.json --bcd BCD.json --out DIR"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#9a9a9a"
COL = {"C": ORANGE, "D": BLUE, "H": GREEN}
NAME = {"C": "centralised hub", "D": "local rules only", "H": "local + hub (polycentric)"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def fig_agents(A, out):
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    g = [r for r in A["grid"] if r["tau"] == 20 and r["b"] == 0.5]
    for k, rho in enumerate((0.1, 0.9)):
        rows = sorted([r for r in g if r["rho"] == rho], key=lambda r: r["N"])
        Ns = [r["N"] for r in rows]
        for a in "CDH":
            ax[k].plot(Ns, [r["err" + a] for r in rows], "o-", color=COL[a], label=NAME[a], ms=3)
        ref = sorted([r for r in A["hub_delay_cost"] if r["rho"] == rho], key=lambda r: r["N"])
        ax[k].plot([r["N"] for r in ref], [r["errC_nodelay"] for r in ref], "--", color=ORANGE, lw=1, label="hub, instant messages")
        ax[k].set_xscale("log", base=2); ax[k].set_xlabel("number of sites N")
        ax[k].set_title(f"global share = {rho}")
    ax[0].set_ylabel("tracking error (world variance = 1)")
    ax[0].legend(frameon=False, fontsize=7)
    cr = A["crossover"]
    for N, ls in ((16, ":"), (256, "-")):
        rows = sorted([r for r in cr if r["N"] == N and r["rho"] == 0.9], key=lambda r: r["tau"])
        t = [r["tau"] for r in rows]
        for a in "CDH":
            ax[2].plot(t, [r["err" + a] for r in rows], ls, color=COL[a], marker="o", ms=3)
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlabel("world time constant (hop times)"); ax[2].set_title("slower worlds (N=16 dotted, 256 solid)")
    save(fig, out, "dm1_agents")


def fig_retro(A, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.9))
    for k, r in enumerate(A["retro"]):
        for a in "CDH":
            ax[k].plot(r["lags"], r[a], color=COL[a], label=NAME[a])
        ax[k].plot(r["lags"], r["g_self"], "--", color=GREY, lw=1, label="global part's own memory")
        ax[k].axhline(0.5, color=GREY, lw=0.6)
        ax[k].set_xlabel("how far back (ticks)"); ax[k].set_title(f"global share {r['rho']}")
        ax[k].set_ylim(-0.05, 1.02)
    ax[0].set_ylabel("past global value recovered, R²")
    ax[0].legend(frameon=False, fontsize=7)
    save(fig, out, "dm2_retrodiction")


def fig_ca(B, out):
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    rules = B["rules"]
    for r, v in rules.items():
        ax[0].plot(range(len(v)), v, color=GREY, lw=0.3, alpha=0.5)
    hl = {"150": BLUE, "30": GREEN, "110": ORANGE, "184": RED, "90": "k"}
    for r, c in hl.items():
        ax[0].plot(range(len(rules[r])), rules[r], color=c, lw=1.6, label=f"rule {r}")
    ax[0].set_xlabel("steps back"); ax[0].set_ylabel("share of the past recoverable from the present")
    ax[0].set_title(f"all 256 local rules, ring of {B['L']} (exact)"); ax[0].legend(frameon=False, fontsize=7)
    for f, c in (("0", "k"), ("1", BLUE), ("2", GREEN), ("4", ORANGE)):
        rows = B["open_closed"][f]
        lab = "closed (isolated ring)" if f == "0" else f"open, {f} edge cell(s) swapped with a bath"
        ax[1].plot([r["t"] for r in rows], [r["recovered"] for r in rows], "o-", color=c, ms=3, label=lab)
        ax[2].plot([r["t"] for r in rows], [r["left_block_entropy_bits"] for r in rows], "o-", color=c, ms=3)
    ax[1].set_xscale("log"); ax[1].set_xlabel("time"); ax[1].set_ylabel("initial interior bits recovered")
    ax[1].set_title("reversible local rule: open vs closed"); ax[1].legend(frameon=False, fontsize=6.5)
    ax[2].set_xscale("log"); ax[2].set_xlabel("time"); ax[2].set_ylabel("coarse entropy of the ordered half (bits)")
    ax[2].set_title("closed recurs; open keeps its arrow")
    save(fig, out, "dm3_local_rules")


def fig_cosmo(C, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.9))
    rows = C["ensembles"]
    s = [r["sigma_kappa"] for r in rows]
    ax[0].plot(s, [r["collapsed_frac_end"] for r in rows], "o-", color=RED, label="patches collapsed")
    ax[0].plot(s, [1 - r["retro_info_frac"] for r in rows], "o-", color=BLUE, label="initial curvature information lost")
    ax[0].set_xscale("log"); ax[0].set_xlabel("spread of initial curvature"); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("collapse erases the past, but not all of it")
    tw = C["two_region_check"]
    for k, c in ((1.0, RED), (5.0, ORANGE), (20.0, GREEN)):
        rr = [r for r in tw if r["k_under"] == k]
        ax[1].plot([r["mass_ratio"] for r in rr], [r["min_qD"] for r in rr], "o-", color=c, label=f"void curvature {k:g}")
    ax[1].axhline(0, color=GREY, lw=0.6)
    for r in rows:
        ax[1].scatter([1.5], [r["min_qD"]], color=BLUE, s=10)
    ax[1].text(1.6, 0.25, "Gaussian\nensembles", fontsize=7, color=BLUE)
    ax[1].set_xscale("log"); ax[1].set_xlabel("void-to-cluster mass ratio"); ax[1].set_ylabel("lowest average deceleration q")
    ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("average acceleration needs void + collapse")
    save(fig, out, "dm4_patches")


def fig_macro(D, out):
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9))
    for L, c in ((8, ORANGE), (16, BLUE), (24, GREEN)):
        rr = [r for r in D["ising2d"] if r["L"] == L and r["beta"] <= 0.46]
        if not rr:
            continue
        b = [r["beta"] for r in rr]
        ax[0].plot(b, [r["r2_macro_plus_micro"] - r["r2_macro"] for r in rr], "o-", color=c, ms=3, label=f"{L}x{L}")
    ax[0].axvline(0.4407, color=GREY, lw=0.6); ax[0].text(0.443, 0.15, "critical", fontsize=7, color=GREY)
    ax[0].set_xlabel("coupling beta"); ax[0].set_ylabel("extra R² from all micro spins")
    ax[0].set_title("2D Ising: macro closes"); ax[0].legend(frameon=False, fontsize=7)
    for N, c in ((8, ORANGE), (32, BLUE), (128, GREEN)):
        rr = [r for r in D["cw"] if r["N"] == N]
        ax[1].plot([r["beta"] for r in rr], [r["C"] for r in rr], color=c, label=f"N={N}")
        ax[2].plot([r["beta"] for r in rr], [r["psi"] for r in rr], color=c, label=f"N={N}")
    ax[1].axhline(1, color=GREY, lw=0.6); ax[1].set_ylim(0, 6)
    ax[1].set_xlabel("coupling beta"); ax[1].set_ylabel("collective information (nats)")
    ax[1].set_title("Curie-Weiss: one-nat onset"); ax[1].legend(frameon=False, fontsize=7)
    ax[2].axhline(0, color=GREY, lw=0.6); ax[2].set_yscale("symlog", linthresh=0.01)
    ax[2].set_xlabel("coupling beta"); ax[2].set_ylabel("Rosas Psi (nats)")
    ax[2].set_title("Curie-Weiss: Psi stays negative")
    save(fig, out, "dm5_macros")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--bcd", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    A = json.load(open(a.a))["A"]; X = json.load(open(a.bcd))
    fig_agents(A, a.out); fig_retro(A, a.out)
    fig_ca(X["B"], a.out); fig_cosmo(X["C"], a.out); fig_macro(X["D"], a.out)


if __name__ == "__main__":
    main()
