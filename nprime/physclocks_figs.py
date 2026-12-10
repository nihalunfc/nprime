"""Figures for study PC1 (physical systems with known dissipation). Input: the dict written by
physclocks.run (PC1_physical_clocks.json). Writes pc1_*.png (and .pdf) into the output folder."""
from __future__ import annotations

import json
import math
import os

import numpy as np

BLUE, ORANGE, GREEN, PURPLE = "#338ced", "#e76624", "#00a888", "#7a5cc4"
GREY, INK, RED = "#8a8f98", "#2b2f36", "#eb6263"
TYPE_COL = {"Galileo PHM": BLUE, "Galileo RAFS": GREEN, "GPS Rb": ORANGE, "GLONASS Cs": PURPLE}
KB, T_ENV = 1.380649e-23, 293.0


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b9bec6", "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.grid": True, "grid.color": "#eceef1", "grid.linewidth": 0.6,
                         "legend.frameon": False, "savefig.dpi": 200})


def _save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")


def fig_counter(res, out, plt):
    from .clockdata import nt_counter_q
    rot = res["colloid"]["rotational"]
    rows = rot["counter"]
    S = np.array([r["Sigma_cont"] for r in rows])
    Ss = np.array([r["Sigma_sector"] for r in rows])
    NT = np.array([r["NT"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
    a = ax[0]
    q = np.array([r["q"] for r in rows])
    a.loglog(S, q, "o-", color=BLUE, ms=4, lw=1.5, label="winding counter precision $q=J^2T/D$")
    a.loglog(S, S, "--", color=INK, lw=1, label="TUR limit $q=\\Sigma$ (model $\\sigma$)")
    a.loglog(S, Ss, ":", color=INK, lw=1, label="model-free lower bound on $\\Sigma$")
    a.set_xlabel("entropy produced $\\Sigma$ (nats, model)")
    a.set_ylabel("$q$")
    a.set_title("(a) rotating colloid: TUR holds with room", fontsize=9)
    a.legend(fontsize=7, loc="upper left")
    b = ax[1]
    grid = np.logspace(math.log10(S.min()), math.log10(S.max()), 40)
    F = [nt_counter_q(g) if g < 2000 else math.sqrt(g / (4 * math.pi)) + 0.37 for g in grid]
    b.semilogx(S, NT, "o-", color=BLUE, ms=4, lw=1.5, label="measured $N_T$ (winding angle)")
    b.semilogx(grid, F, "--", color=INK, lw=1, label="ideal counter at the TUR limit")
    b.semilogx(grid, np.sqrt(grid / (4 * math.pi)), color=GREY, lw=1, label="$\\sqrt{\\Sigma/4\\pi}$")
    b.axhline(2, color=GREY, lw=0.6)
    b.axvline(29.1, color=RED, lw=1, ls=":", label="frontier: $N_T=2$ needs $\\geq 29.1$ nats")
    b.set_ylim(0.9, 14)
    b.set_xlabel("entropy produced $\\Sigma$ (nats)")
    b.set_ylabel("instants told apart $N_T$")
    b.set_title("(b) the count stays under its price", fontsize=9)
    b.legend(fontsize=7, loc="upper left")
    _save(fig, out, "pc1_counter")
    plt.close(fig)


def fig_arrow(res, out, plt):
    from scipy.stats import norm
    rot = res["colloid"]["rotational"]
    ar = rot["arrow"]
    S = np.array([a["Sigma"] for a in ar])
    acc = np.array([a["accuracy"] for a in ar])
    se = np.array([a["acc_se"] for a in ar])
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
    a = ax[0]
    g = np.logspace(-1.3, 2, 100)
    a.semilogx(g, norm.cdf(np.sqrt(g / 2)), "--", color=INK, lw=1, label="prediction (weak drive)")
    a.errorbar(S, acc, yerr=1.96 * se, fmt="o-", color=BLUE, ms=4, lw=1.5, capsize=0, label="rotating colloid (data)")
    mc = rot.get("model_check", [])
    if mc:
        a.plot([mc[0]["Sigma_at_90"]], [0.9], "D", color=ORANGE, ms=6, zorder=5,
               label="fitted model, simulated (90% point)")
    a.axhline(0.9, color=GREY, lw=0.6)
    a.axvline(3.285, color=RED, lw=1, ls=":")
    a.text(3.4, 0.52, "3.285 nats", color=RED, fontsize=7)
    a.set_ylim(0.45, 1.02)
    a.set_xlabel("entropy produced in the segment (nats)")
    a.set_ylabel("direction guessed right")
    a.set_title("(a) arrow of time: learned later than predicted", fontsize=9)
    a.legend(fontsize=7, loc="lower right")
    b = ax[1]
    I = np.array([x["I_dir"] for x in ar])
    rows = rot["counter"]
    b.semilogx(S, I / math.log(2), "o-", color=BLUE, ms=4, lw=1.5, label="information about direction")
    Sc = np.array([r["Sigma_cont"] for r in rows])
    b.semilogx(Sc, np.log([r["NT"] for r in rows]) / math.log(2), "s-", color=ORANGE, ms=4, lw=1.5,
               label="information about the time ($\\log_2 N_T$)")
    b.axhline(0.5, color=GREY, lw=0.6)
    h4 = res["verdicts"]["H4"]
    for x, c in ((h4["Sigma_dir_halfbit"], BLUE), (h4["Sigma_time_halfbit"], ORANGE)):
        b.axvline(x, color=c, lw=0.8, ls=":")
    b.set_ylim(0, 2.4)
    b.set_xlabel("entropy produced (nats)")
    b.set_ylabel("bits")
    b.set_title(f"(b) direction before duration: x{h4['ratio']:.1f} in entropy", fontsize=9)
    b.legend(fontsize=7, loc="upper left")
    _save(fig, out, "pc1_arrow")
    plt.close(fig)


def fig_equilibrium(res, out, plt):
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.1))
    cols = [BLUE, GREEN, GREEN, PURPLE, ORANGE, GREY]
    sets = res["colloid"]["equilibrium"] + [res["colloid"]["rotational_x"]]
    a = ax[0]
    for e, c in zip(sets, cols):
        x = [r["T_over_tau"] for r in e["counts"]]
        y = [r["NT"] for r in e["counts"]]
        a.semilogx(x, y, "-", color=c, lw=1.4, label=e["name"])
    a.axhline(1.142, color=RED, lw=1, ls=":")
    a.text(0.006, 1.146, "free diffusion 1.142", color=RED, fontsize=7)
    a.set_xlabel("history length / relaxation time")
    a.set_ylabel("instants told apart $N_T$")
    a.set_title("(a) a trapped particle forgets its start", fontsize=9)
    a.set_ylim(0.98, 1.17)
    b = ax[1]
    for e, c in zip(sets, cols):
        L = [x["L"] for x in e["arrow"] if x["segments"] >= 50]
        A = [x["accuracy"] for x in e["arrow"] if x["segments"] >= 50]
        b.semilogx(L, A, "o-", color=c, ms=3, lw=1.1, label=e["name"])
    Lg = np.logspace(0, 4, 50)
    b.fill_between(Lg, 0.47, 0.53, color="#eceef1", lw=0, label="pre-registered band")
    b.set_xlabel("segment length (samples)")
    b.set_ylabel("direction guessed right")
    b.set_title("(b) arrow test on the records", fontsize=9)
    b.set_ylim(0.44, 1.0)
    b.legend(fontsize=6.5, loc="upper left")
    _save(fig, out, "pc1_equilibrium")
    plt.close(fig)


def fig_clocks(res, out, plt, lab_ref=None):
    sats = res["gnss"]["satellites"]
    P = {"Galileo PHM": 70.0, "Galileo RAFS": 35.0, "GPS Rb": 39.0, "GLONASS Cs": 80.0}
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    rng = np.random.default_rng(0)
    pg = np.logspace(-1, 3, 50)
    ax.loglog(pg, np.sqrt(pg * 86400 / (KB * T_ENV) / (4 * math.pi)), "--", color=INK, lw=1,
              label="counter ceiling $\\sqrt{\\Sigma/4\\pi}$, 1 day")
    for t, c in TYPE_COL.items():
        v = [s["NT_day"] for s in sats if s["type"] == t]
        x = P[t] * np.exp(rng.normal(0, 0.06, len(v)))
        ax.loglog(x, v, "o", color=c, ms=4, alpha=0.75, mec="white", mew=0.4, label=f"{t} ({len(v)})")
    if lab_ref:
        for name, p, nt in lab_ref:
            ax.loglog([p], [nt], "D", color=GREY, ms=5)
            ax.annotate(name, (p, nt), xytext=(-60, -14), textcoords="offset points", fontsize=7, color=INK)
    ax.set_xlabel("steady power drawn (W; upper nameplate value)")
    ax.set_ylabel("instants told apart in one day $N_T$")
    ax.set_title("Satellite atomic clocks beat the counter ceiling", fontsize=9)
    ax.set_xlim(8, 300)
    ax.set_ylim(2e12, 1e15)
    ax.legend(fontsize=6.5, loc="upper left")
    _save(fig, out, "pc1_clocks")
    plt.close(fig)


def make(res, out, lab_json=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    os.makedirs(out, exist_ok=True)
    if isinstance(res, str):
        res = json.load(open(res))
    lab_ref = None
    if lab_json and os.path.exists(lab_json):
        q = json.load(open(lab_json))
        lab_ref = []
        for c in q["clocks"]:
            if c.get("P") and "86400" in c.get("at", {}):
                lab_ref.append((c["name"].split(" (")[0] + " (lab)", c["P"], c["at"]["86400"]["NT"]))
    fig_counter(res, out, plt)
    fig_arrow(res, out, plt)
    fig_equilibrium(res, out, plt)
    fig_clocks(res, out, plt, lab_ref)
