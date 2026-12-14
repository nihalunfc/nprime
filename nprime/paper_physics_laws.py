"""Figures and number macros for the paper 'Physics in the currency of instants' (study PL).

Run: python -m nprime.paper_physics_laws --results docs/results/PL_physics_laws.json --paper docs/paper/physics-laws
"""
from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def fmt(x, d=3):
    return f"{x:.{d}g}"


def numbers(r):
    m = {}
    e1 = r["E1_zeroth"]; m["zeroEqualNT"] = f"{e1['equal_T_NT']:.4f}"; m["zeroViol"] = str(e1["violations"])
    m["zeroT"] = fmt(e1["T"])
    e2 = r["E2_relax"]
    m["relaxCases"] = str(e2["cases"]); m["relaxViol"] = str(e2["violations"])
    m["spentViol"] = str(e2["spent_violations"])
    m["effMedian"] = f"{100*e2['efficiency_lnNT_over_D0']['median']:.1f}"
    m["effMax"] = f"{100*e2['efficiency_lnNT_over_D0']['max']:.1f}"
    e3 = r["E3_entropic_time"]
    m["etN"] = str(e3["n"]); m["etSpreadT"] = f"{e3['NT_at_t']['spread_ratio']:.1f}"
    m["etSpreadS"] = f"{e3['NT_at_Sigma']['spread_ratio']:.2f}"
    m["etMinT"] = f"{e3['NT_at_t']['min']:.2f}"; m["etMaxT"] = f"{e3['NT_at_t']['max']:.2f}"
    m["etMinS"] = f"{e3['NT_at_Sigma']['min']:.2f}"; m["etMaxS"] = f"{e3['NT_at_Sigma']['max']:.2f}"
    m["etRank"] = f"{e3['rank_corr_with_affinity']:.2f}"; m["etRms"] = f"{e3['one_parameter_fit_rms']:.3f}"
    rows = {(d["affinity"], d["mean_dSigma"]): d for d in r["E4_backwards"]["rows"]}
    m["backOne"] = f"{rows[(0.1,1.0)]['P_backwards']:.2f}"
    m["backTen"] = f"{100*rows[(0.1,10.0)]['P_backwards']:.1f}"
    m["backThirty"] = f"{rows[(0.1,30.0)]['P_backwards']:.0e}".replace("e-0", "\\times10^{-") + "}"
    e5 = r["E5_newton"]
    f = {d["r"]: d for d in e5["free"]}; g = {d["r"]: d for d in e5["force"]}
    m["freeHundred"] = f"{f[100]['NT']:.1f}"; m["freeHundredTh"] = f"{f[100]['theory']:.1f}"
    m["forceHundred"] = f"{g[100]['NT']:.1f}"; m["forceHundredTh"] = f"{g[100]['theory']:.1f}"
    m["freeThree"] = f"{f[300]['NT']:.1f}"; m["freeThreeTh"] = f"{f[300]['theory']:.1f}"
    m["forceThree"] = f"{g[300]['NT']:.1f}"; m["forceThreeTh"] = f"{g[300]['theory']:.1f}"
    e6 = r["E6_quantum"]
    m["qCases"] = str(e6["cases"]); m["qViol"] = str(e6["violations_NT_le_expHE"])
    m["qML"] = f"{e6['adversarial_max_ratio_ML']:.1f}"; m["qMLrand"] = f"{e6['max_ratio_ML']:.2f}"
    m["qMT"] = f"{max(e6['adversarial_max_ratio_MT'], e6['max_ratio_MT']):.2f}"
    e7 = r["E7_kac"]
    m["kacN"] = str(e7["N"]); m["kacFine"] = f"{e7['fine_NT']:.0f}"; m["kacCoarse"] = f"{e7['coarse_NT']:.1f}"
    m["kacSteps"] = str(e7["steps_to_95pct"]); m["kacFalls"] = str(e7["coarse_entropy_falls_before_95pct"])
    e8 = r["E8_constants"]
    m["kaonEvents"] = f"{e8['kaon']['events_needed_90']:.2g}".replace("e+04", "\\times10^{4}")
    m["kaonKL"] = f"{e8['kaon']['KL_per_event']:.2e}".replace("e-05", "\\times10^{-5}")
    return m


def figs(r, out):
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    e3 = r["E3_entropic_time"]
    a = np.array([s["a"] for s in e3["samples"]]); k = np.array([s["k"] for s in e3["samples"]])
    nt = np.array([s["NT_t"] for s in e3["samples"]]); ns = np.array([s["NT_S"] for s in e3["samples"]])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    sc = ax[0].scatter(k, nt, c=np.log10(a), s=9, cmap="viridis")
    ax[0].set_xscale("log"); ax[0].set_xlabel("rate k"); ax[0].set_ylabel(r"$N_T$ at $t=%g$" % e3["t_fixed"])
    ax[0].set_title("clock time t", fontsize=9)
    ax[1].scatter(a, ns, c=np.log10(a), s=9, cmap="viridis")
    aa = np.geomspace(a.min(), a.max(), 100)
    ax[1].plot(aa, np.sqrt(e3["Sigma_fixed"] / (4 * math.pi) * np.tanh(aa / 2) / (aa / 2)) + 0.37, "k-", lw=0.8,
               label="one-parameter law")
    ax[1].axhline(e3["ceiling_at_Sigma"], color="C3", lw=0.8, ls="--", label="ceiling")
    ax[1].set_xscale("log"); ax[1].set_xlabel("affinity per jump a"); ax[1].set_ylabel(r"$N_T$ at $\Sigma=%g$" % e3["Sigma_fixed"])
    ax[1].set_title(r"entropic time $\Sigma$", fontsize=9); ax[1].legend(fontsize=6, frameon=False)
    rows = r["E4_backwards"]["rows"]
    for aff, c in zip([0.1, 1.0, 3.0], ["C0", "C1", "C2"]):
        xs = [d["mean_dSigma"] for d in rows if d["affinity"] == aff]
        ys = [d["P_backwards"] for d in rows if d["affinity"] == aff]
        ax[2].loglog(xs, np.maximum(ys, 1e-12), "o-", color=c, ms=3, label=f"a={aff}")
    ax[2].set_xlabel(r"mean entropy per tick (nats)"); ax[2].set_ylabel("P(entropy runs back)")
    ax[2].set_title("one history", fontsize=9); ax[2].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "pl_entropic_time.pdf")); fig.savefig(os.path.join(out, "pl_entropic_time.png"), dpi=200)
    plt.close(fig)

    e5 = r["E5_newton"]; e7 = r["E7_kac"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    rr = np.array([d["r"] for d in e5["free"]])
    ax[0].loglog(rr, [d["NT"] for d in e5["free"]], "o", color="C0", ms=4, label="free body")
    ax[0].loglog(rr, rr * math.sqrt(math.e / (2 * math.pi)), "-", color="C0", lw=0.8)
    ax[0].loglog(rr, [d["NT"] for d in e5["force"]], "s", color="C1", ms=4, label="constant force")
    ax[0].loglog(rr, rr / math.sqrt(2 * math.pi * math.e), "-", color="C1", lw=0.8)
    ax[0].set_xlabel(r"final speed / thermal speed spread"); ax[0].set_ylabel(r"$N_T$"); ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("Newtonian clocks (no friction)", fontsize=9)
    S = np.array(e7["S_series"]); step = max(1, e7["period"] // 400)
    ax[1].plot(np.arange(len(S)) * step, S / e7["N"], lw=0.7)
    ax[1].set_xlabel("step"); ax[1].set_ylabel("coarse entropy per site (nats)")
    ax[1].set_title("Kac ring: reversible, exact recurrence at 2N", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "pl_newton_kac.pdf")); fig.savefig(os.path.join(out, "pl_newton_kac.png"), dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="docs/results/PL_physics_laws.json")
    ap.add_argument("--paper", default="docs/paper/physics-laws")
    a = ap.parse_args(argv)
    r = json.load(open(a.results))
    m = numbers(r)
    with open(os.path.join(a.paper, "numbers.tex"), "w") as f:
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    figs(r, os.path.join(a.paper, "figs"))


if __name__ == "__main__":
    main()
