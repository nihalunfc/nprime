"""Vector figures for the N Prime synthesis paper.

Reads only the committed result files in docs/results/ (no recomputation),
writes figs/*.pdf next to this script. Run from the repository root:

    python docs/paper/synthesis/make_figs.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "docs" / "results"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GREEN, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8f98", "#222222"
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load(name):
    return json.loads((RES / name).read_text())


def fig_fault_map():
    gens = load("03_generators.json")
    mode_col = {"composites": RED, "misses": BLUE, "cost": ORANGE, "none": GREEN}
    floor = 1e-13
    short = {"sieve": "Segmented sieve", "euler": "Euler $n^2+n+41$", "legendre": "Legendre $2n^2+29$",
             "fung_ruby": "Fung\u2013Ruby", "euler79": "Euler, shifted", "jsww": "Jones et al. 1976",
             "mills": "Mills' constant", "willans": "Willans 1964", "rowland": "Rowland 2008",
             "mersenne": "Mersenne $2^p-1$", "fermat": "Fermat $2^{2^n}+1$"}
    order = ["sieve", "willans", "euler", "euler79", "legendre", "fung_ruby", "rowland", "mills", "jsww", "mersenne", "fermat"]
    by = {g["key"]: g for g in gens}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, field, lab in [(axes[0], "purity", "purity (share of outputs prime)"),
                           (axes[1], "coverage", "coverage (share of primes up to $N$)")]:
        for yi, k in zip(y, order):
            g = by[k]
            mode = next((m for m in mode_col if g["fails_by"].startswith(m)), "misses")
            v = g.get(field)
            ax.hlines(yi, floor, 1, color="#e6e6e6", lw=2, zorder=1)
            if v is None:
                continue
            mk = "<" if v < floor else "o"
            ax.scatter(max(v, floor), yi, s=28, marker=mk, color=mode_col[mode], zorder=3, edgecolor="white", lw=0.5)
        ax.set_xscale("log"); ax.set_xlim(3e-14, 4); ax.set_xlabel(lab)
        ax.set_xticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    axes[0].set_yticks(y, [short[k] for k in order])
    for m, c in [("emits composites", RED), ("misses primes", BLUE), ("too costly", ORANGE), ("no fault (algorithm)", GREEN)]:
        axes[1].scatter([], [], color=c, s=20, label=m)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.2)
    fig.tight_layout(); fig.savefig(OUT / "fig1_fault_map.pdf"); plt.close(fig)


def fig_counting_and_digits():
    c = load("P5_candidates.json")
    rms = c["N2"]["rms_to_1e6"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    Ks = [int(k) for k in rms["sharp"]]
    for key, col, lab in [("sharp", BLUE, "sharp cut-off"), ("fejer", ORANGE, "Fejér taper"), ("gauss", GREEN, "Gaussian taper")]:
        a.plot(Ks, [rms[key][str(k)] for k in Ks], "o-", color=col, ms=3.5, lw=1.2, label=lab)
    a.axhline(rms["R_only"], color=GREY, lw=0.9, ls="--"); a.text(11, rms["R_only"] * 1.07, "$R(x)$", color=GREY, fontsize=7)
    a.axhline(rms["li"], color=RED, lw=0.9, ls=":"); a.text(11, rms["li"] * 0.82, "li$(x)$", color=RED, fontsize=7)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("zeta zeros used, $K$"); a.set_ylabel("RMS error of $\\pi(x)$, $10<x<10^6$")
    a.set_title("(a) N2: explicit formula", loc="left"); a.legend(loc="center right")
    d = c["N4"]["digits"]; n = np.array(d["n"], float)
    for key, col, lab in [("fridman", RED, "Fridman et al. 2019"), ("dusart", ORANGE, "N4u (Dusart radix)"),
                          ("conj", BLUE, "N4c ($\\lceil\\ln^2 p\\rceil$ radix)"), ("entropy", GREEN, "gap entropy (floor)")]:
        b.plot(n, np.maximum(np.array(d[key]), 1) , color=col, lw=1.4, label=lab)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlabel("number of primes encoded"); b.set_ylabel("decimal digits of the constant")
    b.set_title("(b) N4: digits needed by a prime-representing constant", loc="left"); b.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig2_counting_digits.pdf"); plt.close(fig)


def fig_two_mechanisms():
    n = load("P7_nature.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    rows = n["X4"]["rows"]
    Q = np.array([int(q) for q in rows if rows[q]["first_rough_composite"]]); f = np.array([rows[str(q)]["first_rough_composite"] for q in Q], float)
    a.loglog(Q, f, "o", color=BLUE, ms=4, label="measured first false prime")
    nxt = []
    for q in Q:
        p = q + 1
        while any(p % d == 0 for d in range(2, int(p ** 0.5) + 1)):
            p += 1
        nxt.append(p * p)
    a.loglog(Q, nxt, "-", color=GREY, lw=1, label="(next prime above $Q$)$^2$")
    a.set_xlabel("Bragg peaks kept, $q\\leq Q$"); a.set_ylabel("first composite called prime")
    a.set_title("(a) periodic filter (crystal / sieve)", loc="left"); a.legend(loc="upper left")
    edges = np.array(n["N6"]["edges"], float); mid = np.sqrt(edges[:-1] * edges[1:])
    for key, col, lab in [("0", RED, "zeros only"), ("7", BLUE, "N6, $Q=7$")]:
        er = np.array(n["N6"]["rows"][key]["error_rate"], float)
        b.plot(mid[: len(er)], np.maximum(er, 1e-4), "o-", color=col, ms=2.8, lw=1.2,
               label=f"{lab}: first error {n['N6']['rows'][key]['first_error']:,}")
    T = n["N6"]["T"]; b.axvline(T / 4, color=GREY, ls="--", lw=0.8); b.text(T / 4 * 1.05, 2e-4, "$T/4$", color=GREY, fontsize=7)
    b.set_xscale("log"); b.set_yscale("log"); b.set_ylim(7e-5, 1)
    b.set_xlabel("$n$"); b.set_ylabel("share of $n$ misclassified")
    b.set_title("(b) spectral filter (zeta zeros)", loc="left"); b.legend(loc="upper left", fontsize=6.8)
    b.text(25, 1.3e-4, "zero errors drawn at $10^{-4}$", fontsize=6, color=GREY)
    fig.tight_layout(); fig.savefig(OUT / "fig3_two_mechanisms.pdf"); plt.close(fig)


def fig_resist():
    r = load("P7_resist.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.4))
    h = np.arange(1, len(r["r02"]["add_corr"]) + 1)
    band = r["r02"]["chance_band"]
    a.fill_between([0.5, h[-1] + 0.5], -band, band, color=GREY, alpha=0.18, lw=0, label="$\\pm 2/\\sqrt{N}$ (coin flips)")
    a.plot(h, r["r02"]["add_corr"], "o", color=BLUE, ms=3, label="$\\langle\\lambda(n)\\lambda(n+h)\\rangle$, shift")
    a.set_xlim(0.5, h[-1] + 0.5); a.set_ylim(-3 * band, 3 * band)
    a.set_xlabel("shift $h$"); a.set_ylabel("mean correlation, $N=10^7$")
    a.set_title("(a) addition scrambles $\\lambda$ (scaling gives $\\pm1$ exactly)", loc="left"); a.legend(loc="lower left", fontsize=6.8)
    p = r["r08"]
    labs = ["numbers", "primes"]; A = [p["sizeA"] / 1e6, p["primes_in_A"] / 1e6]; B = [p["sizeB"] / 1e6, p["primes_in_B"] / 1e6]
    x = np.arange(2)
    b.bar(x - 0.18, A, 0.34, color=ORANGE, label="$A$: $\\lambda(n)=-1$")
    b.bar(x + 0.18, B, 0.34, color=GREEN, label="$B$: $\\lambda(n)=+1$")
    b.set_xticks(x, labs); b.set_yscale("log"); b.set_ylim(0.05, 20); b.set_ylabel("count up to $10^7$ (millions)")
    b.text(1.18, 0.07, "0", ha="center", fontsize=8, color=GREEN)
    b.set_title(f"(b) parity: divisor counts agree to {p['max_gap_AB']:.4f}", loc="left"); b.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "fig4_resist.pdf"); plt.close(fig)


if __name__ == "__main__":
    fig_fault_map(); fig_counting_and_digits(); fig_two_mechanisms(); fig_resist()
    print("figures written to", OUT)
