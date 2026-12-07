"""Vector figures for the primes-in-nature paper.

Reads only committed result files in docs/results/ (no recomputation) and
writes figs/*.pdf next to this script. Run from the repository root:

    python docs/paper/nature/make_figs.py

Figure 3 is shared with the synthesis paper (docs/paper/synthesis/figs/).
"""
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = ROOT / "docs" / "results"
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GREEN, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8f98", "#222222"
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load(name):
    return json.loads((RES / name).read_text())


def fig_clocks():
    x2 = load("P7_nature.json")["X2"]
    pl = load("P7_clock_plateau.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    sig = [float(k) for k in x2 if k not in ("fit", "0.0")]
    first = [x2[str(k) if str(k) in x2 else k]["first_error"] for k in x2 if k not in ("fit", "0.0")]
    a.loglog(sig, first, "o", color=BLUE, label="measured first error $n^*$")
    s = np.logspace(-3.2, -1.3, 50)
    c, sl = x2["fit"]["c"], x2["fit"]["slope"]
    a.loglog(s, c * s ** sl, color=BLUE, lw=1, label=f"fit $n^*={c:.2f}\\,\\sigma^{{{sl:.2f}}}$")
    a.loglog(s, 1 / (2 * s), color=GREY, lw=1, ls="--", label="one-tick bound $1/(2\\sigma)$")
    a.set_xlabel("clock jitter $\\sigma$ per tick"); a.set_ylabel("first wrong call $n^*$")
    a.set_title("(a) fault line", loc="left"); a.legend()
    cols = {"0.03": RED, "0.01": ORANGE, "0.003": GREEN}
    for k, col in cols.items():
        r = np.array(pl[k])
        b.semilogx(r[:, 0], r[:, 1], "o", ms=3.2, color=col, label=f"error share, $\\sigma={k}$")
        b.semilogx(r[:, 0], r[:, 5], "-", lw=0.8, color=col, alpha=0.7)
    n = np.logspace(2.2, 6, 60)
    b.semilogx(n, 1.77 / np.log(n), color=INK, ls=":", lw=1, label="$1.77/\\ln n$")
    b.plot([], [], "-", color=GREY, lw=0.8, label="independence $b+\\rho-2b\\rho$")
    b.set_ylim(0, 0.45)
    b.set_xlabel("$n$"); b.set_ylabel("share of wrong calls")
    b.set_title("(b) after the fault line", loc="left"); b.legend(fontsize=6.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_clocks.pdf")


def fig_spectral():
    d = load("P7_nature.json")
    x5, x6 = d["X5"], d["X6"]
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.4), gridspec_kw={"width_ratios": [1, 1.1, 1.25]})
    a, b, c = axs
    names = [("zeta", "zeta zeros", GREEN), ("gue", "GUE", GREY), ("poisson", "Poisson", GREY), ("shuffled", "shuffled", GREY)]
    a.bar(range(4), [x5["rows"][k]["precision"] for k, _, _ in names], color=[col for *_, col in names], width=0.65)
    a.set_xticks(range(4)); a.set_xticklabels([n for _, n, _ in names], rotation=30, ha="right")
    a.set_ylabel("precision, $n\\leq 600$"); a.set_ylim(0, 1.05)
    a.set_title("(a) same statistics", loc="left")
    j = x5["jitter"]
    eps = [float(k) for k in j]
    b.semilogx([e if e > 0 else 3e-4 for e in eps], [j[k]["precision"] for k in j], "o-", color=BLUE, ms=3.5, lw=1)
    b.set_xlabel("zero displacement / mean spacing"); b.set_ylabel("precision")
    b.set_ylim(0, 1.05); b.set_title("(b) exact positions", loc="left")
    rows = x6["rows"]
    xs = np.array([r["x"] for r in rows if r["T_star"]]); ts = np.array([r["T_star"] for r in rows if r["T_star"]])
    xa = np.array([r["x"] for r in rows]); ta = np.array([r["T_auc90"] for r in rows])
    c.loglog(xs, ts, "o", color=RED, ms=3.5, label="separation (precision $\\geq 0.99$)")
    xx = np.logspace(1.4, 3.6, 40)
    c.loglog(xx, x6["fit_a"] * xx ** x6["fit_b"], color=RED, lw=0.9, label=f"$T^*={x6['fit_a']:.1f}\\,x^{{{x6['fit_b']:.2f}}}$")
    c.loglog(xa, ta, "s", color=BLUE, ms=3.2, label="ranking (AUC $\\geq 0.9$)")
    c.loglog(xx, x6["auc_law_c"] * 2 * np.pi * xx / np.log(xx), color=BLUE, lw=0.9, ls="--",
             label=f"${x6['auc_law_c']:.1f}\\cdot2\\pi x/\\ln x$")
    c.set_xlabel("$x$"); c.set_ylabel("zero cut-off $T$")
    c.set_title("(c) bandwidth", loc="left"); c.legend(fontsize=6.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_spectral.pdf")


def fig_mechanisms():
    src = ROOT / "docs" / "paper" / "synthesis" / "figs" / "fig3_two_mechanisms.pdf"
    shutil.copyfile(src, OUT / "fig3_two_mechanisms.pdf")


def fig_work():
    u = load("P7_uses.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    rows = u["X13"]["rows"]
    pr = [r for r in rows if r["prime"]]; co = [r for r in rows if not r["prime"]]
    a.plot([r["N"] for r in co], [r["max_cross"] for r in co], "o", color=RED, ms=3.2, label="composite $N$")
    a.plot([r["N"] for r in pr], [r["max_cross"] for r in pr], "o", color=GREEN, ms=3.2, label="prime $N$")
    nn = np.linspace(min(r["N"] for r in rows), max(r["N"] for r in rows), 100)
    a.plot(nn, 1 / np.sqrt(nn), color=GREY, lw=0.9, ls="--", label="ideal $1/\\sqrt{N}$")
    a.set_xlabel("Zadoff--Chu length $N$"); a.set_ylabel("worst cross-correlation")
    a.set_title("(a) 4G/5G sequences", loc="left"); a.legend()
    x12 = u["X12"]
    for name, col in [("LPS X^(5,29) (prime)", GREEN), ("random 6-regular", RED)]:
        b.plot(np.array(x12["eps"]) * 100, x12["decode"][name], "o-", ms=3.2, lw=1, color=col,
               label="LPS $X^{5,29}$ (girth 9)" if "LPS" in name else "random 6-regular (girth 3)")
    b.set_xlabel("erased bits (%)"); b.set_ylabel("messages recovered")
    b.set_title("(b) cycle codes, 36,540 bits", loc="left"); b.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig4_work.pdf")


if __name__ == "__main__":
    fig_clocks(); fig_spectral(); fig_mechanisms(); fig_work()
    print("figures written to", OUT)
