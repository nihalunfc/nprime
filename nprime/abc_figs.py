"""Figures for study ABC1 (abc conjecture).  make_all(results, outdir) writes PNG + PDF."""
from __future__ import annotations

import math
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8f98", "#1f2328"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=170)
    fig.savefig(os.path.join(out, name + ".pdf"))


def make_all(r, out):
    plt = _style()
    os.makedirs(out, exist_ok=True)
    h2 = r["H2"]
    ref = np.array(h2["reference"], float)
    n = np.arange(1, len(ref) + 1)
    own = r["H1"]["counts"]

    # a01: counts by decade
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.semilogy(n, ref, "o-", color=INK, lw=1.6, ms=4, label="reference count (OEIS A216370, ABC@Home)")
    ax.semilogy(np.arange(1, len(own) + 1), own, "s", mfc="none", color=GREEN, ms=8, mew=1.6, label="this study, exhaustive (exact match)")
    ax.semilogy(n, h2["simple"]["model"], "--", color=RED, label="model 1: primes independent")
    ax.semilogy(n, h2["size_aware"]["model"], "-.", color=ORANGE, label="model 2: + powerful part ≤ number")
    ax.semilogy(n, h2["exclusive"]["model"], ":", color=BLUE, lw=2, label="model 3: + 2 and 3 owned once")
    ax.set_xlabel("decade n  (hits with c < 10ⁿ)")
    ax.set_ylabel("number of abc hits (rad(abc) < c)")
    ax.set_title("abc hits: exact counts against three local models (none fitted)")
    ax.legend(fontsize=8, frameon=False)
    _save(fig, out, "a01_counts")
    plt.close(fig)

    # a02: model / reference
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for key, col, ls, lab in (("simple", RED, "--", "model 1"), ("size_aware", ORANGE, "-.", "model 2"), ("exclusive", BLUE, ":", "model 3")):
        ax.semilogy(n, h2[key]["ratio"], ls, color=col, lw=2, marker="o", ms=3, label=lab)
    ax.axhspan(2 / 3, 1.5, color=GREEN, alpha=0.12, label="pre-registered band [2/3, 3/2]")
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_xlabel("decade n")
    ax.set_ylabel("model / exact count")
    ax.set_title("No local model stays in the pre-registered band")
    ax.legend(fontsize=8, frameon=False)
    _save(fig, out, "a02_ratio")
    plt.close(fig)

    # a03: growth law
    g = r["H3"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    loc = g["local_exponent"]
    ax.plot(np.arange(1, len(loc) + 1) + 0.5, loc, "o-", color=INK, label="exact counts: d log₁₀N / d log₁₀X")
    if "model_local_exponent" in g:
        ax.plot(np.arange(1, len(loc) + 1) + 0.5, g["model_local_exponent"]["exclusive"], ":", color=BLUE, lw=2, label="model 3")
    L = np.linspace(4, 18, 200) * math.log(10)
    for name, col, lab in (("exp_sqrt_log_over_loglog", GREEN, "fit exp(κ√(ln X/ln ln X))"), ("power", RED, "fit A·X^β")):
        f = g["forms"][name]
        G = {"power": lambda x: x, "exp_sqrt_log_over_loglog": lambda x: np.sqrt(x / np.log(x))}[name](L)
        y = (f["lnA"] + f["slope"] * G) / math.log(10)
        ax.plot(L[1:] / math.log(10), np.diff(y) / np.diff(L / math.log(10)), color=col, lw=1.2, label=lab + " (fit 10⁴–10¹²)")
    ax.axvspan(12.5, 18.5, color=GREY, alpha=0.12)
    ax.text(15.5, 0.6, "hold-out", ha="center", color=GREY)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("decade")
    ax.set_ylabel("local growth exponent")
    ax.set_title("The growth exponent keeps falling: no fixed power law")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    _save(fig, out, "a03_growth")
    plt.close(fig)

    # a04: quality distribution and tail
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    edges = np.linspace(1, 1.65, 66)
    axs[0].bar(edges[:-1], r["q_hist"], width=0.01, align="edge", color=BLUE)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("quality q = ln c / ln rad(abc)")
    axs[0].set_ylabel(f"hits with c ≤ {r['X']:.0e}")
    axs[0].set_title("Quality of every hit")
    rows = r["H4"]["rows"]
    ls_ = sorted(rows, key=float)
    x = [float(l) for l in ls_]
    axs[1].semilogy(x, [rows[l]["observed"] for l in ls_], "o-", color=INK, label="exact")
    axs[1].semilogy(x, [rows[l]["size_aware"] for l in ls_], "-.", color=ORANGE, label="model 2")
    axs[1].semilogy(x, [rows[l]["exclusive"] for l in ls_], ":", color=BLUE, lw=2, label="model 3")
    axs[1].set_xlabel("λ")
    axs[1].set_ylabel("triples with q > λ")
    axs[1].set_title("The tail")
    axs[1].legend(frameon=False, fontsize=8)
    _save(fig, out, "a04_quality")
    plt.close(fig)

    # a05: per-decade maximum quality and RST
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    mq = r["per_decade_max_q"]
    ax.plot(np.arange(1, len(mq) + 1), mq, "o-", color=INK, label="largest q in [10ⁿ⁻¹, 10ⁿ)")
    hq = r["H5"]["max_q_per_decade"]
    if hq:
        ax.plot([int(k) + 3 * 1 for k in hq], [hq[k] for k in hq], "s", color=ORANGE, mfc="none", ms=7,
                label="Hall triples (x³ − y², placed at decade of c = x³)")
    ax.set_xlabel("decade n of c")
    ax.set_ylabel("quality")
    ax.set_title("Best quality per decade: no upward trend")
    ax.legend(fontsize=8, frameon=False)
    _save(fig, out, "a05_maxq")
    plt.close(fig)

    # a06: Hall triples quality vs the proven lower bound
    tri = r["H5"]["all"]
    if tri:
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        xs = np.array([t["x"] for t in tri], float)
        ax.semilogx(xs, [t["q"] for t in tri], "o", color=ORANGE, label="quality of the abc triple")
        ax.semilogx(xs, [t["q_bound"] for t in tri], "_", color=INK, ms=14, mew=2, label="proven lower bound 3/(3 − ln r / ln x)")
        for t in tri:
            ax.annotate(f"r={t['hall_ratio']:.2f}", (t["x"], t["q"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("x  (|x³ − y²| ≤ √x, gcd(x, y) = 1)")
        ax.set_ylabel("quality")
        ax.set_title("Close cubes and squares are abc hits")
        ax.legend(fontsize=8, frameon=False)
        _save(fig, out, "a06_hall")
        plt.close(fig)
