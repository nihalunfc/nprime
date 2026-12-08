"""Figures for study GB1 (Goldbach structure). Reads docs/results/GB1_goldbach.json
and, for the comet panels, a G(2n) table regenerated with goldbach_table()."""
from __future__ import annotations
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, RED, INK, GRID = "#338ced", "#e76624", "#00a888", "#eb6263", "#2a2a2a", "#dddddd"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 2, "savefig.dpi": 160, "figure.dpi": 100})
MARK = "N Prime · nihalsulaiman.com"


def _wm(fig):
    fig.text(0.99, 0.01, MARK, ha="right", va="bottom", fontsize=6, alpha=0.18)


def comet(G, HL, out):
    rng = np.random.default_rng(0)
    n = rng.integers(3, G.size, 120_000)
    x = 2.0 * n
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(x, G[n], s=0.3, color=BLUE, alpha=0.4, rasterized=True)
    ax[0].set(title="Goldbach comet: G(2n)", xlabel="2n", ylabel="number of partitions G(2n)")
    ax[1].scatter(x, G[n] / HL[n], s=0.3, color=GREEN, alpha=0.4, rasterized=True)
    ax[1].axhline(1, color=INK, lw=1)
    ax[1].set(title="Divided by Hardy-Littlewood (integral form)", xlabel="2n", ylabel="G(2n) / HL(2n)",
              xscale="log", ylim=(0.9, 1.1))
    _wm(fig); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fano(R, out):
    w = R["windows"]; r = R["random_model_z13"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.errorbar([a["x"] for a in w], [a["F"] for a in w], yerr=[2 * a["F_se"] for a in w],
                color=BLUE, marker="o", ms=5, label="real primes")
    ax.plot([a["x"] for a in r], [a["F"] for a in r], color=ORANGE, marker="s", ms=5,
            label="sieved random model (z = 13)")
    zs = R.get("zsweep_1e8", {})
    if zs:
        v = list(zs.values())
        ax.vlines(1.3e8, min(v), max(v), color=INK, lw=3)
        ax.annotate(f"random model, sieving primes up to {min(zs, key=int)}…{max(zs, key=int)}:\nF = {min(v):.2f}–{max(v):.2f}",
                    (1.3e8, max(v)), xytext=(-4, 22), textcoords="offset points", fontsize=7.5, ha="center")
    ax.axhline(1, color="#999999", lw=1, ls="--")
    ax.text(1.2e5, 1.02, "Poisson (independent pairs)", fontsize=8, color="#666666")
    ax.set(xscale="log", ylim=(0, 1.15), xlabel="height 2n", ylabel="Fano factor F = Var / mean",
           title="Goldbach counts fluctuate far less than chance")
    ax.legend(loc="lower right", frameon=False)
    _wm(fig); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def correlation(R, out):
    w = R["windows"][-1]
    T = np.array(R["T_norm"]); h = np.arange(1, T.size + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.vlines(h, 0, w["rho"], color=BLUE, lw=2, label="measured correlation ρ(h)")
    ax.plot(h, w["alpha"] + w["beta"] * (T - 1), "o", color=ORANGE, ms=5, mfc="none", mew=1.5,
            label=f"law β·(S₂(2h) − 1), β = {w['beta']:.4f}")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(xlabel="lag h (compare 2n with 2n + 2h)", ylabel="correlation of residuals",
           title=f"Neighbour correlation follows the pair singular series (2n ≈ {w['x']:.0e}, r = {w['pearson']:.3f})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    _wm(fig); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def pmin(R, out):
    t = R["T4"]["model2"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(t["x"], t["actual_tail"], color=BLUE, marker="o", label="real minimal prime")
    ax.plot(t["x"], t["z13"]["tail"], color=ORANGE, ls="--", label="independence model, local primes ≤ 13")
    ax.plot(t["x"], t["z97"]["tail"], color=GREEN, ls=":", label="independence model, local primes ≤ 97")
    ax.set(xscale="log", yscale="log", xlabel="x", ylabel="share of 2n with p_min(2n) > x",
           title="Minimal Goldbach prime near 2n = 1e8")
    ax.legend(frameon=False)
    _wm(fig); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def records(R, out):
    rec = np.array(R["T4"]["records"], dtype=float)
    rec = rec[rec[:, 0] > 100]
    L = np.log(rec[:, 0])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(rec[:, 0], rec[:, 1] / (L * L * np.log(L)), color=BLUE, marker="o", ms=4)
    ax.set(xscale="log", xlabel="2n (record holders)", ylabel="p_min / (ln² 2n · ln ln 2n)",
           title="Record minimal primes against Granville's scale")
    _wm(fig); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def partial(R, out):
    import math
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    cols = {"1e7": ORANGE, "1e8": BLUE, "1e9": GREEN}
    for X, v in R["Fy"].items():
        lx = math.log(float(X))
        ax.plot([math.log(r["y"]) / lx for r in v], [r["F"] for r in v], marker="o", ms=4, color=cols[X],
                label=f"real primes, 2n ≈ {X}")
    rr = R["Fy_random_z13"]["1e8"]
    ax.plot([math.log(r["y"]) / math.log(1e8) for r in rr], [r["F"] for r in rr], marker="s", ms=4,
            color="#999999", ls="--", label="sieved random model, 2n ≈ 1e8")
    f = R["Fy_fit"]; u = np.linspace(0.3, 1.0, 20)
    ax.plot(u, f["A"] - f["kappa"] * u, color=INK, lw=1, ls=":", label=f"fit F = {f['A']:.3f} − {f['kappa']:.3f}·u")
    ax.set(xlabel="u = ln y / ln 2n  (only partitions with smaller prime p ≤ y)", ylabel="Fano factor F",
           ylim=(0, 1.05), title="Longer sums cancel more: one curve for three heights")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _wm(fig); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def theory(R, out):
    import math
    T = R.get("HL_theory")
    if not T:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    cols = {"1e7": ORANGE, "1e8": BLUE, "1e9": GREEN}
    for X, v in T["points"].items():
        lx = math.log(float(X)); u = [math.log(a["y"]) / lx for a in v]
        ax.plot(u, [a["F_meas"] for a in v], marker="o", ms=4, color=cols[X], label=f"measured, 2n ≈ {X}")
        ax.plot(u, [a["F_pred"] for a in v], ls="--", color=cols[X], lw=1.5)
        ax.plot(u, [1 - 2 * (1 - a["F_pred"]) for a in v], ls=":", color=cols[X], lw=1.5)
    ax.plot([], [], ls="--", color=INK, lw=1.5, label="HL, odd primes only (v1.1)")
    ax.plot([], [], ls=":", color=INK, lw=1.5, label="HL with the factor of the prime 2 (v1.2)")
    ax.axhline(1, color="#999999", lw=1, ls="--")
    ax.set(xlabel="u = ln y / ln 2n", ylabel="Fano factor F", ylim=(0, 1.05),
           title="Trend-removing estimator, v1.1 windows")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _wm(fig); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def parity(R, out):
    """v1.2: measured F of partial counts (one global scale) vs the parity-corrected HL prediction."""
    import math
    T = R.get("HL_parity_v12")
    if not T:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    cols = {1e8: ORANGE, 1e10: BLUE, 1e12: GREEN, 1e14: RED}
    for X, c in cols.items():
        rows = [r for r in T["rows"] if r["X"] == X]
        u = [r["u"] for r in rows]
        ax[0].errorbar(u, [r["F_meas"] for r in rows], yerr=[r["se"] for r in rows], fmt="o", ms=4, color=c,
                       capsize=0, lw=1, label=f"measured, 2n ≈ 10^{round(math.log10(X))}")
        ax[0].plot(u, [r["F_HL_parity"] for r in rows], color=c, lw=1.6)
        ax[0].plot(u, [r["F_HL_v11"] for r in rows], color=c, lw=1.2, ls=":")
    ax[0].plot([], [], color=INK, lw=1.6, label="Hardy–Littlewood, with the factor of the prime 2")
    ax[0].plot([], [], color=INK, lw=1.2, ls=":", label="without it (v1.1): half the drop")
    ax[0].axhline(1, color="#999999", lw=1, ls="--")
    ax[0].set(xlabel="u = ln y / ln 2n", ylabel="Fano factor F of G_y", ylim=(0.35, 1.02),
              title="No fitted parameter: the parity factor closes the gap")
    ax[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    ratio = [(1 - r["F_HL_parity"]) / (1 - r["F_meas"]) for r in T["rows"]]
    old = [(1 - r["F_HL_v11"]) / (1 - r["F_meas"]) for r in T["rows"]]
    ax[1].hist(old, bins=np.linspace(0.3, 1.3, 41), color="#bbbbbb", label="v1.1 (odd primes only)")
    ax[1].hist(ratio, bins=np.linspace(0.3, 1.3, 41), color=BLUE, label="with the prime 2")
    ax[1].axvline(1, color=INK, lw=1); ax[1].axvline(0.5, color=INK, lw=1, ls=":")
    ax[1].set(xlabel="predicted drop / measured drop  (1−F_HL)/(1−F)", ylabel="points (40)",
              title="Ratio: 0.51 → 1.02")
    ax[1].legend(frameon=False, fontsize=8, loc="upper center")
    _wm(fig); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main(results, outdir, table=None):
    parity(json.load(open(results)), f"{outdir}/gb08_parity.png")
    theory(json.load(open(results)), f"{outdir}/gb07_theory.png")
    partial(R := json.load(open(results)), f"{outdir}/gb06_partial.png")
    R = json.load(open(results))
    fano(R, f"{outdir}/gb02_fano.png")
    correlation(R, f"{outdir}/gb03_correlation.png")
    pmin(R, f"{outdir}/gb04_pmin.png")
    records(R, f"{outdir}/gb05_records.png")
    if table:
        G = np.load(table[0]).astype(float); HL = np.load(table[1])
        comet(G, HL, f"{outdir}/gb01_comet.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:5] if len(sys.argv) > 4 else None)
