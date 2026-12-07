"""Figures for study P8 (Pillai).  Input: raw.json from nprime.pillai.run."""
from __future__ import annotations

import json
import math
import os

BLUE, ORANGE, GREEN, RED, GREY, K = "#338ced", "#e76624", "#00a888", "#eb6263", "#9a9a9a", "#222222"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "axes.linewidth": 0.7, "lines.linewidth": 1.3, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
    return plt


def _save(fig, out, name, pdf):
    fig.savefig(os.path.join(out, name + ".png"), dpi=170)
    if pdf:
        fig.savefig(os.path.join(out, name + ".pdf"))


def make(raw, out, pdf=False):
    plt = _plt()
    import numpy as np
    os.makedirs(out, exist_ok=True)
    h1, h2, h3 = raw["H1"], raw["H2"], raw["H3"]

    # p01: census
    C = h1["C"]
    cs = np.arange(1, C + 1)
    reps = np.array([h1["reps_by_c"][str(c)] for c in cs])
    mixed = np.array([h1["mixed_by_c"][str(c)] for c in cs])
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
    ax[0].scatter(cs, mixed, s=1.2, color=BLUE, lw=0, label="mixed (not square − square)")
    none = np.array(h1["no_solution"])
    ax[0].scatter(none, np.zeros_like(none) - 0.4, s=2, color=RED, lw=0, label="no solution at all")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("c")
    ax[0].set_ylabel("solutions of  c = a^x − b^y")
    ax[0].set_title(f"Pillai census: every c ≤ {C:,}, values ≤ 10²¹")
    ax[0].legend(loc="upper left", markerscale=4)
    # cumulative count of c with no solution vs c, by residue mod 4
    mod2 = none[none % 4 == 2]
    ax[1].step(none, np.arange(1, len(none) + 1), color=RED, where="post", label="all c with no solution")
    ax[1].step(mod2, np.arange(1, len(mod2) + 1), color=ORANGE, where="post", ls="--", label="of which c ≡ 2 (mod 4)")
    ax[1].set_xlabel("c")
    ax[1].set_ylabel("count up to c")
    ax[1].set_title("Numbers that are no difference of perfect powers")
    ax[1].legend(loc="upper left")
    _save(fig, out, "p01_census", pdf)
    plt.close(fig)

    # p02: counting law, observed vs expected per pair + cumulative curves
    rows = [r for r in h2["rows"] if r["expected"] >= 3]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    e = np.array([r["expected"] for r in rows])
    o = np.array([r["observed"] for r in rows])
    t = np.array([r["tested"] for r in rows])
    lim = [1, max(e.max(), o.max()) * 1.3]
    xx = np.geomspace(*lim, 100)
    ax[0].fill_between(xx, xx - 2 * np.sqrt(xx), xx + 2 * np.sqrt(xx), color=GREY, alpha=0.25, lw=0, label="model ± 2σ (Poisson)")
    ax[0].plot(xx, xx, color=K, lw=0.8)
    ax[0].scatter(e[t], o[t], color=BLUE, s=16, zorder=3, label="pre-registered pairs (expected ≥ 20)")
    ax[0].scatter(e[~t], o[~t], color=GREEN, s=10, zorder=3, label="other pairs")
    for r in rows:
        if r["tested"]:
            ax[0].annotate(f"({r['p']},{r['q']})", (r["expected"], r["observed"]), fontsize=6, xytext=(3, -7), textcoords="offset points")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("expected events  Σ 2U/(p·a)")
    ax[0].set_ylabel("observed events")
    ax[0].set_title(f"Counting law, U = {h2['U']:g}: pooled {h2['pooled_ratio']:.3f}")
    ax[0].legend(loc="upper left", fontsize=6.5)
    cols = {"2,3": BLUE, "2,5": ORANGE, "3,5": GREEN, "2,7": RED}
    for key, col in cols.items():
        ev = raw["events"].get(key)
        if not ev:
            continue
        p, q = map(int, key.split(","))
        lm = np.sort(np.array([x[4] for x in ev]))
        ax[1].step(lm / math.log(10), np.arange(1, len(lm) + 1), color=col, where="post", label=f"({p},{q})")
        slope = 2 * h2["U"] / (p * q) * math.log(10)
        x0 = lm[0] / math.log(10)
        xs = np.array([x0, lm[-1] / math.log(10)])
        ax[1].plot(xs, slope * (xs - x0), color=col, lw=0.7, ls=":")
    ax[1].set_xlabel("log₁₀ max(a^p, b^q)")
    ax[1].set_ylabel(f"events with u ≤ {h2['U']:g}")
    ax[1].set_title("Events grow linearly in log X, slope 2U/(pq)")
    ax[1].legend(loc="upper left")
    _save(fig, out, "p02_counting_law", pdf)
    plt.close(fig)

    # p03: gap growth
    ks = sorted(int(k) for k in h3["blocks"])
    g = np.array([h3["blocks"][str(k)]["gap"] for k in ks], float)
    rm = np.array([h3["running_min_from_k"][str(k)] for k in ks], float)
    X = np.array([2.0 ** k for k in ks])
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    pairs = [tuple(h3["blocks"][str(k)]["pair"]) for k in ks]
    colmap = {(2, 3): BLUE, (2, 2): GREY}
    ax[0].scatter(X, g, s=9, c=[colmap.get(pq, ORANGE) for pq in pairs], zorder=3)
    ax[0].plot(X, rm, color=K, lw=0.9, drawstyle="steps-post", label="smallest gap from here on")
    xx = np.geomspace(X[0], X[-1], 50)
    ax[0].plot(xx, xx ** (1 / 6), color=RED, ls="--", lw=0.9, label="X^(1/6)")
    ax[0].set_xscale("log", base=10); ax[0].set_yscale("log")
    ax[0].set_xlabel("block [X, 2X)")
    ax[0].set_ylabel("smallest gap between perfect powers")
    ax[0].set_title(f"Gap growth: slope {h3['slope']:.3f} (model 1/6)")
    ax[0].legend(loc="upper left", fontsize=6.5)
    um = np.array(sorted(h3["umin_23"][str(k)] for k in ks if 30 <= k < 70 and str(k) in h3["umin_23"]))
    ax[1].step(um, 1 - np.arange(1, len(um) + 1) / len(um), color=BLUE, where="post", label="data, blocks 2³⁰–2⁷⁰")
    uu = np.linspace(0, um.max() * 1.05, 200)
    ax[1].plot(uu, np.exp(-h3["exp_rate"] * uu), color=RED, ls="--", lw=0.9, label="model exp(−u·ln2/3)")
    ax[1].set_xlabel("smallest u = |a³ − b²| / max^(1/6) in a block")
    ax[1].set_ylabel("share of blocks above u")
    ax[1].set_title(f"Hall-normalised minima, KS p = {h3['ks_exp_p']:.2f}")
    ax[1].legend()
    _save(fig, out, "p03_gap_growth", pdf)
    plt.close(fig)

    # p04: u distribution pooled
    us = []
    for key, ev in raw["events"].items():
        us += [math.exp(x[3]) for x in ev]
    us = np.array(us)
    fig, ax = plt.subplots(figsize=(3.7, 2.8))
    bins = np.linspace(0, h2["U"], 33)
    ax.hist(us, bins=bins, color=BLUE, alpha=0.85)
    ax.axhline(len(us) / 32, color=RED, ls="--", lw=0.9, label="flat (model)")
    ax.set_xlabel("u = |a^p − b^q| / max^(1−1/p−1/q)")
    ax.set_ylabel("events")
    ax.set_title(f"All pairs pooled (n = {len(us)}), KS p = {h2['ks_uniform_p']:.2f}")
    ax.legend()
    _save(fig, out, "p04_u_flat", pdf)
    plt.close(fig)

    # p05: occupancy law (H5 + hold-outs) and the mod-9 signature
    blocks = [raw.get(k) for k in ("H5", "H5_holdout", "H5_holdout2", "H5_holdout3", "H6_window")]
    rows = [r for b in blocks if b for r in b["rows"]]
    if rows:
        fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
        mid = np.array([math.sqrt(r["lo"] * r["hi"]) for r in rows])
        se = np.array([r["se"] for r in rows])
        obs = np.array([r["observed"] for r in rows])

        def z(key=None, P=None):
            out = []
            for r, o, e in zip(rows, obs, se):
                v = r.get(key) if key else r.get("predicted_by_cutoff", {}).get(str(P))
                if v is None and P == 13:
                    v = r.get("predicted_local")
                out.append((o - v) / e if v is not None else np.nan)
            return np.array(out)

        ax[0].axhspan(-3, 3, color=GREY, alpha=0.18, lw=0, label="±3 standard errors")
        ax[0].axhline(0, color=K, lw=0.6)
        ax[0].plot(mid, z(P=13), "o-", ms=3, color=ORANGE, lw=0.8, label="primes ≤ 13 (fixed)")
        ax[0].plot(mid, z(P=31), "s-", ms=3, color=BLUE, lw=0.8, label="primes ≤ 31 (fixed)")
        ax[0].plot(mid, z(key="predicted_rule"), "D-", ms=3.5, color=GREEN, lw=1.2, label="primes ≤ c^(1/6) (rule)")
        h5 = raw["H5"]["C"]
        for key in ("H5_holdout3", "H6_window"):
            if raw.get(key):
                rr = raw[key]["rows"]
                ax[0].axvspan(rr[0]["lo"], rr[-1]["hi"] * (1.25 if key == "H6_window" else 1), color=GREEN, alpha=0.12, lw=0)
        ax[0].text(1.2e8, -7.6, "hold-outs of the rule", fontsize=6.5, color=GREEN)
        zi = z(key="predicted")
        ax[0].text(mid[0], -9.3, f"independent placement: down to {np.nanmin(zi):.0f}σ (off scale)", fontsize=6.5, color=RED)
        ax[0].set_ylim(-10, 9.5)
        ax[0].set_xscale("log")
        ax[0].set_xlabel("c  (c ≡ 2 mod 4)")
        ax[0].set_ylabel("(data − model) / standard error")
        ax[0].set_title("Which local densities fit?")
        ax[0].legend(fontsize=6, loc="upper left", ncol=2)
        top = raw["H5"]["top_lambda_by_residue"]["9"]
        rs = sorted(int(k) for k in top)
        xg = np.arange(9)
        h = np.zeros(9)
        for y in range(9):
            np.add.at(h, (y * y - xg ** 3) % 9, 1)
        ax[1].bar(np.array(rs) - 0.2, [top[str(r)] for r in rs], width=0.4, color=BLUE, label="data, c in [10⁵, 10⁶]")
        ax[1].bar(xg + 0.2, h / 9, width=0.4, color=GREEN, label="local density mod 9")
        ax[1].axhline(1, color=K, lw=0.6)
        ax[1].set_xticks(range(9))
        ax[1].set_xlabel("c mod 9")
        ax[1].set_ylabel("solutions per c, relative")
        ax[1].set_title("Why: cubes mod 9 are only 0, ±1")
        ax[1].legend(fontsize=6.5)
        _save(fig, out, "p05_occupancy", pdf)
        plt.close(fig)


if __name__ == "__main__":
    import sys
    make(json.load(open(sys.argv[1])), sys.argv[2], pdf="--pdf" in sys.argv)
