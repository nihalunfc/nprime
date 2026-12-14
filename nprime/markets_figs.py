"""Figures for study MK1 (markets). python -m nprime.markets_figs --cache DIR --res JSON --out DIR"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import markets as M

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a"


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_pegs(L, res, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    for pid, c, a, b, br in M.PEGS[:4] + [M.PEGS[7]]:
        s = M.series(L, c)
        t0 = pd.Timestamp(br)
        w = s.loc[t0 - pd.Timedelta(days=200):t0 + pd.Timedelta(days=200)]
        x = (w.index - t0).days
        ax.plot(x, 100 * (w.values - s.loc[:b].iloc[-1]), lw=1.2, label=pid)
    ax.axvline(0, color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("days from end of control")
    ax.set_ylabel("move from last controlled close (%)")
    ax.set_title("Control ends: the stored move arrives at once")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    B = res["F"]["breaks"]
    ids = [b["id"] for b in B]
    ax.bar(range(len(B)), [b["top1_share"] for b in B], color=ORANGE, label="peg lifecycles")
    ax.axhline(res["F"]["F2"]["float_median"], color=BLUE, lw=2, label="free floats (median)")
    ax.set_xticks(range(len(B)))
    ax.set_xticklabels(ids, rotation=60, fontsize=7)
    ax.set_ylabel("share of variance in the top 1 % of days")
    ax.set_title("Variance concentration")
    ax.legend(fontsize=7, frameon=False)
    _save(fig, out, "mk1_pegs")


def fig_shocks(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, sid in zip(axes, M.SHOCKS):
        rows = res["F4"][sid]["rows"]
        for c, v in rows.items():
            col = BLUE if v["group"] == "float" else ORANGE
            ax.scatter(v["peak_ratio"], v["halflife"], color=col, s=28)
            ax.annotate(c, (v["peak_ratio"], v["halflife"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
        ax.set_xlabel("volatility peak / pre-shock level")
        ax.set_title(f"{sid}: blue free float, orange managed")
    axes[0].set_ylabel("half-life of the volatility shock (trading days)")
    _save(fig, out, "mk1_shocks")


def fig_stable(D, res, out):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for c, col in (("usdt", GREEN), ("usdc", BLUE), ("dai", ORANGE)):
        ax.plot(D[c].index, 100 * D[c].values, lw=0.8, color=col, label=c.upper())
    ax.set_ylabel("deviation from $1 (%)")
    ax.set_ylim(-4, 8)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Stablecoins: issuer-backed (USDT, USDC) and protocol-backed (DAI)")
    _save(fig, out, "mk1_stable")


def fig_blocks(cache, res, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    bc = M.load_cm(cache, "btc")["BlkCnt"].loc["2021-04-01":"2021-09-30"]
    ax = axes[0]
    ax.plot(bc.index, bc.values, color=GREY, lw=0.6, label="daily blocks")
    ax.plot(bc.index, bc.rolling(7).mean().values, color=BLUE, lw=1.6, label="7-day mean")
    ax.axhline(144, color=GREEN, lw=1, ls="--", label="target 144")
    ax.set_title("Bitcoin 2021: hash rate leaves, the local rule restores the rate")
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax = axes[1]
    ph = res["posthoc"]
    epoch = {"btc": 14.0, "ltc": 3.5}
    for c, col in (("btc", BLUE), ("ltc", ORANGE)):
        ax.bar(c.upper() + "\nmeasured", ph[c]["tau_corrected"], color=col)
        ax.bar(c.upper() + "\nrule window", epoch[c], color=col, alpha=0.4)
    ax.set_ylabel("memory of block-rate deviation (days)")
    ax.set_title("Post hoc: memory = adjustment window")
    _save(fig, out, "mk1_blocks")


def fig_collective(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    for key, lab, col in (("C1", "free floats (9)", BLUE),):
        w = res["C"][key]["windows"]
        ax.plot([pd.Timestamp(x["start"]) for x in w], [x["C"] for x in w], "o-", color=col, label=lab + " plug-in", ms=3)
        ax.plot([pd.Timestamp(x["start"]) for x in w], [x["G"] for x in w], "s--", color=col, alpha=0.5, label=lab + " Gaussian", ms=3)
    w = res["C"]["C2"]["late"]
    ax.plot([pd.Timestamp(x["start"]) for x in w], [x["C"] for x in w], "o-", color=ORANGE, label="crypto (7) plug-in", ms=3)
    ax.plot([pd.Timestamp(x["start"]) for x in w], [x["G"] for x in w], "s--", color=ORANGE, alpha=0.5, label="crypto (7) Gaussian", ms=3)
    ax.axhline(1, color=RED, lw=1)
    ax.set_ylabel("collective information (nats)")
    ax.legend(fontsize=6, frameon=False)
    ax.set_title("One-nat test on market baskets")
    ax = axes[1]
    P = res["C"]["C3"]["pairs"]
    x = [pd.Timestamp(p["start"]) for p in P]
    ax.plot(x, [p["C_float"] for p in P], "o-", color=BLUE, label="7 free floats", ms=3)
    ax.plot(x, [p["C_managed"] for p in P], "o-", color=ORANGE, label="7 managed", ms=3)
    ax.axhline(1, color=RED, lw=1)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("Managed currencies share less")
    _save(fig, out, "mk1_collective")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res = json.load(open(a.res))
    L, _ = M.load_fx(a.cache)
    D = {c: np.log(M.load_cm(a.cache, c)["PriceUSD"].dropna().loc["2019-11-20":]) for c in ("usdt", "usdc", "dai")}
    fig_pegs(L, res, a.out)
    fig_shocks(res, a.out)
    fig_stable(D, res, a.out)
    fig_blocks(a.cache, res, a.out)
    fig_collective(res, a.out)


if __name__ == "__main__":
    main()
