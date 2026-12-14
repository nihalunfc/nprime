"""Figures for study PD (the primes as a DEAD system): python -m nprime.primes_dead_figs RESULTS OUTDIR"""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .primes_dead import buchstab  # noqa: E402

GAMMA = 0.5772156649015329
BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"


def _save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def make(results, out):
    os.makedirs(out, exist_ok=True)
    R = json.load(open(results))
    S = R["S"]
    zs = [r["z"] for r in S]

    # 1: density vs Buchstab, clock ratio, deficit
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    gu, gw = buchstab(umax=12)
    ax[0].plot(gu, math.exp(GAMMA) * gw, color=GREY, lw=1, label=r"$e^{\gamma}\omega(u)$ (Buchstab)")
    ax[0].plot([r["u"] for r in S], [r["density_ratio"] for r in S], "o", color=BLUE, ms=4, label="survivors / Mertens")
    ax[0].axhline(math.exp(GAMMA) / 2, ls=":", color=RED, lw=1)
    ax[0].text(2.1, math.exp(GAMMA) / 2 - 0.02, r"$e^{\gamma}/2$", color=RED, va="top")
    ax[0].set_xlim(1.8, 12)
    ax[0].set_xlabel(r"$u=\ln x/\ln z$  (deep sieve on the left)")
    ax[0].set_ylabel("density ratio")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) the one global correction", fontsize=10)
    ax[1].semilogx(zs, [r["clock_r"] for r in S], "o-", color=GREEN, ms=4)
    ax[1].axhline(math.exp(GAMMA - 1), ls=":", color=RED, lw=1)
    ax[1].text(3, math.exp(GAMMA - 1) + 0.005, r"$e^{\gamma-1}$", color=RED)
    ax[1].set_xlabel("sieve depth z")
    ax[1].set_ylabel(r"clock ratio $r=e^{-E[S\ln S]}$")
    ax[1].set_title("(b) the clock runs down with depth", fontsize=10)
    ax[2].semilogx(zs, [r["deficit"] for r in S], "o-", color=ORANGE, ms=4)
    ax[2].axhline(0.0696002119, ls=":", color=RED, lw=1)
    ax[2].text(3, 0.073, "D (Kerr) limit", color=RED)
    ax[2].set_xlabel("sieve depth z")
    ax[2].set_ylabel("gap-law deficit vs geometric (nats)")
    ax[2].set_title("(c) gap-law order is made by z<=13", fontsize=10)
    _save(fig, out, "pd1_depth")

    # 2: one-nat test across depth
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    cmap = plt.get_cmap("viridis")
    sel = [i for i, r in enumerate(S) if r["z"] >= 3]
    for j, i in enumerate(sel):
        r = S[i]
        c = cmap(j / max(1, len(sel) - 1))
        ax[0].plot(range(1, 9), [x["C"] for x in r["C_mod6"]], color=c, lw=1)
        ax[1].plot(range(1, 9), [x["C"] for x in r["C_tercile"]], color=c, lw=1)
    for a, t in zip(ax[:2], ("(a) gaps mod 6", "(b) gap size terciles")):
        a.axhline(1, ls="--", color=RED, lw=1)
        a.set_xlabel("block length k (gaps)")
        a.set_ylabel(r"$C_k$ beyond the shuffle null (nats)")
        a.set_title(t + "  (colour: z=3 to sqrt x)", fontsize=10)
    a = ax[1]
    a.set_yscale("symlog", linthresh=0.01)
    x = S[-1]["explore"]
    ax[2].plot(range(1, 9), x["gap_mod3_real"], "o-", color=BLUE, ms=4, label="primes: gaps mod 3")
    ax[2].plot(range(1, 9), x["gap_mod3_agent_shuffled"], "s--", color=ORANGE, ms=4, label="agent-3 phases shuffled")
    ax[2].plot(range(1, 9), x["iid_agent_theory"], ":", color=GREY, label=r"theory $(k/2-1+2^{-k})\ln 2$")
    ax[2].plot(range(1, 9), x["residue_mod6"], "^-", color=GREEN, ms=4, label="primes: residue mod 6")
    ax[2].plot(range(1, 5), x["residue_mod30"], "v-", color=RED, ms=4, label="primes: residue mod 30")
    ax[2].axhline(1, ls="--", color=RED, lw=1)
    ax[2].set_xlabel("block length k")
    ax[2].set_ylabel("collective information (nats)")
    ax[2].set_title("(c) the gap 'pass' is one agent, differenced", fontsize=10)
    ax[2].legend(fontsize=7)
    _save(fig, out, "pd2_onenat")

    # 3: pair order
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for h, c in zip(("2", "4", "6", "12", "30", "210"), (BLUE, ORANGE, GREEN, RED, GREY, "#9467bd")):
        ax[0].semilogx(zs, [r["pairs"][h]["R"] for r in S], "o-", ms=3, color=c, label=f"h={h}")
        ax[0].semilogx(zs, [r["pairs"][h]["S_z"] for r in S], ":", color=c, lw=1)
        th = R["S_theory"][h]
        zz = sorted(int(k) for k in th)
        ax[1].loglog(zz, [abs(1 - th[str(k)]) + 1e-12 for k in zz], "o-", ms=3, color=c, label=f"h={h}")
    ax[0].set_xlabel("sieve depth z")
    ax[0].set_ylabel("pair ratio R_z(h) (dots: truncated product)")
    ax[0].legend(fontsize=7, ncol=2)
    ax[0].set_title("(a) pair order = product of local agents", fontsize=10)
    ax[1].set_xlabel("z")
    ax[1].set_ylabel(r"$|1-S_z(h)/S(h)|$")
    ax[1].set_title("(b) pair order is settled by small primes", fontsize=10)
    _save(fig, out, "pd3_pairs")

    # 4: retrodiction
    Rr = R["R"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ks = Rr["pinned_curves"]["ks"]
    for q in ("3", "5", "7", "13", "31", "61", "97"):
        ax[0].semilogx(ks, Rr["pinned_curves"]["frac"][q], "o-", ms=3, label=f"q={q}")
    ax[0].set_xlabel("observed window k (gaps)")
    ax[0].set_ylabel("share of windows with phase mod q pinned")
    ax[0].legend(fontsize=7)
    ax[0].set_title("(a) reading each agent's phase", fontsize=10)
    qs = sorted(int(q) for q in Rr["pin"])
    ax[1].plot(qs, [Rr["pin"][str(q)]["median"] for q in qs], "o", color=BLUE, ms=4, label="primes")
    ax[1].plot(qs, [Rr["pin"][str(q)]["coupon_median"] for q in qs], "-", color=GREY, label="coupon collector")
    ax[1].set_xlabel("agent q")
    ax[1].set_ylabel("median window to pin phase (gaps)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) primes are read faster than chance", fontsize=10)
    hs = Rr["history"]
    ax[2].semilogx([h["k"] for h in hs], [h["F"] for h in hs], "o-", color=GREEN, label="share of struck numbers whose striker is known")
    ax[2].semilogx([h["k"] for h in hs], [h["theory"] for h in hs], ":", color=GREY, label="registered log law")
    ax[2].set_xlabel("observed window k (gaps)")
    ax[2].set_ylabel("history recovered")
    ax[2].legend(fontsize=7)
    ax[2].set_title("(c) the past returns only logarithmically", fontsize=10)
    _save(fig, out, "pd4_retro")

    # 5: models
    M = R["M"]
    names = list(M)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
    import numpy as np
    vals = [np.mean([r["I_excess"] for r in M[n]]) for n in names]
    ax[0].bar(names, vals, color=[BLUE, BLUE, GREY, GREY, ORANGE])
    ax[0].set_ylabel("consecutive-gap MI mod 6 (nats)")
    ax[1].bar(names, [np.mean([r["illegal_k16"] for r in M[n]]) for n in names], color=[BLUE, BLUE, GREY, GREY, ORANGE])
    ax[1].set_ylabel("illegal windows (k=16, q<=13)")
    ax[2].bar(names, [np.mean([r["clock_r"] for r in M[n]]) for n in names], color=[BLUE, BLUE, GREY, GREY, ORANGE])
    ax[2].axhline(math.exp(GAMMA - 1), ls=":", color=RED)
    ax[2].set_ylim(0.6, 0.8)
    ax[2].set_ylabel("clock ratio r")
    for a in ax:
        a.tick_params(axis="x", rotation=30, labelsize=8)
    _save(fig, out, "pd5_models")


if __name__ == "__main__":
    make(sys.argv[1], sys.argv[2])
