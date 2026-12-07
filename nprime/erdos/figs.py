"""Figures for the Erdős-problems study (paper + website)."""
from __future__ import annotations

import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#7a7a7a"


def _style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})


def jump_exponents(XA=10**10):
    """(p_k, E_k, #powers) for every gap with p_{k+1} <= XA that holds a prime power."""
    from .lcmgap import analyse_gap
    from nprime.sieve import simple_sieve
    seen = {}
    for q in simple_sieve(int(math.isqrt(XA))).tolist():
        v = q * q
        while v <= XA:
            p, nxt, pw, J = analyse_gap(v)
            if p not in seen:
                seen[p] = (math.log(J) / math.log(p), len(pw))
            v *= q
    ps = np.array(sorted(seen))
    E = np.array([seen[p][0] for p in ps])
    c = np.array([seen[p][1] for p in ps])
    return ps, E, c


def fig_jumps(out):
    ps, E, c = jump_exponents()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    one = c == 1
    ax.scatter(ps[one], E[one], s=2, color=BLUE, label="gap holds one prime power")
    ax.scatter(ps[~one], E[~one], s=28, color=ORANGE, zorder=3, label="gap holds two prime powers")
    for p, e in zip(ps[~one], E[~one]):
        ax.annotate(f"{p}", (p, e), textcoords="offset points", xytext=(5, 3), fontsize=8, color=ORANGE)
    ax.axhline(1, color=RED, lw=1.2)
    ax.text(2.5, 1.02, "Erdős 458 fails above this line", color=RED, fontsize=8)
    ax.axhline(5 / 6, color=GREY, lw=0.8, ls="--")
    ax.text(2.5e9, 5 / 6 + 0.015, "1/2 + 1/3", color=GREY, fontsize=8, ha="right")
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("prime $p_k$ at the start of the gap")
    ax.set_ylabel("jump exponent $E_k=\\log J_k/\\log p_k$")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.78), fontsize=8, frameon=False)
    fig.savefig(out)
    plt.close(fig)
    return dict(points=int(len(ps)), two_power_gaps=[int(p) for p in ps[~one]], max_E=float(E.max()))


def fig_budget(out):
    from .lcmgap import coprime_sets
    sets = coprime_sets(max_size=5, max_exp=60, target=0.9)
    sets = sorted(sets, key=lambda s: (len(s[0]), -s[1]))[:10]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    cols = [BLUE, ORANGE, GREEN, "#a35cd6", "#c9a227"]
    for i, (S, tot) in enumerate(sets):
        x = 0
        for j, a in enumerate(S):
            ax.barh(i, 1 / a, left=x, color=cols[j % 5], edgecolor="white", height=0.7)
            ax.text(x + 0.5 / a, i, f"1/{a}", ha="center", va="center", fontsize=7, color="white")
            x += 1 / a
        ax.text(max(x, 1) + 0.01, i, f"{tot:.4f}", va="center", fontsize=7)
    ax.axvline(1, color=RED, lw=1.2)
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels(["{" + ",".join(map(str, S)) + "}" for S, _ in sets], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("exponent budget $\\sum 1/a$ (pairwise coprime exponents $a$ of prime powers in one gap)")
    ax.set_xlim(0, 1.15)
    fig.savefig(out)
    plt.close(fig)


def fig_psi(out):
    """Chebyshev psi = log lcm(1..x) around the gap (113, 127): the 'clicks'."""
    import sympy
    xs = np.arange(100, 140)
    psi = [math.log(math.lcm(*range(1, int(x) + 1))) for x in xs]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.step(xs, psi, where="post", color=BLUE, lw=1.4)
    for x in xs:
        x = int(x)
        if sympy.isprime(x):
            ax.axvline(x, color=GREEN, lw=0.5, alpha=0.5)
        else:
            f = sympy.factorint(x)
            if len(f) == 1:
                ax.axvline(x, color=ORANGE, lw=0.8, ls="--")
                (q, a), = f.items()
                ax.text(x, psi[x - 100] + 0.6, f"{q}^{a}", color=ORANGE, fontsize=8, ha="center")
    ax.axvspan(113, 127, color=ORANGE, alpha=0.07)
    ax.text(120, psi[13] - 2.0, "gap (113, 127):\n+log 11 + log 5 = log 55\n< log 113", ha="center", fontsize=8)
    ax.set_xlabel("x")
    ax.set_ylabel("$\\psi(x)=\\log\\,\\mathrm{lcm}(1,\\dots,x)$")
    fig.savefig(out)
    plt.close(fig)


def grimm_profile(points=(10**7, 10**8, 10**9, 10**10, 10**11, 10**12), W=10**8):
    from .grimm import verify
    rows = []
    for x in points:
        r = verify(x, x + W)
        rows.append(dict(x=x, runs=r["runs"], smooth_per_run=r["smooth_members"] / r["runs"],
                         matching_per_run=r["runs_needing_matching"] / r["runs"],
                         max_smooth=r["max_smooth_in_run"], max_run=r["max_run"]))
    return rows


def fig_grimm(rows, out):
    x = np.array([r["x"] for r in rows], float)
    s = np.array([r["smooth_per_run"] for r in rows])
    m = np.array([r["matching_per_run"] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.loglog(x, s, "o-", color=BLUE, label="k-smooth members per run (need a choice)")
    ax.loglog(x, np.maximum(m, 1e-9), "s-", color=ORANGE, label="runs needing a real matching (fraction)")
    ax.set_xlabel("height n (window of $10^8$ integers)")
    ax.set_ylabel("per run")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(out)
    plt.close(fig)


def fig_lcm_blocks(out):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    n = np.arange(0, 2000)
    for k, col in zip(range(2, 6), [BLUE, ORANGE, GREEN, "#a35cd6"]):
        v = [math.log10(math.lcm(*range(int(i) + 1, int(i) + k + 1))) for i in n]
        ax.plot(n + 1, v, ".", ms=1.2, color=col, label=f"k = {k}")
    pts = [(210, 4, 13), (420, 3, 19), (1980, 8, 43), (1861860, 153, 1363)]
    for val, a, b in pts:
        ax.plot([a + 1, b + 1], [math.log10(val)] * 2, "-", color=RED, lw=1)
        ax.plot([a + 1, b + 1], [math.log10(val)] * 2, "o", color=RED, ms=4)
    ax.set_xscale("log")
    ax.set_xlabel("n + 1 (first member of the block)")
    ax.set_ylabel("$\\log_{10} M(n,k)$")
    ax.legend(fontsize=8, frameon=False, markerscale=6)
    fig.savefig(out)
    plt.close(fig)


def fig_woods(pairs, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    xs = np.array([p[0] for p in pairs], float)
    ys = np.array([p[1] for p in pairs], float)
    fam = np.array([(x + 2) & (x + 1) == 0 for x, _ in pairs])  # x = 2^k - 2
    ax.loglog(xs[fam], ys[fam], "o", color=BLUE, label="$x=2^k-2,\\ y=2^k(2^k-2)$")
    ax.loglog(xs[~fam], ys[~fam], "*", ms=12, color=ORANGE, label="Mąkowski (75, 1215)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(out)
    plt.close(fig)


def build(outdir, woods_pairs, grimm_rows=None):
    _style()
    os.makedirs(outdir, exist_ok=True)
    info = {}
    info["jumps"] = fig_jumps(os.path.join(outdir, "e1_jump_exponents.png"))
    fig_budget(os.path.join(outdir, "e2_exponent_budget.png"))
    fig_psi(os.path.join(outdir, "e3_psi_clicks.png"))
    rows = grimm_rows or grimm_profile()
    fig_grimm(rows, os.path.join(outdir, "e4_grimm_profile.png"))
    fig_lcm_blocks(os.path.join(outdir, "e5_lcm_blocks.png"))
    fig_woods(woods_pairs, os.path.join(outdir, "e6_woods_pairs.png"))
    info["grimm_profile"] = rows
    return info
