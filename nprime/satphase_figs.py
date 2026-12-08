"""Figures for the P-vs-NP-through-phase-transitions study (``nprime satphase``).

Same palette and watermark as the explained gallery.  Figures s01-s08.
"""
from __future__ import annotations

import math
import os

import numpy as np

from .explained import _plt, _finish, _note, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from . import satphase as S

YELLOW = "#e5b53b"
PURPLE = "#9b6dd1"


def _group(rows, fam):
    d = {}
    for r in rows:
        if r["fam"] == fam:
            d.setdefault(r["n"], []).append(r)
    for n in d:
        d[n] = sorted(d[n], key=lambda r: r["alpha"])
    return d


def fig_transition(res, ana, path):
    """s01: the transition itself.  P(sat) vs alpha for 2-SAT, 3-SAT, 3-XORSAT, at the largest N,
    with the proven / cavity thresholds marked."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 7), dpi=130)
    c1 = res["c1"]
    nbig = max(r["n"] for r in c1)
    for fam, col, lab, thr in (("3sat", ORANGE, f"3-SAT (NP-complete), N={nbig}", S.ALPHA_S[3]),
                               ("3xor", AQUA, f"3-XORSAT (in P), N={nbig}", S.XOR_S[3])):
        rows = [r for r in c1 if r["fam"] == fam and r["n"] == nbig]
        rows.sort(key=lambda r: r["alpha"])
        ax.plot([r["alpha"] for r in rows], [r["p_sat"] for r in rows], "o-", color=col, label=lab, lw=2)
        ax.axvline(thr, color=col, ls=":", lw=1.3)
    two = _group(res["c2"], "2sat")
    if two:
        nb = max(two)
        rows = two[nb]
        ax.plot([r["alpha"] for r in rows], [r["p_sat"] for r in rows], "s-", color=BLUE,
                label=f"2-SAT (in P), N={nb:,}", lw=2, ms=5)
        ax.axvline(1.0, color=BLUE, ls=":", lw=1.3)
    ax.set_xlabel("clause density  α = clauses / variables")
    ax.set_ylabel("probability the instance is satisfiable")
    ax.set_title("A sharp threshold separates solvable from unsolvable")
    ax.legend(loc="lower left")
    ax.set_ylim(-0.03, 1.03)
    ax.text(2.0, 0.60, "dotted lines: proven (2-SAT α=1,\n3-XORSAT 0.918) and cavity\n(3-SAT 4.267) thresholds.\nComplexity class does not set\nthe sharpness — all three snap\nat a point.",
            ha="left", va="center", fontsize=11, color=MUTED)
    return _finish(fig, path)


def fig_window(res, ana, path):
    """s02: finite-size scaling.  P(sat) curves sharpen with N (left); window width vs N on a
    log-log plot with the fitted exponent (right)."""
    plt = _plt()
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(14, 6.4), dpi=130)
    two = _group(res["c2"], "2sat")
    import matplotlib
    cm = matplotlib.colormaps["viridis"]
    ns = sorted(two)
    for i, n in enumerate(ns):
        rows = two[n]
        axl.plot([r["alpha"] for r in rows], [r["p_sat"] for r in rows], "-o", ms=3,
                 color=cm(0.15 + 0.7 * i / max(1, len(ns) - 1)), label=f"N={n:,}")
    axl.axvline(1.0, color=INK, ls=":", lw=1.2)
    axl.set_xlabel("α = clauses / variables")
    axl.set_ylabel("P(satisfiable)")
    axl.set_title("2-SAT: the step sharpens as N grows", fontsize=15)
    axl.legend(fontsize=10)
    for fam, col, lab, theo in (("2sat", BLUE, "2-SAT", 1 / 3), ("3xor", AQUA, "3-XORSAT", 1 / 2)):
        pts = ana["c2_window"].get(fam, [])
        if len(pts) < 2:
            continue
        x = np.array([math.log10(n) for n, _ in pts])
        y = np.array([math.log10(w) for _, w in pts])
        axr.plot(x, y, "o", color=col, ms=9)
        b = -ana["c2_nu"][fam]["inv_nu"]
        c = y.mean() - b * x.mean()
        xx = np.array([x.min(), x.max()])
        axr.plot(xx, b * xx + c, "-", color=col, lw=2,
                 label=f"{lab}: slope {b:.3f}  (proven −{theo:.3g})")
    axr.set_xlabel("log₁₀ N")
    axr.set_ylabel("log₁₀ (window width)")
    axr.set_title("Window is a power law — exponent differs by family", fontsize=14)
    axr.legend(fontsize=10.5, loc="lower left")
    fig.tight_layout()
    return _finish(fig, path)


def fig_geometry(res, ana, path):
    """s03: what the solution space looks like.  Backbone fraction and number of clusters vs alpha
    (exact enumeration, largest N).  Shows the backbone jump for 3-SAT."""
    plt = _plt()
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(14, 6.4), dpi=130)
    c1 = res["c1"]
    nbig = max(r["n"] for r in c1)
    for fam, col, lab in (("3sat", ORANGE, "3-SAT"), ("3xor", AQUA, "3-XORSAT")):
        rows = [r for r in c1 if r["fam"] == fam and r["n"] == nbig and r.get("backbone") is not None]
        rows.sort(key=lambda r: r["alpha"])
        al = [r["alpha"] for r in rows]
        axl.plot(al, [r["backbone"] for r in rows], "o-", color=col, label=lab, lw=2)
        axr.plot(al, [r["clusters"] for r in rows], "o-", color=col, label=lab, lw=2)
    axl.set_xlabel("α")
    axl.set_ylabel("backbone: fraction of variables frozen in all solutions")
    axl.set_title("Variables freeze near the threshold", fontsize=15)
    axl.legend()
    axr.set_xlabel("α")
    axr.set_ylabel("mean number of solution clusters")
    axr.set_title("Solutions shatter into clusters", fontsize=15)
    axr.legend()
    axr.text(0.98, 0.96, "clusters joined by single-variable flips\n(exact, N=%d)" % nbig,
             transform=axr.transAxes, ha="right", va="top", fontsize=10.5, color=MUTED)
    fig.tight_layout()
    return _finish(fig, path)


def fig_entropy(res, ana, path):
    """s04: solution entropy per variable vs alpha (exact), with the annealed first-moment bound."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 7), dpi=130)
    c1 = res["c1"]
    nbig = max(r["n"] for r in c1)
    for fam, col, lab, k in (("3sat", ORANGE, "3-SAT", 3), ("3xor", AQUA, "3-XORSAT", 3)):
        rows = [r for r in c1 if r["fam"] == fam and r["n"] == nbig and r.get("entropy") is not None]
        rows.sort(key=lambda r: r["alpha"])
        ax.plot([r["alpha"] for r in rows], [r["entropy"] for r in rows], "o-", color=col, label=lab + " (exact)", lw=2)
    aa = np.linspace(0.1, 6, 200)
    ax.plot(aa, np.log(2) + aa * np.log(1 - 2 ** -3), "--", color=ORANGE, lw=1.4, alpha=0.7,
            label="3-SAT annealed bound  ln2 + α ln(7/8)")
    ax.plot(aa, np.maximum(0, (1 - aa) * np.log(2)), "--", color=AQUA, lw=1.4, alpha=0.7,
            label="3-XORSAT  (1−α) ln2")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("α")
    ax.set_ylabel("solution entropy per variable  (log₂ #solutions / N)")
    ax.set_title("Solutions vanish: entropy falls to zero at the threshold")
    ax.set_ylim(-0.05, 0.75)
    ax.legend(fontsize=11)
    return _finish(fig, path)


def fig_cost(res, ana, path):
    """s05: easy-hard-easy.  CDCL conflicts vs alpha for several N, peak at the threshold."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 7), dpi=130)
    import matplotlib
    cm = matplotlib.colormaps["plasma"]
    g = _group(res["c3"], "3sat")
    ns = sorted(g)
    for i, n in enumerate(ns):
        rows = g[n]
        ax.plot([r["alpha"] for r in rows], [max(1, r["conf_med"]) for r in rows], "o-",
                color=cm(0.1 + 0.75 * i / max(1, len(ns) - 1)), label=f"N={n}", lw=2)
    ax.axvline(S.ALPHA_S[3], color=INK, ls=":", lw=1.3)
    ax.set_yscale("log")
    ax.set_xlabel("α = clauses / variables")
    ax.set_ylabel("median CDCL conflicts to decide (log scale)")
    ax.set_title("Easy–hard–easy: the cost peaks exactly at the threshold")
    ax.legend(title="3-SAT", fontsize=10)
    ax.text(0.02, 0.97, "dotted line α=4.267", transform=ax.transAxes, va="top", fontsize=10.5, color=MUTED)
    return _finish(fig, path)


def fig_rate(res, ana, path):
    """s06: exponential growth of the hard-peak cost with N (semilog), fitted rate 2^(omega N)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 7), dpi=130)
    pts = ana.get("c3_rate", {}).get("points", [])
    if pts:
        x = np.array([n for n, _ in pts], float)
        y = np.array([max(1, v) for _, v in pts], float)
        ax.plot(x, y, "o", color=ORANGE, ms=11)
        om = ana["c3_rate"]["omega_bits_per_var"]
        c = np.mean(np.log2(y)) - om * x.mean()
        xx = np.linspace(x.min(), x.max(), 50)
        ax.plot(xx, 2 ** (om * xx + c), "-", color=BLUE, lw=2,
                label=f"fit: conflicts ∝ 2^({om:.4f} N)")
    ax.set_yscale("log", base=2)
    ax.set_xlabel("number of variables N")
    ax.set_ylabel("median conflicts at the hard peak (log₂)")
    ax.set_title("At the threshold the cost grows exponentially in N")
    ax.legend(fontsize=12)
    ax.text(0.02, 0.9, "A complete solver (MiniSat/CDCL) on the hardest density.\n"
            "Exponential rate, no polynomial in sight — but this is one\n"
            "algorithm on random instances, not a proof about P vs NP.",
            transform=ax.transAxes, va="top", fontsize=10.5, color=MUTED)
    return _finish(fig, path)


def fig_localsearch(res, ana, path):
    """s07: the P / heuristic gap.  Left: 3-SAT focused-walk flips/variable diverging toward the
    threshold.  Right: 3-XORSAT — local search stalls above the clustering threshold while
    Gaussian elimination (P) solves the same instances instantly."""
    plt = _plt()
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(14, 6.4), dpi=130)
    c4 = ana["c4"]
    for n, rows in sorted(c4["3sat"].items(), key=lambda kv: int(kv[0])):
        xs = [r["alpha"] for r in rows if r["flips_per_n"] is not None]
        ys = [r["flips_per_n"] for r in rows if r["flips_per_n"] is not None]
        axl.plot(xs, ys, "o-", lw=2, label=f"N={int(n):,}")
    axl.set_yscale("log")
    axl.set_xlabel("α")
    axl.set_ylabel("focused-walk flips per variable to solve (median)")
    axl.set_title("3-SAT: heuristic cost diverges", fontsize=15)
    axl.legend(fontsize=10)

    rows = c4["3xor"].get(2000) or c4["3xor"].get("2000", [])
    al = [r["alpha"] for r in rows]
    solved = [r["solved"] for r in rows]
    axr.plot(al, solved, "o-", color=RED, lw=2, label="local search: fraction solved")
    axr.axvline(S.XOR_D[3], color=INK, ls=":", lw=1.3)
    axr.axhline(1.0, color=AQUA, lw=2.2, label="Gaussian elimination (P): always solves, ~ms")
    axr.set_xlabel("α")
    axr.set_ylabel("fraction solved (planted, so all are satisfiable)")
    axr.set_title("3-XORSAT: a P problem, heuristic stalls", fontsize=15)
    axr.set_ylim(-0.03, 1.05)
    axr.legend(fontsize=10.5, loc="center left")
    axr.text(S.XOR_D[3] + 0.005, 0.5, "clustering\nthreshold\nα_d=0.818", fontsize=10, color=MUTED, va="center")
    fig.tight_layout()
    return _finish(fig, path)


def fig_factor(res, ana, path):
    """s08: factoring as SAT.  CDCL conflicts vs bit length (semilog), fitted exponent compared
    with the N^0.5 of trial division; the wall that encryption rests on."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 7), dpi=130)
    c5 = res["c5"]
    bits = np.array([r["bits"] for r in c5], float)
    conf = np.array([max(1, r["conf_med"]) for r in c5], float)
    ax.plot(bits, conf, "o", color=ORANGE, ms=11, label="CDCL conflicts to factor a semiprime")
    b = ana["c5_rate"]["conf_bits_per_bit"]
    c = np.mean(np.log2(conf)) - b * bits.mean()
    xx = np.linspace(bits.min(), bits.max(), 50)
    ax.plot(xx, 2 ** (b * xx + c), "-", color=BLUE, lw=2,
            label=f"fit: conflicts ∝ 2^({b:.2f}·bits) = N^{b:.2f}")
    # trial-division reference ~ sqrt(N) = 2^(0.5 bits), anchored at the first point
    ax.plot(xx, conf[0] * 2 ** (0.5 * (xx - bits[0])), "--", color=MUTED, lw=1.6,
            label="trial division ∝ N^0.5 = 2^(0.5·bits)")
    ax.set_yscale("log", base=2)
    ax.set_xlabel("bit length of N (= log₂ N)")
    ax.set_ylabel("median CDCL conflicts (log₂)")
    ax.set_title("Factoring as SAT: no shortcut past √N")
    ax.legend(fontsize=11, loc="upper left")
    ax.text(0.98, 0.04, "A general-purpose solver on the multiplier encoding gets\n"
            "no asymptotic speedup over trial division.  Public-key\n"
            "cryptography rests on this hardness — not on primes\n"
            "lacking a formula (see /n-prime/resist/).",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, color=MUTED)
    return _finish(fig, path)


def make_all(res, ana, out):
    os.makedirs(out, exist_ok=True)
    paths = []
    for name, fn in (("s01_transition", fig_transition), ("s02_window", fig_window),
                     ("s03_geometry", fig_geometry), ("s04_entropy", fig_entropy),
                     ("s05_cost", fig_cost), ("s06_rate", fig_rate),
                     ("s07_localsearch", fig_localsearch), ("s08_factoring", fig_factor)):
        paths.append(fn(res, ana, os.path.join(out, name + ".png")))
    return paths
