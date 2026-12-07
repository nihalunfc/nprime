"""Figures for the Collatz study (``nprime collatz``).  Same palette and watermark as the gallery."""
from __future__ import annotations

import math
import os

import numpy as np

from .explained import _plt, _finish, _note, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from . import collatz as C

YELLOW = "#e5b53b"


def _orbit(n, p, q, steps):
    xs = [n]
    x = n
    for _ in range(steps):
        x = (p * x + q - 1) // q if x & 1 else x >> 1
        xs.append(x)
        if x == 1:
            break
    return xs


def k01_orbits(R, path):
    """What the family looks like: orbits of the same start under four multipliers."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=100)
    n0 = 27
    rows = [(3 * C.Q // 2, "θ = 3/2  (this is 3x+1)", INK), (int(1.9 * C.Q) | 1, "θ = 1.9", BLUE),
            (int(2.1 * C.Q) | 1, "θ = 2.1", ORANGE), (5 * C.Q // 2, "θ = 5/2  (this is 5x+1)", RED)]
    for p, lab, col in rows:
        xs = _orbit(n0, p, C.Q, 400)
        ax.plot(np.log10(np.array(xs, dtype=float)), color=col, lw=1.6, label=lab)
    ax.set_xlabel("step")
    ax.set_ylabel("size of the number (log₁₀)")
    ax.set_title("One starting number (27), four rules: halve if even, multiply by θ and round up if odd")
    ax.legend(loc="upper left")
    _note(ax, "θ below 2: the walk drifts down\n(3x+1 reaches 1 after 70 steps)", (70, 0.05), (110, 2.6), color=MUTED)
    return _finish(fig, path)


def k02_stopping(R, path):
    plt = _plt()
    c = R["C1C2"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7), dpi=100, gridspec_kw=dict(width_ratios=[1.25, 1]))
    n = np.array(c["sample_n"], float)
    s = np.array(c["sample_s"], float)
    a.scatter(n, s, s=3, color=BLUE, alpha=0.5, lw=0)
    xx = np.logspace(0.3, math.log10(c["N"]), 100)
    a.plot(xx, c["pred_ratio"] * np.log(xx), color=ORANGE, lw=2.4, label="random-walk model: 6.95 · ln n")
    a.set_xscale("log")
    a.set_xlabel("starting number n")
    a.set_ylabel("steps to reach 1")
    a.set_title("3x+1: steps to reach 1, every n below 10⁹")
    a.legend(loc="upper left")
    h = np.array(c["hist_top_decade"], float)
    x = np.arange(len(h))
    b.bar(x, h / h.sum(), width=1.0, color=BLUE, alpha=0.75, label=f"measured, n in [{c['hist_lo']:.0e}, {c['N']:.0e})")
    top = c["rows"][-1]
    mu, var = top["mean_s"], top["var"]
    g = np.exp(-(x - mu) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)
    b.plot(x, g, color=ORANGE, lw=2.2, label="bell curve with the same mean and spread")
    b.set_xlim(0, min(len(h), mu + 6 * math.sqrt(var)))
    b.set_xlabel("steps to reach 1")
    b.set_ylabel("share of starting numbers")
    b.set_title("The spread is a bell curve (known)")
    b.legend(loc="upper right", fontsize=11)
    return _finish(fig, path)


def k03_family(R, path):
    """Headline: one random-walk model predicts the whole family, below and above theta_c = 2."""
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7), dpi=100)
    F = R["F_below"]["rows"]
    th = np.array([r["theta"] for r in F])
    sl = np.array([r["dist_slope"] for r in F])
    tt = np.linspace(1.01, 1.995, 300)
    a.plot(tt, [1 / abs(C.drift(t)) for t in tt], color=ORANGE, lw=2.4, label="model: 2 / ln(2/θ)")
    a.scatter(th, sl, s=18, color=BLUE, zorder=3, label="measured slope (steps per unit of ln n)")
    a.axvline(1.5, color=MUTED, lw=1, ls=":")
    a.text(1.505, 3, "3x+1", color=MUTED)
    a.set_yscale("log")
    a.set_xlabel("multiplier θ")
    a.set_ylabel("steps needed per factor e of the start")
    a.set_title("Below θ = 2: orbits come down, slower near 2")
    a.legend(loc="upper left", fontsize=11)
    G = R["F_above"]["rows"]
    th2 = np.array([r["theta"] for r in G])
    rf = np.array([r["r_fit"] for r in G])
    tt2 = np.linspace(2.005, max(th2) + 0.05, 300)
    b.plot(tt2, [C.lundberg_r(t) for t in tt2], color=ORANGE, lw=2.4, label="model: root r of ½θ⁻ʳ + ½·2ʳ = 1")
    b.scatter(th2, rf, s=18, color=RED, zorder=3, label="measured exponent r")
    for t, lab in ((2.5, "5x+1"), (3.5, "7x+1")):
        b.axvline(t, color=MUTED, lw=1, ls=":")
        b.text(t + 0.01, 0.05, lab, color=MUTED)
    b.set_xlabel("multiplier θ")
    b.set_ylabel("r in  P(orbit from n ever comes down) ≈ c·n⁻ʳ")
    b.set_title("Above θ = 2: coming down gets rarer as n grows")
    b.legend(loc="upper left", fontsize=11)
    return _finish(fig, path)


def k04_fall(R, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7.2), dpi=100)
    G = R["F_above"]["rows"]
    pick = [r for r in G if abs(r["theta"] - 2.5) < 1e-9 or abs(r["theta"] - 3.5) < 1e-9]
    others = [r for r in G if r not in pick]
    pick += [others[len(others) // 6], others[len(others) // 2]]
    cols = [RED, YELLOW, BLUE, AQUA]
    for r, col in zip(sorted(pick, key=lambda r: r["theta"]), cols):
        pts = [(x, f) for x, f, m in r["bins"] + r["big"] if f > 0]
        x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
        ax.scatter(x, y, s=22, color=col, zorder=3)
        xx = np.logspace(2, 12.3, 50)
        ax.plot(xx, math.exp(r["intercept"]) * xx ** (-r["r_pred"]), color=col, lw=1.6, alpha=0.8,
                label=f"θ = {r['theta']:.3f}: predicted r = {r['r_pred']:.3f}, measured {r['r_fit']:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("starting number n")
    ax.set_ylabel("share of orbits that ever fall below 64")
    ax.set_title("Above the tipping point most orbits escape, and the survivors thin out as a power of n")
    ax.legend(loc="lower left", fontsize=11)
    return _finish(fig, path)


def k05_cycles(R, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7), dpi=100)
    F = R["F_below"]["rows"]
    th = np.array([r["theta"] for r in F])
    tot = np.array([r["cycles"] for r in F])
    two = np.array([r["two_cycles_pred"] for r in F])
    ax.step(th, two, where="mid", color=ORANGE, lw=2, label="proven count of 2-cycles n → 2n → n (odd n < 1/(2−θ))")
    ax.scatter(th, tot, s=20, color=BLUE, zorder=3, label=f"all cycles reached from n < {R['F_below']['N']:.0e}")
    ax.scatter(th, tot - two, s=16, color=RED, zorder=3, marker="x", label="cycles that are not 2-cycles")
    for L, a in ((1, 4), (1, 3), (1, 2), (2, 3), (3, 4)):
        t = 2 ** (L / a)
        ax.axvline(t, color=MUTED, lw=0.8, ls=":")
        ax.text(t, 0.6, f"2^({L}/{a})", color=MUTED, fontsize=10, ha="right", rotation=90)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("multiplier θ")
    ax.set_ylabel("number of distinct cycles")
    ax.set_title("Where cycles appear: few and scattered, until θ nears 2 and 2-cycles flood in")
    ax.legend(loc="upper left", fontsize=11)
    return _finish(fig, path)


def k06_information(R, path):
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7), dpi=100)
    e = R["C3"]["rows"]
    k = [r["k"] for r in e]
    a.plot(k, [r["rate"] for r in e], "o-", color=RED, label="whole orbit, down to 1")
    a.plot(k, [r["rate_bulk"] for r in e], "o-", color=BLUE, label=f"only while the orbit is above {R['C3']['floor']:,}")
    a.axhline(1, color=MUTED, ls=":")
    a.set_xlabel("block length k (steps)")
    a.set_ylabel("entropy per step (bits)")
    a.set_title("Odd/even pattern: a fair coin, except in the final funnel")
    a.legend(loc="lower left", fontsize=11)
    c4 = R["C4"]
    kk = np.array([r["k"] for r in c4["rows"]]); r2 = np.array([r["R2"] for r in c4["rows"]])
    b.plot(kk, r2, "o", color=BLUE, label="measured")
    b.plot(kk, c4["pred_slope"] * kk, color=ORANGE, lw=2, label=f"model: k·|μ| / ln n  (slope {c4['pred_slope']:.4f})")
    b.set_xlabel("k = how many lowest binary digits of n are known")
    b.set_ylabel("share of the variance of the step count explained")
    b.set_title("Each known binary digit explains the same small slice")
    b.legend(loc="upper left", fontsize=11)
    return _finish(fig, path)


def k07_tree(R, path):
    plt = _plt()
    G = R["G"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7), dpi=100)
    m = np.array(G["sample_m"], float); S = np.array(G["sample_S"], float)
    col = np.where(m % 3 == 0, FAINT, np.where(m % 3 == 1, BLUE, AQUA))
    a.scatter(m, np.maximum(S, 0.8), s=3, c=col, lw=0)
    a.plot(m, 6.952 * G["N"] / m, color=ORANGE, lw=2, label="(1/|μ|) · N/m = 6.95 N/m")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("node m"); a.set_ylabel(f"orbits from n < {G['N']:.0e} that pass through m")
    a.set_title("The 3x+1 tree: traffic through each number")
    a.legend(loc="upper right", fontsize=11)
    x = np.array(G["ccdf_x"]); y = np.array(G["ccdf_y"])
    b.loglog(x, y, "o", ms=3, color=BLUE, label="measured share of nodes with W > w")
    w0 = x[np.argmin(abs(y - 1e-2))]
    xx = np.logspace(math.log10(w0), math.log10(x.max()), 20)
    b.loglog(xx, 1e-2 * (xx / w0) ** -2.0, color=ORANGE, lw=2, label="branching-walk prediction: slope −2")
    b.set_xlabel("W = traffic × m / N  (average over all nodes: 6.95)")
    b.set_ylabel("share of nodes above")
    b.set_title(f"Highways: heavy tail, measured exponent {G['kappa_fit']:.2f}")
    b.legend(loc="lower left", fontsize=11)
    return _finish(fig, path)


def k08_affine(R, path):
    plt = _plt()
    A = R["A1"]["rows"]
    fig, ax = plt.subplots(figsize=(13, 7), dpi=100)
    b = np.array([r["b"] for r in A]); c = np.array([r["cycles"] for r in A])
    ax.scatter(b, c, s=10, color=BLUE)
    ax.set_xlabel("b in the rule  n → (3n + b)/2 for odd n")
    ax.set_ylabel(f"distinct cycles reached from n < {R['A1']['N']:.0e}")
    ax.set_title("3x+b: how many loops each rule has")
    return _finish(fig, path)


def k09_resonance(R, path):
    plt = _plt()
    X = R["RES"]
    fig, ax = plt.subplots(figsize=(13, 7.2), dpi=100)
    cols = [BLUE, ORANGE, AQUA, RED, YELLOW]
    dd = np.logspace(math.log10(4e-4), math.log10(2e-2), 50)
    ax.plot(dd, 0.5 / dd, color=INK, lw=1.4, ls="--", label="a = L = 1 (proven exactly): 1/(2δ)")
    for (f, col) in zip(X["fits"], cols):
        rr = [r for r in X["rows"] if r["a"] == f["a"] and r["L"] == f["L"] and r["side"] == -1 and r["resonant"] > 0]
        ax.loglog([r["delta"] for r in rr], [r["resonant"] for r in rr], "o-", color=col, ms=6,
                  label=f"θ just below 2^({f['L']}/{f['a']}) = {2 ** (f['L'] / f['a']):.4f}: slope {f['slope']:.2f}")
    ax.set_xlabel("δ = distance of θ below the resonance 2^(L/a)")
    ax.set_ylabel("cycles with a odd steps and L halvings")
    ax.set_title("Cycles are born at every 2^(L/a): their number grows like 1/δ, and is zero just above")
    ax.legend(loc="upper right", fontsize=10.5)
    return _finish(fig, path)


def k10_resonances(R, path):
    plt = _plt()
    X = R["RESC"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7), dpi=100)
    for fz in X["fits"]:
        col = RED if fz["above_c"] else BLUE
        a.scatter(fz["star"], -fz["slope"], s=40, color=col, zorder=3)
        a.annotate(f"{fz['L']}/{fz['a']}", (fz["star"], -fz["slope"]), xytext=(4, 4), textcoords="offset points",
                   color=MUTED, fontsize=9)
    a.axhspan(0.85, 1.15, color=FAINT, alpha=0.5, lw=0)
    a.axhline(1, color=ORANGE, lw=2)
    a.axvline(2, color=MUTED, ls=":")
    a.set_xlabel("resonance 2^(L/a)  (label L/a; red: above the tipping point θ = 2)")
    a.set_ylabel("fitted exponent (loops ∝ δ^−exponent)")
    a.set_title("21 resonances fixed in advance: all ≈ 1")
    a.set_ylim(0.6, 1.4)
    for fz in X["fits"]:
        col = RED if fz["above_c"] else BLUE
        b.scatter(fz["a"] + 0.08 * (fz["L"] % 5), fz["C"], s=40, color=col)
    b.set_yscale("log")
    b.set_xlabel("a = odd steps in the loop")
    b.set_ylabel("C(a, L) = loops × δ")
    b.set_title("The constant C(a, L)")
    return _finish(fig, path)


def make_all(R, out):
    os.makedirs(out, exist_ok=True)
    paths = []
    for fn, name in ((k01_orbits, "k01_orbits"), (k02_stopping, "k02_stopping"), (k03_family, "k03_family"),
                     (k04_fall, "k04_fall"), (k05_cycles, "k05_cycles"), (k06_information, "k06_information"),
                     (k07_tree, "k07_tree"), (k08_affine, "k08_affine")) + (((k09_resonance, "k09_resonance"),) if "RES" in R else ()) + (((k10_resonances, "k10_resonances"),) if "RESC" in R else ()):
        paths.append(fn(R, os.path.join(out, name + ".jpg")))
    return paths
