"""Figures for the Lehmer study (paper PDFs + website PNGs)."""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#7a7a7a"


def _style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def read_trajectory(log_path):
    ys, ks = [], []
    for line in open(log_path):
        m = re.search(r"y=([0-9.e+]+).*min K so far ([0-9,]+)", line)
        if m:
            ys.append(float(m.group(1)))
            ks.append(int(m.group(2).replace(",", "")))
    return np.array(ys), np.array(ks)


def fig_three(out, R):
    tr = np.array(R["extended"]["three"]["trajectory"], dtype=float)
    y, K = tr[:, 0], tr[:, 1]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.loglog(y, K, color=BLUE, lw=2, label="this work: cyclic-set bound (rigorous at every $y$)")
    ax.axhline(298848, color=GREY, ls=":", label="Hagis 1988: 298,848")
    ax.axhline(4e7, color=ORANGE, ls="--", label="Burcsi, Czirbusz, Farkas 2011: $4\\times10^7$")
    i = np.searchsorted(K, 4e7)
    if 0 < i < len(y):
        ax.plot([y[i]], [K[i]], "o", color=ORANGE)
        ax.annotate(f"reached at $y\\approx{y[i]:.2g}$", (y[i], K[i]), xytext=(8, -16), textcoords="offset points", fontsize=8)
    ax.set_xlabel("$y$ = largest prime scanned")
    ax.set_ylabel("lower bound for $\\omega(n)$ when $3\\mid n$")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _save(fig, out, "l1_three_divides")


def fig_products(out, k_target=3):
    """Partial products prod p/(p-1) for a few cyclic choices T (case 3 does not divide n)."""
    from sympy import primerange
    pool = np.array([p for p in primerange(5, 60000) if p % 3], dtype=np.int64)
    small = (5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
    cases = [("all primes from 5, no cyclic exclusions (naive)", None, GREY),
             ("$T=\\{5,7,13,17,19,23,37\\}$ (optimal $T$)", (5, 7, 13, 17, 19, 23, 37), BLUE),
             ("$T=\\{5,7\\}$", (5, 7), GREEN),
             ("$T=\\emptyset$ (no prime below 53)", (), ORANGE)]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for lab, T, col in cases:
        if T is None:
            ps = pool
        else:
            base = [q for q in T]
            rest = pool[(pool > 53)]
            ok = np.ones(rest.shape[0], bool)
            for q in T:
                ok &= rest % q != 1
            ps = np.concatenate([np.array(base, dtype=np.int64), rest[ok]])
        lp = np.cumsum(np.log(ps / (ps - 1.0)))
        ax.semilogx(np.arange(1, len(lp) + 1), np.exp(lp), color=col, lw=1.8, label=lab)
    for k in (2, 3):
        ax.axhline(k, color=RED, lw=0.8, ls="--")
    ax.set_ylim(1, 3.6)
    ax.set_xlabel("number of prime factors $\\omega$")
    ax.set_ylabel("largest possible $n/\\varphi(n)$")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _save(fig, out, "l2_products")


def fig_euler_index(out, R):
    sc = np.array(R["near_miss"]["scatter"], dtype=float)
    dec = R["near_miss"]["decades"]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.semilogx(sc[:, 0], sc[:, 1], ".", ms=2, color=BLUE, alpha=0.5, label="Carmichael numbers (sample)")
    ax.semilogx([10 ** d["decade"] for d in dec], [d["max_E"] for d in dec], "o-", color=ORANGE, label="largest $n/\\varphi(n)$ per decade")
    ax.axhline(2, color=RED, ls="--", lw=1, label="Lehmer needs $n/\\varphi(n)>2$")
    ax.set_ylim(0.95, 2.35)
    ax.set_xlabel("$n$")
    ax.set_ylabel("Euler index $n/\\varphi(n)$")
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=1)
    _save(fig, out, "l3_euler_index")


def fig_model(out, R):
    rows = R["near_miss"]["model"]
    cs = [str(r["c"]) for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(x - 0.27, [r["observed"] for r in rows], 0.27, color=BLUE, label="observed")
    ax.bar(x, [r["model_M"] for r in rows], 0.27, color=GREY, label="model M (divisibility only)")
    ax.bar(x + 0.27, [r["model_Mprime"] for r in rows], 0.27, color=GREEN, label="model M$'$ (divisibility + size)")
    ax.set_yscale("log")
    ax.set_xticks(x, cs)
    ax.set_xlabel("$c$  (event: defect $D(n)$ divides $c$; $c=1$ is a Lehmer number)")
    ax.set_ylabel("count of Carmichael numbers")
    ax.legend(fontsize=8, frameon=False)
    _save(fig, out, "l4_models")


def fig_defect(out, R):
    dec = R["near_miss"]["decades"]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    d = [x["decade"] for x in dec]
    ax.plot(d, [x["logD_logn_median"] for x in dec], "o-", color=BLUE, label="median $\\log D/\\log n$")
    ax.plot(d, [x["logD_logn_min"] for x in dec], "s-", color=ORANGE, label="minimum $\\log D/\\log n$")
    ax.set_xlabel("decade $10^{k-1}<n\\leq10^k$")
    ax.set_ylabel("$\\log D(n)/\\log n$")
    ax.set_ylim(0, None)
    ax.legend(fontsize=8, frameon=False)
    _save(fig, out, "l5_defect")


def run(out, results_json):
    _style()
    os.makedirs(out, exist_ok=True)
    R = json.load(open(results_json))
    fig_three(out, R)
    fig_products(out)
    fig_euler_index(out, R)
    fig_model(out, R)
    fig_defect(out, R)
