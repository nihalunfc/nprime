"""Figures m01-m08 for phase 7M (meanings for mathematics with no known use)."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a"
MARK = "N Prime · nihalsulaiman.com"


def _save(fig, out, name):
    fig.text(0.995, 0.005, MARK, ha="right", va="bottom", fontsize=7, alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=130)
    plt.close(fig)


def m01(R, out):
    E = R["E1"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    cols = {"eta^-1": BLUE, "eta^-24": ORANGE, "j (Monster)": RED, "mock theta f": GREEN}
    for k, v in E.items():
        if k == "checks":
            continue
        lab = {"eta^-1": "partitions p(n)  (c = 1)", "eta^-24": "24 free bosons 1/eta^24  (c = 24)",
               "j (Monster)": "Monster module, j(q)  (c = 24)", "mock theta f": "Ramanujan mock theta f  (c_eff = 1/4)"}.get(k)
        ax.plot(v["curve_n"], v["curve_err"], color=cols.get(k, GREY), lw=2 if lab else 0.8, alpha=1 if lab else 0.4,
                label=lab or None)
    ax.axhline(0.05, color=GREY, ls=":", lw=1)
    ax.text(max(E["eta^-1"]["curve_n"]), 0.055, "5 %", ha="right", color=GREY, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("level n (energy above the vacuum)")
    ax.set_ylabel("|ln(count) - Cardy entropy| / ln(count)")
    ax.set_title("E1  When does a state count become thermodynamics? Monster vs free bosons")
    ax.legend(fontsize=8)
    _save(fig, out, "m01_thermal_onset.png")


def m02(R, out):
    E = R["E2"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    for i, r in enumerate(E["random"]):
        ax.plot(E["ls"], r, color=GREY, lw=0.9, alpha=0.7, label="two random rotations" if i == 0 else None)
    ax.plot(E["ls"], E["bt"], color=BLUE, lw=2, marker="o", ms=3, label="Banach-Tarski pair (cos = 1/3, axes x, z)")
    ax.axhline(E["bound"], color=RED, ls="--", lw=1.2, label="Ramanujan bound sqrt(3)/2")
    ax.set_xlabel("harmonic degree l")
    ax.set_ylabel("largest |eigenvalue| of the averaging operator")
    ax.set_title("E2  Mixing on the sphere")
    ax.legend(fontsize=7, loc="lower right")
    ax = axs[1]
    x = np.linspace(-0.999, 0.999, 400) * E["bound"]
    q = 3
    km = (q + 1) * np.sqrt(np.clip(4 * q - (4 * x) ** 2, 0, None)) / (2 * math.pi * ((q + 1) ** 2 - (4 * x) ** 2)) * 4
    ax.hist(E["pooled"], bins=40, density=True, color=BLUE, alpha=0.6, label="BT eigenvalues, l = last 10")
    ax.plot(x, km, color=ORANGE, lw=2, label="Kesten-McKay (4-regular tree)")
    ax.set_xlabel("eigenvalue")
    ax.set_title("Spectrum = free-group (tree) law")
    ax.legend(fontsize=7)
    _save(fig, out, "m02_banach_tarski.png")


def m03(R, out):
    E = R["E3"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    for (k, rows), c in zip([(k, v) for k, v in E.items() if k != "hist_eigs"], (BLUE, GREEN)):
        n = [r["n"] for r in rows]
        ax.plot(n, [r["edge"] for r in rows], marker="o", color=c, label=f"Legendre matrix, {k}")
        ax.plot(n, [r["edge_random"] for r in rows], marker="s", ls="--", color=c, alpha=0.5, label="random +-1, same n")
    ax.axhline(2, color=GREY, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("number of primes n")
    ax.set_ylabel("spectral edge / sqrt(n)")
    ax.set_title("E3  Primes as knots: the 'linking' matrix")
    ax.legend(fontsize=7)
    ax = axs[1]
    e = np.array(E["hist_eigs"])
    ax.hist(e, bins=60, density=True, color=BLUE, alpha=0.6, label="eigenvalues / sqrt(n)")
    x = np.linspace(-2, 2, 300)
    ax.plot(x, np.sqrt(4 - x * x) / (2 * math.pi), color=ORANGE, lw=2, label="Wigner semicircle")
    ax.set_title("Bulk = random-matrix law")
    ax.legend(fontsize=7)
    _save(fig, out, "m03_prime_links.png")


def m04(R, out):
    E = R["E4"]
    ts = np.array(E["ts"])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    cols = [BLUE, ORANGE, GREEN, RED, GREY, "#7a5195"]
    for (k, S), c in zip(E["curves"].items(), cols * 3):
        ax.plot(ts, S, color=c, lw=1.6, label=k.replace("a=", "alpha="))
    ax.plot(ts, E["ring_curve"], color="k", ls="--", lw=1.2, label="ordinary 1-D diffusion (slope 1/2)")
    ax.set_xscale("log")
    ax.set_xlabel("time t")
    ax.set_ylabel("entropy S(t) (nats)")
    ax.set_title("E4  p-adic diffusion keeps a logarithmic clock: dS/d ln t = 1/alpha, any p")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, out, "m04_padic_clock.png")


def m05(R, out):
    rows = R["E5"]["rows"]
    n = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(n, [r["quaternion_R"] for r in rows], marker="o", color=GREEN, label="quaternions (associative)")
    ax.errorbar(n, [r["R"] for r in rows], yerr=[r["R_sd"] for r in rows], marker="o", color=BLUE, capsize=3,
                label="octonions")
    ax.plot(n, [r["random_R"] for r in rows], ls="--", color=RED, label="if bracketings were independent")
    ax.set_yscale("log")
    ax.set_xlabel("number of factors n")
    ax.set_ylabel("coherence R = |mean over all bracketings|")
    ax.set_title("E5  How fast does non-associativity erase the product?")
    ax.legend(fontsize=8)
    _save(fig, out, "m05_octonions.png")


def m06(R, out):
    E = R["E6"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = list(E)
    for i, k in enumerate(names):
        ax.scatter([i - 0.1] * len(E[k]["lambda2"]), E[k]["lambda2"], color=BLUE, s=30,
                   label="random Cayley graph of the group" if i == 0 else None)
        ax.scatter([i + 0.1] * len(E[k]["random_regular"]), E[k]["random_regular"], color=GREY, s=30, marker="s",
                   label="random 4-regular graph, same size" if i == 0 else None)
    ax.axhline(2 * math.sqrt(3), color=RED, ls="--", label="Ramanujan bound 2 sqrt(3)")
    ax.set_xticks(range(len(names)), [f"{k}\n|G| = {E[k]['order']:,}" for k in names])
    ax.set_ylabel("second |eigenvalue|")
    ax.set_title("E6  Sporadic and simple groups as networks")
    ax.legend(fontsize=7)
    _save(fig, out, "m06_group_networks.png")


def m07(R, out):
    E = R["E7"]
    k = np.arange(len(E["index_dist"]))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(k - 0.18, E["index_dist"], width=0.36, color=BLUE, label=f"primes 5..{E['pmax']}")
    ax.bar(k + 0.18, E["poisson"], width=0.36, color=ORANGE, label="Poisson(1/2)")
    ax.set_xlabel("irregularity index (how many B_k the prime divides)")
    ax.set_ylabel("share of primes")
    ax.set_title(f"E7  Primes inside exotic-sphere counts: entropy {E['entropy_bits']:.3f} vs {E['poisson_entropy_bits']:.3f} bits")
    ax.legend(fontsize=8)
    _save(fig, out, "m07_irregular.png")


def m08(R, out):
    E = R["E8"]
    fig, ax = plt.subplots(figsize=(7, 4))
    d = E["g4_first_digits"]
    ax.plot(range(len(d)), d, color=BLUE, marker=".")
    ax.set_xlabel("step")
    ax.set_ylabel("digits of the Goodstein term (start 4)")
    ax.set_title(f"E8  Goodstein(4) ends after ~10^{E['g4_length_log10']:.3g} steps")
    _save(fig, out, "m08_goodstein.png")


def m09(R, out):
    E = R["E9"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    ax.loglog(E["Ns"], E["D"], marker="o", color=BLUE, label=f"tau(p) angles, slope {E['slope']:.3f}")
    ax.loglog(E["Ns"], E["D_random"], marker="s", ls="--", color=GREY, label=f"independent samples, slope {E['slope_random']:.3f}")
    ax.axhline(0.05, color=RED, ls=":", lw=1)
    ax.set_xlabel("number of primes N")
    ax.set_ylabel("discrepancy D_N to Sato-Tate")
    ax.set_title("E9  Sato-Tate law for Ramanujan's tau: onset")
    ax.legend(fontsize=7)
    ax = axs[1]
    h = np.array(E["theta_hist"])
    c = np.linspace(0, math.pi, len(h) + 1)
    ax.bar((c[1:] + c[:-1]) / 2, h, width=c[1] - c[0], color=BLUE, alpha=0.6, label="theta_p, p <= %d" % E["N"])
    t = np.linspace(0, math.pi, 200)
    ax.plot(t, 2 / math.pi * np.sin(t) ** 2, color=ORANGE, lw=2, label="(2/pi) sin^2")
    ax.set_xlabel("angle theta_p")
    ax.legend(fontsize=7)
    _save(fig, out, "m09_sato_tate.png")


def m10(R, out):
    E = R["E10"]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    cols = [BLUE, ORANGE, GREEN, RED, "#7a5195"]
    for (k, d), c in zip(E.items(), cols):
        y = np.array(d["values"]) / d["bound"]
        ax.plot(range(1, len(y) + 1), y, color=c, lw=1.6, marker=".", label=f"{k}: breaks {d['breaks']}/{d['degrees']}")
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xlabel("harmonic degree l")
    ax.set_ylabel("largest |eigenvalue| / Ramanujan bound")
    ax.set_title("E10  Which rotation sets mix the sphere optimally?")
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, out, "m10_rotation_sets.png")


def m11(R, out):
    rows = R["E11"]
    n = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(n, [r["prime_edge"] for r in rows], marker="o", color=BLUE, label="Legendre matrix on primes = 1 mod 4")
    ax.plot(n, [r["squarefree_edge"] for r in rows], marker="s", color=ORANGE, label="Jacobi matrix on square-free m = 1 mod 4")
    ax.axhline(2, color=GREY, ls=":", label="random sign matrix")
    ax.set_xscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("spectral edge / sqrt(n x density)")
    ax.set_title("E11  The edge deficit is a property of quadratic symbols, not of primes")
    ax.legend(fontsize=7)
    _save(fig, out, "m11_jacobi_control.png")


def m12(R, out):
    E, B = R["E12"], R["E10"]["Banach-Tarski arccos(1/3)"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(range(1, len(B["values"]) + 1), np.array(B["values"]) / B["bound"], color=BLUE, marker=".",
            label="Banach-Tarski pair alone (4-regular, bound sqrt(3)/2)")
    ax.plot(range(1, len(E["values"]) + 1), np.array(E["values"]) / E["bound"], color=GREEN, marker="o", ms=3,
            label="all 40 norm-3 rotations over Z[sqrt2] (10-regular Hecke, bound 0.6)")
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xlabel("harmonic degree l")
    ax.set_ylabel("largest |eigenvalue| / Ramanujan bound")
    ax.set_title("E12  The Hecke operator that contains the Banach-Tarski pair")
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, out, "m12_hecke.png")


def build(R, out):
    os.makedirs(out, exist_ok=True)
    for f in (m01, m02, m03, m04, m05, m06, m07, m08, m09, m10, m11, m12):
        f(R, out)


if __name__ == "__main__":
    import sys
    R = json.load(open(sys.argv[1]))
    build(R, sys.argv[2])
