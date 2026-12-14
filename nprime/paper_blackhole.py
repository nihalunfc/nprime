"""Figures and numbers.tex for the BH1 paper (instants in black-hole evaporation)."""
from __future__ import annotations

import json
import math
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def figs(R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fdir = os.path.join(out, "figs")
    os.makedirs(fdir, exist_ok=True)
    rows = R["counts"]
    ns = sorted(set(r["n"] for r in rows))

    # fig 1: Page curve + counts vs n
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    nmax = ns[-1]
    pr = np.array([r["page"] for r in rows if r["n"] == nmax])
    k = np.arange(nmax + 1)
    ax[0].plot(k, pr.mean(0) / math.log(2), "-o", color=BLUE, ms=4, label="unitary (Haar), fine-grained")
    ax[0].plot(k, k, "--", color=RED, label="Hawking (no purification)")
    ax[0].axvline(nmax / 2, color=GREY, ls=":", lw=1)
    ax[0].text(nmax / 2 + 0.15, 0.5, "Page time", color=GREY, fontsize=8)
    ax[0].set_xlabel("qubits emitted k")
    ax[0].set_ylabel("radiation entropy S(R_k) [bits]")
    ax[0].set_title(f"Page curve, n = {nmax}", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    _style(ax[0])
    for key, col, lab in (("NT_G", GREY, "whole hole + radiation"), ("NT_U", BLUE, "radiation, unitary"),
                          ("NT_BH", GREEN, "interior, unitary"), ("NT_L", ORANGE, "radiation, slot-by-slot observer"),
                          ("NT_H", RED, "radiation, Hawking")):
        m = [np.mean([r[key] for r in rows if r["n"] == n]) for n in ns]
        ax[1].plot(ns, m, marker="o", color=col, ms=4, label=lab, ls="--" if key == "NT_L" else "-")
    nn = np.array(ns)
    ax[1].plot(nn, nn + 1, ":", color="k", lw=1, label="n + 1 (every step told apart)")
    ax[1].set_xlabel("black-hole size n [qubits]")
    ax[1].set_ylabel("time count N_T")
    ax[1].set_title("Instants each observer can tell apart", fontsize=10)
    ax[1].legend(fontsize=7, frameon=False)
    _style(ax[1])
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, "bh_counts.pdf"))
    fig.savefig(os.path.join(fdir, "bh_counts.png"), dpi=160)
    plt.close(fig)

    # fig 2: infall timing + HP
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    tm = R["timing"]
    n = tm["n"]
    ch = np.array([r["chi"] for r in tm["runs"]])
    pg = np.array([r["page"] for r in tm["runs"]])
    k = np.arange(n + 1)
    ax[0].plot(k, ch.mean(0), "-o", color=BLUE, ms=4, label="when it fell in: χ(t_d; R_k)")
    ax[0].axhline(math.log(tm["K"]), color=BLUE, ls=":", lw=1)
    ax[0].text(0.2, math.log(tm["K"]) + 0.04, f"ln K = ln {tm['K']} (all infall times told apart)", fontsize=8, color=BLUE)
    ax[0].plot(k, np.zeros_like(k, dtype=float), "--", color=RED, label="Hawking control (always 0)")
    ax[0].axvline(n / 2, color=GREY, ls=":", lw=1)
    ax[0].axhline(1.0, color=GREEN, ls="-.", lw=0.8)
    ax[0].text(0.2, 1.03, "one nat", fontsize=8, color=GREEN)
    ax[0].set_xlabel("qubits emitted k")
    ax[0].set_ylabel("nats")
    ax[0].set_title(f"The radiation learns ‘when’ only after the Page time (n = {n})", fontsize=9)
    ax[0].legend(fontsize=8, frameon=False, loc="center left")
    _style(ax[0])
    hp = R["hp"]
    cols = [RED, ORANGE, GREEN, BLUE]
    for i, td in enumerate(sorted(set(r["td"] for r in hp["runs"]))):
        I = np.array([r["I"] for r in hp["runs"] if r["td"] == td]).mean(0)
        ax[1].plot(np.arange(len(I)), I, "-o", ms=3, color=cols[i % 4], label=f"diary thrown in at step {td}")
        ax[1].axvline(td, color=cols[i % 4], ls=":", lw=0.7)
    ax[1].axhline(2 * math.log(2), color="k", ls=":", lw=1)
    ax[1].set_xlabel("qubits emitted k")
    ax[1].set_ylabel("I(Ref ; R_k) [nats]")
    ax[1].set_title("Hayden–Preskill diary (check of the code)", fontsize=10)
    ax[1].legend(fontsize=7, frameon=False)
    _style(ax[1])
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, "bh_timing.pdf"))
    fig.savefig(os.path.join(fdir, "bh_timing.png"), dpi=160)
    plt.close(fig)

    # fig 3: SYK
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    syk = R["syk"]
    for i, n in enumerate(sorted(set(r["n"] for r in syk))):
        taus = sorted(set(r["tau"] for r in syk if r["n"] == n))
        m = [np.mean([r["chi_B"][-1] for r in syk if r["n"] == n and r["tau"] == t]) for t in taus]
        ax[0].semilogx(taus, m, "-o", ms=4, color=[BLUE, ORANGE][i % 2], label=f"SYK, n = {n} qubits")
    ax[0].axhline(math.log(4), color="k", ls=":", lw=1)
    ax[0].axhline(1.0, color=GREEN, ls="-.", lw=0.8)
    ax[0].text(min(taus), 1.03, "one nat", fontsize=8, color=GREEN)
    ax[0].set_xlabel("scramble time per step τ (J = 1)")
    ax[0].set_ylabel("infall instants in full radiation [nats]")
    ax[0].set_title("A physical scrambler: timing switches on", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    _style(ax[0])
    n = max(r["n"] for r in syk)
    ref = np.array(R["haar_page_ref"][str(n)])
    k = np.arange(n + 1)
    ax[1].plot(k, ref / math.log(2), "-", color="k", lw=2, label="Haar")
    cmap = matplotlib.colormaps["viridis"]
    taus = sorted(set(r["tau"] for r in syk if r["n"] == n))
    for j, t in enumerate(taus):
        p = np.mean([r["page"] for r in syk if r["n"] == n and r["tau"] == t], axis=0)
        ax[1].plot(k, p / math.log(2), "-", color=cmap(j / max(1, len(taus) - 1)), lw=1, label=f"τ = {t}")
    ax[1].set_xlabel("qubits emitted k")
    ax[1].set_ylabel("S(R_k) [bits]")
    ax[1].set_title(f"SYK Page curves, n = {n}", fontsize=10)
    ax[1].legend(fontsize=6, frameon=False, ncol=2)
    _style(ax[1])
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, "bh_syk.pdf"))
    fig.savefig(os.path.join(fdir, "bh_syk.png"), dpi=160)
    plt.close(fig)


def numbers(R, out):
    rows = R["counts"]
    ns = sorted(set(r["n"] for r in rows))
    nmax = ns[-1]
    L = []

    def d(name, val):
        L.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    def mean(key, n=nmax):
        return float(np.mean([r[key] for r in rows if r["n"] == n]))

    def sd(key, n=nmax):
        return float(np.std([r[key] for r in rows if r["n"] == n]))

    d("Nmax", nmax)
    d("NTU", f"{mean('NT_U'):.2f}")
    d("NTUsd", f"{sd('NT_U'):.2f}")
    d("NTH", f"{mean('NT_H'):.3f}")
    d("NTL", f"{mean('NT_L'):.2f}")
    d("NTG", f"{mean('NT_G'):.2f}")
    d("NTBH", f"{mean('NT_BH'):.2f}")
    d("RatioUH", f"{mean('NT_U') / mean('NT_H'):.2f}")
    d("FracU", f"{mean('NT_U') / (nmax + 1):.3f}")
    d("FracH", f"{mean('NT_H') / (nmax + 1):.3f}")
    d("FracG", f"{mean('NT_G') / (nmax + 1):.3f}")
    d("DchiUH", f"{mean('chi_U') - mean('chi_H'):.3f}")
    d("DchiOne", f"{mean('chi_U_half1') - mean('chi_H_half1'):.3f}")
    d("DchiTwo", f"{mean('chi_U_half2') - mean('chi_H_half2'):.3f}")
    V = R["verdicts"]
    for h in V:
        d("V" + "H" + "abcdefghij"[int(h[1:]) - 1], V[h]["verdict"])
    tm = R["timing"]
    ch = np.array([r["chi"] for r in tm["runs"]]).mean(0)
    n = tm["n"]
    d("TimN", n)
    d("TimFull", f"{ch[-1]:.3f}")
    d("TimHalf", f"{ch[n // 2]:.3f}")
    d("TimPre", f"{ch[n // 2 - 1]:.3f}")
    d("LnFour", f"{math.log(4):.3f}")
    # SYK tau* from verdict detail
    d("SykDetail", V["H8"]["detail"].replace("_", "\\_").replace("*", "$^*$"))
    sc = R["scale"]
    for key, nm in (("solar", "Sun"), ("primordial_1e12kg", "Prim")):
        s = sc[key]
        for f, v in (("S", s["S_BH_nats"]), ("Nq", s["N_quanta"]), ("Ctr", s["NT_counter"]),
                     ("Rec", s["NT_record_hawking"]), ("Area", s["area_per_counter_instant_lP2"])):
            e = int(math.floor(math.log10(v)))
            d(nm + f, f"{v / 10 ** e:.1f}\\times10^{{{e}}}")
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write("\n".join(L) + "\n")


def run(results, out):
    with open(results) as f:
        R = json.load(f)
    os.makedirs(out, exist_ok=True)
    figs(R, out)
    numbers(R, out)
    print(f"wrote figures and numbers.tex to {out}")
