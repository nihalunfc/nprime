"""Vector figures for the N6-in-real-systems paper.

Reads only docs/results/P7D_practical.json (written by `nprime practical`),
writes figs/*.pdf next to this script. Run from the repository root:

    python docs/paper/practical/make_figs.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R = json.loads((ROOT / "docs" / "results" / "P7D_practical.json").read_text())
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GREEN, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8f98", "#222222"
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def smallest_factor(n):
    p = 2
    while p * p <= n:
        if n % p == 0:
            return p
        p += 1
    return n


# Figure 1: N6 as a size oracle
P1 = R["P1"]
Ks = P1["K"]
T = np.array([P1["exact"][str(k)]["T"] for k in Ks])
fe = np.array([P1["exact"][str(k)]["first_error"] for k in Ks])
nf = np.array([P1["exact"][str(k)]["n_false"] for k in Ks])
nm = np.array([P1["exact"][str(k)]["n_missed"] for k in Ks])
zc = np.array([P1["zc"][str(k)]["correct_share"] for k in Ks])
safe = np.array([P1["zc"][str(k)]["wrong_pick_is_prime_share"] for k in Ks])

fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.25))
a = ax[0]
a.plot(T, fe, "o-", color=BLUE, ms=3.5, lw=1, label="first wrong call")
a.plot(T, 0.5 * T, "--", color=GREY, lw=0.8, label=r"$T/2$")
for s, lab in ((139, "139"), (839, "839"), (1151, "1151"), (3300, r"$12\cdot275$")):
    a.axhline(s, color=ORANGE, lw=0.5, alpha=0.6)
    a.text(T[-1], s + 40, lab, fontsize=6.5, color=ORANGE, ha="right")
a.set_xlabel(r"zero height $T$ (taper scale)")
a.set_ylabel(r"$n$")
a.set_title("(a) exact range of N6 ($Q=31$)")
a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9))
a = ax[1]
x = np.arange(len(Ks))
a.bar(x - 0.2, nf, 0.4, color=RED, label="false primes")
a.bar(x + 0.2, nm, 0.4, color=BLUE, label="missed primes")
a.set_yscale("symlog", linthresh=1)
a.set_xticks(x, [f"{k // 1000}k" if k >= 1000 else str(k) for k in Ks], fontsize=7)
a.set_xlabel("zeros $K$")
a.set_title(r"(b) errors for $n\leq3500$")
a.set_ylim(0, 3000)
a.legend(ncol=2, fontsize=6.5, loc="upper center")
a = ax[2]
a.plot(Ks, 100 * zc, "o-", color=GREEN, ms=3.5, lw=1, label="ZC length correct")
a.plot(Ks, 100 * safe, "s--", color=ORANGE, ms=3, lw=1, label="wrong pick still prime")
a.set_xscale("log")
a.set_xticks(Ks, [f"{k:,}" for k in Ks], fontsize=6.5)
a.minorticks_off()
a.set_ylim(0, 105)
a.set_xlabel("zeros $K$")
a.set_ylabel("% of $N_{RB}=3,\\dots,275$")
a.set_title("(c) LTE/NR Zadoff–Chu length")
a.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig1_oracle.pdf")
plt.close(fig)

# Figure 2: cost of a wrong call
rows = R["P2"]["rows"]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
a = ax[0]
N = np.logspace(math.log10(20), math.log10(2500), 200)
a.plot(N, 1 / np.sqrt(N), color=GREY, lw=0.8, label=r"$1/\sqrt{N}$ (prime, ideal)")
for r in rows:
    a.plot(r["prime"], r["zc_prime"], "o", color=BLUE, ms=4)
    a.plot(r["composite"], r["zc_composite"], "s", color=RED, ms=4)
    p = smallest_factor(r["composite"])
    a.plot(r["composite"], 1 / math.sqrt(p), "+", color=INK, ms=7, mew=0.8)
    if r["composite"] > 500:
        a.annotate(f'{r["composite"]}={r["factor"].replace("x", chr(215))}', (r["composite"], r["zc_composite"]),
                   xytext=(-48, -9) if r["composite"] == 611 else (3, 3), textcoords="offset points", fontsize=5.8, color=RED)
a.annotate("25, 35, 55, 65\n(smallest factor 5)", (45, 0.447), xytext=(0, -22), textcoords="offset points",
           fontsize=5.8, color=RED, ha="center")
a.plot([], [], "o", color=BLUE, ms=4, label="prime $N$ (measured)")
a.plot([], [], "s", color=RED, ms=4, label="composite $N$ (measured)")
a.plot([], [], "+", color=INK, ms=7, label=r"$1/\sqrt{p_{\min}(N)}$")
a.set_xscale("log")
a.set_yscale("log")
a.set_xlabel("sequence length $N$")
a.set_ylabel("worst periodic cross-correlation")
a.set_title("(a) Zadoff–Chu root sets")
a.legend(loc="lower left", fontsize=6.5)
a = ax[1]
small = [r for r in rows if "qrd_prime" in r]
labels = [f'{r["prime"]}/{r["composite"]}' for r in small]
x = np.arange(len(small))
w = 0.2
a.bar(x - 1.5 * w, [r["qrd_composite"] for r in small], w, color=BLUE, label="QRD diffusion (prime = 1)")
a.bar(x - 0.5 * w, [r["mura_composite"] for r in small], w, color=RED, label="MURA side-lobe/peak (prime = 0)")
a.bar(x + 0.5 * w, [1 / r["costas_composite"][1] for r in small], w, color=GREEN, label="1/Costas overlap (prime = 1)")
a.bar(x + 1.5 * w, [1 - r["rs_fail_composite"] for r in small], w, color=ORANGE, label="RS erasures decoded (prime = 1)")
a.set_xticks(x, labels, fontsize=7)
a.set_ylim(0, 1.05)
a.set_xlabel("prime / composite size")
a.set_title("(b) composite size, every system")
a.legend(fontsize=5.8, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig2_wrong_call.pdf")
plt.close(fig)

# Figure 3: using the halves directly
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
a = ax[0]
P3 = R["P3"]
pr = [r["p"] for r in P3["rows"]]
a.plot(pr, [r["prime_positions"] for r in P3["rows"]], "o-", color=RED, ms=3, lw=1, label="pulses at primes")
a.plot(pr, [r["uniform"] for r in P3["rows"]], "^-", color=GREY, ms=3, lw=1, label="uniform")
a.plot(pr, [r["random_mean"] for r in P3["rows"]], "s-", color=BLUE, ms=3, lw=1, label="random (mean)")
a.plot(pr, [r["golomb_erdos_turan"] for r in P3["rows"]], "D-", color=GREEN, ms=3, lw=1, label=r"Erd\H{o}s--Tur\'an ruler"
       if False else "Erdos-Turan ruler")
a.set_xlabel("pulses (= ruler prime $p$)")
a.set_ylabel("worst range side-lobe")
a.set_title("(a) radar pulse trains")
a.legend(fontsize=6)
a = ax[1]
P4 = R["P4"]["rows"]
names = ["primes 7, 11, 13", "coprime composites 8, 9, 11", "primes 29, 31, 37", "coprime 27, 32, 35",
         "non-coprime 30, 32, 36", "robust 4 x primes (7, 11, 13)", "robust 6 x primes (3, 5, 7)"]
short = ["7,11,13", "8,9,11", "29,31,37", "27,32,35", "30,32,36", "28,44,52", "18,30,42"]
cols = [RED, RED, RED, RED, GREEN, GREEN, GREEN]
vals = [100 * P4[n]["correct_tol1"] for n in names]
a.barh(np.arange(len(names)), vals, color=cols)
for i, v in enumerate(vals):
    a.text(v + 2 if v < 50 else v - 2, i, f"{v:.0f}%", va="center", ha="left" if v < 50 else "right", fontsize=6.5,
           color=INK if v < 50 else "white")
a.set_yticks(np.arange(len(names)), short, fontsize=6.5)
a.invert_yaxis()
a.set_xlim(0, 100)
a.set_xlabel(r"% ranges correct, $\pm1$ bin noise")
a.set_title("(b) multi-PRF ranging (CRT)")
a = ax[2]
bank = R["P5"]["bank"]
Kb = [b["K"] for b in bank]
for key, c, m in (("zeta zeros", ORANGE, "o"), ("GUE", BLUE, "s"), ("Poisson", GREY, "^")):
    a.plot(Kb, [b[key]["mean"] for b in bank], m + "-", color=c, ms=3, lw=1, label=key)
a.plot(Kb, [0 * b["uniform"]["mean"] for b in bank], "D-", color=GREEN, ms=3, lw=1, label="uniform")
a.set_xscale("log", base=2)
a.set_xlabel("users $K$")
a.set_ylabel("worst cross-talk (mean)")
a.set_title("(c) HFM chirp bank")
a.legend(fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "fig3_direct.pdf")
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
