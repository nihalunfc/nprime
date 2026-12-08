"""Vector figures for the shapes paper (light journal style).
Run from the repository root: python docs/paper/meaning/make_figs.py
Reads docs/results/shapes/*.json; recomputes the two diffraction panels (about 30 s)."""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from nprime.shapes_tiling import hat_tiles, penrose, unit_density, sk, PHI

OUT = os.path.join(os.path.dirname(__file__), "figs")
os.makedirs(OUT, exist_ok=True)
R = "docs/results/shapes/"
T = json.load(open(R + "shapes_tiling.json"))
E = json.load(open(R + "shapes_e8.json"))
P = json.load(open(R + "shapes_poly.json"))
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.bbox": "tight"})
C = {"lattice": "k", "hat": "#1f77b4", "Penrose": "#d95f02", "random gas": "#999999"}

# ---- Fig 1: hat patch + diffraction of hat and Penrose
polys, refl, cents = hat_tiles(4)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
m = np.hypot(*cents.T) < 14
ax[0].add_collection(PolyCollection([polys[i] for i in np.where(m)[0]],
                     facecolors=["#d62728" if refl[i] else "#c6dbef" for i in np.where(m)[0]], edgecolors="k", lw=0.2))
ax[0].set_xlim(-12, 12); ax[0].set_ylim(-12, 12); ax[0].set_aspect("equal"); ax[0].axis("off")
ax[0].set_title("(a) hat patch (red: reflected)", fontsize=9)
k = np.linspace(-14, 14, 241)
hp, hR = unit_density(cents, 40)
pv, _, _ = penrose(R=34)
pp, pR = unit_density(pv, 32)
for a, (Q, RR, name) in zip(ax[1:], ((hp, hR, "hat"), (pp, pR, "Penrose"))):
    S = sk(Q, RR, k, k)
    a.imshow(np.log10(S + 1e-2), extent=[-14, 14, -14, 14], origin="lower", cmap="Greys", vmin=0.7, vmax=np.log10(S.max()) - 0.3)
    a.set_title(f"({'b' if name=='hat' else 'c'}) {name}: $\\log_{{10}}|S(\\mathbf{{k}})|^2/N$", fontsize=9)
    a.set_xlabel("$k_x$")
fig.savefig(os.path.join(OUT, "fig1_tilings.pdf")); plt.close(fig)

# ---- Fig 2: Bragg scaling, number variance, electrons
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for n, v in T["T3_bragg_scaling"]["sets"].items():
    ax[0].loglog(v["N"], v["I"], "o-", ms=3, color=C[n], label=f"{n} ({v['slope']:.2f})")
ax[0].set_xlabel("$N_{\\rm eff}$"); ax[0].set_ylabel("brightest spot $|S|^2/N$"); ax[0].legend(fontsize=7)
ax[0].set_title("(a) Bragg scaling", fontsize=9)
HU = json.load(open(R + "shapes_hu.json"))["sets"]
for key, n in (("hat L7 centroid", "hat"), ("Penrose", "Penrose"), ("lattice", "lattice"), ("random gas", "random gas")):
    v = HU[key]
    ax[1].loglog(v["R"], v["var"], "o-", ms=3, color=C[n], label=f"{n} ($\\beta$={v['beta']:.2f})")
ax[1].set_xlabel("window radius $R$"); ax[1].set_ylabel("$\\sigma^2_N(R)$"); ax[1].legend(fontsize=7)
ax[1].set_title("(b) number variance", fontsize=9)
el = T["T6_T7_electrons"]
pz = el["penrose_zero_modes"]["runs"]
ax[2].plot([r["n"] for r in pz], [r["frac_all"] for r in pz], "s-", color=C["Penrose"], ms=4, label="Penrose, all sites")
ax[2].plot([r["n"] for r in pz], [r["frac_interior"] for r in pz], "o-", color=C["Penrose"], mfc="w", ms=4, label="Penrose, interior")
ax[2].axhline(81 - 50 * PHI, color="k", ls="--", lw=0.8, label="$81-50\\tau$")
ax[2].set_xlabel("sites"); ax[2].set_ylabel("zero-mode fraction"); ax[2].legend(fontsize=7)
ax[2].set_title("(c) Penrose zero modes", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_order.pdf")); plt.close(fig)

# ---- Fig 3: E8
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
ed = E["ed"]
for hz in sorted(set(r["hz"] for r in ed)):
    rr = [r for r in ed if r["hz"] == hz]
    ax[0].plot([r["L"] for r in rr], [r["m2_over_m1"] for r in rr], "o-", ms=3, label=f"$h_z$={hz}")
ax[0].axhline(PHI, color="k", ls="--", lw=0.8)
ax[0].set_ylim(1.3, 1.75); ax[0].set_xlabel("chain length $L$"); ax[0].set_ylabel("$m_2/m_1$"); ax[0].legend(fontsize=6, ncol=2)
ax[0].set_title("(a) exact diagonalisation", fontsize=9)
ex = E["experiment"]
n = np.arange(1, len(ex["amelin_ratios"]) + 1)
ax[1].errorbar(n, ex["amelin_ratios"], yerr=[0] + ex["ratio_sigma_assumed"][1:], fmt="ko", ms=4, label="CoNb$_2$O$_6$ (Amelin 2020)")
for alg, st in (("E8", "-"), ("E7", "--"), ("D8", ":")):
    ax[1].plot(n, ex["fit"][alg]["pred"], st, label=f"{alg} (RMS {ex['fit'][alg]['rms']:.3f})")
ax[1].set_xlabel("particle $n$"); ax[1].set_ylabel("$m_n/m_1$"); ax[1].legend(fontsize=7)
ax[1].set_title("(b) measured masses", fontsize=9)
sm = E["second_moment"]
names = list(sm)
ax[2].bar(names, [sm[x]["G"] for x in names], color=["#bbb", "#999", "#777", "#1f77b4"])
for i, x in enumerate(names):
    ax[2].text(i, sm[x]["G"] + 0.0003, f"{sm[x]['G']:.5f}", ha="center", fontsize=7)
ax[2].set_ylim(0.065, 0.086); ax[2].set_ylabel("normalised second moment $G$")
ax[2].set_title("(c) quantizer quality", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_e8.pdf")); plt.close(fig)

# ---- Fig 4: 24-cell, knots
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
rows = P["s3_N24"]["rows"]
gaps = [max(r["rel_gap"], 1e-16) for r in rows]
ax[0].bar(range(len(rows)), gaps, color=["#d62728" if r["beats"] else "#bbb" for r in rows])
ax[0].set_yscale("log"); ax[0].set_xticks(range(len(rows))); ax[0].set_xticklabels([r["potential"] for r in rows], rotation=90, fontsize=6)
ax[0].set_ylabel("$(E_{24\\text{-cell}}-E_{\\rm best})/E_{24\\text{-cell}}$")
ax[0].set_title("(a) 24 points on $S^3$: red = 24-cell beaten", fontsize=9)
kn = P["knots"]["results"]
for model, st in (("equilateral", "o"), ("gaussian", "s")):
    Ns = sorted(int(x) for x in kn[model])
    ax[1].semilogy(Ns, [kn[model][str(N)]["p_det1"] for N in Ns], st, ms=4, label=model)
    f = P["knots"]["fits"].get(model, {})
    if "N0_free" in f:
        x = np.linspace(min(Ns), max(Ns), 50)
        ax[1].plot(x, f["C_free"] * np.exp(-x / f["N0_free"]), "-", lw=0.8, color="k")
ax[1].set_xlabel("polygon length $N$"); ax[1].set_ylabel("P(det = 1)"); ax[1].legend(fontsize=7)
ax[1].set_title("(b) random closed polygons", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_poly_knots.pdf")); plt.close(fig)
print("figures in", OUT)
