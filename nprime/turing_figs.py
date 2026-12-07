"""Figures for the Turing robustness study (t01-t09).  Palette = project palette."""
from __future__ import annotations

import math
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8f98", "#1f2328"
GCOL = {"ring32": ORANGE, "ring256": BLUE, "er256": GREEN}
GLAB = {"ring32": "ring, 32 sites (~3.5 wavelengths)", "ring256": "ring, 256 sites (~28 wavelengths)",
        "er256": "random network (Erdos-Renyi giant component)"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "figure.dpi": 110, "savefig.dpi": 150, "legend.frameon": False})
    return plt


def _mark(fig):
    fig.text(0.995, 0.005, "N Prime · nihalsulaiman.com", ha="right", va="bottom", fontsize=6, color=GREY, alpha=0.5)


def _save(fig, out, name):
    _mark(fig)
    p = os.path.join(out, name)
    fig.savefig(p, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return p


def make_all(res, ana, out, quick=False):
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    paths = []

    # t01 atlas: probability of a pattern vs diffusion ratio
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (key, title) in enumerate((("atlas2", "two species"), ("atlas3", "three species, one immobile"))):
        rows = res[key]
        d = [r["d"] for r in rows]
        ax[k].plot(d, [r["p_turing_given_stable"] for r in rows], "o-", color=BLUE, label="deterministic Turing instability")
        for c, ls in (("2", ":"), ("10", "--")):
            ax[k].plot(d, [r["p_noise_by_contrast"][c] / max(r["stable"] / r["S"], 1e-12) for r in rows], "s" + ls,
                       color=ORANGE, label=f"noise-driven peak only, contrast >= {c}")
        ax[k].set_xscale("log")
        ax[k].set_yscale("symlog", linthresh=1e-4)
        ax[k].set_ylim(0, 0.1)
        ax[k].set_xlabel("diffusion ratio d = D_inhibitor / D_activator")
        ax[k].set_ylabel("share of stable random kinetics")
        ax[k].set_title(title)
    ax[0].legend(fontsize=8)
    paths.append(_save(fig, out, "t01_atlas.png"))

    # t02 robustness to 10% jitter
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for key, mk, lab in (("atlas2", "o", "2 species"), ("atlas3", "^", "3 species")):
        rows = res[key]
        d = [r["d"] for r in rows if r.get("rob_turing") is not None]
        ax.plot(d, [r["rob_turing"] for r in rows if r.get("rob_turing") is not None], mk + "-", color=BLUE,
                label=f"Turing kinetics stay Turing ({lab})")
        dn = [r["d"] for r in rows if r.get("rob_noise") is not None]
        ax.plot(dn, [r["rob_noise"] for r in rows if r.get("rob_noise") is not None], mk + "--", color=ORANGE,
                label=f"noise-peak kinetics keep a peak ({lab})")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("diffusion ratio d")
    ax.set_ylabel("mean share kept under 10% jitter")
    ax.legend(fontsize=7.5)
    paths.append(_save(fig, out, "t02_robustness.png"))

    # t03 margin law
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    cols = [ORANGE, GREEN, BLUE, RED, INK, GREY, "#9b59b6"]
    for i, r in enumerate([r for r in res["atlas2"] if r.get("law")]):
        L = r["law"]
        ax[0].scatter(L["pred"], L["meas"], s=6, alpha=0.5, color=cols[i % len(cols)], label=f"d = {r['d']:g}")
        ax[1].scatter(L["pred_margin_only"], L["meas"], s=6, alpha=0.5, color=cols[i % len(cols)])
    for a_, t in zip(ax, ("full law: diffusion margin x kinetic stability", "diffusion margin only")):
        a_.plot([0, 1], [0, 1], color=GREY, lw=1)
        a_.set_xlabel("predicted share kept (no simulation)")
        a_.set_ylabel("measured share kept (jitter)")
        a_.set_title(t, fontsize=10)
    ax[0].legend(fontsize=7, markerscale=2)
    paths.append(_save(fig, out, "t03_margin_law.png"))

    # t04 twin ratio vs Omega (ring256 or first)
    names = list(res["onset"].keys())
    gname = "ring256" if "ring256" in names else names[0]
    o = res["onset"][gname]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    cm = plt.get_cmap("viridis")
    for i, r in enumerate(o["twin4"]):
        ax.plot(r["omegas"], r["ratio"], "-", color=cm(i / max(1, len(o["twin4"]) - 1)), label=f"eps = {r['eps']:g}")
    ax.axhline(4, color=RED, lw=1, ls="--")
    ax.text(ax.get_xlim()[0] if False else min(o["twin4"][0]["omegas"]), 4.4, "twin test: 4x", color=RED, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("molecules per site at unit concentration, Omega (noise ~ 1/sqrt(Omega))")
    ax.set_ylabel("amplitude ratio  above / below threshold")
    ax.set_title(GLAB[gname], fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    paths.append(_save(fig, out, "t04_twin_ratio.png"))

    # t05 Omega* vs eps
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, a in ana["onset"].items():
        e = [x for x, y in a["twin4"] if y]
        y = [y for x, y in a["twin4"] if y]
        ax.plot(e, y, "o", color=GCOL.get(name, INK), label=f"{GLAB.get(name, name)}: nu = {a['fit4']['nu']:.2f}" if a["fit4"] else name)
        es = [x for x, y in a["spectral"] if y]
        ys = [y for x, y in a["spectral"] if y]
        ax.plot(es, ys, "-", color=GCOL.get(name, INK), alpha=0.6)
    e0 = np.array([0.02, 0.3])
    for nu, ls in ((1.5, ":"), (2.0, "--")):
        ax.plot(e0, 200 * (e0 / 0.1) ** (-nu), ls, color=GREY, lw=1, label=f"slope -{nu:g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("distance from threshold eps")
    ax.set_ylabel("onset copy number Omega* (4x twin test)")
    ax.set_title("dots: noisy simulation   lines: spectral prediction (no fit)", fontsize=9)
    ax.legend(fontsize=7)
    paths.append(_save(fig, out, "t05_onset_size.png"))

    # t06 Brazovskii crossover: local gamma_eff
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name, a in ana["onset"].items():
        L = a["local_slope_wvar"]
        ax.plot(L["eps"], L["gamma_eff"], "-", color=GCOL.get(name, INK), label=GLAB.get(name, name))
    ax.axhline(0.5, color=GREY, ls=":", lw=1)
    ax.axhline(1.0, color=GREY, ls="--", lw=1)
    ax.text(1.1e-3, 0.53, "many modes in the band: 1/2 (Brazovskii)", fontsize=7.5, color=GREY)
    ax.text(1.1e-3, 1.03, "one isolated mode: 1 (mean field)", fontsize=7.5, color=GREY)
    ax.set_xscale("log")
    ax.set_xlabel("distance below threshold eps")
    ax.set_ylabel("effective susceptibility exponent gamma_eff")
    ax.legend(fontsize=7.5)
    paths.append(_save(fig, out, "t06_gamma_crossover.png"))

    # t07 linear noise check
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, o in res["onset"].items():
        ax.plot([x["pred"] for x in o["linear"]], [x["sim"] for x in o["linear"]], "o", color=GCOL.get(name, INK),
                label=GLAB.get(name, name))
    lim = [min(x["pred"] for o in res["onset"].values() for x in o["linear"]) * 0.8,
           max(x["pred"] for o in res["onset"].values() for x in o["linear"]) * 1.2]
    ax.plot(lim, lim, color=GREY, lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("predicted Omega x variance below threshold (spectrum only)")
    ax.set_ylabel("simulated")
    ax.legend(fontsize=7)
    paths.append(_save(fig, out, "t07_linear_noise_check.png"))

    # t08 quenched heterogeneity tolerance
    if ana.get("quenched"):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for name, a in ana["quenched"].items():
            e = [x for x, y in a["twin4"] if y]
            y = [y for x, y in a["twin4"] if y]
            mu = a["fit_N"]["nu"] / 2 if a["fit_N"] else float("nan")
            ax.plot(e, y, "o", color=GCOL.get(name, INK), label=f"{GLAB.get(name, name)}: h* ~ eps^{mu:.2f}")
            if a.get("spectral_h"):
                ax.plot([r["eps"] for r in res["quenched"][name]["twin4"]], a["spectral_h"], "-", color=GCOL.get(name, INK), alpha=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("distance from threshold eps")
        ax.set_ylabel("largest frozen cell-to-cell spread h* (4x twin test)")
        ax.set_title("dots: simulation   lines: static-response prediction", fontsize=9)
        ax.legend(fontsize=7)
        paths.append(_save(fig, out, "t08_heterogeneity.png"))

    # t10 hysteresis
    if res.get("hysteresis"):
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for name, h in res["hysteresis"].items():
            e = [-r["eps"] for r in h["rows"]]
            keys = [k for k in h["rows"][0] if k.startswith("var_start_")]
            small, big = sorted(keys, key=lambda k: float(k.split("_")[-1]))
            ax.plot(e, [max(r[big], 1e-12) for r in h["rows"]], "o-", color=GCOL.get(name, INK),
                    label=f"{GLAB.get(name, name)}: large start")
            ax.plot(e, [max(r[small], 1e-12) for r in h["rows"]], "x--", color=GCOL.get(name, INK), alpha=0.7,
                    label=f"{GLAB.get(name, name)}: tiny start")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("distance BELOW the linear threshold, eps")
        ax.set_ylabel("final pattern variance (no noise)")
        ax.set_title("a pattern that survives below threshold = subcritical, hysteretic onset", fontsize=9)
        ax.legend(fontsize=7)
        paths.append(_save(fig, out, "t10_hysteresis.png"))

    # t09 kymographs
    from . import turing as T
    M = 128
    bc = T.b_threshold(T.laplacian_spectrum(*T.ring_graph(M)))
    steps = 6000 if quick else 40000
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True, sharey=True)
    for i, om in enumerate((1e2, 1e3, 1e5)):
        Ks = {sgn: T.kymograph(M, bc * (1 + sgn * 0.1), om, 0.01, steps, steps // 200, 7 + i) for sgn in (1, -1)}
        lo, hi = np.percentile(Ks[1], 1), np.percentile(Ks[1], 99)
        for j, sgn in enumerate((-1, 1)):
            ax[j, i].imshow(Ks[sgn].T, aspect="auto", cmap="cividis", origin="lower", vmin=lo, vmax=hi,
                            extent=[0, steps * 0.01, 0, M])
            ax[j, i].set_title(f"{'above' if sgn > 0 else 'below'} threshold (eps = 0.1), Omega = {om:.0e}", fontsize=8)
    fig.suptitle("same colour scale in each column: below threshold the noise-driven stripes are faint at large Omega", fontsize=9)
    for a_ in ax[1]:
        a_.set_xlabel("time")
    for a_ in ax[:, 0]:
        a_.set_ylabel("position on ring")
    paths.append(_save(fig, out, "t09_kymographs.png"))
    return paths
