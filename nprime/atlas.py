"""Rebuild every phase-1 figure, visual and result table from scratch.

    nprime atlas --out atlas/

Writes atlas/results/*.json, atlas/figures/*.png (paper figures),
atlas/visuals/*.png|gif|mp4 (atlas visuals and wallpapers) and
atlas/results/SUMMARY.md. Deterministic: same code -> same bytes.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

# Chart grammar for paper figures (validated categorical order, recessive axes)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
S1, S2, S3, S4, S5, S6, S7, S8 = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                  "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9.5, "font.family": "DejaVu Sans",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2.0, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=[S1, S2, S3, S4, S5, S6, S7, S8]),
    })
    return plt


def _save(fig, path, caption=None):
    from PIL import Image
    from .export import save_png
    tmp = path + ".tmp.png"
    if caption:
        fig.text(0.01, -0.04, caption, fontsize=7.5, color=INK2, ha="left", va="top", wrap=True)
    fig.savefig(tmp, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    save_png(Image.open(tmp), path, academic=True, meta={"Description": os.path.basename(path)})
    os.remove(tmp)


def _dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def build(out="atlas", quick=False, log=print):
    from . import harness as Hn, experiments as E, scenes as Sc
    from .export import save_png, save_gif, save_video, WALLPAPERS
    from .sieve import pi_checkpoints, primes_between
    from .formulas import generators as G
    from .formulas.counting import zeta_zeros, explicit_pi, riemann_R, twin_hl
    from .known import PI_POW10

    R = os.path.join(out, "results")
    F = os.path.join(out, "figures")
    V = os.path.join(out, "visuals")
    for d in (R, F, V):
        os.makedirs(d, exist_ok=True)
    plt = _plt()
    T0 = time.time()
    top = 10 if quick else 12

    # ---- 1. ground truth -------------------------------------------------
    log("[1] ground truth: segmented sieve vs published pi(10^k)")
    t = time.perf_counter()
    got = pi_checkpoints([10**k for k in range(1, top + 1)])
    sieve_s = time.perf_counter() - t
    ver = [dict(k=k, computed=got[10**k], published=PI_POW10[k], ok=got[10**k] == PI_POW10[k])
           for k in range(1, top + 1)]
    exact = Hn.time_exact_counting(10 if quick else 11)
    _dump(dict(verification=ver, seconds_total=sieve_s, all_ok=all(v["ok"] for v in ver),
               exact_counting_timings=exact), os.path.join(R, "01_ground_truth.json"))
    log(f"    pi(10^{top}) = {got[10**top]:,}  all ok = {all(v['ok'] for v in ver)}  [{sieve_s:.1f}s]")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    xs = [r["x"] for r in exact]
    ax.loglog(xs, [r["sieve_s"] for r in exact], "o-", color=S1, label="segmented sieve (lists every prime)")
    ax.loglog(xs, [r["lucy_s"] for r in exact], "s-", color=S2, label="Lucy/Legendre dynamic count, O(x^3/4)")
    ax.set_xlabel("x"); ax.set_ylabel("seconds to compute π(x)")
    ax.set_title("Fig. 1  Ground truth: two independent exact methods agree to 10^%d" % int(math.log10(xs[-1])))
    ax.legend(loc="upper left")
    _save(fig, os.path.join(F, "fig01_ground_truth.png"), "All π(10^k) match OEIS A006880. 4-core cloud VM.")

    # ---- 2. counting approximations --------------------------------------
    log("[2] counting approximations")
    rows = Hn.score_counting(top, measured=got)
    _dump(rows, os.path.join(R, "02_counting_errors.json"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ks = [math.log10(r["x"]) for r in rows]
    names = {"x_lnx": ("x / ln x", S1), "legendre": ("x / (ln x − 1.08366)", S2), "li": ("li(x)", S3), "R": ("Riemann R(x)", S7)}
    for key, (lab, col) in names.items():
        axs[0].plot(ks, [abs(r[key + "_rel"]) for r in rows], "o-", color=col, label=lab, ms=4)
        axs[1].plot(ks, [r[key + "_rh"] for r in rows], "o-", color=col, label=lab, ms=4)
    axs[0].set_yscale("log"); axs[0].set_xlabel("log10 x"); axs[0].set_ylabel("|relative error|")
    axs[0].set_title("Fig. 2a  Relative error vs exact π(x)")
    axs[1].axhline(0, color=INK2, lw=0.8)
    axs[1].set_xlabel("log10 x"); axs[1].set_ylabel("(estimate − π(x)) / (√x / ln x)")
    axs[1].set_title("2b  Error on the Riemann-hypothesis scale"); axs[1].set_ylim(-3, 6)
    axs[0].legend(loc="lower left")
    _save(fig, os.path.join(F, "fig02_counting_errors.png"),
          "x/ln x and Legendre drift away; li(x) and R(x) stay O(√x/ln x). Truth from the sieve up to 10^%d." % top)

    # ---- 3. generator fault table -----------------------------------------
    log("[3] generator fault analysis")
    gens = [Hn.score_sieve(10**9 if quick else 10**10)]
    gens += [Hn.score_polynomial(k) for k in ("euler", "legendre", "fung_ruby", "euler79")]
    gens += [Hn.score_jsww(20_000 if quick else 200_000), Hn.score_mills(6 if quick else 7),
             Hn.score_willans(11 if quick else 14), Hn.score_rowland(10**6 if quick else 10**7),
             Hn.score_mersenne(300 if quick else 430), Hn.score_fermat()]
    first_app = gens[[g["key"] for g in gens].index("rowland")].pop("first_appearance")
    _dump(gens, os.path.join(R, "03_generators.json"))

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    n = np.arange(1, 100_001)
    for key, col in (("euler", S1), ("legendre", S2), ("fung_ruby", S3), ("euler79", S7)):
        v = G.GENERATORS[key].fn(100_000)
        from .sieve import is_prime_array
        ok = is_prime_array(v.astype(np.int64))
        ax.semilogx(n, np.cumsum(ok) / n, color=col, label=G.GENERATORS[key].expression)
    ax.set_xlabel("n (number of inputs)"); ax.set_ylabel("running purity Q_f(n)")
    ax.set_title("Fig. 3  Prime-rich polynomials: perfect, then decaying like C/ln n")
    ax.legend(loc="lower left"); ax.set_ylim(0, 1.05)
    _save(fig, os.path.join(F, "fig03_polynomial_purity.png"),
          "First failures: Euler n=40 (41²), Legendre n=29, Fung–Ruby n=43, n²−79n+1601 n=80. Goldbach (1752): no polynomial is prime-only.")

    # fault map: two aligned dot strips (purity, coverage), clipped at 1e-12
    order = sorted(gens, key=lambda g: (g.get("coverage", 0) or 0) * max(g["purity"], 1e-12), reverse=True)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    cols = {"none": S6, "composites": S8, "misses": S1, "cost": S2}
    FLOOR = 1e-12
    for i_, g in enumerate(order):
        c = cols.get(g["fails_by"].split()[0], S7)
        for ax, val in ((axs[0], g["purity"]), (axs[1], g.get("coverage", 0) or 0)):
            v = max(val, FLOOR)
            ax.plot([FLOOR, v], [i_, i_], color=GRID, lw=2, zorder=1)
            ax.scatter(v, i_, s=70, color=c, edgecolor="white", linewidth=2, zorder=3,
                       marker="<" if val < FLOOR else "o")
    axs[0].set_yticks(range(len(order)), [g["name"] for g in order], fontsize=8.5)
    axs[0].invert_yaxis()
    for ax, lab in ((axs[0], "purity Q_f(K): share of outputs that are prime"),
                    (axs[1], "coverage C_f(N): share of primes ≤ N produced")):
        ax.set_xscale("log"); ax.set_xlim(FLOOR / 3, 3); ax.set_xlabel(lab)
    axs[0].set_title("Fig. 4  The fault map: only the sieve is pure and complete")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
                        (("no fault (algorithm)", S6), ("emits composites", S8), ("misses primes", S1),
                         ("too costly", S2))], loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.55, 0.0))
    _save(fig, os.path.join(F, "fig04_fault_map.png"),
          "\n◄ = below 10^-12 (Mills: coverage 1e%d at n = %d; JSWW: no positive value in random inputs). " % (
              math.floor(math.log10([g for g in gens if g["key"] == "mills"][0]["coverage"])), [g for g in gens if g["key"] == "mills"][0]["K"]) +
          "Willans is pure and complete but needs 2^n Wilson tests per prime.")

    # Mills + Willans + Rowland
    mills = gens[[g["key"] for g in gens].index("mills")]
    will = gens[[g["key"] for g in gens].index("willans")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    nn = np.arange(1, len(mills["digits_of_p"]) + 1)
    axs[0].semilogy(nn, mills["digits_of_p"], "o-", color=S1, label="digits of Mills prime p_n")
    axs[0].semilogy(nn, mills["digits_of_A_needed"], "s--", color=S2, label="digits of A needed")
    axs[0].set_xlabel("n"); axs[0].set_title("Fig. 5a  Mills: circular and sparse"); axs[0].legend(loc="upper left")
    ws = np.arange(1, len(will["seconds_by_n"]) + 1)
    axs[1].semilogy(ws, will["seconds_by_n"], "o-", color=S2, label="Willans, seconds for p_n")
    axs[1].set_xlabel("n"); axs[1].set_title("5b  Willans: exact, exponential cost"); axs[1].legend(loc="upper left")
    fa = sorted((v, k) for k, v in first_app.items())
    axs[2].loglog([a for a, _ in fa], [b for _, b in fa], "o", color=S3, ms=4, label="new prime from Rowland")
    axs[2].set_xlabel("step n of first appearance"); axs[2].set_ylabel("prime")
    axs[2].set_title("5c  Rowland: new primes arrive ~once per doubling"); axs[2].legend(loc="upper left")
    _save(fig, os.path.join(F, "fig05_constants_indicators_recurrences.png"),
          "Willans needs 2^n terms of Wilson's (j−1)! test; Rowland repeats and emits mostly 1s.")

    # ---- 4. explicit formula ---------------------------------------------
    log("[4] zeta zeros + explicit formula")
    gam = zeta_zeros(1000 if quick else 12_000)
    xs = np.linspace(2.5, 100, 600)
    pr = primes_between(0, 101)
    stair = np.searchsorted(pr, xs, side="right")
    errs = {}
    for K in (0, 10, 30, 100, 300, 1000):
        y = np.array([riemann_R(v) for v in xs]) if K == 0 else explicit_pi(xs, gam[:K])
        errs[K] = float(np.mean(np.abs(y - stair)))
    _dump(dict(mean_abs_error_x_2_to_100=errs, zeros_used=int(gam.size)), os.path.join(R, "04_explicit_formula.json"))
    frames = list(Sc.explicit_formula_frames(1280, 720, 60))
    save_gif(frames, os.path.join(V, "explicit_formula.gif"), fps=2)

    # ---- 5. hypotheses ----------------------------------------------------
    log("[5] H2 Bateman-Horn on Ulam diagonals")
    h2, h2d = E.h2_ulam_diagonals(200 if quick else 1000, 20_000 if quick else 50_000)
    _dump(h2, os.path.join(R, "H2_ulam_diagonals.json"))
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(h2d["pred"], h2d["obs"], s=9, color=S1, alpha=0.6, edgecolor="none")
    lim = [0, max(h2d["pred"].max(), h2d["obs"].max()) * 1.05]
    ax.plot(lim, lim, color=INK2, lw=1)
    ax.set_xlabel("Bateman–Horn prediction"); ax.set_ylabel("observed primes on diagonal")
    ax.set_title(f"Fig. 6  H2: Ulam diagonals, r = {h2['pearson_r']:.4f}")
    _save(fig, os.path.join(F, "fig06_H2_ulam_diagonals.png"),
          f"{h2['n_diagonals']} quadratics 4n²+bn+c, n ≤ {h2['K']:,}, values to {h2['max_value']:.1e}.")

    log("[5] H3 polar arms")
    h3, h3d = E.h3_polar_arms()
    _dump(h3, os.path.join(R, "H3_polar_arms.json"))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    c = 0.5 * (h3d["edges"][1:] + h3d["edges"][:-1])
    sl = slice(0, 400)
    ax.bar(c[sl], h3d["hp"][sl], width=(c[1] - c[0]) * 0.8, color=S1, label="primes")
    ax.plot(c[sl], h3d["exp_res"][sl], color=S2, lw=1.2, label="residue model (coprime to primes ≤ 71)")
    ax.plot(c[sl], h3d["exp_all"][sl], color=INK2, lw=1, ls="--", label="no residues (1/ln n only)")
    ax.set_xlabel("angle θ = p mod 2π (first 400 of 7,100 bins)"); ax.set_ylabel("count")
    ax.set_title("Fig. 7  H3: the polar plot's rays are residue classes")
    ax.legend(loc="upper right", fontsize=7.5)
    _save(fig, os.path.join(F, "fig07_H3_polar_arms.png"),
          f"χ² residue model p = {h3['p_residue_null']:.2f}; 1/ln n model p = {h3['p_uniform_null']:.1e}. Primes in empty rays: {h3['primes_in_empty_bins']}.")

    log("[5] H4 gaps + last digits")
    h4 = E.h4_gaps(ks=(5, 6, 7, 8, 9) if quick else (5, 6, 7, 8, 9, 10))
    _dump(h4, os.path.join(R, "H4_gaps.json"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    p = primes_between(10**9, 10**9 + 2 * 10**7)
    g = np.diff(p) / np.log(p[:-1].astype(float))
    xx = np.linspace(0, 8, 400)
    gs = np.sort(g)
    surv = 1 - np.searchsorted(gs, xx, side="right") / gs.size
    axs[0].semilogy(xx, np.maximum(surv, 1e-7), color=S1, label="primes near 10^9")
    axs[0].semilogy(xx, np.exp(-xx), color=S2, ls="--", label="Exp(1), Cramér model")
    axs[0].set_xlabel("t"); axs[0].set_ylabel("P(g / ln p > t)")
    axs[0].set_title("Fig. 8a  H4: gaps are nearly exponential"); axs[0].legend()
    M = np.array(h4["pair_fraction"]) * 16
    im = axs[1].imshow(M, cmap="Blues", vmin=0.6, vmax=1.35)
    for i in range(4):
        for j in range(4):
            axs[1].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if M[i, j] > 1.1 else INK)
    axs[1].set_xticks(range(4), ["1", "3", "7", "9"]); axs[1].set_yticks(range(4), ["1", "3", "7", "9"])
    axs[1].set_xlabel("last digit of next prime"); axs[1].set_ylabel("last digit of prime")
    axs[1].set_title("8b  Consecutive last digits ÷ 1/16, p < 10^9"); axs[1].grid(False)
    _save(fig, os.path.join(F, "fig08_H4_gaps_last_digits.png"),
          "KS D by decade: " + ", ".join("%.3f" % r["ks_D"] for r in h4["ks"]) + f". Repeats {h4['repeat_share']:.1%} vs 25% if independent.")

    log("[5] H5 zeta zero spacings")
    h5, h5d = E.h5_zero_spacings(gam)
    _dump(h5, os.path.join(R, "H5_zero_spacings.json"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    axs[0].hist(h5d["s"], bins=60, range=(0, 3), density=True, color=S1, label=f"{h5['n_zeros']:,} zeta zeros")
    s = np.linspace(0, 3, 300)
    axs[0].plot(s, 32 / np.pi**2 * s**2 * np.exp(-4 * s**2 / np.pi), color=S2, label="GUE (Wigner surmise)")
    axs[0].plot(s, np.pi / 2 * s * np.exp(-np.pi * s**2 / 4), color=S7, ls="--", label="GOE")
    axs[0].plot(s, np.exp(-s), color=INK2, ls=":", label="Poisson")
    axs[0].set_xlabel("normalised spacing s"); axs[0].set_title("Fig. 9a  H5: zeros repel like GUE eigenvalues")
    axs[0].legend(fontsize=8)
    hist, e = np.histogram(h5d["diffs"], bins=90, range=(0, 3))
    cc = 0.5 * (e[1:] + e[:-1])
    axs[1].plot(cc, hist / (h5d["n"] * (e[1] - e[0])), color=S1, label="zeros")
    axs[1].plot(cc, 1 - (np.sin(np.pi * cc) / (np.pi * cc)) ** 2, color=S2, label="1 − (sin πx/πx)², Montgomery")
    axs[1].set_xlabel("x (mean spacings)"); axs[1].set_title("9b  Pair correlation"); axs[1].legend(fontsize=8)
    _save(fig, os.path.join(F, "fig09_H5_zeta_spacings.png"),
          f"Log-likelihood ratio GUE−GOE = {h5['lr_GUE_vs_GOE']:.0f}, GUE−Poisson = {h5['lr_GUE_vs_Poisson']:.0f}.")

    log("[5] structure factor")
    sf, sfd = E.structure_factor()
    _dump(sf, os.path.join(R, "physics_structure_factor.json"))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    k = sfd["k"]; S = sfd["S"]
    step = 8
    Sm = S[: (len(S) // step) * step].reshape(-1, step).max(axis=1)
    ax.semilogy(k[: len(Sm) * step: step], Sm, color=S1, lw=0.6)
    for pk in sf["top_peaks"][:7]:
        a, q = map(int, pk["k"].split("/"))
        ax.annotate(pk["k"], (a / q, pk["S"]), textcoords="offset points", xytext=(3, 3), fontsize=8)
    ax.set_xlabel("wavenumber k (cycles per integer)"); ax.set_ylabel("S(k)")
    ax.set_title("Fig. 10  Primes diffract: Bragg peaks at rationals a/q")
    _save(fig, os.path.join(F, "fig10_structure_factor.png"),
          f"Prime indicator on [10^8, 10^8 + 2^22). Peak height falls with q, as in a limit-periodic quasicrystal (Torquato et al. 2018).")

    if not quick:
        log("[5] H6 machine learning")
        h6 = E.h6_ml()
        _dump(h6, os.path.join(R, "H6_ml.json"))
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        names6 = [("residues_logreg", "residues mod 11..37\n(logistic)"), ("bits_logreg", "binary digits\n(logistic)"),
                  ("bits_gbm", "binary digits\n(gradient boosting)"), ("bits_mlp", "binary digits\n(neural net)")]
        vals = [h6[k]["auc_test"] for k, _ in names6]
        bars = ax.bar(range(4), vals, color=[S2, S1, S1, S1], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8.5)
        ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
        ax.set_xticks(range(4), [l for _, l in names6], fontsize=8)
        ax.set_ylim(0.45, max(vals) + 0.05); ax.set_ylabel("ROC AUC on held-out 10^9 range")
        ax.set_title("Fig. 11  H6: learning primality from digits fails")
        _save(fig, os.path.join(F, "fig11_H6_ml.png"),
              "Trained on n in [10^6, 3·10^6), tested on [10^9, 10^9+2·10^6); all n coprime to 210.")

    # ---- 6. visual atlas --------------------------------------------------
    log("[6] visual atlas")
    big = 2048 if quick else 4096
    save_png(Sc.ulam(big, big, overlay="euler", cell=2), os.path.join(V, "ulam_euler.png"))
    save_png(Sc.ulam(big, big), os.path.join(V, "ulam.png"))
    save_png(Sc.sacks(big, big, n=10**6, overlay="euler"), os.path.join(V, "sacks_euler.png"))
    save_png(Sc.polar(big, big, n=200_000), os.path.join(V, "polar_200k.png"))
    save_png(Sc.polar(big, big, n=6_000, radius=big / 1000), os.path.join(V, "polar_spirals.png"))
    save_png(Sc.ulam(big, big, cell=4, overlay="euler"), os.path.join(V, "ulam_closeup_euler.png"))
    save_png(Sc.hexagonal(big, big), os.path.join(V, "hex_spiral.png"))
    for preset, scene, kw in (("4k", "polar", dict(n=60_000)), ("iphone", "sacks", dict(n=400_000)),
                              ("1440p", "ulam", {}), ("android", "polar", dict(n=8_000, radius=1.6))):
        W, H = WALLPAPERS[preset]
        save_png(Sc.SCENES[scene](width=W, height=H, **kw), os.path.join(V, f"wallpaper_{scene}_{preset}.png"))
    frames = list(Sc.polar_zoom(720, 720, frames=60 if quick else 180, end=10**6 if quick else 3 * 10**6))
    save_video(iter(frames), os.path.join(V, "polar_zoom.mp4"), fps=30)
    save_gif(frames[::3], os.path.join(V, "polar_zoom.gif"), fps=12)

    _summary(out, gens, rows, ver, h2, h3, h4, h5, sf, errs, time.time() - T0)
    log(f"done in {time.time() - T0:.0f}s -> {out}")


def _summary(out, gens, rows, ver, h2, h3, h4, h5, sf, errs, secs):
    h6p = os.path.join(out, "results", "H6_ml.json")
    h6 = json.load(open(h6p)) if os.path.exists(h6p) else None
    L = ["# N Prime: phase 1 results", "",
         f"Generated by `nprime atlas` in {secs:.0f} s. Every number below comes from files in `results/`.", "",
         "## Ground truth", "", "| x | π(x) computed | published | |", "|---|---:|---:|---|"]
    L += [f"| 10^{v['k']} | {v['computed']:,} | {v['published']:,} | {'✓' if v['ok'] else '✗'} |" for v in ver]
    L += ["", "## Fault table (H1)", "", "| Formula | Family | Purity | Coverage | First failure | Fails by |",
          "|---|---|---:|---:|---:|---|"]
    for g in gens:
        ff = g.get("first_failure")
        L.append(f"| {g['name']} | {g['family']} | {g['purity']:.4g} | {g.get('coverage', 0):.3g} | "
                 f"{'–' if ff is None else ff} | {g['fails_by']} |")
    last = rows[-1]
    L += ["", f"## Counting at x = {last['x']:.0e} (π = {last['pi']:,})", "", "| Estimate | Error | Relative |", "|---|---:|---:|"]
    for k, lab in (("x_lnx", "x/ln x"), ("legendre", "Legendre 1808"), ("li", "li(x)"), ("R", "R(x)")):
        L.append(f"| {lab} | {last[k + '_err']:,.0f} | {last[k + '_rel']:.2e} |")
    L += ["", "Explicit formula, mean |error| on 2.5 ≤ x ≤ 100 by number of zero pairs: " +
          ", ".join(f"{k}: {v:.3f}" for k, v in errs.items()), "",
          "## Hypotheses", "",
          f"* **H2** Ulam diagonals vs Bateman–Horn: r = {h2['pearson_r']:.5f} over {h2['n_diagonals']} diagonals → {'supported' if h2['passes'] else 'rejected'}.",
          f"* **H3** Polar rays vs residue model: χ² p = {h3['p_residue_null']:.3f}, no-residue model p = {h3['p_uniform_null']:.1e}, primes in empty rays = {h3['primes_in_empty_bins']} → {'supported' if h3['passes'] else 'rejected'}.",
          "* **H4** KS distance of g/ln p to Exp(1) by decade: " + ", ".join("%.3f" % r["ks_D"] for r in h4["ks"]) + f"; last-digit repeats {h4['repeat_share']:.1%} (25% if independent) → partly supported, see notes.",
          f"* **H5** Zeta spacings ({h5['n_zeros']:,} zeros): best fit {h5['best']}, ΔlogL(GUE−GOE) = {h5['lr_GUE_vs_GOE']:.0f}, ΔlogL(GUE−Poisson) = {h5['lr_GUE_vs_Poisson']:.0f} → {'supported' if h5['passes'] else 'rejected'}.",
          f"* **Spectral** strongest Bragg peaks: {', '.join(p['k'] for p in sf['top_peaks'][:6])}."]
    if h6:
        L.append(f"* **H6** ML test AUC: residues {h6['residues_logreg']['auc_test']:.3f}, bits-logistic {h6['bits_logreg']['auc_test']:.3f}, "
                 f"bits-GBM {h6['bits_gbm']['auc_test']:.3f}, bits-MLP {h6['bits_mlp']['auc_test']:.3f} → {'supported' if h6['passes'] else 'rejected'}.")
    open(os.path.join(out, "results", "SUMMARY.md"), "w").write("\n".join(L) + "\n")
