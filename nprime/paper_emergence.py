"""Numbers, table and vector figures for the emergence paper (docs/paper/emergence)."""
from __future__ import annotations

import json
import os

import numpy as np

from . import emergence_he1 as H

INK, MUTED = "#1f2430", "#6b7080"
BLUE, ORANGE, AQUA, RED, YELLOW = "#2f7fd8", "#d9601f", "#00977a", "#d64a4c", "#c99a1f"
FAMILY = {"random": RED, "block75": ORANGE, "block50": ORANGE, "block25": ORANGE, "stratified": ORANGE,
          "regular": BLUE, "golden": AQUA, "sqrt2": AQUA, "vdc2": AQUA, "vdc3": AQUA,
          "sqrtn": YELLOW, "sqrtp": YELLOW, "pphi": YELLOW}
SHORT = {"random": "random", "block75": r"block $\alpha{=}.75$", "block50": r"block $\alpha{=}.5$",
         "block25": r"block $\alpha{=}.25$", "stratified": "stratified", "regular": "evenly spaced",
         "golden": r"$\{i\varphi\}$", "sqrt2": r"$\{i\sqrt{2}\}$", "vdc2": "vdC 2 (Sobol)", "vdc3": "vdC 3 (Halton)",
         "sqrtn": r"$\{\sqrt{n}\}$", "sqrtp": r"$\{\sqrt{p}\}$", "pphi": r"$\{p\varphi\}$"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    return plt


def he1_numbers(A):
    L = A["layouts"]
    nus = {k: v["fit"]["nu_bar"] for k, v in L.items() if v["fit"]}
    gains = {k: g for k, g in A["nstar_ratio_vs_random"].items() if g}
    errs_r = [abs(v["fit"]["nu_bar"] - 1 / v["delta_r"]) for v in L.values() if v["fit"] and v["delta_r"] > 0]
    errs_D = [abs(v["fit"]["nu_bar"] - 1 / v["delta_D"]) for v in L.values() if v["fit"]]
    return {
        "heNuMin": f"{min(nus.values()):.2f}" if nus else "--", "heNuMax": f"{max(nus.values()):.2f}" if nus else "--",
        "heCorrD": f"{A.get('corr_invdeltaD_nu', float('nan')):.2f}",
        "heCorrR": f"{A.get('corr_invdeltar_nu', float('nan')):.2f}",
        "heCorrDR": f"{A.get('corr_deltaD_deltar', float('nan')):.2f}",
        "heSpearman": f"{A.get('spearman_deltaD_nu', float('nan')):.2f}",
        "heErrR": f"{np.mean(errs_r):.2f}" if errs_r else "--", "heErrD": f"{np.mean(errs_D):.2f}" if errs_D else "--",
        "heEpsRef": f"{A['eps_ref']:.3g}",
        "heGainMax": f"{max(gains.values()):.0f}" if gains else "--",
    }


def he1_table(A):
    rows = []
    for sc, v in sorted(A["layouts"].items(), key=lambda kv: kv[1]["delta_D"]):
        nu = f"{v['fit']['nu_bar']:.2f} $\\pm$ {v['fit']['se']:.2f}" if v["fit"] else "--"
        g = A["nstar_ratio_vs_random"].get(sc)
        rows.append(f"{SHORT[sc]} & {v['delta_D']:.2f} & {1 / v['delta_D']:.2f} & {nu} & "
                    f"{v['delta_r']:.2f} & {'--' if not g else f'{g:.1f}'} \\\\")
    return ("\\begin{table}[t]\n\\centering\\small\n"
            "\\caption{Controlled test of H-E1 (Kuramoto, Gaussian frequencies, sample sd fixed at 1). "
            "$\\delta_D$: discrepancy exponent of the layout ($D^*_N\\sim N^{-\\delta_D}$); $1/\\delta_D$: prediction of Eq.~(\\ref{eq:gen}); "
            "$\\nub$: twin test ($2\\times$) with standard error; $\\delta_r$: measured decay exponent of the disordered twin "
            f"at $\\eps={A['eps_ref']:.3g}$, $N\\ge400$; last column: $\\Nst$(random)$/\\Nst$(layout) "
            f"at $\\eps={A['eps_ref']:.3g}$.}}\n\\label{{tab:he1}}\n"
            "\\begin{tabular}{lccccc}\n\\toprule\nlayout & $\\delta_D$ & $1/\\delta_D$ & $\\nub$ & $\\delta_r$ & gain \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def fig_he1(A, path):
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    L = A["layouts"]
    xs = np.linspace(0.9, 2.2, 10)
    a.plot(xs, xs, "--", color=MUTED, lw=1, label=r"$\bar\nu=1/\delta$")
    for sc, v in L.items():
        if not v["fit"]:
            continue
        a.errorbar(1 / v["delta_D"], v["fit"]["nu_bar"], yerr=v["fit"]["se"], fmt="o", color=FAMILY[sc], ms=5, capsize=2)
        a.annotate(SHORT[sc], (1 / v["delta_D"], v["fit"]["nu_bar"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
    a.set_xlabel(r"inverse discrepancy exponent $1/\delta_D$")
    a.set_ylabel(r"onset exponent $\bar\nu$ (twin test)")
    a.legend(frameon=False, loc="upper left")
    order = sorted(L, key=lambda s: L[s]["delta_D"])
    g = [A["nstar_ratio_vs_random"].get(s) or 0 for s in order]
    b.barh(range(len(order)), g, color=[FAMILY[s] for s in order])
    b.set_yticks(range(len(order)), [SHORT[s] for s in order], fontsize=8)
    b.axvline(1, color=MUTED, lw=0.8)
    b.set_xlabel(rf"$N^*$(random) / $N^*$(layout) at $\varepsilon={A['eps_ref']:.3g}$")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_data(real, path):
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    ff = real["fireflies"]
    big = [5, 10, 15, 20]
    rw = [ff["per_N"][str(n)]["rel_width"] for n in big]
    a.loglog(big, rw, "o-", color=ORANGE, label=f"data (slope {ff['fits_N5_to_20']['rel_width']['slope']:.2f})")
    a.loglog(big, [ff["min_of_N"][str(n)]["rel_width"] for n in big], "s--", color=BLUE,
             label=f"earliest firefly (slope {ff['min_of_N_slope']['rel_width']:.2f})")
    a.loglog(big, rw[0] * (np.array(big) / 5) ** -0.5, ":", color=AQUA, label="slope $-1/2$")
    a.set_xticks(big, [str(n) for n in big])
    a.set_yticks([0.2, 0.3, 0.5, 0.7, 1.0], ["0.2", "0.3", "0.5", "0.7", "1"])
    a.minorticks_off()
    a.set_xlabel("fireflies $N$")
    a.set_ylabel("spread of the beat (IQR/median)")
    a.set_title("(a) fireflies", fontsize=10)
    a.legend(frameon=False, fontsize=8, loc="lower left")
    for s in real["neurons"]["sessions"]:
        r = s["dt50ms"]
        b.semilogx(r["Ns"], r["ratio"], color=INK, alpha=0.6, lw=0.9)
        Ne = np.logspace(np.log10(r["Ns"][-1]), 4, 40)
        ro, rd = r["rho_ordered"], r["rho_disordered"]
        b.semilogx(Ne, np.sqrt((ro + (1 - ro) / Ne) / (rd + (1 - rd) / Ne)), ":", color=MUTED, lw=0.8)
    b.axhline(2, color=AQUA, ls="--", lw=1)
    b.axhline(4, color=RED, ls="--", lw=1)
    b.text(2.2, 4.08, r"$f=4$", color=RED, fontsize=8)
    b.text(2.2, 2.08, r"$f=2$", color=AQUA, fontsize=8)
    b.set_xlim(2, 1e4)
    b.set_ylim(0.9, 4.5)
    b.set_xlabel("sampled units $N$")
    b.set_ylabel(r"$\chi_{\rm sleep}/\chi_{\rm wake}$")
    b.set_title("(b) mouse cortex, 14 sessions", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def build(he1_raw, real_raw, out):
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    with open(he1_raw) as f:
        A = H.analyze(json.load(f))
    nums = he1_numbers(A)
    p_num = os.path.join(out, "numbers.tex")
    with open(p_num, "w") as f:
        f.write("% generated by nprime emergence-paper\n")
        for k, v in nums.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    p_tab = os.path.join(out, "he1_table.tex")
    with open(p_tab, "w") as f:
        f.write(he1_table(A))
    paths = [p_num, p_tab, fig_he1(A, os.path.join(out, "figs", "fig_he1.pdf"))]
    if real_raw:
        with open(real_raw) as f:
            paths.append(fig_data(json.load(f), os.path.join(out, "figs", "fig_data.pdf")))
    return paths
