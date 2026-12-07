"""Figures and number macros for study U1 (Mersenne and Fermat heuristics).

nprime mersenne-paper --results docs/results/U1_mersenne_fermat.json --out docs/paper/mersenne-fermat
writes figs/*.pdf (paper) and figs/*.png (website) and numbers.tex.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, INK, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#222222", "#9a9a9a"
EG = math.exp(0.57721566490153286061)


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "tight",
                         "font.family": "DejaVu Sans"})
    return plt


def _save(fig, out, name):
    d = os.path.join(out, "figs")
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + ".pdf"))
    fig.savefig(os.path.join(d, name + ".png"), dpi=200)


def run(results, out):
    plt = _style()
    R = json.load(open(results))
    M = np.array(R["mersenne_exponents"], float)
    M13 = R["M1_M3"]["complete_from_521"]
    M13t = R["M1_M3"]["tested_once_from_521"]
    M45 = R["M4_M5"]
    M6 = R["M6"]
    F1 = R["F1"]
    F2 = R["F2"]
    W1 = R["W1"]

    # u01 staircase
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.log2(M)
    big = x[x >= math.log2(500)]
    xs = np.concatenate([[math.log2(500)], big, [math.log2(R["tested_once_below"])]])
    ys = np.concatenate([[0], np.arange(1, len(big) + 1), [len(big)]])
    ax.step(xs, ys, where="post", color=BLUE, lw=1.6, label="known Mersenne primes, $p\\geq 521$")
    g = np.linspace(math.log2(500), 30, 200)
    mu = EG * (g - math.log2(500))
    from scipy.stats import poisson
    ax.fill_between(g, poisson.ppf(0.025, mu), poisson.ppf(0.975, mu), color=ORANGE, alpha=0.18, lw=0,
                    label="95% band, rate $e^{\\gamma}$ per doubling")
    ax.plot(g, mu, color=ORANGE, lw=1.4, label="Lenstra–Pomerance–Wagstaff, $e^{\\gamma}\\,\\Delta\\log_2 p$")
    for v, lab in [(R["verified_below"], "all verified"), (R["tested_once_below"], "all tested once")]:
        ax.axvline(math.log2(v), color=GREY, lw=0.8, ls="--")
        ax.text(math.log2(v) - 0.15, 3, lab, rotation=90, ha="right", va="bottom", color=GREY, fontsize=7.5)
    ax.set_xlabel("$\\log_2 p$ (exponent $p$ of $2^p-1$)")
    ax.set_ylabel("count since $p=500$")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_xlim(math.log2(500) - 0.3, 30)
    _save(fig, out, "u01_staircase"); plt.close(fig)

    # u02 spacings
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    d = np.sort(np.array(M13t["spacings"]))
    ax.step(d, np.arange(1, len(d) + 1) / len(d), where="post", color=BLUE, lw=1.6, label="observed spacings of $\\log_2 p$")
    t = np.linspace(0, d.max() * 1.05, 200)
    ax.plot(t, 1 - np.exp(-EG * t), color=ORANGE, lw=1.4, label="exponential, rate $e^{\\gamma}$")
    lam = len(d) / d.sum()
    ax.plot(t, 1 - np.exp(-lam * t), color=GREEN, lw=1.2, ls="--", label=f"exponential, fitted rate {lam:.2f}")
    ax.set_xlabel("gap in $\\log_2 p$ between consecutive exponents")
    ax.set_ylabel("cumulative fraction")
    ax.legend(loc="lower right", fontsize=7.5)
    _save(fig, out, "u02_spacings"); plt.close(fig)

    # u03 sharper heuristic and tau(p-1)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    h = M45["hist"]
    e = np.array(h["null_E1_edges"]); c = 0.5 * (e[1:] + e[:-1]); w = e[1] - e[0]
    axs[0].bar(c, h["null_E1"], width=w, color=GREY, alpha=0.6, label="if only Euler's $k=1$ rule matters")
    axs[0].bar(c, h["alt"], width=w, color=GREEN, alpha=0.45, label="if the sharper model $S_K$ were true")
    axs[0].axvline(M45["observed"]["S_no1_minus_W4mod"], color=RED, lw=1.8, label="observed (40 exponents)")
    axs[0].set_xlabel("log-likelihood gain from $k=2..1000$")
    axs[0].set_ylabel("simulations")
    axs[0].legend(fontsize=7, loc="upper left")
    pe = np.linspace(0.3, 0.8, 51); pc = 0.5 * (pe[1:] + pe[:-1])
    axs[1].bar(pc, h["null_pct"], width=0.01, color=GREY, alpha=0.6, label="heuristic (no $\\tau$ effect)")
    axs[1].bar(pc, h["alt_pct"], width=0.01, color=GREEN, alpha=0.45, label="predicted by $S_K$")
    axs[1].axvline(M45["observed"]["mean_percentile"], color=RED, lw=1.8, label="observed")
    axs[1].set_xlabel("mean percentile of $\\log\\tau(p-1)/\\log\\log p$")
    axs[1].legend(fontsize=7, loc="upper left")
    _save(fig, out, "u03_sharper"); plt.close(fig)

    # u04 factor laws
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    O = np.array(M6["observed"], float); E = np.array(M6["expected"], float)
    keep = E > 5
    lab = [b for b, k in zip(M6["bins"], keep) if k]
    xx = np.arange(keep.sum())
    axs[0].errorbar(xx, O[keep] / E[keep], yerr=1.96 * np.sqrt(E[keep]) / E[keep], fmt="o", color=BLUE, capsize=3)
    axs[0].axhline(1, color=ORANGE, lw=1.2)
    axs[0].set_xticks(xx); axs[0].set_xticklabels(lab, rotation=30, fontsize=7)
    axs[0].set_xlabel("$k$ in $q=2kp+1$")
    axs[0].set_ylabel("observed / expected ($\\sum 1/k$)")
    axs[0].set_title(f"Mersenne: {M6['total_observed']:,} divisors, {M6['n_p']:,} exponents", fontsize=8.5)
    bk = F1["by_k"]
    keys = list(bk)
    o = np.array([bk[k]["observed"] for k in keys], float); ee = np.array([bk[k]["expected"] for k in keys])
    xx = np.arange(len(keys))
    axs[1].errorbar(xx, o / ee, yerr=1.96 * np.sqrt(ee) / ee, fmt="o", color=BLUE, capsize=3)
    axs[1].axhline(1, color=ORANGE, lw=1.2)
    axs[1].set_xticks(xx); axs[1].set_xticklabels(keys, rotation=30, fontsize=7)
    axs[1].set_xlabel("$k$ in $p=k\\cdot2^n+1$")
    axs[1].set_title(f"Fermat: {F1['observed']} divisors found, {F1['expected']:.1f} expected", fontsize=8.5)
    for a in axs:
        a.set_ylim(0, 2)
    _save(fig, out, "u04_factor_laws"); plt.close(fig)

    # u05 Fermat excess n - m - 2
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ob = F1["excess"]["observed"]; ex = F1["excess"]["expected"]
    xx = np.arange(len(ob))
    ax.bar(xx - 0.2, ob, width=0.4, color=BLUE, label="observed")
    ax.bar(xx + 0.2, ex, width=0.4, color=ORANGE, label="geometric, ratio 1/2")
    ax.set_xticks(xx); ax.set_xticklabels([str(i) for i in range(len(ob) - 1)] + [f"{len(ob)-1}+"])
    ax.set_xlabel("$n-m-2$ for $k\\cdot 2^n+1 \\mid F_m$")
    ax.set_ylabel("divisors")
    ax.legend(fontsize=7.5)
    _save(fig, out, "u05_fermat_excess"); plt.close(fig)

    # u06 Fermat primes
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ms = np.arange(0, 46)
    prior = [min(1, EG * (m + 2) / 2.0 ** m) for m in ms]
    ax.semilogy(ms, prior, color=GREY, lw=1, ls=":", label="no search done: $e^{\\gamma}(m+2)/2^m$")
    rows = F2["rows"]
    ax.semilogy([r["m"] for r in rows], [r["P_sieve"] for r in rows], "o", color=ORANGE, ms=3.5,
                label="given Keller's search: $e^{\\gamma}\\log_2 B/2^m$")
    ax.semilogy([r["m"] for r in rows], [r["P_boklan_conway"] for r in rows], "s", color=GREEN, ms=3,
                label="Boklan–Conway bound $4/2^m$")
    ax.axvspan(4.5, 32.5, color=RED, alpha=0.08)
    ax.text(18.5, 0.3, "$F_5$–$F_{32}$: known composite", ha="center", fontsize=7.5, color=RED)
    for m in range(5):
        ax.plot(m, 1, "*", color=BLUE, ms=8)
    ax.text(2, 0.03, "$F_0$–$F_4$ prime", ha="center", fontsize=7.5, color=BLUE)
    ax.set_xlabel("$m$ in $F_m=2^{2^m}+1$")
    ax.set_ylabel("heuristic probability $F_m$ is prime")
    ax.legend(fontsize=7, loc="lower left")
    _save(fig, out, "u06_fermat_primes"); plt.close(fig)

    # u07 residues mod 8 and the covariate decomposition
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    r8 = M45["M5b"]["residues"]["8"]
    xx = np.arange(len(r8["residues"]))
    axs[0].bar(xx - 0.2, r8["observed"], width=0.4, color=BLUE, label="observed")
    axs[0].bar(xx + 0.2, r8["expected"], width=0.4, color=ORANGE, label="heuristic (Euler exact)")
    axs[0].set_xticks(xx); axs[0].set_xticklabels([f"{r} mod 8" for r in r8["residues"]])
    axs[0].set_ylabel("exponents $p\\geq521$")
    axs[0].legend(fontsize=7.5)
    names = ["S", "log_tau", "v2", "three", "log_tau_rest"]
    labels = ["$\\log\\tau/\\log\\log p$", "$\\log\\tau(p-1)$", "$v_2(p-1)$", "$3\\mid p-1$", "$\\log\\tau$ odd part, no 3"]
    b = [M45["M5b"][n]["beta"][0] for n in names]; s = [M45["M5b"][n]["se"][0] for n in names]
    yy = np.arange(len(names))[::-1]
    axs[1].errorbar(b, yy, xerr=1.96 * np.array(s), fmt="o", color=BLUE, capsize=3)
    axs[1].axvline(0, color=GREY, lw=0.8)
    axs[1].set_yticks(yy); axs[1].set_yticklabels(labels, fontsize=7.5)
    axs[1].set_xlabel("conditional-logit $\\beta$ (95% CI), one covariate at a time")
    _save(fig, out, "u07_residues"); plt.close(fig)

    # u08 round 2: the mod-8 lead on fresh data
    r2p = os.path.join(os.path.dirname(results), "U1b_round2.json")
    if os.path.exists(r2p):
        R2 = json.load(open(r2p))
        fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=False)
        r8 = M45["M5b"]["residues"]["8"]
        panels = [("Mersenne (round 1, found here)", r8["observed"], r8["expected"]),
                  (f"Wagstaff, {R2['R1']['n']} exponents (fresh)", R2["R1"]["mod8_observed"], R2["R1"]["mod8_expected"]),
                  (f"repunits b=3..12, {R2['R2']['n']} exponents (fresh)", R2["R2"]["mod8_observed"], R2["R2"]["mod8_expected"])]
        for ax, (t, o, e) in zip(axs, panels):
            xx = np.arange(4)
            ax.bar(xx - 0.2, o, width=0.4, color=BLUE, label="observed")
            ax.bar(xx + 0.2, e, width=0.4, color=ORANGE, label="heuristic")
            ax.set_xticks(xx); ax.set_xticklabels(["1", "3", "5", "7"])
            ax.set_xlabel("$p$ mod 8"); ax.set_title(t, fontsize=7.5)
        axs[0].set_ylabel("exponents"); axs[0].legend(fontsize=7)
        _save(fig, out, "u08_round2"); plt.close(fig)

    # numbers.tex
    N = {}
    N["nM"] = len(R["mersenne_exponents"])
    N["rate"] = f"{M13['rate_mle']:.2f}"
    N["rateLo"] = f"{M13['rate_ci'][0]:.2f}"; N["rateHi"] = f"{M13['rate_ci'][1]:.2f}"
    N["nBig"] = M13["n"]; N["eWfour"] = f"{M13['expected_W4']:.1f}"; N["eWzero"] = f"{M13['expected_W0']:.1f}"
    N["pWfour"] = f"{M13['p_value_W4']:.2f}"
    N["ksP"] = f"{M13['ks_p']:.2f}"; N["disp"] = f"{M13['dispersion']:.2f}"; N["dispP"] = f"{M13['dispersion_p_two_sided']:.2f}"
    N["nOne"] = M13["mod4"]["n_1mod4"]; N["nOdd"] = M13["mod4"]["n_odd"]
    N["eOne"] = f"{M13['mod4']['expected_1mod4_W4']:.1f}"; N["pOne"] = f"{M13['mod4']['p_two_sided']:.2f}"
    o = M45["observed"]
    N["gainObs"] = f"{o['S_no1_minus_W4mod']:.2f}"
    N["gainNull"] = f"{M45['null_E1']['S_k2plus']['mean']:.2f}"; N["gainNullSd"] = f"{M45['null_E1']['S_k2plus']['sd']:.2f}"
    N["gainAlt"] = f"{M45['alt_S']['S_k2plus']['mean']:.2f}"; N["gainP"] = f"{M45['null_E1']['p_value']:.2f}"
    N["pctObs"] = f"{o['mean_percentile']:.3f}"; N["pctNull"] = f"{M45['null_E1']['mean_percentile']:.3f}"
    N["pctNullSd"] = f"{M45['null_E1']['mean_percentile_sd']:.3f}"; N["pctP"] = f"{M45['null_E1']['p_percentile']:.3f}"
    N["pctAlt"] = f"{M45['alt_S']['mean_percentile']:.3f}"
    for key, nm in [("clogit_offset_W4", "BW"), ("clogit_offset_S", "BS")]:
        N["beta" + nm] = f"{M45[key]['beta']:.2f}"; N["se" + nm] = f"{M45[key]['se']:.2f}"; N["p" + nm] = f"{M45[key]['p']:.3f}"
    b5 = M45["M5b"]
    N["betaVtwo"] = f"{b5['v2']['beta'][0]:.2f}"; N["seVtwo"] = f"{b5['v2']['se'][0]:.2f}"; N["pVtwo"] = f"{b5['v2']['p']:.3f}"
    N["betaThree"] = f"{b5['three']['beta'][0]:.2f}"; N["pThree"] = f"{b5['three']['p']:.2f}"
    N["betaSgivenV"] = f"{b5['S+v2']['beta'][0]:.2f}"; N["seSgivenV"] = f"{b5['S+v2']['se'][0]:.2f}"
    N["pEight"] = f"{b5['residues']['8']['p']:.3f}"
    i1 = b5["residues"]["8"]["residues"].index(1)
    N["obsOneEight"] = b5["residues"]["8"]["observed"][i1]; N["expOneEight"] = f"{b5['residues']['8']['expected'][i1]:.1f}"
    N["rho"] = f"{M45['spearman_S_vs_logG']['rho']:.3f}"
    N["msixObs"] = f"{M6['total_observed']:,}".replace(",", "{,}"); N["msixExp"] = f"{M6['total_expected']:.0f}"
    N["msixRatio"] = f"{M6['ratio']:.3f}"; N["msixZ"] = f"{M6['z']:.2f}"; N["msixNp"] = f"{M6['n_p']:,}".replace(",", "{,}")
    N["msixMaxZ"] = f"{max(abs(z) for z in M6['bin_z']):.1f}"; N["msixFrac"] = f"{100*M6['frac_p_with_factor']:.1f}"
    N["foneObs"] = F1["observed"]; N["foneExp"] = f"{F1['expected']:.1f}"; N["foneP"] = f"{F1['p_two_sided']:.2f}"
    N["fonePrimes"] = f"{F1['n_primes']:,}".replace(",", "{,}"); N["foneChi"] = f"{F1['excess']['chi2']:.2f}"; N["foneChiP"] = f"{F1['excess']['p']:.2f}"
    def sci(v):
        m, e = f"{v:.1e}".split("e")
        return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"
    N["ftwoSieve"] = sci(F2['expected_new_sieve']); N["ftwoBC"] = sci(F2['expected_new_boklan_conway_bound'])
    N["ftwoRatio"] = f"{F2['ratio']:.0f}"; N["ftwoPrior"] = f"{F2['prior_expected_F5_F32']:.2f}"; N["ftwoAllComp"] = f"{F2['prob_all_F5_F32_composite']:.2f}"
    N["wagN"] = W1["n_from_100"]; N["wagE"] = f"{W1['expected_W0']:.1f}"; N["wagP"] = f"{W1['p_two_sided']:.2f}"
    N["wagRate"] = f"{W1['rate']:.2f}"; N["wagLo"] = f"{W1['rate_ci'][0]:.2f}"; N["wagHi"] = f"{W1['rate_ci'][1]:.2f}"
    pr = R["predictions"]
    N["predBillion"] = f"{pr['1.43e+08-1e+09']['expected']:.1f}"; N["predTwoE"] = f"{pr['1.43e+08-2e+08']['p_at_least_one']:.2f}"
    if os.path.exists(r2p):
        for key, L in (("R1", "A"), ("R2", "B"), ("R3", "C")):
            x = R2[key]
            N["n" + "R" + L] = x["n"]
            N["o" + "R" + L] = x["obs_1mod8"]; N["e" + "R" + L] = f"{x['exp_1mod8']:.1f}"
            N["p" + "R" + L] = f"{x['p_1mod8']:.2f}"; N["v" + "R" + L] = f"{x['mean_v2']:.2f}"
            N["ev" + "R" + L] = f"{x['exp_mean_v2']:.2f}"; N["pv" + "R" + L] = f"{x['p_v2']:.2f}"
        N["wagSeven"] = R2["R1"]["mod8_observed"][3]; N["wagSevenE"] = f"{R2['R1']['mod8_expected'][3]:.1f}"
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        for k, v in N.items():
            assert k.isalpha(), k
            f.write(f"\\newcommand{{\\num{k}}}{{{v}}}\n")
    return N
