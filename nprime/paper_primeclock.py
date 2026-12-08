"""Figure, numbers and tables for the prime-clock rate section (S5) of the Q1 paper.

`nprime primeclock-paper --results docs/results/Q1b_prime_clock_rate.json --out docs/paper/quantity-of-time`
writes figs/fig5_clockrate.(pdf|png), primeclock_numbers.tex and primeclock_table.tex.
Nothing is fitted here; the second-order fit is reported in the results file.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .paper_quantity import _style, _save, BLUE, ORANGE, GREEN, PURPLE, RED, INK, GREY

GAMMA = 0.5772156649015329


def _sci(x):
    e = int(math.floor(math.log10(float(x)) + 1e-9))
    m = float(x) / 10 ** e
    return f"10^{{{e}}}" if abs(m - 1) < 1e-9 else f"{m:g}\\times10^{{{e}}}"


def fig5(R, out, plt):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    a = ax[0]
    G = R["model_grid"]
    L = np.array(G["L"])
    m = L >= 6
    a.axhline(1 - GAMMA, color=INK, lw=0.8, ls=":")
    a.text(100, 1 - GAMMA + 0.002, r"limit $1-\gamma$", fontsize=7, color=INK)
    a.plot(L[m], np.array(G["G0"])[m], color=GREY, lw=1.2, ls="--", label="Gallagher law $s(g)e^{-g/L}$")
    a.plot(L[m], np.array(G["first"])[m], color=ORANGE, lw=1.6, label=r"first order: $1-\gamma-\frac{\ln 2\pi L-1}{2L}$")
    a.plot(L[m], np.array(G["HL3"])[m], color=GREEN, lw=1.6, label="Hardy–Littlewood order 3")
    W = R["windows"]
    a.errorbar([w["L"] for w in W], [w["ESlnS"] for w in W], yerr=[2 * w["se"] for w in W], fmt="o", ms=3.2,
               color=BLUE, label=r"exact windows $10^6$–$10^{30}$")
    a.set_xlabel(r"$L=\ln x$ (mean gap)")
    a.set_ylabel(r"$\mathrm{E}[S\ln S]$, $S=g/\bar g$")
    a.set_xlim(8, 140); a.set_ylim(0.27, 0.43)
    a.legend(loc="lower right", fontsize=6.6)
    a.set_title("(a) local law of the gaps", fontsize=8.5, loc="left")
    b = ax[1]
    rows = R["whole"]["rows"]
    N = np.array([r["N"] for r in rows], float)
    b.semilogx(N, [r["NT_over_pi"] for r in rows], "o", ms=3.2, color=BLUE, label=r"exact, all primes $\leq N$")
    b.semilogx(N, [math.exp(r["pred_first"]) for r in rows], "-", color=ORANGE, lw=1.4, label="first-order law")
    b.semilogx(N, [math.exp(r["pred_hl3"]) for r in rows], "-", color=GREEN, lw=1.4, label="Hardy–Littlewood order 3")
    X = R["whole_extrapolation"]
    b.semilogx([x["N"] for x in X], [x["pred_first_ratio"] for x in X], "--", color=ORANGE, lw=1.0)
    b.axhline(math.exp(GAMMA - 1), color=INK, lw=0.8, ls=":")
    b.text(1e30, math.exp(GAMMA - 1) + 0.003, r"$e^{\gamma-1}=0.6552$", fontsize=7)
    b.text(1e7, 0.753, f"unconditional sieve bound: {R['sieve_bound'][0]['limsup_NT_over_pi']:.4f} (above the plot)", fontsize=6.6, color=RED)
    b.set_xlabel(r"$N$")
    b.set_ylabel(r"$N_T/\pi(N)$")
    b.set_ylim(0.645, 0.76)
    b.set_xlim(1e6, 1e60)
    b.legend(loc="upper right", fontsize=6.6, bbox_to_anchor=(1, 0.93))
    b.set_title("(b) the whole history", fontsize=8.5, loc="left")
    fig.tight_layout()
    _save(fig, out, "fig5_clockrate")
    plt.close(fig)


def numbers(R):
    rows = R["whole"]["rows"]
    top = rows[-1]
    W = R["windows"]
    w30 = [w for w in W if str(w["x"]) in ("1e30",)]
    M = R["models"]
    resid = [abs(w["ESlnS"] - h) for w, h in zip(W, M["HL3"]) if w["L"] >= 20]
    resid1 = [abs(w["ESlnS"] - f) for w, f in zip(W, (1 - GAMMA - (np.log(2 * np.pi * np.array([w["L"] for w in W])) - 1) / (2 * np.array([w["L"] for w in W])))) if w["L"] >= 20]
    fg = R["friedlander_goldston"][-1]
    sb = R["sieve_bound"]
    so = R["second_order_fit"]
    op = R["one_percent"]
    ex = {round(math.log10(x["N"])): x for x in R["whole_extrapolation"]}
    d = {
        "PCtopN": _sci(top["N"]),
        "PCtopRatio": f"{top['NT_over_pi']:.5f}",
        "PCtopFirst": f"{math.exp(top['pred_first']):.5f}",
        "PCtopHLthree": f"{math.exp(top['pred_hl3']):.5f}",
        "PCtopRenyi": f"{top['renyi2_bound']:.3f}",
        "PCtopMtwo": f"{top['sum_g2_over_xlogx']:.3f}",
        "PCfg": f"{fg['constant']:.5f}",
        "PCfgH": _sci(fg["H"]),
        "PCsieveB": f"{sb[0]['min_ESlnS']:.5f}",
        "PCsieveRatio": f"{sb[0]['limsup_NT_over_pi']:.4f}",
        "PCsieveBwu": f"{sb[1]['limsup_NT_over_pi']:.4f}",
        "PCresidHL": f"{max(resid, default=float('nan')):.4f}",
        "PCresidFirst": f"{max(resid1, default=float('nan')):.4f}",
        "PConePctL": f"{op['ratio']['L']:.0f}",
        "PConePctX": f"10^{{{op['ratio']['log10_x']:.0f}}}",
        "PConePctLs": f"{op['ESlnS']['L']:.0f}",
        "PConePctXs": f"10^{{{op['ESlnS']['log10_x']:.0f}}}",
        "PCsecA": f"{so['a']:.2f}", "PCsecB": f"{so['b']:.2f}", "PCsecC": f"{so['c']:.2f}",
        "PCextraThirty": f"{ex[30]['pred_first_ratio']:.4f}" if 30 in ex else "--",
        "PCextraSixty": f"{ex[60]['pred_first_ratio']:.4f}" if 60 in ex else "--",
        "PCwThirty": f"{w30[0]['ESlnS']:.4f}" if w30 else "--",
    }
    return "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in d.items()) + "\n"


def tables(R):
    M = R["models"]
    lines = ["\\newcommand{\\TableClockWindows}{\\begin{tabular}{rrrrrrr}\\toprule",
             "$x$ & $L$ & gaps & $\\E[S\\ln S]$ & first order & HL2 & HL3\\\\\\midrule"]
    for i, w in enumerate(R["windows"]):
        L = w["L"]
        f1 = 1 - GAMMA - (math.log(2 * math.pi * L) - 1) / (2 * L)
        lines.append(f"${_sci(float(w['x']))}$ & {L:.2f} & {w['gaps']:,} & {w['ESlnS']:.5f}({round(w['se'] * 1e5):d}) & {f1:.5f} & {M['HL2'][i]:.5f} & {M['HL3'][i]:.5f}\\\\".replace(",", "{,}"))
    lines.append("\\bottomrule\\end{tabular}}")
    lines += ["\\newcommand{\\TableClockWhole}{\\begin{tabular}{rrrrrr}\\toprule",
              "$N$ & $\\pi(N)$ & $N_T/\\pi$ & first order & HL3 & $(N{-}1)^2/\\pi\\sum c^2$\\\\\\midrule"]
    for r in R["whole"]["rows"]:
        if r["N"] < 10 ** 7 or str(r["N"])[0] not in "1":
            continue
        lines.append(f"${_sci(r['N'])}$ & {r['pi']:,} & {r['NT_over_pi']:.5f} & {math.exp(r['pred_first']):.5f} & {math.exp(r['pred_hl3']):.5f} & {r['renyi2_bound']:.4f}\\\\".replace(",", "{,}"))
    lines.append("\\bottomrule\\end{tabular}}")
    return "\n".join(lines) + "\n"


def make(results, out):
    R = json.load(open(results))
    plt = _style()
    fig5(R, out, plt)
    with open(os.path.join(out, "primeclock_numbers.tex"), "w") as f:
        f.write(numbers(R))
    with open(os.path.join(out, "primeclock_table.tex"), "w") as f:
        f.write(tables(R))
    return f"wrote fig5_clockrate, primeclock_numbers.tex, primeclock_table.tex in {out}"
