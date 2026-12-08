"""Figure, numbers and table for the 'optimal clock' section (study Q1, optimal clock) of the Q1 paper.

`nprime optclock-paper --results docs/results/Q1_optimal_clock.json --out docs/paper/quantity-of-time`
writes figs/fig5_optclock.(pdf|png), optclock_numbers.tex and optclock_table.tex.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .paper_quantity import BLUE, ORANGE, GREEN, PURPLE, RED, INK, GREY, GAMMA, _style, _save

SEQ_STYLE = {
    "primes": (BLUE, "o"), "Granville (z = 13)": (PURPLE, "s"), "ludic numbers": (GREEN, "^"),
    "lucky numbers": ("#b08a00", "v"), "Cramer with parity": (ORANGE, "D"), "Cramer": (RED, "x"),
    "Hawkins random sieve": (GREY, "+"), "Beurling li^-1(k) (real)": (INK, "*"),
    "greedy admissible (z = 13)": ("#555555", "p"),
}


def fig5(R, out, plt):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    a = ax[0]
    c = R["continuum"]
    rows = c["rows"]
    dh = np.array([r["dh"] for r in rows])
    rr = np.array([r["r"] for r in rows])
    keep = dh <= 0.32
    a.plot(dh[keep], rr[keep], "-", color=INK, lw=1.6, label=r"frontier $r^*$: best clock for its entropy")
    x = np.linspace(0, 0.12, 200)
    a.plot(x, c["r_exp"] * np.exp(c["sqrt_law_c"] * np.sqrt(x)), ":", color=INK, lw=1, label=r"square-root law $e^{\gamma-1+c\sqrt{\Delta h}}$")
    G = R["gallagher_limit"]
    a.plot([g["deficit"] for g in G], [g["r"] for g in G], "o-", color=ORANGE, ms=3.5, lw=1.2, label=r"Hardy–Littlewood gap law, $L=20\ldots3{\times}10^4$")
    W = R["windows"]
    a.plot([w["deficit"] for w in W], [w["r"] for w in W], "s", color=GREEN, ms=3.5, label=r"primes, windows $10^{18}$–$10^{30}$")
    a.axhline(c["r_exp"], color=GREY, lw=0.8, ls="--")
    a.axvline(c["D"], color=GREY, lw=0.8, ls="--")
    a.plot([c["D"]], [c["r_at_D"]], "*", color=BLUE, ms=11, label=f"$D$ spent optimally: {c['r_at_D']:.3f}", zorder=5)
    a.plot([0], [c["r_exp"]], "o", color=INK, ms=5)
    a.text(0.004, c["r_exp"] - 0.008, r"maximum entropy: $e^{\gamma-1}$", fontsize=7, color=INK, va="top")
    a.text(c["D"] + 0.004, 0.625, r"$D$", fontsize=7.5, color=GREY)
    a.set_xlim(-0.005, 0.3)
    a.set_ylim(0.6, 0.9)
    a.set_xlabel(r"order: entropy deficit of the gap law $\Delta h$ (nats)")
    a.set_ylabel(r"time count per tick $r=N_T/\#\mathrm{ticks}$")
    a.legend(loc="upper left", fontsize=6.0, bbox_to_anchor=(0.0, 1.0), markerscale=0.8)
    a.set_title("(a) what order buys in time", fontsize=8.5, loc="left")
    b = ax[1]
    names = []
    for s in R["sequences"]:
        if s["name"] not in names:
            names.append(s["name"])
    for nm in names:
        if nm not in SEQ_STYLE:
            continue
        col, mk = SEQ_STYLE[nm]
        pts = [s for s in R["sequences"] if s["name"] == nm]
        lab = nm.replace("li^-1(k) (real)", r"$\mathrm{li}^{-1}(k)$").replace("Cramer", "Cramér")
        b.errorbar([p["N"] for p in pts], [p["r_mean"] for p in pts], yerr=[p["r_sd"] for p in pts], fmt=mk + "-",
                   color=col, ms=4, lw=1.1, capsize=2, label=lab)
    b.axhline(math.exp(GAMMA - 1), color=GREY, lw=0.8, ls="--")
    b.axhline(1.0, color=GREY, lw=0.8, ls=":")
    b.text(min(p["N"] for p in R["sequences"]), math.exp(GAMMA - 1) - 0.006, r"$e^{\gamma-1}$, every maximum-entropy clock", fontsize=6.8, color=GREY, va="top")
    b.set_xscale("log")
    b.set_ylim(0.6, 1.08)
    b.set_xlabel("height $N$")
    b.set_ylabel(r"$r=N_T/\#\mathrm{ticks}$")
    b.legend(loc="center", fontsize=5.6, ncol=2, bbox_to_anchor=(0.5, 0.6), columnspacing=0.8)
    b.set_title("(b) same density, different clocks", fontsize=8.5, loc="left")
    fig.tight_layout()
    _save(fig, out, "fig5_optclock")
    plt.close(fig)


def numbers(R, out):
    c = R["continuum"]
    W = R["windows"]
    G = R["gallagher_limit"]
    S = R["sequences"]
    Nmax = max(s['N'] for s in S if s['N'] <= 10**7)
    get = lambda nm, N=Nmax: next(s for s in S if s["name"] == nm and s["N"] == N)
    m = {
        "OCc": f"{c['sqrt_law_c']:.4f}",
        "OCrD": f"{c['r_at_D']:.4f}",
        "OCgainD": f"{100 * c['gain_at_D']:.1f}",
        "OCbD": f"{c['b_at_D']:.3f}",
        "OCretEighteen": f"{W[0]['time_return']:.3f}",
        "OCretThirty": f"{W[-1]['time_return']:.3f}",
        "OCrEighteen": f"{W[0]['r']:.4f}",
        "OCrThirty": f"{W[-1]['r']:.4f}",
        "OCfrEighteen": f"{W[0]['r_star']:.4f}",
        "OCfrThirty": f"{W[-1]['r_star']:.4f}",
        "OCdefThirty": f"{W[-1]['deficit']:.4f}",
        "OCgalLmax": f"{G[-1]['L']:,}".replace(",", "{,}"),
        "OCgalRetFirst": f"{G[0]['time_return']:.3f}",
        "OCgalRetLast": f"{G[-1]['time_return']:.3f}",
        "OCgalDefLast": f"{G[-1]['deficit']:.4f}",
        "OCgalRLast": f"{G[-1]['r']:.4f}",
        "OCprimes": f"{get('primes')['r_mean']:.4f}",
        "OCgranville": f"{get('Granville (z = 13)')['r_mean']:.4f}",
        "OCludic": f"{get('ludic numbers')['r_mean']:.4f}",
        "OClucky": f"{get('lucky numbers')['r_mean']:.4f}",
        "OCcramer": f"{get('Cramer')['r_mean']:.4f}",
        "OCcramerpar": f"{get('Cramer with parity')['r_mean']:.4f}",
        "OChawkins": f"{get('Hawkins random sieve')['r_mean']:.4f}",
        "OCbeurling": f"{get('Beurling li^-1(k) (real)')['r_mean']:.4f}",
        "OCgreedy": f"{get('greedy admissible (z = 13)')['r_mean']:.4f}",
    }
    with open(os.path.join(out, "optclock_numbers.tex"), "w") as f:
        f.write("% generated by nprime optclock-paper; do not edit\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return m


def table(R, out):
    S = R["sequences"]
    Ns = sorted({s["N"] for s in S})
    names = []
    for s in S:
        if s["name"] not in names:
            names.append(s["name"])
    lines = ["\\begin{tabular}{l" + "r" * len(Ns) + "r}", "\\toprule",
             "sequence & " + " & ".join(f"$N=10^{{{int(round(math.log10(N)))}}}$" for N in Ns) + " & $\\mathrm{Var}(S)$ at $10^7$\\\\", "\\midrule"]
    for nm in names:
        cells = []
        for N in Ns:
            p = [s for s in S if s["name"] == nm and s["N"] == N]
            if not p:
                cells.append("--")
            else:
                p = p[0]
                cells.append(f"{p['r_mean']:.4f}" + (f"$\\pm${p['r_sd']:.4f}" if p["r_sd"] > 0 else ""))
        N7 = max(N for N in Ns if N <= 10**7)
        p7 = [s for s in S if s["name"] == nm and s["N"] == N7]
        v = f"{np.mean([r['var_over_mean2'] for r in p7[0]['runs']]):.3f}" if p7 else "--"
        label = nm.replace("li^-1(k)", "$\\mathrm{li}^{-1}(k)$").replace("Cramer", "Cram\\'er")
        lines.append(f"{label} & " + " & ".join(cells) + f" & {v}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    W = R["windows"]
    wl = ["\\begin{tabular}{rrrrrr}", "\\toprule", "$x$ & mean gap & deficit (nats) & $r$ & frontier $r^*$ & time return\\\\", "\\midrule"]
    for w in W:
        wl.append(f"$10^{{{int(round(math.log10(float(w['x']))))}}}$ & {w['mean']:.2f} & {w['deficit']:.4f} & {w['r']:.4f} & {w['r_star']:.4f} & {w['time_return']:.3f}\\\\")
    wl += ["\\midrule", "\\multicolumn{6}{l}{first-order Hardy--Littlewood law $s(g)e^{-g/L}$}\\\\"]
    for g in R["gallagher_limit"]:
        wl.append(f"$L={g['L']}$ & {g['mean']:.2f} & {g['deficit']:.4f} & {g['r']:.4f} & {g['r_star']:.4f} & {g['time_return']:.3f}\\\\")
    wl += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(out, "optclock_table.tex"), "w") as f:
        f.write("% generated by nprime optclock-paper; do not edit\n")
        f.write("\\newcommand{\\TableOptSeq}{%\n" + "\n".join(lines) + "}\n")
        f.write("\\newcommand{\\TableOptWin}{%\n" + "\n".join(wl) + "}\n")


def make(results, out):
    R = json.load(open(results))
    os.makedirs(out, exist_ok=True)
    plt = _style()
    fig5(R, out, plt)
    m = numbers(R, out)
    table(R, out)
    return m
