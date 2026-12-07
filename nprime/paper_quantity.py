"""Figures and generated numbers for the paper 'How much time is there?' (study Q1).

`nprime quantity-paper --results docs/results/Q1_quantity_of_time.json --out docs/paper/quantity-of-time`
writes figs/fig1..fig4 (PDF + PNG) and numbers.tex (macros used in main.tex). Everything is read
from the results file; nothing is fitted here except the straight-line exponents reported in it.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

BLUE, ORANGE, GREEN, PURPLE, RED = "#338ced", "#e76624", "#00a888", "#7d5bd6", "#eb6263"
INK, GREY = "#222222", "#777777"
GAMMA = 0.5772156649015329


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
                         "legend.frameon": False, "legend.fontsize": 7.5, "savefig.dpi": 220, "pdf.fonttype": 42})
    return plt


def _save(fig, out, name):
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    fig.savefig(os.path.join(out, "figs", name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "figs", name + ".png"), bbox_inches="tight", dpi=200)


def fig1(R, out, plt):
    """N_T against entropy: records (linear), driven counters (square root), equilibrium (flat)."""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    a = ax[0]
    cav = R["records"]["cavity"]
    S = np.array([r["S_over_k"] for r in cav["rows"]])
    a.plot(S, [r["NT_records"] for r in cav["rows"]], "o-", color=BLUE, ms=4, label="cavity with records (entropic time)")
    a.plot(S, [r["NT_state"] for r in cav["rows"]], "s-", color=GREY, ms=3.5, label="cavity, position only")
    markers = ["^", "v", "D", "o"]
    cols = [ORANGE, GREEN, PURPLE, RED]
    for (u, m, c) in zip([0.05, 0.2, 0.5, 0.9], markers, cols):
        rows = [r for r in R["counters"]["rows"] if r["u"] == u]
        a.plot([r["Sigma"] for r in rows], [r["NT"] for r in rows], m + "-", color=c, ms=3.5, lw=1.4, label=f"counter, bias u = {u}")
    sg = np.logspace(0, 6, 50)
    a.plot(sg, np.sqrt(sg / (4 * math.pi)), "--", color=INK, lw=1, label=r"$\sqrt{\Sigma/4\pi k_B}$")
    a.plot(sg, 1 + sg / math.log(cav["x"]), ":", color=BLUE, lw=1)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(1, 1e6); a.set_ylim(0.8, 3e5)
    a.set_xlabel(r"entropy $S$ (nats): history entropy, or entropy produced $\Sigma$")
    a.set_ylabel(r"distinguishable instants $N_T=e^{I}$")
    a.legend(loc="upper left", fontsize=6.6)
    a.set_title("(a) how much time a given entropy buys", fontsize=8.5, loc="left")
    b = ax[1]
    for (u, m, c) in zip([0.05, 0.2, 0.5, 0.9], markers, cols):
        rows = [r for r in R["counters"]["rows"] if r["u"] == u]
        b.plot([r["A"] for r in rows], [r["NT"] / r["asym"] for r in rows], m + "-", color=c, ms=3.5, lw=1.4, label=f"u = {u}")
    b.axhline(1, color=INK, lw=1, ls="--")
    b.set_xscale("log")
    b.set_ylim(0.8, 2.6)
    b.set_xlabel("activity $A$ (jumps)")
    b.set_ylabel(r"exact $N_T$ / $u\sqrt{A/2\pi}$")
    b.legend(fontsize=7)
    b.set_title("(b) exact against the asymptotic law", fontsize=8.5, loc="left")
    fig.tight_layout()
    _save(fig, out, "fig1_quantity")


def fig2(R, out, plt):
    """Direction before duration."""
    from scipy.stats import norm
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a = ax[0]
    Sg = np.logspace(-1, 3, 200)
    a.plot(Sg, norm.cdf(np.sqrt(Sg / 2)), color=ORANGE, label="P(direction correct)")
    rows = [r for r in R["counters"]["rows"] if r["u"] == 0.05]
    a2 = a.twinx() if False else None
    a.set_xscale("log")
    a.set_xlabel(r"entropy produced $\Sigma$ (nats)")
    a.set_ylabel("probability / instants")
    nt = [r["NT"] for r in rows]
    a.plot([r["Sigma"] for r in rows], np.array(nt) / 2, "o-", color=BLUE, ms=4, label=r"$N_T/2$ (counter, u = 0.05)")
    av = R["arrow_vs_instant"]["rows"]
    s90 = np.mean([r["Sigma_arrow90"] for r in av]); s2 = np.mean([r["Sigma_NT2"] for r in av])
    a.axvline(s90, color=ORANGE, ls=":", lw=1); a.axvline(s2, color=BLUE, ls=":", lw=1)
    a.text(s90 * 0.9, 0.12, f"arrow at 90%\n{s90:.2f} nats", fontsize=7, color=INK, ha="right")
    a.text(s2 * 1.1, 0.12, f"second instant\n{s2:.0f} nats", fontsize=7, color=INK)
    a.set_ylim(0, 1.6)
    a.legend(loc="upper left", fontsize=7)
    a.set_title("(a) a clock knows its direction first", fontsize=8.5, loc="left")
    b = ax[1]
    rows = R["arrow"]["rows"]
    b.plot([r["eps"] for r in rows], [r["Sigma90"] for r in rows], "o-", color=ORANGE, ms=4, label=r"exact: $n^*\sigma$")
    b.axhline(R["arrow"]["gaussian"], color=INK, ls="--", lw=1, label=r"$2\,\Phi^{-1}(0.9)^2=3.285$")
    b.set_xscale("log"); b.set_ylim(0, 4.5)
    b.set_xlabel(r"bias $\varepsilon$ (forward probability $1/2+\varepsilon$)")
    b.set_ylabel(r"entropy for a 90% arrow (nats)")
    b.legend(fontsize=7, loc="lower left")
    b.set_title(r"(b) the arrow is a 3.3-nat event at every bias", fontsize=8.5, loc="left")
    fig.tight_layout()
    _save(fig, out, "fig2_arrow")


def fig3(R, out, plt):
    """Emergence as the first distinguishable alternative."""
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    cw = R["curie_weiss"]
    eps = [r["eps"] for r in cw["rows"]]
    a = ax[0]
    for key, m, c, lab in (("N4", "o", BLUE, "twin ratio 4x"), ("N2", "s", GREEN, "twin ratio 2x"), ("Nkl", "^", ORANGE, "KL = 1 nat")):
        a.plot(eps, [r[key] for r in cw["rows"]], m + "-", color=c, ms=3.5, lw=1.3, label=lab)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(r"$\varepsilon=|K/K_c-1|$"); a.set_ylabel(r"onset size $N^*$")
    a.legend(fontsize=6.8)
    f = cw["fits"]
    fs = cw.get("fits_small_eps") or {}
    f = fs if fs.get("N4") and fs.get("Nkl") else f
    a.set_title(f"(a) Curie-Weiss, exact: {f['N4']['exponent']:.3f}, {f['Nkl']['exponent']:.3f} (pred. 2)", fontsize=7.6, loc="left")
    b = ax[1]
    sn = R["snr"]["percolation"] if R.get("snr") else None
    if sn:
        b.plot(sn["eps"], sn["Nsnr"], "^-", color=ORANGE, ms=3.5, lw=1.3, label="signal-to-noise = 1")
        b.legend(fontsize=6.8, loc="upper right")
    import json as _j
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xlabel(r"$\varepsilon=|c-1|$"); b.set_ylabel(r"$N^*$")
    if sn:
        b.set_title(f"(b) ER percolation: {sn['fit']['exponent']:.2f} (pred. 3)", fontsize=7.6, loc="left")
    c = ax[2]
    conf = R["confirmations"]
    ys = np.arange(len(conf))
    for i, r in enumerate(conf):
        c.errorbar(r["measured"], i, xerr=r["se"] or 0, fmt="o", color=BLUE, ms=4)
        c.plot(r["predicted"], i, "x", color=INK, ms=6)
    c.set_yticks(ys); c.set_yticklabels([r["system"].split(" (")[0] for r in conf], fontsize=6.5)
    c.set_xlabel(r"onset exponent ($\bullet$ measured, $\times$ $2\beta+\gamma$)")
    c.set_title("(c) earlier studies", fontsize=7.6, loc="left")
    c.set_xlim(1.2, 3.4)
    fig.tight_layout()
    _save(fig, out, "fig3_emergence")


def fig4(R, out, plt):
    """The primes as a clock, and their order budget."""
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
    P = R["primes"]
    a = ax[0]
    cl = P["clock"]; win = R["prime_windows"]
    mu_c = [math.log(r["N"]) for r in cl]
    a.plot([r["N"] for r in cl], [r["ESlnS"] for r in cl], "o", color=BLUE, ms=4, label="all primes to N")
    xw = [float(w["x"]) for w in win]
    a.plot(xw, [w["ESlnS"] for w in win], "s", color=GREEN, ms=3.5, label=r"windows $10^{18}$-$10^{30}$")
    allx = [r["N"] for r in cl] + xw
    a.plot(allx, [r["models"]["gallagher"] for r in cl] + [w["models"]["gallagher"] for w in win], "-", color=ORANGE, lw=1.2, label="Hardy-Littlewood (Gallagher) law")
    a.plot(allx, [r["models"]["geometric"] for r in cl] + [w["models"]["geometric"] for w in win], ":", color=GREY, lw=1.2, label="geometric (random)")
    a.axhline(1 - GAMMA, color=INK, ls="--", lw=1)
    a.text(1e6, 1 - GAMMA + 0.006, r"$1-\gamma$", fontsize=7)
    a.set_xscale("log"); a.set_ylim(0.2, 0.45)
    a.set_xlabel("height"); a.set_ylabel(r"$\mathbb{E}[S\ln S]$, so $N_T/\pi(N)\to e^{\gamma-1}$")
    a.legend(fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 0.0))
    a.set_ylim(0.12, 0.45)
    a.set_title("(a) primes as a clock", fontsize=7.6, loc="left")
    b = ax[1]
    qs = [3, 5, 7, 11, 13]
    cols = [BLUE, ORANGE, GREEN, PURPLE, RED]
    xs = [float(bb["x"]) for bb in P["budget"]]
    for q, c in zip(qs, cols):
        b.plot(xs, [bb[f"q{q}"]["kl_rate"] for bb in P["budget"]], "o-", color=c, ms=3.5, lw=1.2, label=f"q = {q}")
        b.axhline(math.log(q / (q - 1)), color=c, ls=":", lw=0.9)
    b.plot(xs, [bb["D_marginal"] for bb in P["budget"]], "s--", color=INK, ms=3.5, lw=1.2, label="single-gap deficit")
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xlabel("height x"); b.set_ylabel("nats per gap")
    b.set_ylim(0.012, 0.6)
    from matplotlib.ticker import FixedLocator, NullFormatter, FormatStrFormatter
    b.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.4]))
    b.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    b.yaxis.set_minor_formatter(NullFormatter())
    b.legend(fontsize=5.8, ncol=2, loc="lower right")
    b.set_title(r"(b) memory mod $q$ vs single gaps", fontsize=7.6, loc="left")
    c = ax[2]
    for blk, m in zip(P["llr"], ["o", "s"]):
        for model, col in (("marginal", GREY), ("marginal+residues", BLUE)):
            rows = [r for r in blk["rows"] if r["model"] == model]
            c.plot([r["n"] for r in rows], [r["accuracy"] for r in rows], m + "-", color=col, ms=3.5, lw=1.2,
                   label=f"{'single gaps' if model == 'marginal' else 'gaps + residues'}, {blk['x']}")
    c.axhline(0.9, color=INK, ls="--", lw=0.8)
    c.set_xscale("log", base=2); c.set_ylim(0.45, 1.02)
    c.set_xlabel("consecutive gaps seen"); c.set_ylabel("accuracy: primes vs random")
    c.legend(fontsize=6)
    c.set_title("(c) when arithmetic emerges", fontsize=7.6, loc="left")
    fig.tight_layout()
    _save(fig, out, "fig4_primes")


def numbers(R, out):
    m = {}
    av = R["arrow_vs_instant"]["rows"]
    m["SigmaArrow"] = f"{np.mean([r['Sigma_arrow90'] for r in av]):.2f}"
    m["SigmaTwo"] = f"{np.mean([r['Sigma_NT2'] for r in av]):.0f}"
    m["EqLimit"] = f"{R['counters']['eq_limit']:.3f}"
    cwa = R["curie_weiss"]
    cw = cwa.get("fits_small_eps") or {}
    cw = cw if cw.get("N4") and cw.get("Nkl") and cw.get("N2") else cwa["fits"]
    ls = [x for x in cwa.get("local_slopes", {}).get("Nkl", []) if x]
    m["CWlocal"] = f"{ls[0]:.3f}" if ls else "--"
    kr = [x for x in cwa.get("kl_over_twin", []) if x]
    m["KLratio"] = f"{kr[0]:.3f}" if kr else "--"
    m["CWfour"] = f"{cw['N4']['exponent']:.3f}({round(cw['N4']['se'] * 1000):d})"
    m["CWkl"] = f"{cw['Nkl']['exponent']:.3f}({round(cw['Nkl']['se'] * 1000):d})"
    sn = R["snr"]["percolation"]["fit"]
    m["PercSNR"] = f"{sn['exponent']:.2f}({round(sn['se'] * 100):d})"
    cl = R["primes"]["clock"][-1]
    m["ClockN"] = f"{cl['N']:.0e}".replace("e+0", r"\times10^{") + "}"
    m["ClockRatio"] = f"{cl['NT_over_pi']:.4f}"
    w = R["prime_windows"][-1]
    m["ESlnSthirty"] = f"{w['ESlnS']:.4f}"
    m["GalThirty"] = f"{w['models']['gallagher']:.4f}"
    b18 = [b for b in R["primes"]["budget"] if b["x"] == "1e18"]
    if b18:
        b = b18[0]
        m["DmargEighteen"] = f"{b['D_marginal']:.4f}"
        m["QthreeEighteen"] = f"{b['q3']['kl_rate']:.4f}"
        m["SumEighteen"] = f"{sum(b[f'q{q}']['kl_rate'] for q in (3, 5, 7, 11, 13)):.3f}"
    cos = R["cosmology"]
    m["logS"] = f"{cos['log10_S_dS']:.2f}"
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return m


def make(results, out):
    R = json.load(open(results))
    plt = _style()
    os.makedirs(out, exist_ok=True)
    fig1(R, out, plt); fig2(R, out, plt); fig3(R, out, plt); fig4(R, out, plt)
    tables(R, out)
    return numbers(R, out)


def _tab(cols, header, rows):
    s = "\\begin{tabular}{" + cols + "}\\toprule\n" + " & ".join(header) + "\\\\\\midrule\n"
    s += "\n".join(" & ".join(r) + "\\\\" for r in rows)
    return s + "\n\\bottomrule\\end{tabular}"


def tables(R, out):
    T = {}
    rows = []
    for r in R["counters"]["rows"]:
        if r["A"] in (1e2, 1e3, 1e4, 1e5):
            rows.append([f"{r['u']}", f"{r['A']:.0e}".replace("e+0", "e"), f"{r['Sigma']:.1f}", f"{r['NT']:.3f}", f"{r['asym']:.3f}",
                         f"{r['TUR']:.3f}", f"{r['KUR']:.2f}"])
    T["TableCounters"] = _tab("rrrrrrr", ["$u$", "$A$", "$\\Sigma$", "$N_T$ exact", "$u\\sqrt{A/2\\pi}$", "$\\sqrt{\\Sigma/4\\pi}$", "$\\sqrt{A/2\\pi}$"], rows)
    mc = R["counters"]["monte_carlo"]
    T["MCline"] = "; ".join(f"$u={m['u']}$, $A={m['A']:.0f}$: {m['NT_mc']:.3f} (s.e.\\ of $\\ln N_T$ {m['se_lnNT']:.3f}) vs exact {m['NT_exact']:.3f}" for m in mc) + "."
    rows = []
    for r in R["records"]["rows"]:
        rows.append([str(r["N"]), f"{r['p']}", f"{r['NT_classical']:.2f}", f"{r['classical_asym']:.2f}",
                     f"{r['NT_quantum']:.2f}" if "NT_quantum" in r else "--", f"{r['quantum_law']:.0f}" if "quantum_law" in r else "--"])
    T["TableRecords"] = _tab("rrrrrr", ["$N$", "$p$", "classical $N_T$", "$(N{+}1)e^{-h(p)/p}$", "quantum $e^E$", "$1+Np$"], rows)
    rows = [[str(r["n"]), f"{r['S_over_k']:.1f}", str(r["NT_records"]), f"{r['NT_state']:.4f}"] for r in R["records"]["cavity"]["rows"]]
    T["TableRecords"] += "\n\n\\medskip\\textit{Cavity, $x=26$}\\\\[2pt]" + _tab("rrrr", ["$n$", "$S/k_B$", "$N_T$ with records", "$N_T$ position only"], rows)
    rows = [[f"{r['eps']}", f"{r['sigma']:.5f}", str(r["n90"]), f"{r['Sigma90']:.3f}"] for r in R["arrow"]["rows"]]
    rows += [[f"counter $u={r['u']}$", "", "", f"arrow {r['Sigma_arrow90']:.2f}; $N_T=2$ at {r['Sigma_NT2']:.1f}"] for r in R["arrow_vs_instant"]["rows"]]
    T["TableArrow"] = _tab("rrrr", ["$\\varepsilon$", "$\\sigma$ per step", "$n^*$", "$n^*\\sigma$ (nats)"], rows)
    rows = []
    qs = (3, 5, 7, 11, 13)
    for b in R["primes"]["budget"]:
        rows.append([b["x"].replace("1e", "$10^{") + "}$", f"{b['gaps']:,}", f"{b['mean_gap']:.2f}", f"{b['D_marginal']:.4f}"] +
                    [f"{b[f'q{q}']['kl_rate']:.4f}" for q in qs] + [f"{sum(b[f'q{q}']['kl_rate'] for q in qs):.3f}"])
    rows.append(["limit", "", "", "0.0696"] + [f"{math.log(q / (q - 1)):.4f}" for q in qs] + [f"{sum(math.log(q / (q - 1)) for q in qs):.3f}"])
    T["TableBudget"] = _tab("rrrr" + "r" * 6, ["$x$", "gaps", "$\\bar g$", "$D_1$"] + [f"$r_{{{q}}}$" for q in qs] + ["$\\sum r_q$"], rows)
    rows = []
    for blk in R["primes"]["llr"]:
        for model in ("marginal", "marginal+residues"):
            rr = [r for r in blk["rows"] if r["model"] == model]
            rows.append([blk["x"].replace("1e", "$10^{") + "}$", "single gaps" if model == "marginal" else "gaps + residues"] + [f"{r['accuracy']:.3f}" for r in rr])
    ns = [r["n"] for r in R["primes"]["llr"][0]["rows"] if r["model"] == "marginal"]
    T["TableLLR"] = _tab("ll" + "r" * len(ns), ["$x$", "model"] + [f"$n={n}$" for n in ns], rows)
    rows = [[f"{r['N']:.0e}".replace("e+0", "e"), f"{r['pi']:,}", f"{r['NT']:.4g}", f"{r['NT_over_pi']:.4f}", f"{r['ESlnS']:.4f}", f"{r['models']['geometric']:.4f}", f"{r['models']['gallagher']:.4f}"] for r in R["primes"]["clock"]]
    rows += [[w["x"], "window", "", "", f"{w['ESlnS']:.4f}", f"{w['models']['geometric']:.4f}", f"{w['models']['gallagher']:.4f}"] for w in R["prime_windows"]]
    T["TableClock"] = _tab("rrrrrrr", ["$N$ or $x$", "$\\pi(N)$", "$N_T$", "$N_T/\\pi(N)$", "$\\mathbb E[S\\ln S]$", "geometric", "Gallagher"], rows)
    cwf = R["curie_weiss"].get("fits_small_eps") or {}
    cwf = cwf if cwf.get("N2") else R["curie_weiss"]["fits"]
    T["CWtwo"] = f"${cwf['N2']['exponent']:.3f}({round(cwf['N2']['se'] * 1000):d})$"
    with open(os.path.join(out, "table.tex"), "w") as f:
        for k, v in T.items():
            f.write(f"\\newcommand{{\\{k}}}{{%\n{v}}}\n")
