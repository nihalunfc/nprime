"""Numbers and tables for the Navier-Stokes probe paper (docs/paper/navier-stokes).

    python -m nprime.ns_paper RESULTS_DIR   -> writes numbers.tex, *_table.tex, copies figures
"""
from __future__ import annotations
import json, math, os, shutil, sys

PAPER = os.path.join(os.path.dirname(__file__), "..", "docs", "paper", "navier-stokes")


def _f(x, d=2):
    return f"{x:.{d}f}"


def onset_text(R):
    rows = list(R["chk"].values()) + [e for e in R["gclm"].values() if e["nu"] > 0]
    by = {}
    for e in rows:
        by.setdefault(e["a"], set()).add(e["status"] == "wstop")
    stopped = [a for a, s in by.items() if s == {False}]
    blown = [a for a, s in by.items() if s == {True}]
    lo = max(a for a in stopped if a < min(blown)) if stopped and blown else None
    hi = min(blown) if blown else None
    return lo, hi


def write(results_dir, paper=PAPER):
    R = json.load(open(os.path.join(results_dir, "results.json")))
    G = R["gclm"]; H = R["hl"]; ha = R["hl_arrest"]; tg = R.get("tg_scaling", {})
    g = lambda a: G[f"gclm_{a:g}_0_16384"]["fit"]
    hinv = H["hl_0_16384"]["fit"]
    best = {}
    for e in H.values():
        if e["nu"] > 0 and (e["nu"] not in best or e["N"] > best[e["nu"]]["N"]):
            best[e["nu"]] = e
    nus = sorted(best)
    q = ha["q_measured"]
    qB = 1 / (2 * 2.92 - 1)
    # nu needed for W_peak = 1000 from fit through the geometric centre
    import numpy as np
    x = np.log([1 / n for n in nus]); y = np.log([best[n]["wpk"] for n in nus])
    c = y.mean() - q * x.mean()
    nu1000 = -(math.log(1000) - c) / q / math.log(10)
    lo, hi = onset_text(R)
    chk = R["chk"]
    def tconv(a, nu):
        es = sorted([e for e in chk.values() if e["a"] == a and e["nu"] == nu and e["status"] == "wstop"], key=lambda e: e["N"])
        return ", ".join(f"{e['t_end']:.5f}" for e in es)
    tgr = sorted(R["tg"].values(), key=lambda e: (e["nu"] == 0, -(e["nu"] or 0)))
    m = {
        "HLgamma": _f(hinv["gamma"], 1), "HLcw": _f(hinv["c_w"]), "HLcl": _f(hinv["c_l"]), "HLT": _f(hinv["T"], 3),
        "HLq": _f(q, 3), "HLqpredA": _f(ha["q_predicted"], 3), "HLqpredB": _f(qB, 3), "HLrtwo": _f(ha["r2"], 4),
        "HLqth": _f(ha["q_theta"], 2), "HLdecades": f"{math.log10(max(nus) / min(nus)):.0f}",
        "HLfactor": _f(10 ** q, 2), "HLnumin": f"10^{{{math.log10(min(nus)):.1f}}}".replace(".0}", "}"),
        "HLnuthousand": f"{{{nu1000:.0f}}}", "HLell": _f(ha["ell_exponent"], 2),
        "HLellpredA": _f(hinv["gamma"] / (2 * hinv["gamma"] - 1), 2), "HLellpredB": _f(2.92 / (2 * 2.92 - 1), 2),
        "HLSslope": _f(ha["S_slope"], 2), "HLSpred": _f(ha["S_slope_predicted"], 2),
        "HLtable": "; ".join(f"$\\nu={n:.0e}$: $W_{{\\rm peak}}={best[n]['wpk']:.2f}$".replace("e-0", "\\times10^{-").replace("$: $W", "}$: $W") for n in nus),
        "GgammaZero": _f(g(0.0)["gamma"]), "GgammaQ": _f(g(0.25)["gamma"]), "GgammaMone": _f(g(-1.0)["gamma"]),
        "GgammaMhalf": _f(g(-0.5)["gamma"]),
        "Onset": f"$a={lo:g}$ (viscosity stops the growth) and $a={hi:g}$ (blow-up survives)" if lo is not None and hi is not None else "--",
        "ConvA": tconv(0.0, 1e-3), "ConvB": tconv(0.25, 1e-2),
        "OnsetPa": _f(R["gclm_onset"]["0.001"]["p"], 2), "OnsetPb": _f(R["gclm_onset"]["0.003"]["p"], 2),
        "OnsetRtwo": _f(min(R["gclm_onset"]["0.001"]["r2"], R["gclm_onset"]["0.003"]["r2"]), 4),
        "ArrLo": _f(min(e["q_measured"] / e["q_predicted"] for e in R["gclm_arrest"]), 2),
        "ArrHi": _f(max(e["q_measured"] / e["q_predicted"] for e in R["gclm_arrest"]), 2),
        "ArrQneg": _f([e for e in R["gclm_arrest"] if e["a"] == max(x["a"] for x in R["gclm_arrest"])][0]["q_measured"], 2),
        "TGSslope": _f(tg.get("S_slope", float("nan")), 2),
        "TGdexp": _f(tg.get("delta_exponent") or float("nan"), 2),
        "TGdruns": ", ".join(f"{r:.0f}" for r in sorted(tg.get("delta_runs", []))),
        "TGepsmax": f"{[2 * e['nu'] * e['Zmax'] for e in R['tg'].values() if e['nu'] and abs(1 / e['nu'] - 1600) < 1][0]:.4f}",
    }
    with open(os.path.join(paper, "numbers.tex"), "w") as f:
        for k, v in m.items():
            f.write(f"\\newcommand{{\\num{k}}}{{{v}}}\n")
    # gclm table
    A = sorted({e["a"] for e in G.values()})
    lines = [r"\begin{table}[t]\centering\small", r"\caption{Generalised CLM family. Inviscid exponents (fit on the last 30\% of the run) and the highest vorticity reached with viscosity ($\dagger$: passed $10^5$, blow-up).}\label{tab:gclm}",
             r"\begin{tabular}{rrrrrrrr}\toprule", r"$a$ & $c_\omega$ & $c_\ell$ & $\gamma$ & margin & $\nu=10^{-2}$ & $3\times10^{-3}$ & $10^{-3}$\\\midrule"]
    for a in A:
        e = G.get(f"gclm_{a:g}_0_16384")
        if not e or a == 1.0:
            continue
        f_ = e.get("fit")
        vis = []
        for nu, N in ((1e-2, 4096), (3e-3, 4096), (1e-3, 8192)):
            v = G.get(f"gclm_{a:g}_{nu:g}_{N}")
            vis.append("--" if not v else (r"$\dagger$" if v["status"] == "wstop" else
                       f"{v['wpk']:.1f}" + ("*" if v["tpk"] > 0.98 * v["t_end"] else "")))
        ex = (f"{f_['c_w']:.2f} & {f_['c_l']:.2f} & {f_['gamma']:.2f} & {f_['margin']:+.2f}" if f_ else
              r"\multicolumn{4}{c}{no blow-up by $t=6$}")
        lines.append(f"{a:g} & " + ex + " & " + " & ".join(vis) + r"\\")
    lines += [r"\bottomrule\end{tabular}", r"\par\smallskip\footnotesize At $a=1$ the initial datum $-\sin x$ is an exact steady state of the De~Gregorio equation and nothing happens. *: still growing when the run ended at $t=6$.", r"\end{table}"]
    open(os.path.join(paper, "gclm_table.tex"), "w").write("\n".join(lines) + "\n")
    # onset table
    rows = sorted(chk.values(), key=lambda e: (e["a"], -e["nu"], e["N"]))
    L = [r"\begin{table}[h]\centering\small", r"\caption{Viscous runs near the switch and grid-refinement checks: outcome, time at stop, highest vorticity reached, smallest width. ``blow-up'' = passed $10^4$.}\label{tab:onset}",
         r"\begin{tabular}{rrrlrrr}\toprule", r"$a$ & $\nu$ & $N$ & outcome & $t_{\rm stop}$ & $W_{\rm peak}$ & $\ell_{\min}$\\\midrule"]
    for e in rows:
        L.append(f"{e['a']:g} & {e['nu']:.0e} & {e['N']} & {'blow-up' if e['status'] == 'wstop' else 'stopped'} & {e['t_end']:.4f} & {e['wpk']:.4g} & {e['ellmin']:.2e}\\\\")
    L += [r"\bottomrule\end{tabular}\end{table}"]
    open(os.path.join(paper, "onset_table.tex"), "w").write("\n".join(L) + "\n")
    # arrest table
    L = [r"\begin{table}[h]\centering\small", r"\caption{Arrest exponent in the CLM family for $a<0$: measured $q$ in $W_{\rm peak}\propto\nu^{-q}$ against $1/(2\gamma-1)$.}\label{tab:arrest}",
         r"\begin{tabular}{rrrrr}\toprule", r"$a$ & $\gamma$ & $q$ predicted & $q$ measured & $\nu$ values\\\midrule"]
    for e in R["gclm_arrest"]:
        L.append(f"{e['a']:g} & {e['gamma']:.2f} & {e['q_predicted']:.3f} & {e['q_measured']:.3f} & " + ", ".join(f"{n:g}" for n in e["nus"]) + r"\\")
    L += [r"\bottomrule\end{tabular}\end{table}"]
    open(os.path.join(paper, "arrest_table.tex"), "w").write("\n".join(L) + "\n")
    # TG table
    T = [r"\begin{table}[h]\centering\small", r"\caption{Taylor--Green vortex. $\delta_{\min}k_{\max}<1$ marks an under-resolved run.}\label{tab:tg}",
         r"\begin{tabular}{rrrrrrr}\toprule", r"$Re$ & grid & $Z_{\max}$ & $t(Z_{\max})$ & $\|\omega\|_{\infty,\max}$ & $\delta_{\min}$ & $\delta_{\min}k_{\max}$ & $S_{\max}$\\\midrule"]
    T[2] = r"\begin{tabular}{rrrrrrrr}\toprule"
    for e in tgr:
        re = "$\\infty$" if not e["nu"] else f"{1 / e['nu']:.0f}"
        dm = "--" if e["delta_min"] is None else f"{e['delta_min']:.4f}"
        dk = "--" if e["kmax_delta_min"] is None else f"{e['kmax_delta_min']:.2f}"
        T.append(f"{re} & ${e['N']}^3$ & {e['Zmax']:.3f} & {e['tZmax']:.1f} & {e['winfmax']:.2f} & {dm} & {dk} & {e['Smax']:.2f}\\\\")
    T += [r"\bottomrule\end{tabular}\end{table}"]
    open(os.path.join(paper, "tg_table.tex"), "w").write("\n".join(T) + "\n")
    os.makedirs(os.path.join(paper, "figs"), exist_ok=True)
    for fn in os.listdir(results_dir):
        if fn.startswith("ns0") and fn.endswith(".jpg"):
            shutil.copy(os.path.join(results_dir, fn), os.path.join(paper, "figs", fn))
    return m


if __name__ == "__main__":
    print(write(sys.argv[1]))
