"""Figures for study QC (quantum coherence and the time count).

Run: python -m nprime.qcoherence_figs --res DIR_WITH_QC_JSON --out FIGDIR
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#888888"


def harmonic(n):
    return sum(1.0 / k for k in range(1, n + 1))


def make(R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.4))

    # (a) time count of a d-level clock: classical vs quantum
    a = ax[0, 0]
    C = R["P5_classical"]
    best = {}
    for key in ("free", "ladder", "smooth"):
        for r in C[key]:
            best[r["d"]] = max(best.get(r["d"], -1), r["I"])
    ds = np.array(sorted(best))
    a.plot(ds, [best[d] for d in ds], "o-", color=BLUE, label="best classical $d$-state chain")
    eq = C["equal"]
    a.plot([r["d"] for r in eq], [r["I"] for r in eq], "s--", color=BLUE, alpha=0.5, ms=4,
           label="equal-rate ladder")
    dd = np.geomspace(2, 16384, 60)
    a.plot(dd, np.log(dd), color=GREY, lw=1, label=r"Holevo $\ln d$")
    rows = R["P4_cstar"]["rows"]
    a.plot([r["d"] for r in rows], [math.log(r["d"]) - r["loss"] for r in rows], "o-", color=RED, ms=3,
           label="quantum, best state + phase reading")
    a.plot(dd, 0.5 * np.log(dd / (2 * math.pi)), ":", color=BLUE, lw=1, label=r"$\frac{1}{2}\ln(d/2\pi)$")
    a.set_xscale("log")
    a.set_xlabel("dimension $d$ (levels or states)")
    a.set_ylabel(r"$\ln N_T$ (nats)")
    a.set_title("(a) Coherence doubles the logarithm")
    a.legend(fontsize=7.5, loc="upper left")

    # (b) share per nat of excess entropy
    b = ax[0, 1]
    W = R["P7_shares"]["quantum_weak"]
    for d, col in ((2, RED), (3, ORANGE), (4, GREEN)):
        rr = [r for r in W if r["d"] == d]
        b.plot([r["Q"] for r in rr], [r["share"] for r in rr], "o-", color=col, label=f"quantum, d={d}")
    cb = R["P7_shares"]["classical_best"]
    for i, (d, v) in enumerate(sorted(cb.items(), key=lambda x: int(x[0]))):
        b.axhline(v, color=BLUE, lw=1, ls=["-", "--", ":"][i % 3], label=f"best classical, d={d}")
    b.axhspan(0.39, 0.53, color=GREY, alpha=0.15, label="TT2 random quantum (0.39-0.53)")
    b.set_xscale("log")
    b.set_ylim(0, 1.05)
    b.set_xlabel(r"quality $Q=\omega/\gamma$ (coherent oscillations per damping time)")
    b.set_ylabel(r"$\chi_T\,/\,D(\rho_0\Vert\sigma)$, best window")
    b.set_title("(b) Instants per nat of excess entropy")
    b.legend(fontsize=7, loc="center right")

    # (c) best-state loss
    c = ax[1, 0]
    P4 = R["P4_cstar"]
    xs = [r["d"] for r in P4["rows"]]
    c.plot(xs, [r["loss"] for r in P4["rows"]], "o-", color=RED, ms=3, label="best state, phase reading")
    c.plot(xs, [r["flat_loss"] for r in P4["rows"]], "s-", color=ORANGE, ms=3, label="flat state (exact)")
    c.axhline(P4["cstar"], color=RED, lw=0.8, ls="--", label=f"$c^*={P4['cstar']:.6f}$")
    c.axhline(P4["flat_limit"], color=ORANGE, lw=0.8, ls="--", label=r"$2-2\gamma$")
    c.axhline(P4["lower_bound_hirschman"], color=GREY, lw=0.8, ls=":", label=r"Hirschman bound $1-\ln2$")
    c.set_xscale("log")
    c.set_xlabel("$d$")
    c.set_ylabel(r"loss $\ln d-\ln N_T$ (nats)")
    c.set_title("(c) The best clock state")
    c.legend(fontsize=7.5)

    # (d) hardware
    e = ax[1, 1]
    H = R.get("P8_hardware")
    if H:
        q = np.array([r["share_q"] for r in H["rows"]])
        cl = np.array([r["share_cl"] for r in H["rows"]])
        bins = np.linspace(0, max(q.max(), 0.8) * 1.02, 60)
        e.hist(cl, bins=bins, color=BLUE, alpha=0.8, label="best classical two-state chain, same fixed point")
        e.hist(q, bins=bins, color=GREEN, alpha=0.7, label="qubit clock with its calibrated T1, T2")
        e.set_xlabel(r"instants per nat, $\chi_T/D(\rho_0\Vert\sigma)$")
        e.set_ylabel("qubits")
        e.set_yscale("log")
        e.set_title(f"(d) {H['n_qubits']} IBM qubits: {H['beats_classical']} above the classical ceiling")
        e.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"qc_panels.{ext}"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--numbers", default=None)
    a = ap.parse_args()
    R = json.load(open(os.path.join(a.res, "QC_quantum_coherence.json")))
    make(R, a.out)
    if a.numbers:
        write_numbers(R, a.numbers)



def write_numbers(R, path):
    """LaTeX macros with every number quoted in the paper."""
    P4, P6, P7 = R["P4_cstar"], R["P6_split"], R["P7_shares"]
    C = R["P5_classical"]
    best = {}
    for key in ("free", "ladder", "smooth"):
        for r in C[key]:
            best[r["d"]] = max(best.get(r["d"], -1), r["I"])
    dmax_cl = max(best)
    flat = [r for r in R["P3_global"] if r["state"] == "flat"]
    bst = [r for r in R["P3_global"] if r["state"] == "best"]
    povm = R["P3_povm"]
    loc_flat = [r for r in R["P2_local"] if r["state"] == "flat"]
    loc_best = [r for r in R["P2_local"] if r["state"] == "best"]
    H = R.get("P8_hardware", {})
    W = {(r["d"], r["Q"]): r["share"] for r in P7["quantum_weak"]}
    m = {
        "QCcstar": f"{P4['cstar']:.6f}", "QCcstarErr": f"{P4['cstar_err']:.0e}".replace("e-0", "\\times10^{-") + "}",
        "QCdBig": str(max(r["d"] for r in P4["rows"])),
        "QCkaiser": f"{R['P4_windows']['kaiser_2.5']:.4f}", "QCsine": f"{R['P4_windows']['sine']:.4f}",
        "QCflatDmax": str(max(r["d"] for r in flat)), "QCbestDmax": str(max(r["d"] for r in bst)),
        "QCgapMax": f"{max(max(r['max_gap'] for r in flat), max(r['max_gap'] for r in bst)):.1e}",
        "QCpovmDs": ",".join(str(r["d"]) for r in povm), "QCpovmExcess": f"{max(r['excess'] for r in povm):.1e}",
        "QClocDmax": str(max(r["d"] for r in loc_flat)), "QClocBestDmax": str(max(r["d"] for r in loc_best) if loc_best else 0),
        "QClocBestTop": f"{max(r['top'][3] for r in loc_best):.3f}" if loc_best else "",
        "QCclDmax": str(dmax_cl), "QCclAtMax": f"{best[dmax_cl]:.3f}",
        "QCclOffset": f"{best[dmax_cl] - 0.5 * math.log(dmax_cl):.2f}",
        "QCqAtMax": f"{math.log(dmax_cl) - [r['loss'] for r in P4['rows'] if r['d'] == dmax_cl][0]:.3f}" if dmax_cl in [r['d'] for r in P4['rows']] else "",
        "QCsplitN": str(P6["n"]), "QCsplitViol": str(P6["violations_initial_bound"]),
        "QCsplitMin": f"{P6['min_margin_initial']:.3f}", "QCncN": str(P6["noncovariant_n"]),
        "QCncViol": str(P6["noncovariant_violations"]),
        "QCshareQten": f"{W.get((2, 10), 0):.2f}", "QCshareQhund": f"{W.get((2, 100), 0):.2f}",
        "QCshareQk": f"{W.get((2, 1000), 0):.3f}",
        "QCclShareTwo": f"{P7['classical_best']['2']:.3f}", "QCclShareThree": f"{P7['classical_best']['3']:.3f}",
        "QCclShareFour": f"{P7['classical_best']['4']:.3f}",
    }
    if H:
        m.update({"QChwN": f"{H['n_qubits']:,}".replace(",", "{,}"), "QChwB": str(H["n_backends"]),
                  "QChwBeat": f"{H['beats_classical']:,}".replace(",", "{,}"),
                  "QChwRatio": f"{H['ratio_median']:.1f}", "QChwRmin": f"{H['ratio_min']:.1f}",
                  "QChwRmax": f"{H['ratio_max']:.1f}", "QChwShareQ": f"{H['share_q_median']:.2f}",
                  "QChwShareC": f"{H['share_cl_median']:.3f}", "QChwPer": f"{int(H['periods_min']):,}".replace(",", "{,}"),
                  "QChwClip": str(H["t2_clipped"])})
    ch = R.get("P7_chains", [])
    if ch:
        lines = ["\\begin{table}[h]\\centering\\small",
                 "\\begin{tabular}{rrcccc}\\toprule",
                 "$N$ & $\\gamma$ & $\\chi_T$ quantum & $\\chi_T$ coherence removed & $C_r(\\rho_0)$ & share $\\chi_T/D$\\\\\\midrule"]
        keys = sorted({(r["n"], r["gamma"]) for r in ch})
        for n, g in keys:
            rr = [r for r in ch if r["n"] == n and r["gamma"] == g]
            mean = lambda k: float(np.mean([r[k] for r in rr if r[k] is not None]))
            lines.append(f"{n} & {g:g} & {mean('chi_quantum'):.3f} & {mean('chi_dephased'):.3f} & {mean('C0'):.3f} & {mean('share'):.3f}\\\\")
        lines += ["\\bottomrule\\end{tabular}",
                  "\\caption{XXZ chains, mean over N\\'eel, domain-wall and uniform-superposition starts; best of four windows.}",
                  "\\label{tab:chains}\\end{table}"]
        open(os.path.join(os.path.dirname(path), "chains_table.tex"), "w").write("\n".join(lines) + "\n")
    with open(path, "w") as f:
        f.write("% generated by nprime.qcoherence_figs.write_numbers from QC_quantum_coherence.json\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return m


if __name__ == "__main__":
    main()
