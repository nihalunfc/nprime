"""Figures and numbers.tex for the Study OL paper (origin of life as a one-nat onset).

    nprime life-onset-paper --results docs/results/OL_life_onset.json --out docs/paper/life-onset
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import life_onset as lo

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a"
COL_N = {6: GREEN, 7: BLUE, 8: ORANGE}
COL_S = {2.0: GREEN, 10.0: BLUE, 100.0: ORANGE}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def fig_replicators(r, out):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axs[0]
    for L, ls in ((64, ":"), (256, "--"), (1024, "-")):
        rr = sorted([x for x in r["B_C"] if x["sigma"] == 10.0 and x["L"] == L], key=lambda x: x["eps"])
        ax.plot([x["eps"] for x in rr], [max(x["C"], 1e-4) for x in rr], ls, color=BLUE, label=f"L = {L}")
    ax.axhline(1, color=RED, lw=1); ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yscale("log"); ax.set_ylim(1e-4, 20)
    ax.set_xlabel("ε = 1 − uL / ln σ   (ε > 0: copies keep the master)"); ax.set_ylabel("collective information C (nats)")
    ax.set_title("Replicators (σ = 10): one nat only just inside the threshold", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8); _style(ax)
    ax = axs[1]
    allr = r["B_Lstar"] + r["amendment_E"]["E3_Lstar"]
    for s in (2.0, 10.0, 100.0):
        rr = sorted([x for x in allr if x["sigma"] == s and x["Lstar"]], key=lambda x: x["eps"])
        ax.plot([x["eps"] for x in rr], [x["Lstar"] for x in rr], "o-", ms=3.5, color=COL_S[s], label=f"σ = {s:g}")
    e = np.array([0.003, 0.3])
    ax.plot(e, 1.6 / e, color=GREY, lw=1, ls="--", label="slope −1 (first order)")
    ax.plot(e, 0.05 / e ** 2, color=GREY, lw=1, ls=":", label="slope −2 (mean-field)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("distance from the error threshold ε"); ax.set_ylabel("twin one-nat length L* (sites)")
    ax.set_title("Onset size of template replication", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5); _style(ax)
    ax = axs[2]
    for s in (2.0, 10.0, 100.0):
        rr = [x for x in r["amendment_E"]["E4_eps0"] if x["sigma"] == s]
        rr2 = []
        for L in lo.B_L:
            cands = [x["C"] for x in r["B_C"] if x["sigma"] == s and x["L"] == L]
            rr2.append(max(cands))
        ax.plot(lo.B_L, rr2, "o-", ms=3.5, color=COL_S[s], label=f"σ = {s:g}, peak C")
    ax.axhline(1, color=RED, lw=1)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("sequence length L"); ax.set_ylabel("largest C over ε (nats)")
    ax.set_title("Weak selection: grade grows like L; strong: bounded", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8); _style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ol_replicators.pdf")); fig.savefig(os.path.join(out, "ol_replicators.png"), dpi=150)
    plt.close(fig)


def _median_curve(grid, n):
    return [float(np.median([x["C"] for x in grid if x["n"] == n and x["f"] == f])) for f in lo.A_GRID_F]


def fig_chemistry(r, out):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axs[0]
    for conv, rows, ls in (("each direction", r["A1"], "-"), ("reversible pair (Hordijk–Steel)", r["amendment_E"]["E1_A1_pair"], "--")):
        for n in (6, 8, 10):
            rr = [x for x in rows if x["n"] == n]
            ax.plot([x["f"] for x in rr], [x["p_raf"] for x in rr], ls, color={6: GREEN, 8: ORANGE, 10: RED}[n],
                    label=f"n = {n}, {conv}" if n in (6, 10) or ls == "-" else None)
    ax.axhline(0.5, color=GREY, lw=0.8)
    ax.set_xlabel("catalysis level f"); ax.set_ylabel("P(network holds a RAF)")
    ax.set_title("Structure: when a self-sustaining set exists", fontsize=9.5)
    ax.legend(frameon=False, fontsize=6.8); _style(ax)
    for ax, key, title in ((axs[1], None, "Pre-registered chemistry (δ = 0.2): never ignites"),
                           (axs[2], "0.05", "Slower outflow (δ = 0.05): one nat in the ignition window")):
        grid = r["A_grid"] if key is None else r["amendment_E"]["E2"][key]["grid"]
        for n in (6, 7, 8):
            ax.plot(lo.A_GRID_F, np.maximum(_median_curve(grid, n), 1e-3), "o-", ms=3.5, color=COL_N[n], label=f"n = {n}")
            fr = r["verdicts"]["A1_f_raf"][str(n)]
            ax.axvline(fr, color=COL_N[n], lw=0.8, ls=":")
        ax.axhline(1, color=RED, lw=1)
        ax.set_yscale("log"); ax.set_ylim(1e-3, 300)
        ax.set_xlabel("catalysis level f (dotted: RAF onset f_RAF)"); ax.set_ylabel("median C over 12 networks (nats)")
        ax.set_title(title, fontsize=9.5); ax.legend(frameon=False, fontsize=8); _style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ol_chemistry.pdf")); fig.savefig(os.path.join(out, "ol_chemistry.png"), dpi=150)
    plt.close(fig)


def fig_traces(r, out):
    p = dict(lo.A_PARAMS); p["delta"] = 0.05
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1]))
    for ax, (n, f), title in ((axs[0], (7, 3.0), "n = 7, f = 3: dead chemistry, then ignition"),
                              (axs[1], (8, 4.0), "n = 8, f = 4: ignition at step ~1,500")):
        g = [x for x in r["amendment_E"]["E2"]["0.05"]["grid"] if x["n"] == n and x["f"] == f]
        best = max(g, key=lambda x: x["C"])
        net = lo.polymer_network(n)
        rng = np.random.default_rng(10_000 * n + int(round(f * 100)) * 100 + best["k"])
        ptr, cat = lo.random_catalysis(net[0], len(net[2]), f, rng)
        X = lo.simulate(net, ptr, cat, p["burn"] + p["steps"], seed=int(rng.integers(1 << 30)), p=p)[p["burn"]:]
        phi = X[:, ~net[1]].sum(1)
        ax.plot(phi, color=BLUE, lw=0.5)
        ax.set_xlabel("step"); ax.set_ylabel("molecules present φ")
        ax.set_title(f"{title} (C = {best['C']:.1f} nats)", fontsize=9.5); _style(ax)
    ax = axs[2]
    for s in (2.0, 10.0, 100.0):
        rr = r["verdicts"]["B3"]["per_sigma"][str(s)]
        ax.bar([f"σ={s:g}\nkeeps", f"σ={s:g}\nmelts"], [rr["NT_ordered"], rr["NT_past"]], color=[GREEN, ORANGE])
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_ylabel("time count N_T over 200 generations"); ax.set_title("A replicator that keeps its sequence\ntells almost no instants apart", fontsize=9.5)
    ax.tick_params(axis="x", labelsize=7); _style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ol_traces.pdf")); fig.savefig(os.path.join(out, "ol_traces.png"), dpi=150)
    plt.close(fig)


def numbers(r, out):
    v = r["verdicts"]; am = r["amendment_E"]
    e2 = am["E2"]["0.05"]
    d = {}
    for n in ("6", "7", "8", "9", "10"):
        d[f"fraf{['six','seven','eight','nine','ten'][int(n)-6]}"] = f"{v['A1_f_raf'][n]:.2f}"
        d[f"fpair{['six','seven','eight','nine','ten'][int(n)-6]}"] = f"{am['E1_f_raf_pair'][n]:.2f}"
    d["atwoRaf"] = f"{100*e2['A2']['frac_raf_C_ge_1']:.0f}"
    d["atwoNoraf"] = f"{100*e2['A2']['frac_noraf_C_lt_1']:.0f}"
    for n, w in (("6", "six"), ("7", "seven"), ("8", "eight")):
        fc = e2["A3"]["f_C"][n]
        d[f"fC{w}"] = f"{fc:.2f}" if fc else "none"
    for s, w in (("2.0", "two"), ("10.0", "ten"), ("100.0", "hundred")):
        d[f"btwoExp{w}"] = f"{v['B2']['per_sigma'][s]['exponent']:.2f}"
        d[f"ethreeExp{w}"] = f"{am['E3'][s]['exponent']:.2f}"
        d[f"bthreeKeep{w}"] = f"{v['B3']['per_sigma'][s]['NT_ordered']:.4f}"
        d[f"bthreeMelt{w}"] = f"{v['B3']['per_sigma'][s]['NT_past']:.2f}"
        d[f"boneMax{w}"] = f"{v['B1']['per_sigma'][s]['max_C_ordered']:.2f}"
    dd = [x for x in r["A_grid"] if "dead_robust_central" in x]
    d["deadN"] = str(len(dd))
    d["deadDec"] = f"{100*np.mean([x['dead_robust_decentral'] for x in dd]):.1f}"
    d["deadCen"] = f"{100*np.mean([x['dead_robust_central'] for x in dd]):.1f}"
    d["deadDecE"] = f"{100*np.mean([x['dead_robust_decentral'] for x in e2['grid'] if 'dead_robust_central' in x]):.1f}"
    d["deadCenE"] = f"{100*np.mean([x['dead_robust_central'] for x in e2['grid'] if 'dead_robust_central' in x]):.1f}"
    d["deadCdec"] = f"{np.median([x['C'] for x in e2['grid'] if 'dead_robust_central' in x]):.2f}"
    d["deadCcen"] = f"{np.median([x['dead_C_central'] for x in e2['grid'] if 'dead_robust_central' in x]):.2f}"
    ps = r.get("posthoc_split", [])
    d["splitN"] = str(len(ps))
    d["splitIgn"] = str(sum(x["ignition_step"] is not None for x in ps))
    a = [x["C_after"] for x in ps if "C_after" in x]; b = [x["C_before"] for x in ps if "C_before" in x]
    d["splitAfterN"] = str(len(a)); d["splitAfterMed"] = f"{np.median(a):.2f}"; d["splitAfterOne"] = str(sum(x >= 1 for x in a))
    d["splitBeforeN"] = str(len(b)); d["splitBeforeMed"] = f"{np.median(b):.2f}"; d["splitBeforeOne"] = str(sum(x >= 1 for x in b))
    with open(os.path.join(out, "numbers.tex"), "w") as fh:
        for k, val in d.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{val}}}\n")
    return d


def run(results, out):
    os.makedirs(out, exist_ok=True)
    with open(results) as fh:
        r = json.load(fh)
    fig_replicators(r, out); fig_chemistry(r, out); fig_traces(r, out)
    return numbers(r, out)


if __name__ == "__main__":
    import sys
    print(run(sys.argv[1], sys.argv[2]))
