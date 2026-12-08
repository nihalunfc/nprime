"""Numbers, table and figures for the G1 paper (docs/paper/emergence-theory) from `nprime emergence-theory`."""
from __future__ import annotations

import json
import math
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"


def _f(x, d=3):
    return f"{x:.{d}f}"


def numbers(r):
    led = r["ledger"]["rows"]
    lo = min(led, key=lambda x: x["T"])
    tc = min(led, key=lambda x: abs(x["T"] - 2.269))
    hi = min(led, key=lambda x: abs(x["T"] - 4.0))
    g = r["grades"]
    on = g["onset"]
    h = r["hierarchy"]
    big = max(h["blocks"], key=lambda b: b["n"])
    ons = [o for o in h["onset"] if o["Kstar_eps2"]]
    best = {}
    for o in ons:                                   # smallest eps2 per n
        if o["n"] not in best or o["eps2"] < best[o["n"]]["eps2"]:
            best[o["n"]] = o
    nmax = max(best)
    # level-2 onset: linear extrapolation K* eps^2 = c (1 + a eps) from the three smallest eps2, per n
    ext = {}
    for nn in sorted({o["n"] for o in ons}):
        oo = sorted([o for o in ons if o["n"] == nn], key=lambda o: o["eps2"])[:3]
        A = np.vstack([[o["eps2"] for o in oo], np.ones(len(oo))]).T
        c = np.linalg.lstsq(A, [o["Kstar_eps2"] for o in oo], rcond=None)[0]
        ext[nn] = (float(c[1]), oo[0]["pred"])
    k = r["kuramoto"]
    p = r["percolation"]
    Ncrit = g["N"][-1]
    Ccrit = g["grades"]["critical"]["C"][-1]
    d = {
        "LedgerTlo": _f(lo["T"], 1), "LedgerTClo": _f(lo["TC"], 2), "LedgerRHSlo": _f(lo["ledger_rhs"], 2),
        "LedgerTCc": _f(tc["TC"], 2), "LedgerRHSc": _f(tc["ledger_rhs"], 2), "LedgerConeC": _f(tc["C1"][0], 2),
        "LedgerCtwoC": _f(tc["C2"], 2), "LedgerThi": _f(hi["T"], 0), "LedgerTChi": _f(hi["TC"], 2),
        "LedgerCdirHi": _f(hi["C_direct"], 2), "LedgerAllOK": "all" if all(x["ledger_ok"] for x in led) else "NOT all",
        "GradeBelowPred": _f(g["pred_below"]), "GradeBelowMeas": _f(g["measured_below"]),
        "GradeNmax": f"{Ncrit:,}".replace(",", "{,}"), "GradeCritExp": _f(g["crit_exponent"], 2),
        "GradeCritRatio": _f(Ccrit / math.sqrt(Ncrit), 3),
        "GradeRateMeas": _f(g["above_rate"], 4), "GradeRatePred": _f(g["pred_rate"], 4),
        "OnsetTwinExp": _f(on["exp_twin"], 2), "OnsetTwinSE": _f(on["se_twin"], 2),
        "OnsetTwinConst": _f(on["twin_const"][0], 3), "OnsetEpsMin": _f(on["eps"][0], 4),
        "OnsetShufMax": f"{int(max(x for x in on['shuffle'] if x))}",
        "PrecursorChi": _f(g["precursor_chi"], 2), "PrecursorEps": _f(g["precursor_eps"], 3),
        "HierJ": _f(h["J"], 1), "HierMstar": _f(h["mstar"], 4), "HierNmax": str(big["n"]),
        "HierGcRatio": _f(big["Gc"] / big["Gc_pred_hard"], 3), "HierLamMax": _f(big["lam"], 3),
        "HierDisGc": _f(h["disordered"][-1]["Gc"], 3),
        "HierOnsetN": str(nmax), "HierOnsetEps": _f(best[nmax]["eps2"], 3),
        "HierOnsetMeas": _f(best[nmax]["Kstar_eps2"], 3), "HierOnsetPred": _f(best[nmax]["pred"], 3),
        "HierOnsetLam": _f(best[nmax]["lam"], 3), "HierXonesq": _f(h["x1_check"]["lam2"], 4),
        "HierExtMaxErr": _f(100 * max(abs(a / b - 1) for a, b in ext.values()), 1),
        "HierExtN": ", ".join(f"{a:.3f}/{b:.3f}" for a, b in ext.values()),
        "HierCtwoSlope": _f(h["C2"]["C"][-1] / h["C2"]["K"][-1], 3),
        "KurM": str(k["M"]), "KurN": str(k["n"]), "KurDtwo": _f(k["D2"], 1),
        "PercM": str(p["M"]), "PercN": str(p["n"]),
    }
    # Kuramoto: below/above split of the collapse
    xs, ys = [], []
    for row in k["rows"]:
        for q in row["pts"]:
            xs.append(q["x"]), ys.append(q["R2"])
    xs, ys = np.array(xs), np.array(ys)
    d["KurRtwoBelow"] = _f(float(ys[xs < 0.8].mean()), 2) if (xs < 0.8).any() else "--"
    d["KurRtwoAbove"] = _f(float(ys[xs > 1.5].mean()), 2) if (xs > 1.5).any() else "--"
    pred = np.array([math.sqrt(max(0, 1 - 1 / x)) for x in xs])
    d["KurRMSabove"] = _f(float(np.sqrt(np.mean((ys[xs > 1.5] - pred[xs > 1.5]) ** 2))), 3) if (xs > 1.5).any() else "--"
    # crossing of R2 = 0.4 in renormalised x and in bare K2 / 2 D2, per K1
    cx, cb = [], []
    for row in k["rows"]:
        pts = row["pts"]
        for a, b in zip(pts, pts[1:]):
            if a["R2"] < 0.4 <= b["R2"]:
                f = (0.4 - a["R2"]) / (b["R2"] - a["R2"])
                cx.append(a["x"] + f * (b["x"] - a["x"]))
                cb.append((a["K2"] + f * (b["K2"] - a["K2"])) / (2 * k["D2"]))
                break
    d["KurCrossX"] = ", ".join(f"{v:.2f}" for v in cx)
    d["KurCrossBare"] = ", ".join(f"{v:.2f}" for v in cb)
    d["KurSpreadX"] = _f(max(cx) / min(cx), 1)
    d["KurSpreadBare"] = _f(max(cb) / min(cb), 1)
    d["KurPredBare"] = ", ".join(f"{1 / row['r1_pred'] ** 2:.2f}" for row in k["rows"])
    d["KurKones"] = ", ".join(f"{row['K1']:g}" for row in k["rows"])
    pe = [abs(q["R2"] - q["R2_pred"]) for row in p["rows"] for q in row["pts"] if q["mu"] >= 1.5]
    d["PercMAEabove"] = _f(float(np.mean(pe)), 3)
    pb = [q["R2"] for row in p["rows"] for q in row["pts"] if q["mu"] <= 0.6]
    d["PercBelow"] = _f(float(np.mean(pb)), 3)
    return d


def write_numbers(d, path):
    with open(path, "w") as f:
        f.write("% generated by `nprime emergence-theory-paper` -- do not edit\n")
        for k, v in d.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def figures(r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(out, exist_ok=True)

    # fig1: ledger
    led = r["ledger"]["rows"]
    T = [x["T"] for x in led]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    w = 0.6
    xs = np.arange(len(T))
    ax.bar(xs, [x["C1_sum"] for x in led], w, color=BLUE, label=r"level 1: $\sum_b C_b$ (four $2\times2$ blocks)")
    ax.bar(xs, [x["C2"] for x in led], w, bottom=[x["C1_sum"] for x in led], color=ORANGE, label=r"level 2: $C_{\rm global}$ (blocks shuffled)")
    ax.plot(xs, [x["TC"] for x in led], "k_", ms=22, mew=2, label=r"total correlation $TC(X)$")
    ax.axhline(1, color=GREY, lw=0.8, ls=":")
    ax.set_xticks(xs, [f"{t:g}" for t in T])
    ax.set_xlabel("temperature $T$ (4x4 Ising, exact)")
    ax.set_ylabel("nats")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "g1_ledger.pdf"))
    fig.savefig(os.path.join(out, "g1_ledger.png"), dpi=160)
    plt.close(fig)

    # fig2: grades + onset
    g = r["grades"]
    N = np.array(g["N"], float)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axs[0]
    for lab, col in (("below", BLUE), ("critical", GREEN), ("above", ORANGE)):
        ax.loglog(N, g["grades"][lab]["C"], color=col, label=f"K = {g['grades'][lab]['K']} ({lab})")
    ax.loglog(N, g["pred_rate"] * N, ls="--", color=ORANGE, lw=0.8)
    ax.loglog(N, 0.5854 * np.sqrt(N), ls="--", color=GREEN, lw=0.8)
    ax.axhline(g["pred_below"], ls="--", color=BLUE, lw=0.8)
    ax.axhline(1, color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("members $N$")
    ax.set_ylabel("collective information $C_N$ (nats)")
    ax.set_title("three grades (Curie-Weiss, exact)", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    ax = axs[1]
    on = g["onset"]
    e = np.array(on["eps"])
    tw = np.array([x if x else np.nan for x in on["twin"]], float)
    sh = np.array([x if x else np.nan for x in on["shuffle"]], float)
    ax.loglog(e, tw, "o-", color=ORANGE, ms=3, label="twin null (new phase)")
    ax.loglog(e, 0.8417 * e ** -2.0, "--", color=ORANGE, lw=0.8, label=r"$0.8417\,\varepsilon^{-2}$")
    ax.loglog(e, sh, "s-", color=BLUE, ms=3, label="shuffle null (structure)")
    ax.set_xlabel(r"distance from threshold $\varepsilon$")
    ax.set_ylabel(r"one-nat size $N^*$")
    ax.set_title("two questions, two onsets", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "g1_grades.pdf"))
    fig.savefig(os.path.join(out, "g1_grades.png"), dpi=160)
    plt.close(fig)

    # fig3: hierarchy
    h = r["hierarchy"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axs[0]
    n = np.array([b["n"] for b in h["blocks"]])
    ax.loglog(n, [b["Gc"] for b in h["blocks"]], "o-", color=ORANGE, ms=3, label=r"exact $G_c=n/\langle M_b^2\rangle$")
    ax.loglog(n, [b["Gc_pred_hard"] for b in h["blocks"]], "--", color=GREY, label=r"$1/(n\,m_1^{*2})$ (ordered blocks)")
    ax.set_xlabel("block size $n$")
    ax.set_ylabel("level-2 threshold $G_c$")
    ax.set_title(f"emergence lowers the next threshold (J = {h['J']})", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    ax = axs[1]
    cols = [BLUE, GREEN, ORANGE, RED]
    for i, nn in enumerate(sorted({o["n"] for o in h["onset"]})):
        oo = [o for o in h["onset"] if o["n"] == nn and o["Kstar_eps2"]]
        ax.semilogx([o["eps2"] for o in oo], [o["Kstar_eps2"] for o in oo], "o-", ms=3, color=cols[i % 4],
                    label=f"n = {nn} (lambda = {oo[0]['lam']:.2f})")
        ax.axhline(oo[0]["pred"], color=cols[i % 4], ls="--", lw=0.8)
    ax.axhline(0.8417, color="k", ls=":", lw=0.8)
    ax.set_xticks([0.025, 0.05, 0.1, 0.2], ["0.025", "0.05", "0.1", "0.2"])
    ax.minorticks_off()
    ax.set_xlabel(r"level-2 distance $\varepsilon_2$")
    ax.set_ylabel(r"$K^*\varepsilon_2^2$ (blocks)")
    ax.set_title(r"level-2 onset in blocks $\to 0.8417\,\lambda/2$", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "g1_hierarchy.pdf"))
    fig.savefig(os.path.join(out, "g1_hierarchy.png"), dpi=160)
    plt.close(fig)

    # fig4: Kuramoto + percolation collapses
    k = r["kuramoto"]
    p = r["percolation"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axs[0]
    for i, row in enumerate(k["rows"]):
        ax.plot([q["K2"] / (2 * k["D2"]) for q in row["pts"]], [q["R2"] for q in row["pts"]], "o:", ms=3,
                color=cols[i % 4], alpha=0.35)
        ax.plot([q["x"] for q in row["pts"]], [q["R2"] for q in row["pts"]], "o-", ms=3, color=cols[i % 4],
                label=f"K1 = {row['K1']:g}")
    x = np.linspace(1, 9, 200)
    ax.plot(x, np.sqrt(1 - 1 / x), "k--", lw=0.8, label=r"$\sqrt{1-1/x}$")
    ax.set_xlim(0, 6)
    ax.set_xlabel(r"$x=K_2\,r_1^2/2\Delta_2$ (faint: $K_2/2\Delta_2$)")
    ax.set_ylabel("cluster-phase order $R_2$")
    ax.set_title("modular Kuramoto", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    ax = axs[1]
    for i, row in enumerate(p["rows"]):
        ax.plot([q["mu_meas"] for q in row["pts"]], [q["R2"] for q in row["pts"]], "o-", ms=3, color=cols[i % 4],
                label=f"c_in = {row['cin']:g}")
    mu = np.linspace(0.05, 5, 200)
    from .emergence_theory import giant_frac
    ax.plot(mu, [giant_frac(m) for m in mu], "k--", lw=0.8, label="ER giant fraction")
    ax.set_xlabel(r"$\mu=n\,S_1^2\,c_{\rm out}$")
    ax.set_ylabel("share of local giants merged")
    ax.set_title("block percolation", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "g1_cascades.pdf"))
    fig.savefig(os.path.join(out, "g1_cascades.png"), dpi=160)
    plt.close(fig)


def build(results, out):
    with open(results) as f:
        r = json.load(f)
    d = numbers(r)
    os.makedirs(out, exist_ok=True)
    write_numbers(d, os.path.join(out, "numbers.tex"))
    figures(r, os.path.join(out, "figs"))
    return d
