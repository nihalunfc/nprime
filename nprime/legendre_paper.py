"""Figures, numbers.tex and tables for the L1 paper (docs/paper/legendre)."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .legendre import UBINS, theorem_table

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})


def _chi2_equalprob(data_hist, model_hist, nbins=20):
    """Two-sample chi^2 on bins of equal model probability (merged from the fine grid)."""
    d = np.asarray(data_hist, float); m = np.asarray(model_hist, float)
    cm = np.cumsum(m) / m.sum()
    edges = [0]
    for q in np.linspace(0, 1, nbins + 1)[1:-1]:
        edges.append(int(np.searchsorted(cm, q)) + 1)
    edges.append(len(m))
    edges = sorted(set(edges))
    D = np.array([d[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])
    M = np.array([m[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])
    keep = (D + M) > 0
    D, M = D[keep], M[keep]
    nd, nm = D.sum(), M.sum()
    k1, k2 = math.sqrt(nm / nd), math.sqrt(nd / nm)
    chi2 = float(np.sum((k1 * D - k2 * M) ** 2 / (D + M)))
    return chi2, len(D) - 1


def analyse(R):
    A = {}
    # T2
    rows = R["D3"]
    rel = np.array([r["ratio"] - 1 for r in rows])
    z = np.array([r["z"] for r in rows])
    cr = np.array([r["obs"] / r["cramer_pred"] - 1 for r in rows])
    A["T2"] = {"rms_rel": float(np.sqrt(np.mean(rel ** 2))), "max_absz": float(np.max(np.abs(z))),
               "rms_z": float(np.sqrt(np.mean(z ** 2))), "mean_rel": float(rel.mean()),
               "cramer_rms_rel": float(np.sqrt(np.mean(cr ** 2))),
               "pass": bool(np.sqrt(np.mean(rel ** 2)) < 0.003 and np.max(np.abs(z)) < 4),
               "Cmin": min((r["C"], r["k"]) for r in rows), "Cmax": max((r["C"], r["k"]) for r in rows)}
    # T3
    T3 = {}
    for k, blk in R["D2"].items():
        mod = R["models"][k]
        row = {}
        for m in ("M0", "M1", "M2"):
            c2, dof = _chi2_equalprob(blk["hist_u"], mod[m])
            row[m] = {"chi2": c2, "dof": dof}
        row["mean_data"] = blk["mean_u"]
        row["mean_model"] = mod["mean"]
        # share of delta+ = 1 mod 3 (data vs models)
        res3 = np.array(blk["res_dp"]["3"])
        row["share1mod3"] = float(res3[:, 1].sum() / res3.sum())
        for m in ("M0", "M1", "M2"):
            ds = np.array(mod["dp_small"][m][:400])
            idx = np.arange(400)
            row[f"share1mod3_{m}"] = float(ds[idx % 3 == 1].sum() / ds.sum())
        row["pass"] = bool(row["M2"]["chi2"] / row["M2"]["dof"] < 3 and
                           row["M1"]["chi2"] - row["M2"]["chi2"] > 50 and row["M0"]["chi2"] - row["M2"]["chi2"] > 50)
        T3[k] = row
    A["T3"] = T3
    # T4
    T4 = []
    for tp in R["tail_pred"]:
        e = str(len(str(tp["n_hi"] - 1)))
        d = R["D1_decades"].get(e)
        if d is None:
            continue
        T4.append({"decade": e, "obs_w": d["max_w"][2], "obs_n": d["max_w"][0], "obs_dp": d["max_w"][1],
                   "q025": tp["q025"], "median": tp["median"], "q975": tp["q975"],
                   "inside": tp["q025"] <= d["max_w"][2] <= tp["q975"]})
    for tp, (k, blk) in zip(R["tail_pred_blocks"], R["D2"].items()):
        T4.append({"decade": "block1e" + k, "obs_w": blk["max_w"][2], "obs_n": blk["max_w"][0], "obs_dp": blk["max_w"][1],
                   "q025": tp["q025"], "median": tp["median"], "q975": tp["q975"],
                   "inside": tp["q025"] <= blk["max_w"][2] <= tp["q975"]})
    A["T4"] = T4
    # pre-registered T4 as written: one band for the largest w over all decades of D1 together
    if R["tail_pred"] and "Ecount" in R["tail_pred"][0]:
        ws = R["tail_pred"][0]["w0"] + R["tail_pred"][0]["dw"] * np.arange(len(R["tail_pred"][0]["Ecount"]))
        F = np.exp(-np.sum([tp["Ecount"] for tp in R["tail_pred"]], axis=0))
        qa = lambda pr: float(ws[min(int(np.searchsorted(F, pr)), len(ws) - 1)])
        wmax = R["D1"]["max_w"][2]
        A["T4_all"] = {"n_lo": R["tail_pred"][0]["n_lo"], "n_hi": R["tail_pred"][-1]["n_hi"], "obs_w": wmax,
                       "q025": qa(0.025), "median": qa(0.5), "q975": qa(0.975),
                       "p_exceed": float(1 - F[int(np.searchsorted(ws, wmax))])}
    return A


def figures(R, A, out):
    fd = os.path.join(out, "figs")
    os.makedirs(fd, exist_ok=True)
    # F1 margin: records of delta+ vs n, Legendre 2n+1, RH bound, log^2
    rec = np.array(R["D1"]["rec_dp"], float)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    n = np.logspace(0.3, 16.2, 300)
    ax.loglog(n, 2 * n + 1, color=RED, lw=1.5, label=r"Legendre allows $2n+1$")
    ax.loglog(n, 44 / 25 * n * np.log(n), color=GREY, lw=1, ls="--", label=r"RH guarantees $\approx (44/25)\,n\log n$ (CMS 2019)")
    ax.loglog(n, (2 * np.log(n)) ** 2, color=GREEN, lw=1, ls=":", label=r"Cramér scale $\log^2(n^2)$")
    ax.loglog(rec[:, 0], rec[:, 1], "o", ms=2.5, color=BLUE, label=r"record $\delta^+(n)$, $n\leq 10^8$ (exact)")
    blk = [(int(k), v["max_dp"]) for k, v in R["D2"].items()]
    ax.loglog([v[0] for _, v in blk], [v[1] for _, v in blk], "s", ms=3.5, color=ORANGE,
              label=r"largest $\delta^+$ in blocks of $10^6$ at $10^9$ to $10^{16}$")
    ax.axvline(7.05e13, color=GREY, lw=0.6)
    ax.text(7.05e13 * 1.3, 3, "verified to\n$7.05\\cdot10^{13}$\n(Sorenson–Webster)", fontsize=7, color=GREY)
    ax.set_xlabel("$n$"); ax.set_ylabel(r"offset of first prime after $n^2$")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.savefig(os.path.join(fd, "l1_margin.pdf")); fig.savefig(os.path.join(fd, "l1_margin.png"), dpi=200)
    plt.close(fig)
    # F2 histograms at the top block
    ks = sorted(R["D2"], key=int)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, k in zip(axs, (ks[0], ks[-1])):
        rb = lambda a: np.asarray(a, float).reshape(-1, 5).sum(1)
        E = UBINS[::5]
        x = 0.5 * (E[1:] + E[:-1])
        h = rb(R["D2"][k]["hist_u"]); h /= h.sum() * 0.25
        ax.semilogy(x, np.maximum(h, 1e-9), color="k", lw=1.2, label="data")
        for m, c in (("M0", GREY), ("M1", ORANGE), ("M2", BLUE)):
            g = rb(R["models"][k][m]); g /= g.sum() * 0.25
            ax.semilogy(x, np.maximum(g, 1e-9), color=c, lw=0.9, label=m)
        ax.set_xlim(0, 8); ax.set_ylim(1e-4, 2)
        ax.set_title(f"$n\\in[10^{{{k}}},10^{{{k}}}+10^6)$", fontsize=8)
        ax.set_xlabel(r"$u=\delta^+(n)/\log n^2$")
    axs[0].set_ylabel("density"); axs[0].legend(fontsize=7, frameon=False)
    fig.savefig(os.path.join(fd, "l1_hist.pdf")); fig.savefig(os.path.join(fd, "l1_hist.png"), dpi=200)
    plt.close(fig)
    # F3 offset densities
    rows = R["D3"]
    k = np.array([r["k"] for r in rows]); C = np.array([r["C"] for r in rows])
    obs = np.array([r["obs"] for r in rows]); S = np.array([r["cramer_pred"] for r in rows])
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    axs[0].bar(k, obs / S, color=BLUE, width=0.8, label="observed / Cramér")
    axs[0].plot(k, C, "k.", ms=3, label="$C(k)$ (Bateman–Horn)")
    axs[0].set_xlabel("$k$"); axs[0].set_ylabel(r"density of primes $n^2+k$, relative")
    axs[0].legend(fontsize=7, frameon=False)
    z = np.array([r["z"] for r in rows])
    axs[1].plot(k, z, "o", ms=2.5, color=BLUE)
    axs[1].axhline(0, color="k", lw=0.5)
    for s in (-2, 2):
        axs[1].axhline(s, color=GREY, lw=0.5, ls="--")
    axs[1].set_xlabel("$k$"); axs[1].set_ylabel("$z$ (observed vs $C(k)\\sum 1/\\log(n^2+k)$)")
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "l1_offsets.pdf")); fig.savefig(os.path.join(fd, "l1_offsets.png"), dpi=200)
    plt.close(fig)
    # F4 Andrica + interval counts
    an = R["andrica"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    dec = an["max_by_decade"]
    xs = [10 ** (i + 0.5) for i in range(len(dec))]
    ys = list(dec.values())
    axs[0].loglog(xs, ys, "o-", ms=3, color=BLUE, label=r"max $\sqrt{p_{k+1}}-\sqrt{p_k}$ per decade")
    p = np.logspace(1, 19, 100)
    axs[0].loglog(p, np.minimum(1476, (np.log(p)) ** 2) / (2 * np.sqrt(p)), color=GREY, ls="--", lw=0.8,
                  label=r"$\min(1476,\log^2 p)/(2\sqrt{p})$")
    axs[0].axhline(1, color=RED, lw=1, label="Andrica bound 1")
    axs[0].set_xlabel("$p_k$"); axs[0].legend(fontsize=6.5, frameon=False)
    d4 = R["D4"]
    cs = np.array(d4["counts_sample"], float)          # c(n) for n = 1..200
    nn = np.arange(1, len(cs) + 1, dtype=float)
    ratio = cs / ((2 * nn + 1) / np.log(nn * nn + nn + 0.5))
    axs[1].plot(nn, ratio, "o", ms=2, color=ORANGE)
    mn = d4["min_ratio_n>=10"]
    axs[1].plot([mn[0]], [mn[2]], "o", ms=5, mfc="none", color="k")
    axs[1].axhline(1, color="k", lw=0.5)
    axs[1].set_xlabel("$n$"); axs[1].set_ylabel(r"$c(n)\,\log(n^2+n)/(2n+1)$")
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "l1_andrica.pdf")); fig.savefig(os.path.join(fd, "l1_andrica.png"), dpi=200)
    plt.close(fig)
    # F5 worst case vs model bands
    T4 = [t for t in A["T4"]]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    lab = [t["decade"].replace("block", "") for t in T4]
    x = np.arange(len(T4))
    ax.errorbar(x, [t["median"] for t in T4],
                yerr=[[t["median"] - t["q025"] for t in T4], [t["q975"] - t["median"] for t in T4]],
                fmt="_", color=BLUE, capsize=3, label="M2 95% band")
    ax.plot(x, [t["obs_w"] for t in T4], "o", color="k", ms=4, label="observed")
    ax.set_xticks(x); ax.set_xticklabels([("$n<10^{%s}$" % l) if not l.startswith("1e") else "$10^{%s}$+" % l[2:] for l in lab],
                                         fontsize=6.5, rotation=30)
    ax.set_ylabel(r"$\max\,\delta^+(n)/\log^2(n^2)$"); ax.legend(fontsize=7, frameon=False)
    fig.savefig(os.path.join(fd, "l1_worst.pdf")); fig.savefig(os.path.join(fd, "l1_worst.png"), dpi=200)
    plt.close(fig)


def _fmt(x, d=3):
    return f"{x:.{d}f}"


def numbers(R, A, out):
    D1 = R["D1"]
    m = {}
    m["NoneE"] = f"{int(math.log10(R['N1']))}"
    m["DoneMeanU"] = _fmt(D1["mean_u"]); m["DoneMeanV"] = _fmt(D1["mean_v"])
    m["DoneMaxRatio"] = f"{D1['max_ratio_L']:.4f}"
    n_, d_, w_ = D1["max_w"]
    m["DoneMaxWn"] = f"{n_:,}".replace(",", "{,}"); m["DoneMaxWd"] = str(d_); m["DoneMaxW"] = _fmt(w_)
    m["DoneMaxDPn"] = f"{D1['max_dp'][0]:,}".replace(",", "{,}"); m["DoneMaxDP"] = str(D1["max_dp"][1])
    m["DoneMaxDPAllowed"] = f"{2 * D1['max_dp'][0] + 1:,}".replace(",", "{,}")
    m["DoneMaxDMn"] = f"{D1['max_dm'][0]:,}".replace(",", "{,}"); m["DoneMaxDM"] = str(D1["max_dm"][1])
    m["DoneRecs"] = str(len(D1["rec_dp"]))
    m["DoneSpan"] = f"{D1['max_span_sqrt']:.4f}"
    T2 = A["T2"]
    m["TtwoRms"] = f"{100 * T2['rms_rel']:.3f}"; m["TtwoMaxZ"] = f"{T2['max_absz']:.2f}"; m["TtwoRmsZ"] = f"{T2['rms_z']:.2f}"
    m["TtwoCramer"] = f"{100 * T2['cramer_rms_rel']:.1f}"; m["TtwoPass"] = "passed" if T2["pass"] else "failed"
    m["TtwoCmin"] = f"{T2['Cmin'][0]:.4f}"; m["TtwoCminK"] = str(T2["Cmin"][1])
    m["TtwoCmax"] = f"{T2['Cmax'][0]:.4f}"; m["TtwoCmaxK"] = str(T2["Cmax"][1])
    top = max(A["T3"], key=int); bot = min(A["T3"], key=int)
    for tag, k in (("Lo", bot), ("Hi", top)):
        r = A["T3"][k]
        for mm in ("M0", "M1", "M2"):
            m[f"Tthree{tag}{mm.replace('0','Zero').replace('1','One').replace('2','Two')}"] = f"{r[mm]['chi2'] / r[mm]['dof']:.2f}"
        m[f"Tthree{tag}MeanData"] = _fmt(r["mean_data"])
        m[f"Tthree{tag}MeanMtwo"] = _fmt(r["mean_model"]["M2"])
        m[f"Tthree{tag}MeanMone"] = _fmt(r["mean_model"]["M1"])
        m[f"Tthree{tag}MeanMzero"] = _fmt(r["mean_model"]["M0"])
        m[f"Tthree{tag}ShareData"] = _fmt(r["share1mod3"]); m[f"Tthree{tag}ShareMone"] = _fmt(r["share1mod3_M1"])
        m[f"Tthree{tag}ShareMtwo"] = _fmt(r["share1mod3_M2"])
    m["TthreePassCount"] = str(sum(r["pass"] for r in A["T3"].values())); m["TthreeBlocks"] = str(len(A["T3"]))
    m["TfourInside"] = str(sum(t["inside"] for t in A["T4"])); m["TfourTotal"] = str(len(A["T4"]))
    if "T4_all" in A:
        ta = A["T4_all"]
        m["TfourAllLo"] = f"{ta['q025']:.2f}"; m["TfourAllHi"] = f"{ta['q975']:.2f}"
        m["TfourAllMed"] = f"{ta['median']:.2f}"; m["TfourAllP"] = f"{ta['p_exceed']:.2f}"
        m["TfourAllPass"] = "passes" if ta["q025"] <= ta["obs_w"] <= ta["q975"] else "fails"
    fl = R["failure"]
    m["FailTwoE"] = f"{fl[1]['log10_P_fail_at_n0'] / 1e6:.1f}"
    m["FailSW"] = f"{fl[2]['log10_P_fail_at_n0'] / 1e12:.2f}"
    an = R["andrica"]
    m["AndricaX"] = f"10^{{{int(math.log10(an['X']))}}}"
    m["AndricaRecs"] = str(len(an["records"]))
    d4 = R["D4"]
    m["DfourMin"] = _fmt(d4["min_ratio_n>=10"][2]); m["DfourMinN"] = str(d4["min_ratio_n>=10"][0])
    m["DfourSd"] = _fmt(d4["sd_ratio_last_1e4"]); m["DfourMean"] = _fmt(d4["mean_ratio_last_1e4"])
    m["RunMinutes"] = f"{R['seconds'] / 60:.0f}"
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write("% generated by nprime legendre-paper; do not edit\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    # tables
    with open(os.path.join(out, "table_t3.tex"), "w") as f:
        f.write("\\begin{tabular}{lrrrrrrr}\\toprule\n")
        f.write("block start & mean $u$ & M2 & M1 & M0 & $\\chi^2_{M2}$ & $\\chi^2_{M1}$ & $\\chi^2_{M0}$\\\\\\midrule\n")
        for k in sorted(A["T3"], key=int):
            r = A["T3"][k]
            f.write(f"$10^{{{k}}}$ & {r['mean_data']:.4f} & {r['mean_model']['M2']:.4f} & {r['mean_model']['M1']:.4f} & {r['mean_model']['M0']:.4f}"
                    f" & {r['M2']['chi2']:.1f} & {r['M1']['chi2']:.1f} & {r['M0']['chi2']:.1f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    with open(os.path.join(out, "table_t4.tex"), "w") as f:
        f.write("\\begin{tabular}{lrrrrc}\\toprule\n")
        f.write("range of $n$ & worst $n$ & $\\delta^+$ & $w$ & M2 95\\% band & inside\\\\\\midrule\n")
        for t in A["T4"]:
            lab = t["decade"]
            lab = f"$10^{{{lab[7:]}}}+[0,10^6)$" if lab.startswith("block") else f"$[10^{{{int(lab)-1}}},10^{{{lab}}})$"
            f.write(f"{lab} & {t['obs_n']:,} & {t['obs_dp']} & {t['obs_w']:.3f} & [{t['q025']:.3f}, {t['q975']:.3f}] & {'yes' if t['inside'] else 'no'}\\\\\n".replace(",", "{,}", 1 if False else -1))
        f.write("\\bottomrule\\end{tabular}\n")
    with open(os.path.join(out, "table_t5.tex"), "w") as f:
        f.write("\\begin{tabular}{lrrrrr}\\toprule\n")
        f.write("$n$ & Legendre needs & Oppermann needs & RH (CMS) gives & BHP gives & Dusart gives\\\\\\midrule\n")
        for t in R["theorems"]:
            def e(x):
                ex = int(math.floor(math.log10(x)))
                return f"${x / 10 ** ex:.2f}\\cdot10^{{{ex}}}$"
            f.write(f"{e(t['n'])} & {e(t['legendre_needs'])} & {e(t['oppermann_needs'])} & {e(t['RH_CMS'])} & {e(t['BHP_0525'])} & {e(t['Dusart_2018'])}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")


def build(data, out):
    with open(os.path.join(data, "legendre.json")) as f:
        R = json.load(f)
    os.makedirs(out, exist_ok=True)
    R["theorems"] = theorem_table()
    A = analyse(R)
    figures(R, A, out)
    numbers(R, A, out)
    with open(os.path.join(out, "analysis.json"), "w") as f:
        json.dump(A, f, indent=1)
    print(json.dumps({"T2": A["T2"], "T4_inside": [t["inside"] for t in A["T4"]],
                      "T3": {k: {m: round(v[m]["chi2"] / v[m]["dof"], 2) for m in ("M0", "M1", "M2")} for k, v in A["T3"].items()}}, indent=1))
    return A
