"""Study M1 full run: windows, model tables, tests H1-H3, post hoc HL3/EVT, forecasts, figures.

python -m nprime.maxgaps_full --work DIR [--out docs/results/M1_maxgaps.json] [--figs docs/paper/maxgaps/figs]
Windows (14 x 1e10) take ~8 min on 4 cores; B(g) to 2400 ~3 min; C(g) to 640 ~2 min; sieved model y<=23 ~1 min.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle

import numpy as np

from . import maxgaps as M

COL = dict(C="#eb6263", G0="#b07aa1", HL1="#e76624", HL2="#338ced", HL3x="#00a888", EVT="#222222")
NAMES = dict(C="Cramér", G0="Gallagher (order 0)", HL1="HL order 1", HL2="HL order 2", HL3x="HL order 3 (ext.)",
             EVT="Extreme-value fit")


def compute(work: str) -> dict:
    os.makedirs(work, exist_ok=True)
    f = f"{work}/tab2400.npz"
    if not os.path.exists(f):
        t = M.model_tables(2400); np.savez(f, **{k: t[k] for k in ("g", "S2", "A", "B")})
    tab = dict(np.load(f))
    f = f"{work}/k3_640.npz"
    if not os.path.exists(f):
        np.savez(f, **M.third_order(640))
    t3 = dict(np.load(f))
    ghs = []
    for y in (7, 11, 13, 17, 19, 23):
        f = f"{work}/gs{y}.pkl"
        if not os.path.exists(f):
            pickle.dump(M.granville_hist(y, 2400), open(f, "wb"))
        ghs.append(pickle.load(open(f, "rb")))
    for k in range(12, 19):
        for mult in (2, 5):
            f = f"{work}/m_{mult}e{k}.npz"
            if not os.path.exists(f):
                r = M.window_maxima(mult * 10 ** k)
                np.savez(f, **{a: r[a] for a in ("H", "W", "blk", "count", "gmax", "start")})
    wins = M.load_windows(work)
    gr = M.make_grids(tab, ghs)
    k3c = M.fit_k3(t3)
    Ls = gr["C"].Ls
    t3x = M.hl3_tables(tab, k3c)
    gr["HL3x"] = M.Grid(M.tails(M.gap_law3(Ls, t3x)), Ls, tab["g"])
    fits, pooled = M.gev_fits(wins)
    ef = M.evt_tail_fit(fits)
    gr["EVT"] = M.evt_grid(ef, tab["g"].astype(float))
    recs = M.records()
    out = dict(
        records=[{**r, "p": str(r["p"])} for r in recs],
        windows=[dict(H=w["H"], primes=int(w["count"].sum()), top=int(w["gmax"].max()),
                      top_start=str(int(w["start"][int(np.argmax(w["gmax"]))]))) for w in wins],
        total_primes=int(sum(int(w["count"].sum()) for w in wins)),
        k2_samples={str(g): float(tab["B"][g // 2 - 1] - tab["A"][g // 2 - 1] ** 2 / 2) for g in (100, 400, 1000, 1550, 2400)},
        k3_samples={str(g): float(t3["k3"][g // 2 - 1]) for g in (100, 300, 640)},
        k3_fit=k3c, gev=fits, gev_pooled=pooled, evt_fit=ef,
        H1=M.test_H1(gr, recs), H2=M.test_H2(gr), H3b=M.block_pit(gr, wins),
        forecast=M.forecast(gr, 101412319996363309069 + 1854),
        terms_at_record={},
    )
    for L, G in ((30.6, 420), (40.75, 560), (44.4, 1550)):
        i = G // 2 - 1
        A = tab["A"][i]; k2 = tab["B"][i] - A ** 2 / 2; k3 = t3x["K3"][i]
        row = dict(order1=float(A / L), order2=float(k2 / L ** 2), order3=float(-k3 / L ** 3))
        for name in ("C", "HL2", "HL3x"):
            T = gr[name].T[np.searchsorted(Ls, L)]
            row[f"beta_eff_{name}"] = float(20 / -(math.log(T[i + 5]) - math.log(T[i - 5])))
        out["terms_at_record"][f"L={L},g={G}"] = row
    # record model medians for the figure: median first-occurrence location of each G
    med = {}
    for name in ("C", "HL2", "HL3x", "EVT"):
        g = gr[name]
        xs = []
        for G in range(100, 2341, 20):
            j = g.gi(G); i = np.searchsorted(g.N[:, j], math.log(2))
            xs.append([G, float(g.Ls[i]) if i < g.Ls.size else None])
        med[name] = xs
    out["median_curves"] = med
    # out-of-sample cdf
    cdfs = {}
    Gs = np.arange(1552, 2101, 2)
    for name, g in gr.items():
        cdfs[name] = [math.exp(-(g.N_at(G, 1e20) - g.N_at(G, 2 ** 64))) for G in Gs]
    out["oos_cdf"] = dict(G=Gs.tolist(), cdf=cdfs)
    out["gs_y"] = {f"GS{gh['y']}": dict(c=gh["c"], period=gh["P"]) for gh in ghs}
    return out


def figures(res: dict, figdir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    recs = res["records"]
    # fig 1: records, CSG ratio and median curves
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    p = np.array([float(r["p"]) for r in recs]); g = np.array([r["g"] for r in recs]); L = np.log(p)
    m = p > 100
    ax[0].plot(L[m], g[m], "o", ms=3, color="#444", label="record gaps (85)")
    for name in ("C", "HL2", "HL3x", "EVT"):
        c = np.array([v for v in res["median_curves"][name] if v[1] is not None])
        ax[0].plot(c[:, 1], c[:, 0], color=COL[name], lw=1.2, label=NAMES[name])
    ax[0].axvline(math.log(2 ** 64), color="#999", ls=":", lw=0.8)
    ax[0].set_xlabel("log p"); ax[0].set_ylabel("gap"); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("Record gaps and model median first occurrence", fontsize=8)
    ax[1].plot(L[m], g[m] / L[m] ** 2, "o", ms=3, color="#444")
    ax[1].axhline(1, color=COL["C"], lw=0.8, ls="--"); ax[1].axhline(2 * math.exp(-0.5772156649), color="#999", lw=0.8, ls="--")
    ax[1].text(5, 1.02, "Cramér 1", fontsize=7, color=COL["C"]); ax[1].text(5, 1.135, r"Granville $2e^{-\gamma}$", fontsize=7, color="#666")
    ax[1].set_xlabel("log p"); ax[1].set_ylabel("g / log² p"); ax[1].set_ylim(0, 1.25)
    ax[1].set_title("Cramér–Shanks–Granville ratio", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{figdir}/m1_records.pdf"); fig.savefig(f"{figdir}/m1_records.png", dpi=200); plt.close(fig)
    # fig 2: ln U per record + out-of-sample cdf
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    names = ["C", "HL1", "GS23", "HL2", "HL3x", "EVT"]
    for i, name in enumerate(names):
        lu = np.array(res["H1"][name]["lnU"])
        ax[0].plot(lu, i + np.random.default_rng(i).uniform(-0.2, 0.2, lu.size), ".", ms=3,
                   color=COL.get(name, "#8c564b"))
        ax[0].plot([lu.mean()] * 2, [i - 0.35, i + 0.35], color="k", lw=1.5)
    ax[0].axvline(-0.5772156649, color="k", ls=":", lw=0.8)
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels([NAMES.get(n, "Sieved y=23") for n in names], fontsize=7)
    ax[0].set_xlabel("ln U  (records 19–80; correct model: mean −γ)")
    oc = res["oos_cdf"]
    for name in ("C", "HL1", "GS23", "HL2", "HL3x", "EVT"):
        ax[1].plot(oc["G"], oc["cdf"][name], color=COL.get(name, "#8c564b"), lw=1.2, label=NAMES.get(name, "Sieved y=23"))
    ax[1].axvline(1724, color="k", ls=":", lw=0.8); ax[1].text(1728, 0.05, "observed 1724", fontsize=7)
    ax[1].set_xlabel("largest gap in (2^64, 10^20]"); ax[1].set_ylabel("P(max < G), frozen at 2^64")
    ax[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); fig.savefig(f"{figdir}/m1_tests.pdf"); fig.savefig(f"{figdir}/m1_tests.png", dpi=200); plt.close(fig)
    # fig 3: PIT histograms + EVT scale
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for name in ("C", "HL2", "HL3x", "EVT"):
        u = np.array(res["H3b"][name]["u"])
        h, e = np.histogram(u, bins=20, range=(0, 1))
        ax[0].step(e[:-1], h / u.size * 20, where="post", color=COL[name], label=NAMES[name])
    ax[0].axhline(1, color="k", ls=":", lw=0.8); ax[0].set_xlabel("PIT of block maximum (1,400 blocks)")
    ax[0].set_ylabel("density"); ax[0].legend(frameon=False, fontsize=7)
    Lw = np.array([f["L"] for f in res["gev"]]); bw = np.array([f["beta"] for f in res["gev"]])
    ax[1].plot(Lw, bw, "o", color="#444", ms=4, label="Gumbel scale, fresh windows")
    xx = np.linspace(28, 46, 50)
    ax[1].plot(xx, xx, color=COL["C"], ls="--", lw=1, label="Cramér: scale = log x")
    ax[1].plot(xx, np.polyval(res["evt_fit"]["beta"], xx), color=COL["EVT"], lw=1, label="linear fit")
    tr = res["terms_at_record"]
    for k, v in tr.items():
        Lk = float(k.split(",")[0][2:])
        ax[1].plot([Lk], [v["beta_eff_HL3x"]], "s", color=COL["HL3x"], ms=5)
    ax[1].plot([], [], "s", color=COL["HL3x"], label="HL order 3 local scale")
    ax[1].set_xlabel("log x"); ax[1].set_ylabel("tail scale β"); ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(f"{figdir}/m1_evt.pdf"); fig.savefig(f"{figdir}/m1_evt.png", dpi=200); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="m1work")
    ap.add_argument("--out", default="docs/results/M1_maxgaps.json")
    ap.add_argument("--figs", default="docs/paper/maxgaps/figs")
    a = ap.parse_args(argv)
    res = compute(a.work)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    slim = json.loads(json.dumps(res, default=float))
    figures(slim, a.figs)
    for k in ("H3b",):
        for m in slim[k].values():
            m["u"] = [round(x, 5) for x in m["u"]]
    json.dump(slim, open(a.out, "w"), indent=1)
    return slim


if __name__ == "__main__":
    main()
