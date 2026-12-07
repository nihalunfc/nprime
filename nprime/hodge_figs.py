"""Figures for study H1 (Hodge). ``make(results_dir, fig_dir)``."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sympy import isprime

BLUE, ORANGE, GREEN, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#9aa0a6", "#1f2328"
WCOL = {2: BLUE, 4: GREEN, 6: ORANGE, 8: RED, 10: "#7b4fd0"}
WLAB = {2: "width 2: linear subspaces (pairs)", 4: "width 4: + surface blocks (Lefschetz 1,1)",
        6: "width 6: fourfold atoms", 8: "width 8: sixfold atoms", 10: "width 10: eightfold atoms"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=160, bbox_inches="tight")
    plt.close(fig)


def make(res_dir, out):
    os.makedirs(out, exist_ok=True)
    C = json.load(open(os.path.join(res_dir, "census.json")))
    T = json.load(open(os.path.join(res_dir, "tate.json")))
    K = json.load(open(os.path.join(res_dir, "k3.json")))

    # h01: Hodge density
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for n, mk in ((2, "o"), (4, "s"), (6, "^"), (8, "D")):
        rows = [c for c in C if c["n"] == n]
        d = np.array([c["d"] for c in rows])
        y = np.array([c["hodge_prim"] / c["hkk_prim"] for c in rows])
        pr = np.array([isprime(int(x)) for x in d])
        ax.plot(d, y, "-", color=GREY, lw=0.6, alpha=0.6)
        ax.scatter(d[~pr], y[~pr], s=9, marker=mk, color=BLUE, label=f"n={n}, composite d" if n == 2 else None)
        ax.scatter(d[pr], y[pr], s=12, marker=mk, color=ORANGE, label=f"n={n}, prime d" if n == 2 else None)
        ax.text(d[-1] * 1.02, y[-1], f"n={n}", fontsize=8, va="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("degree d of the Fermat variety  $x_0^d+\\dots+x_{n+1}^d=0$")
    ax.set_ylabel("Hodge classes / $h^{k,k}_{prim}$")
    ax.set_title("How much of the middle (k,k) cohomology is rational (Hodge) at the Fermat point")
    ax.legend(frameon=False, fontsize=8, title="orange = prime degree", title_fontsize=8)
    _style(ax)
    _save(fig, out, "h01_hodge_density.png")

    # h02: width composition, fourfolds and sixfolds
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.4), sharex=False)
    for ax, n, dmax in ((axes[0], 4, 80), (axes[1], 6, 60)):
        rows = [c for c in C if c["n"] == n and c["d"] <= dmax]
        d = [c["d"] for c in rows]
        bottom = np.zeros(len(rows))
        for w in range(2, n + 3, 2):
            v = np.array([c["by_width"].get(str(w), c["by_width"].get(w, 0)) / c["hodge_prim"] for c in rows])
            ax.bar(d, v, bottom=bottom, color=WCOL[w], width=0.8, label=WLAB[w])
            bottom += v
        for x in d:
            if isprime(x):
                ax.text(x, 1.01, "p", ha="center", fontsize=6, color=ORANGE)
        ax.set_ylim(0, 1.06)
        ax.set_ylabel(f"share of Hodge classes\n(Fermat {n}-folds)")
        _style(ax)
        ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axes[1].set_xlabel("degree d   (p = prime degree: every Hodge class comes from linear subspaces)")
    fig.suptitle("Which construction reaches each Hodge class: share by width", y=1.0)
    _save(fig, out, "h02_width_shares.png")

    # h03: existence map of top-width atoms
    ns = [2, 4, 6, 8]
    dmax = 84
    grid = np.full((len(ns), dmax + 1), np.nan)
    for c in C:
        if c["d"] <= dmax and c["n"] in ns:
            ws = [int(w) for w, v in c["by_width"].items() if v]
            grid[ns.index(c["n"]), c["d"]] = max(ws) if ws else np.nan
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap([WCOL[w] for w in (2, 4, 6, 8, 10)])
    norm = BoundaryNorm([1, 3, 5, 7, 9, 11], cmap.N)
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.imshow(grid[:, 3:], aspect="auto", cmap=cmap, norm=norm, extent=(2.5, dmax + 0.5, len(ns) - 0.5, -0.5),
              interpolation="nearest")
    ax.set_yticks(range(len(ns)), [f"n={n}" for n in ns])
    ax.set_xticks(range(5, dmax + 1, 5))
    for x in range(3, dmax + 1):
        if isprime(x):
            ax.text(x, -0.62, "|", ha="center", fontsize=6, color=ORANGE)
    ax.set_xlabel("degree d   (orange ticks = primes; grey = not computed)")
    ax.set_title("Largest atom needed (width) for Fermat n-folds: blue 2, green 4, orange 6, red 8, purple 10", pad=16)
    _save(fig, out, "h03_width_map.png")

    # h04: Tate excess by residue class
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (n, d) in zip(axes, ((4, 7), (4, 12), (4, 13))):
        rows = [t for t in T if t["n"] == n and t["d"] == d]
        by = {}
        for t in rows:
            by.setdefault(t["p_mod_d"], t)
        rs = sorted(by)
        y = [by[r]["tate"] / by[r]["hodge"] for r in rs]
        cols = [RED if by[r]["tate"] == by[r]["prim_total"] else (BLUE if by[r]["tate"] == by[r]["hodge"] else GREEN)
                for r in rs]
        ax.bar([str(r) for r in rs], y, color=cols)
        ax.set_yscale("log")
        ax.set_title(f"Fermat fourfold d={d}", fontsize=9)
        ax.set_xlabel("p mod d")
        _style(ax)
    axes[0].set_ylabel("Tate classes / Hodge classes")
    fig.suptitle("Reduction mod p: blue = no extra classes, green = extra Tate classes, red = supersingular "
                 "(all middle cohomology algebraic over F_p-bar)", fontsize=9)
    _save(fig, out, "h04_tate_vs_hodge.png")

    # h05: diagonal K3
    fig, ax = plt.subplots(figsize=(8, 3.8))
    lab = ["+".join(f"x^{a}" for a in k["exponents"]) for k in K]
    ax.barh(lab, [k["rho"] for k in K], color=[ORANGE if k["rho"] == 20 else BLUE for k in K])
    for i, k in enumerate(K):
        ax.text(k["rho"] + 0.2, i, f"ρ={k['rho']}  (rank T = φ({k['lcm']}) = {k['rank_T']})", va="center", fontsize=7)
    ax.set_xlim(0, 27)
    ax.set_xlabel("Picard number ρ of the K3 surface (max 20 over C)")
    ax.set_title("The 14 diagonal (Gepner-type) K3 surfaces  Σ x_i^{a_i}=0,  Σ 1/a_i = 1", fontsize=10)
    _style(ax)
    _save(fig, out, "h05_k3_picard.png")


OPEN_DEGREES = (44, 51, 52)  # Miranda-Movasati-Rufino-Villaflor (2026): HC open for X_d^n, d < 65 only here


def make_hilbert(hilbert_json, out):
    from sympy import factorint
    Hb = [r for r in json.load(open(hilbert_json)) if "A" in r]
    Hb = [r for r in Hb if r["d"] <= 90]
    Hb.sort(key=lambda r: r["d"])
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for r in Hb:
        d, A = r["d"], r["A"]
        f = factorint(d)
        if len(f) == 1 and list(f.values())[0] == 1:
            col = ORANGE
        elif len(f) == 1:
            col = GREEN
        else:
            col = BLUE
        ax.bar(d, A, color=col, width=0.8)
        if d in OPEN_DEGREES:
            ax.bar(d, A, color="none", edgecolor=RED, lw=2, width=0.9)
            ax.text(d, A + 0.6, "open", ha="center", fontsize=7, color=RED)
    ax.axhline(6, color=GREY, lw=0.8, ls="--")
    ax.text(Hb[0]["d"], 6.4, "length 6 = fourfolds", fontsize=7, color=GREY)
    ax.set_xlabel("degree d")
    ax.set_ylabel("A(d) = longest indecomposable\nHodge character")
    ax.set_title("Every Hodge class on every Fermat variety of degree d is built from atoms of length ≤ A(d)\n"
                 "orange = prime d (A=2), green = prime power, blue = two or more primes, red box = Hodge conjecture still open",
                 fontsize=9)
    _style(ax)
    _save(fig, out, "h06_atom_length.png")


def atom_table_tex(hilbert, path):
    """LaTeX table of A(d) (paper)."""
    rows = sorted((r for r in hilbert if "A" in r), key=lambda r: r["d"])
    cells = [f"{r['d']}&{r['A']}" for r in rows]
    ncol = 6
    per = -(-len(cells) // ncol)
    cols = [cells[i * per:(i + 1) * per] for i in range(ncol)]
    lines = []
    for i in range(per):
        lines.append("&".join(c[i] if i < len(c) else "&" for c in cols) + r"\\")
    head = "&".join(["$d$&$A$"] * ncol)
    tex = (r"\begin{table}[h]\centering\footnotesize" "\n"
           r"\begin{tabular}{" + "rr|" * (ncol - 1) + "rr}\\toprule\n" + head + r"\\\midrule" "\n"
           + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n"
           r"\caption{Exact longest atom $A(d)$ of the monoid of Hodge characters of degree $d$ (Normaliz). "
           r"Degrees not listed did not finish within our time budget.}\label{tab:A}" "\n" r"\end{table}" "\n")
    open(path, "w").write(tex)


def atom_table_md(hilbert):
    rows = sorted((r for r in hilbert if "A" in r), key=lambda r: r["d"])
    out = ["| d | A(d) | atoms | d | A(d) | atoms |", "|---|---|---|---|---|---|"]
    half = -(-len(rows) // 2)
    for i in range(half):
        a = rows[i]
        b = rows[i + half] if i + half < len(rows) else None
        out.append(f"| {a['d']} | {a['A']} | {a['atoms']} | " + (f"{b['d']} | {b['A']} | {b['atoms']} |" if b else " | | |"))
    return "\n".join(out)
