"""Figure 6 and numbers for the section 'Entropy below the uncertainty border' (study QU) of the flagship paper.

`nprime uncertainty-paper --results docs/results/QU_quantum_uncertainty.json --out docs/paper/quantity-of-time`
writes figs/fig6_uncertainty.(pdf|png) and numbers_uncertainty.tex. Everything is read from the results file.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .paper_quantity import BLUE, ORANGE, GREEN, PURPLE, RED, INK, GREY, _style, _save


def _slope(xs, ys):
    return float(np.polyfit(np.log(xs), ys, 1)[0])


def fig6(R, out, plt):
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.9))
    # (a) entropic uncertainty with and without memory (Werner states)
    a = ax[0, 0]
    W = R["U1_eur"]["werner"]
    lam = [r["lambda"] for r in W]
    a.plot(lam, [r["no_memory"] for r in W], color=GREY, label="H(X)+H(Z), no memory")
    a.plot(lam, [r["with_memory"] for r in W], color=BLUE, label="H(X|B)+H(Z|B)")
    a.plot(lam, [r["bound"] for r in W], "--", color=ORANGE, lw=1.2, label="ln 2 + S(A|B)")
    a.axhline(math.log(2), color=INK, lw=0.8, ls=":")
    a.set_xlabel(r"entanglement weight $\lambda$")
    a.set_ylabel("uncertainty (nats)")
    a.set_title("(a) memory lowers the floor to 0", fontsize=8.5, loc="left")
    a.legend(fontsize=6.3, loc="lower left")
    # (b) memory theorem: decohered clock and isotropic clock
    b = ax[0, 1]
    D = R["U3_memory"]["decohered"]
    c = [r["c"] for r in D]
    b.plot(c, [r["lnNT_memory"] for r in D], color=BLUE, label="clock + purifying memory")
    b.plot(c, [r["lnNT_alone"] for r in D], color=ORANGE, label="clock alone = H(E) - S(A)")
    b.plot(c, [r["H_E"] - r["S_A"] for r in D], ":", color=INK, lw=1.2)
    I = R["U3_memory"]["isotropic"]
    b.plot([r["lambda"] for r in I], [r["lnNT_memory"] for r in I], "--", color=PURPLE, lw=1.3,
           label=r"isotropic, with memory ($\lambda$)")
    b.plot([r["lambda"] for r in I], [r["H_E_given_B"] for r in I], "-.", color=GREEN, lw=1.1, label=r"its $H(E|B)$")
    b.set_xlabel(r"overlap $c$ of environment records  /  $\lambda$")
    b.set_ylabel(r"$\ln N_T$ ($T\to\infty$, nats)")
    b.set_title("(b) time a quantum memory buys (d = 4)", fontsize=8.5, loc="left")
    b.legend(fontsize=5.8, loc="center left", frameon=True, framealpha=0.9, edgecolor="none")
    # (c) N-qubit clocks
    q = ax[0, 2]
    rows = R["U4_qubits"]["rows"]
    N = np.array([r["N"] for r in rows])
    for kind, col, lab in [("uniform", BLUE, "uniform Dicke (N+1)"), ("sine", GREEN, "sine (Berry-Wiseman)"),
                           ("squeezed", PURPLE, "spin-squeezed"), ("product", ORANGE, "product (SQL)"),
                           ("ghz", RED, "GHZ")]:
        xs = [r["N"] for r in rows if kind in r]
        q.plot(xs, [r[kind]["NT"] for r in rows if kind in r], "o-", ms=2.8, lw=1.3, color=col, label=lab)
    q.plot(N, np.exp([r["product_bound"] for r in rows]), "--", color=INK, lw=0.9, label="product-state bound")
    q.set_xscale("log"); q.set_yscale("log")
    q.set_xlabel("qubits N")
    q.set_ylabel(r"instants $N_T$ (full period)")
    q.set_title("(c) entanglement buys instants", fontsize=8.5, loc="left")
    q.legend(fontsize=5.8, loc="upper left", frameon=True, framealpha=0.9, edgecolor="none")
    # (d) finite-T, N = 32
    f = ax[1, 0]
    F = R["U4_qubits"]["finiteT"]
    T = np.array(F["T"])
    for kind, col in [("uniform", BLUE), ("squeezed", PURPLE), ("product", ORANGE), ("ghz", RED)]:
        f.plot(T, np.exp(F["lnNT"][kind]), color=col, lw=1.4, label=kind)
    f.set_xlabel(r"window $T$ (one period $=2\pi$)")
    f.set_ylabel(r"$N_T$")
    f.set_title(f"(d) counting over a window, N = {F['N']}", fontsize=8.5, loc="left")
    f.legend(fontsize=6.3)
    # (e) light cone
    e = ax[1, 1]
    L = R["U5_lightcone"]
    chi = np.array(L["chi"])
    t = np.array(L["t"])
    im = e.imshow(np.log10(np.maximum(chi, 1e-8)), origin="lower", aspect="auto",
                  extent=[t[0], t[-1], -0.5, L["L"] - 0.5], cmap="viridis", vmin=-6, vmax=0)
    fr = [(x["t_front"], x["d"]) for x in L["front"] if x["t_front"] is not None]
    e.plot([p[0] for p in fr], [p[1] for p in fr], "w.", ms=4)
    e.set_xlabel("time t (1/J)")
    e.set_ylabel("distance d (sites)")
    e.grid(False)
    cb = fig.colorbar(im, ax=e, fraction=0.05, pad=0.02)
    cb.set_label(r"$\log_{10}\ln N_T$ about the clock", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    e.set_title("(e) shared time spreads in a cone", fontsize=8.5, loc="left")
    # (f) equilibration hides time
    g = ax[1, 2]
    Q = R["U6_equilibration"]
    g.plot(Q["Ts"], Q["lnNT_global"], "o-", ms=3, color=BLUE, label="whole chain (pure)")
    g.plot(Q["Ts"], Q["lnNT_local"], "s-", ms=3, color=ORANGE, label="one qubit")
    g.axhline(Q["H_E_global"], color=BLUE, ls=":", lw=1)
    g.set_xscale("log")
    g.set_xlabel("window T")
    g.set_ylabel(r"$\ln N_T$ (nats)")
    g.set_title("(f) entanglement hides time", fontsize=8.5, loc="left")
    g.legend(fontsize=6.3, loc="center right", frameon=True, framealpha=0.9, edgecolor="none")
    fig.tight_layout()
    _save(fig, out, "fig6_uncertainty")
    plt.close(fig)


def numbers(R, out):
    rows = R["U4_qubits"]["rows"]
    big = [r for r in rows if r["N"] >= 32]
    Ns = [r["N"] for r in big]
    m = R["U3_memory"]
    L = R["U5_lightcone"]
    Q = R["U6_equilibration"]
    last = rows[-1]
    fock = R["U2_bbm"]["fock"]
    vals = {
        "QUnRand": m["n_random"],
        "QUidErr": f"{max(m['identity_max_err'], 1e-16):.0e}".replace("e-", r"\times10^{-") + "}",
        "QUslopeProd": f"{_slope(Ns, [r['product']['lnNT'] for r in big]):.3f}",
        "QUslopeUnif": f"{_slope(Ns, [r['uniform']['lnNT'] for r in big]):.3f}",
        "QUslopeSine": f"{_slope(Ns, [r['sine']['lnNT'] for r in big]):.3f}",
        "QUslopeSq": f"{_slope(Ns, [r['squeezed']['lnNT'] for r in big]):.2f}",
        "QUNmax": last["N"],
        "QUprodNT": f"{last['product']['NT']:.2f}",
        "QUprodBound": f"{math.exp(last['product_bound']):.2f}",
        "QUunifNT": f"{last['uniform']['NT']:.0f}",
        "QUsineNT": f"{last['sine']['NT']:.0f}",
        "QUsqNT": f"{last['squeezed']['NT']:.0f}",
        "QUfrontV": f"{L['front_velocity']:.2f}",
        "QUchain": L["L"],
        "QUnoSig": f"{R['U5_nosignal']['max_change_in_rho_B']:.0e}".replace("e-", r"\times10^{-") + "}",
        "QUeqL": Q["L"],
        "QUeqHE": f"{Q['H_E_global']:.2f}",
        "QUeqGlob": f"{Q['lnNT_global'][-1]:.2f}",
        "QUeqLocPeak": f"{max(Q['lnNT_local']):.2f}",
        "QUeqLocEnd": f"{Q['lnNT_local'][-1]:.4f}",
        "QUeqSloc": f"{Q['S_local_late_mean']:.3f}",
        "QUbbmOne": f"{fock[1]['bbm_gap']:.3f}",
        "QUbbmTwelve": f"{fock[-1]['bbm_gap']:.2f}",
        "QUbbmN": fock[-1]["n"],
    }
    path = os.path.join(out, "numbers_uncertainty.tex")
    with open(path, "w") as f:
        for k, v in vals.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return vals


def make(results, out):
    with open(results) as f:
        R = json.load(f)
    plt = _style()
    fig6(R, out, plt)
    return numbers(R, out)
