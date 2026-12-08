"""Figures for study AM1 (altermagnets as emergent clocks)."""
from __future__ import annotations

import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#888888"


def _save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=160, bbox_inches="tight")


def fig_magnons(out):
    import matplotlib.pyplot as plt
    from .altermagnet import lswt
    path = [(0, 0), (np.pi / 2, np.pi / 2), (np.pi, 0), (0, 0), (np.pi / 2, -np.pi / 2)]
    labels = ["Γ", "M/2 (1,1)", "X", "Γ", "M/2 (1,-1)"]
    ks, ticks, s = [], [0], 0.0
    for (a, b), (c, d) in zip(path[:-1], path[1:]):
        t = np.linspace(0, 1, 120)
        ks += [(a + (c - a) * u, b + (d - b) * u) for u in t]
        s += np.hypot(c - a, d - b)
        ticks.append(s)
    k = np.array(ks)
    x = np.concatenate([np.linspace(ticks[i], ticks[i + 1], 120) for i in range(len(ticks) - 1)])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for dlt, ls in ((0.0, "--"), (0.5, "-")):
        wp, wm = lswt(k[:, 0], k[:, 1], delta=dlt)
        ax[0].plot(x, wp, ls, color=BLUE if dlt else GREY, lw=1.6, label=f"ω₊  δ={dlt}")
        ax[0].plot(x, wm, ls, color=ORANGE if dlt else GREY, lw=1.6, label=f"ω₋  δ={dlt}")
    ax[0].set_xticks(ticks, labels)
    ax[0].set_ylabel("magnon energy (J1)")
    ax[0].set_title("Chiral magnon branches (dashed: antiferromagnet)")
    ax[0].legend(fontsize=7, frameon=False)
    g = np.linspace(-np.pi, np.pi, 201)
    KX, KY = np.meshgrid(g, g)
    wp, wm = lswt(KX, KY, delta=0.5)
    im = ax[1].pcolormesh(KX, KY, wp - wm, cmap="RdBu_r", shading="auto")
    ax[1].set_aspect("equal")
    ax[1].set_title("Splitting ω₊ − ω₋ (d-wave)")
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    _save(fig, out, "am1_magnons")
    plt.close(fig)


def fig_onenat(R, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    Ts = sorted({r["T"] for r in R["mc"]})
    cmap = plt.get_cmap("viridis")
    for j, T in enumerate(Ts):
        col = cmap(j / max(1, len(Ts) - 1))
        for r in R["mc"]:
            if r["T"] != T:
                continue
            N = np.array(r["L"]) ** 2
            ax[0].plot(N, r["C"], "-o" if r["delta"] else "--", color=col, ms=3,
                       label=f"T={T}" if r["delta"] else None)
    ax[0].axhline(1, color=RED, lw=1)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("spins N")
    ax[0].set_ylabel("collective information C(m_s), nats")
    ax[0].set_title("One-nat test (dashed: antiferromagnet)")
    ax[0].legend(fontsize=7, frameon=False, ncol=2)
    for d, col in ((0.0, GREY), (0.5, BLUE)):
        rows = [r for r in R["mc"] if r["delta"] == d]
        ax[1].plot([r["T"] for r in rows], [r["binder"][-1] for r in rows], "-o", color=col, ms=3,
                   label=f"Binder U, L={rows[0]['L'][-1]}, δ={d}")
        ax[1].plot([r["T"] for r in rows], [r["binder"][-2] for r in rows], ":", color=col)
    ax[1].set_xlabel("T (J1)")
    ax[1].set_ylabel("Binder cumulant")
    ax[1].legend(fontsize=7, frameon=False)
    ax[1].set_title("Ordering temperature (dotted: next smaller L)")
    _save(fig, out, "am1_onenat")
    plt.close(fig)


def fig_level2(R, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for r in R["level2"]:
        col = BLUE if r["delta"] else GREY
        mk = {0.9: "o", 1.1: "s", 1.6: "^"}.get(r["T"], "o")
        ax[0].scatter(r["C_ms"], r["C_phi2"], color=col, marker=mk, s=18,
                      label=f"δ={r['delta']}, T={r['T']}")
        tw = [np.nan if v is None else v for v in r["twin_phi2"]]
        tm = [np.nan if v is None else v for v in r["twin_ms"]]
        ax[1].plot(np.array(r["L"]) ** 2, np.array(tw) / np.array(tm), "-" + mk, color=col, ms=4,
                   label=f"δ={r['delta']}, T={r['T']}")
    lim = [1e-2, 100]
    ax[0].plot(lim, lim, color=RED, lw=1)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("C of the spin order m_s (nats)")
    ax[0].set_ylabel("C of the split bands Φ2 (nats)")
    ax[0].set_title("Level 2 copies level 1 (on or under the diagonal)")
    ax[0].legend(fontsize=6, frameon=False)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("spins N")
    ax[1].set_ylabel("twin nats read by the bands / twin nats in m_s")
    ax[1].set_title("Uniform band readout of the Néel sign")
    ax[1].legend(fontsize=6, frameon=False)
    _save(fig, out, "am1_level2")
    plt.close(fig)


def fig_clocks(R, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    rs = sorted({c["Delta_over_w"] for c in R["clocks"]})
    cols = [GREY, GREEN, ORANGE, BLUE, RED]
    for r, col in zip(rs, cols):
        cs = sorted([c for c in R["clocks"] if c["Delta_over_w"] == r], key=lambda c: c["Q"])
        Q = [c["Q"] for c in cs]
        ax[0].plot(Q, [c["N_max"] for c in cs], "o", color=col,
                   label="antiferromagnet (Δ=0)" if r == 0 else f"Δ/ω̄ = {r:.3f}")
        ax[0].plot(Q, [c["pred"]["N_pred"] for c in cs], "-", color=col, lw=1)
    Qg = np.geomspace(20, 5000, 50)
    ax[0].plot(Qg, np.sqrt(2 * Qg / (4 / (np.pi * Qg)) ** (1 / 3)), ":", color="k", lw=1,
               label="heuristic bound √(2Q/r*) ∝ Q^(2/3)")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("magnon quality factor Q = ω̄ / linewidth")
    ax[0].set_ylabel("most instants from one snapshot, N_T")
    ax[0].set_title("Chiral splitting turns a snapshot into a vernier clock")
    ax[0].legend(fontsize=7, frameon=False)
    Qp = max(c["Q"] for c in R["clocks"] if c["Q"] <= 1000)
    for r, col in zip(rs, cols):
        c = [c for c in R["clocks"] if c["Delta_over_w"] == r and c["Q"] == Qp][0]
        ax[1].plot(c["T_periods"], c["N_T"], "-o", color=col, ms=3,
                   label="Δ=0" if r == 0 else f"Δ/ω̄ = {r:.3f}")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("history length T (fast periods)")
    ax[1].set_ylabel("N_T")
    ax[1].set_title(f"Snapshot time count, Q = {Qp}")
    ax[1].legend(fontsize=7, frameon=False)
    _save(fig, out, "am1_clocks")
    plt.close(fig)


def figures(R, out):
    import matplotlib
    matplotlib.use("Agg")
    fig_magnons(out)
    fig_onenat(R, out)
    fig_level2(R, out)
    fig_clocks(R, out)
