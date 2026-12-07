"""Figures for the Navier-Stokes blow-up probe (reads raw/*.npz and results.json)."""
from __future__ import annotations
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .ns_study import load, _name

BLUE, ORANGE, GREEN, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8f98", "#1d2430"
SEQ = plt.get_cmap("viridis")


def _style(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)
    if title:
        ax.set_title(title, fontsize=11, loc="left", color=INK)


def _save(fig, out, name):
    fig.tight_layout()
    p = os.path.join(out, name)
    fig.savefig(p, dpi=150, pil_kwargs={"quality": 88})
    plt.close(fig)
    return p


def make_all(out):
    raw = os.path.join(out, "raw")
    R = json.load(open(os.path.join(out, "results.json")))
    plan = R.get("plan_done", R["plan"])
    made = []
    # ---- ns01: gCLM inviscid scaling
    inv = [p for p in plan["gclm"] if p[1] == 0 and p[0] != 1.0]  # a=1: -sin x is a steady state
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
    for i, (a, nu, N) in enumerate(inv):
        d = load(raw, "gclm", a, nu, N)
        e = R["gclm"][_name("gclm", a, nu, N)]
        f = e.get("fit")
        if not f:
            continue
        T = f["T"]; tt = T - d["t"]; ok = tt > 0
        c = SEQ(i / max(len(inv) - 1, 1))
        axs[0].loglog(tt[ok], d["winf"][ok], color=c, lw=1.4, label=f"a = {a:g}")
        axs[1].loglog(tt[ok], d["ell"][ok], color=c, lw=1.4)
    axs[0].set_xlabel("time left before the fitted blow-up time, T − t"); axs[0].set_ylabel("peak vorticity  max|ω|")
    axs[1].set_xlabel("T − t"); axs[1].set_ylabel("width of the peak  ℓ = max|ω| / max|ω′|")
    axs[0].invert_xaxis(); axs[1].invert_xaxis()
    axs[0].legend(fontsize=8, ncol=2, frameon=False)
    _style(axs[0], "Peak grows as the clock runs out"); _style(axs[1], "…while the peak narrows")
    A = [a for a, nu, N in inv if R["gclm"][_name("gclm", a, nu, N)].get("fit")]
    G = [R["gclm"][_name("gclm", a, 0.0, N)]["fit"]["gamma"] for a, nu, N in inv if R["gclm"][_name("gclm", a, nu, N)].get("fit")]
    axs[2].plot(A, G, "o-", color=BLUE)
    axs[2].axhline(0.5, color=RED, ls="--", lw=1); axs[2].text(A[0], 0.55, "γ = 1/2: below it, viscosity can no longer keep up (scaling argument)", color=RED, fontsize=8)
    axs[2].set_xlabel("advection strength a"); axs[2].set_ylabel("scale exponent γ = c_ℓ / c_ω")
    _style(axs[2], "How fast the peak narrows, per model")
    made.append(_save(fig, out, "ns01_gclm_scaling.jpg"))

    # ---- ns02: gCLM with viscosity: survive or stopped
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.9))
    allv = [e for e in list(R["gclm"].values()) + list(R.get("chk", {}).values()) if e["nu"] > 0]
    arr = R.get("gclm_arrest", [])
    for i, e in enumerate(arr):
        pts = {}
        for v in allv:
            if v["a"] == e["a"] and (v["nu"] not in pts or v["N"] > pts[v["nu"]]["N"]):
                pts[v["nu"]] = v
        n_ = sorted(pts)
        ax[0].loglog([1 / n for n in n_], [pts[n]["wpk"] for n in n_], "o-", color=SEQ(i / max(len(arr) - 1, 1)),
                     label=f"a = {e['a']:g}")
    ax[0].set_xlabel("1 / viscosity"); ax[0].set_ylabel("highest vorticity reached")
    ax[0].legend(fontsize=8, ncol=2, frameon=False); _style(ax[0], "a < 0: viscosity stops it, the peak grows as ν^−q")
    noblow = {e["a"] for k, e in R["gclm"].items() if e["nu"] == 0 and e["status"] == "tmax"}
    for v in allv:
        col = GREY if v["a"] in noblow else (RED if v["status"] == "wstop" else GREEN)
        ax[1].scatter(v["a"], 1 / v["nu"], s=70, marker="s", color=col, edgecolor="none")
    ax[1].set_yscale("log"); ax[1].set_xlabel("advection strength a"); ax[1].set_ylabel("1 / viscosity")
    ax[1].scatter([], [], marker="s", color=RED, label="blows up even with viscosity")
    ax[1].scatter([], [], marker="s", color=GREEN, label="viscosity stops the growth")
    ax[1].scatter([], [], marker="s", color=GREY, label="no blow-up by t = 6 even without viscosity")
    ax[1].axvline(0, color=INK, lw=0.6, ls=":")
    ax[1].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    _style(ax[1], "Who survives viscosity")
    made.append(_save(fig, out, "ns02_gclm_viscous.jpg"))

    # ---- ns03: HL model inviscid profiles + scaling; ns04 viscous arrest
    hinv = [p for p in plan["hl"] if p[0] == 0]
    pbest = hinv[-1]
    for p in hinv:
        if os.path.exists(os.path.join(raw, _name("hl", *p) + ".npz")):
            pbest = p
    d = load(raw, "hl", *pbest); e = R["hl"][_name("hl", *pbest)]; f = e["fit"]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    tt = f["T"] - d["t"]; ok = (tt > 0) & (d["winf"] > 0.5)
    ax[0].loglog(tt[ok], d["winf"][ok], color=BLUE, label="peak vorticity max|ω|")
    ax[0].loglog(tt[ok], d["gth"][ok], color=ORANGE, label="steepest θ slope max|θ′|")
    ax[0].loglog(tt[ok], d["ell"][ok], color=GREEN, label="peak width ℓ")
    ax[0].invert_xaxis(); ax[0].set_xlabel("T − t"); ax[0].legend(fontsize=8, frameon=False)
    _style(ax[0], f"Hou–Luo wall model: c_ω ≈ {f['c_w']:.2f}, c_ℓ ≈ {f['c_l']:.2f}")
    vis = sorted([(v["nu"], v) for v in R["hl"].values() if v["nu"] > 0], key=lambda z: z[0])
    if vis:
        x = np.array([1 / n for n, v in vis]); y = np.array([v["wpk"] for n, v in vis])
        ax[1].loglog(x, y, "o", color=BLUE, label="highest vorticity reached")
        ha = R.get("hl_arrest", {})
        if ha.get("q_measured") is not None:
            xx = np.geomspace(x.min(), x.max(), 20)
            xc = np.exp(np.log(x).mean()); yc = np.exp(np.log(y).mean())
            ax[1].loglog(xx, yc * (xx / xc) ** ha["q_measured"], color=BLUE, lw=1,
                         label=f"fit: grows like ν^−{ha['q_measured']:.3f}")
            if ha.get("q_predicted"):
                ax[1].loglog(xx, yc * (xx / xc) ** ha["q_predicted"], color=RED, ls="--", lw=1,
                             label=f"scaling prediction, our γ: ν^−{ha['q_predicted']:.3f}")
            ax[1].loglog(xx, yc * (xx / xc) ** (1 / (2 * 2.92 - 1)), color=ORANGE, ls=":", lw=1.2,
                         label="scaling prediction, Chen–Hou γ = 2.92: ν^−0.207")
        ax[1].set_xlabel("1 / viscosity"); ax[1].legend(fontsize=8, frameon=False)
    _style(ax[1], "With viscosity the wall collapse is stopped")
    made.append(_save(fig, out, "ns03_houluo.jpg"))

    # ---- ns04: Taylor-Green
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for i, (nu, N, tmax) in enumerate(plan["tg"]):
        if not os.path.exists(os.path.join(raw, _name("tg", nu, N, tmax) + ".npz")):
            continue
        d = load(raw, "tg", nu, N, tmax)
        c = RED if nu == 0 else SEQ(i / max(len(plan["tg"]) - 1, 1))
        lab = "no viscosity" if nu == 0 else f"Re = {1 / nu:.0f}"
        ax[0].plot(d["t"], d["Z"], color=c, label=lab)
        if "spec" in d:
            from .ns_analysis import delta_from_spectra
            dl, td = delta_from_spectra(d["t"], d["spec"], N // 3)
            ok = np.isfinite(dl) & (dl > 0)
            ax[1].semilogy(td[ok], dl[ok], color=c)
        ax[2].plot(d["t"], d["S"], color=c)
    ax[1].axhline(1 / (128 // 3), color=GREY, ls=":", lw=1); ax[1].text(1.2, 1.1 / (128 // 3), "grid limit, 128³ (δ·k_max = 1)", fontsize=8, color=GREY)
    ax[0].set_xlabel("time"); ax[0].set_ylabel("enstrophy (½⟨|ω|²⟩)"); ax[0].legend(fontsize=8, frameon=False)
    ax[1].set_xlabel("time"); ax[1].set_ylabel("analyticity width δ"); ax[2].set_xlabel("time"); ax[2].set_ylabel("spectral entropy S (nats)")
    _style(ax[0], "3D Navier–Stokes, Taylor–Green vortex"); _style(ax[1], "Distance to a singularity, δ(t)"); _style(ax[2], "How many scales are active")
    made.append(_save(fig, out, "ns04_taylor_green.jpg"))

    # ---- ns06: approach to the switch at a = 0, and the arrest exponent per a
    on = R.get("gclm_onset", {}); arr = R.get("gclm_arrest", [])
    if on or arr:
        fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
        for i, (nu, e) in enumerate(sorted(on.items())):
            c = [ORANGE, BLUE][i % 2]
            x = -np.array(e["a"]); y = np.array(e["wpk"])
            ax[0].loglog(x, y, "o", color=c, label=f"ν = {float(nu):g}")
            xx = np.geomspace(x.min() * 0.8, x.max() * 1.1, 20)
            ax[0].loglog(xx, e["C"] * xx ** (-e["p"]), color=c, lw=1, label=f"fit ∝ |a|^−{e['p']:.2f}")
        ax[0].set_xlabel("distance from the switch, |a|  (a < 0)"); ax[0].set_ylabel("highest vorticity reached")
        ax[0].legend(fontsize=8, frameon=False); _style(ax[0], "Approaching a = 0, the stopped peak diverges")
        if arr:
            ax[1].plot([e["a"] for e in arr], [e["q_measured"] for e in arr], "o-", color=BLUE, label="measured q")
            ax[1].plot([e["a"] for e in arr], [e["q_predicted"] for e in arr], "s--", color=RED, label="scaling prediction 1/(2γ − 1)")
            ax[1].set_xlabel("advection strength a"); ax[1].set_ylabel("q in  peak ∝ ν^−q")
            ax[1].legend(fontsize=8, frameon=False); _style(ax[1], "Arrest exponent: right trend, prediction ~30% too small")
        made.append(_save(fig, out, "ns06_gclm_onset.jpg"))

    # ---- ns05: entropy view summary
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    tg = sorted([(v["nu"], v["Smax"]) for v in R["tg"].values() if v["nu"]])
    if tg:
        x = np.log([1 / n for n, s in tg]); y = [s for n, s in tg]
        ax.plot(x, y, "o-", color=GREEN, label=f"3D Taylor–Green (slope {R.get('tg_scaling', {}).get('S_slope', float('nan')):.2f})")
    hl = sorted([(v["nu"], v["Smax"]) for v in R["hl"].values() if v["nu"] > 0])
    if hl:
        x = np.log([1 / n for n, s in hl]); y = [s for n, s in hl]
        ax.plot(x, y, "o-", color=ORANGE, label=f"Hou–Luo wall model (slope {R.get('hl_arrest', {}).get('S_slope', float('nan')):.2f})")
    ax.set_xlabel("ln(1 / viscosity)"); ax.set_ylabel("peak spectral entropy S_max (nats)")
    ax.legend(fontsize=8, frameon=False); _style(ax, "Entropy view: a blow-up needs S → ∞; viscosity caps it")
    made.append(_save(fig, out, "ns05_entropy.jpg"))
    return made
