"""Figures for study C2 (``nprime cosmo-opt``). Same palette and watermark as the gallery."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .explained import _plt, _finish, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from . import cosmo as C
from . import cosmo_opt as O

YELLOW = "#e5b53b"
MCOL = {"lcdm": INK, "wcdm": AQUA, "w0wa": ORANGE, "hde": BLUE, "thde": YELLOW, "lscdm": RED}
MNAME = {"lcdm": "ΛCDM", "wcdm": "wCDM", "w0wa": "w0waCDM (DESI form)", "hde": "holographic DE",
         "thde": "Tsallis/Barrow", "lscdm": "sign-switching Λ"}


def _tern(X):
    """Barycentric (radiation, matter, dark energy) -> plane."""
    r, m, d = X
    return m + d / 2, d * math.sqrt(3) / 2


def fig_simplex(R, p, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=110)
    # KL contours = ln(S_dS,inst / S_H) = -ln Omega_de
    n = 300
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, math.sqrt(3) / 2, n))
    d = ys * 2 / math.sqrt(3)
    m = xs - d / 2
    r = 1 - m - d
    inside = (r >= 0) & (m >= 0) & (d > 0)
    kl = np.where(inside, -np.log(np.clip(d, 1e-12, None)), np.nan)
    cs = ax.contourf(xs, ys, kl, levels=[0, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16], cmap="viridis_r", alpha=0.85)
    cb = fig.colorbar(cs, ax=ax, shrink=0.7)
    cb.set_label("entropy deficit  ln(S_dS / S_H) = KL(dark-energy corner ‖ Ω)")
    # replicator vector field (Lambda: fitness -3w = (-1, 0, 3))
    f = np.array([-1.0, 0.0, 3.0])
    g = np.linspace(0.04, 0.96, 13)
    for a_ in g:
        for b_ in g:
            if a_ + b_ >= 0.97:
                continue
            X = np.array([a_, b_, 1 - a_ - b_])
            v = X * (f - X @ f)
            x0, y0 = _tern(X)
            x1, y1 = _tern(X + 0.04 * v / (np.linalg.norm(v) + 1e-12))
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    lna = np.linspace(math.log(1e-8), math.log(30), 3000)
    c = O.composition("lcdm", p, lna)
    X = np.vstack([c["Or"], c["Om"], c["Ode"]])
    x, y = _tern(X)
    ax.plot(x, y, color=ORANGE, lw=5, zorder=5, label="our universe (ΛCDM fit, a = 10⁻⁸ → 30)")
    c0 = O.composition("lcdm", p, np.array([0.0]))
    xt, yt = _tern(np.vstack([c0[k] for k in ("Or", "Om", "Ode")]))
    ax.plot(xt, yt, "o", color=RED, ms=14, zorder=6, label="today: 69 % of the final horizon entropy")
    ax.plot([0, 1, 0.5, 0], [0, 0, math.sqrt(3) / 2, 0], color=INK, lw=1.5)
    ax.text(-0.03, -0.04, "radiation\n(w = 1/3)", ha="center", va="top", fontsize=13)
    ax.text(1.03, -0.04, "matter\n(w = 0)", ha="center", va="top", fontsize=13)
    ax.text(0.5, math.sqrt(3) / 2 + 0.02, "dark energy Λ (w = −1)\nde Sitter: maximum entropy", ha="center", va="bottom",
            fontsize=13)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("1. Cosmic history as steepest ascent on the composition triangle\n"
                 "(the Friedmann flow is a replicator / Fisher–Rao gradient flow)", fontsize=14, pad=60)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), fontsize=11, ncol=2)
    return _finish(fig, str(out / "co01_simplex.jpg"))


def fig_q(R, figdata, out):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), dpi=110)
    z = O.ZGRID
    for ax, combo in zip(axes, ("BAO+CMB+SN", "BAO+CMB")):
        for m in ("lcdm", "w0wa"):
            k = f"qband|{combo}|{m}"
            if k not in figdata:
                continue
            b = figdata[k]
            ax.fill_between(z, b[0], b[4], color=MCOL[m], alpha=0.15, lw=0)
            ax.fill_between(z, b[1], b[3], color=MCOL[m], alpha=0.35, lw=0)
            ax.plot(z, b[2], color=MCOL[m], lw=2.2, label=MNAME[m])
        ax.axhline(0, color=MUTED, lw=1, ls=":")
        ax.set_xlabel("redshift z"); ax.set_ylabel("deceleration q (negative = accelerating)")
        e = R["R2_R3_posterior"].get(combo, {}).get("w0wa")
        if e:
            ax.set_title(f"{combo}: w0wa has q rising today in {100 * e['P_dq0_positive']:.1f} % of the posterior",
                         fontsize=12)
        ax.legend(loc="upper right", fontsize=11)
        ax.set_xlim(0, 3)
    fig.suptitle("2. Fisher's theorem test: with constant-w ingredients q can only fall. Does the data agree?",
                 fontsize=14)
    fig.tight_layout()
    return _finish(fig, str(out / "co02_q_monotone.jpg"))


def fig_entropy(R, p, curves4, out):
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=110)
    f = C.future_history("lcdm", p, amax=30, n=4000)
    S = f["S"] / f["S"][-1]
    ax.plot(f["t"], S, color=ORANGE, lw=2.5)
    c = O.composition("lcdm", p, np.log(f["a"]))
    i = int(np.argmin(np.abs(c["Ode"] - 1 / 3)))
    ax.axvline(f["t"][i], color=RED, ls="--", lw=1.4)
    ax.text(f["t"][i] + 0.5, 0.05, f"inflection = acceleration onset\nΩΛ = 1/3, z = {1 / f['a'][i] - 1:.2f}",
            color=RED, fontsize=11)
    t0 = float(np.interp(1.0, f["a"], f["t"]))
    ax.axvline(t0, color=INK, ls=":", lw=1.2); ax.text(t0 + 0.5, 0.9, "today", fontsize=11)
    ax.set_xlim(0, 60)
    ax.set_xlabel("cosmic time [Gyr]"); ax.set_ylabel("horizon entropy S_H / S_dS")
    ax.set_title("3a. Horizon entropy: convex growth, then saturation", fontsize=13)
    cols = [INK, AQUA, BLUE, YELLOW, ORANGE, RED]
    for (w, cv), col in zip(curves4.items(), cols):
        lab = "w = −1 (Λ): finite maximum" if float(w) == -1 else f"w = {float(w):.2f}: no maximum"
        bx.plot(cv["t"], np.exp(cv["lnS"]), color=col, lw=2.2, label=lab)
    bx.set_yscale("log"); bx.set_xlabel("Gyr after today"); bx.set_ylabel("S_H / S_H(today)")
    bx.set_title("3b. Greedy vs bounded: larger w gives more entropy; only Λ has a ceiling", fontsize=13)
    bx.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    return _finish(fig, str(out / "co03_entropy_paths.jpg"))


def fig_multidim(R, figdata, out):
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=110)
    sc, lab = figdata["pc_scores"], figdata["pc_labels"]
    for m in MCOL:
        s = lab == m
        if s.any():
            ax.scatter(sc[s, 0], sc[s, 1], s=8, color=MCOL[m], alpha=0.6, label=MNAME[m], lw=0)
    ev = R["R6_pca"]["explained"]
    ax.set_xlabel(f"PC1 of q(z) ({100 * ev[0]:.1f} % of variance)")
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.1f} %)")
    ax.set_title("4a. Functional PCA of 900 fitted expansion histories", fontsize=13)
    ax.legend(fontsize=10, markerscale=3)
    psi, kl = figdata["dm_psi"], figdata["dm_kl"]
    h = bx.scatter(psi[:, 0], psi[:, 1], c=np.log10(np.clip(kl, 1e-6, None)), s=6, cmap="cividis", lw=0)
    cb = fig.colorbar(h, ax=bx); cb.set_label("log10 entropy deficit ln(S_dS/S_H)")
    rho = R["R6_diffusion"]["spearman_psi1"]
    bx.set_xlabel("diffusion coordinate ψ1"); bx.set_ylabel("ψ2")
    bx.set_title(f"4b. Diffusion map of cosmic states: |ρ(ψ1, deficit)| = {rho['KL_entropy_deficit']:.3f}", fontsize=13)
    fig.tight_layout()
    return _finish(fig, str(out / "co04_multidim.jpg"))


def fig_cep(R, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 6), dpi=110)
    c = R["R8_cep"]
    x = np.array(c["log10_L_over_obs"])
    for k, col, lab in (("A_diamond_only", BLUE, "A: Λ changes only the causal diamond"),
                        ("B_diamond_and_halos", ORANGE, "B: Λ also stops halo formation")):
        ax.plot(x, c[k]["pdf"], color=col, lw=2.5,
                label=f"{lab}  (P(Λ < Λobs) = {c[k]['P_below_obs']:.2f})")
    ax.axvline(0, color=RED, lw=2, ls="--"); ax.text(0.05, 0.03, "observed Λ", color=RED, fontsize=12)
    ax.set_xlabel("log10 (Λ / Λ observed)"); ax.set_ylabel("probability per decade")
    ax.set_title("5. Weighting each Λ by the entropy its universe produces: the observed Λ is typical", fontsize=13)
    ax.legend(fontsize=11, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    ax.set_ylim(0, 0.75)
    return _finish(fig, str(out / "co05_cep_lambda.jpg"))


def fig_ledger(R, p, out):
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=110)
    L = R["R7_ledger"]
    hist = [h for h in L["history"] if h["z"] <= 20]
    z = np.array([h["z"] for h in hist])
    ax.plot(1 + z, [h["log10_S"] for h in hist], "o-", color=ORANGE, lw=2.5, label="matter + radiation + black holes")
    ax.axhline(L["log10_S_max"], color=RED, ls="--", lw=1.5, label="all matter in one black hole (Penrose bound)")
    ax.axhline(math.log10(L["S_dS"]), color=AQUA, ls=":", lw=1.5, label="de Sitter horizon (final maximum)")
    ax.axhline(math.log10(L["contents"]["cmb_photons"] + L["contents"]["relic_neutrinos"]), color=MUTED, ls="-.", lw=1.2, label="photons + neutrinos (constant: expansion is adiabatic)")
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xlabel("1 + z (time runs to the right)"); ax.set_ylabel("log10 entropy / k_B (observable universe)")
    ax.set_title("6a. Entropy ledger: gravity, not cooling, does the work", fontsize=13)
    ax.legend(fontsize=9.5, loc="center left")
    zz = np.geomspace(1e-2, 1100, 300)
    D = O.growth("lcdm", p, -np.log1p(zz))
    bx.plot(1 + zz, 0.81 * D, color=BLUE, lw=2.5)
    bx.set_xscale("log"); bx.set_yscale("log"); bx.invert_xaxis()
    bx.axhline(1, color=MUTED, ls=":")
    bx.set_xlabel("1 + z"); bx.set_ylabel("σ8(z): rms clumping on 8 Mpc/h")
    bx.set_title("6b. Weyl proxy: starts smooth, then clumps", fontsize=13)
    fig.tight_layout()
    return _finish(fig, str(out / "co06_ledger_weyl.jpg"))


def fig_fisher(R, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 6), dpi=110)
    for m in ("lcdm", "w0wa"):
        fr = R["R5_fisher_rao"].get(m)
        if not fr:
            continue
        cv = fr["curve"]
        ax.plot(cv["lna"], np.array(cv["L"]) / math.pi, color=MCOL[m], lw=2.4,
                label=f"{MNAME[m]}: total {fr['length_total'] / math.pi:.2f} π, {100 * fr['fraction_done_today']:.0f} % done today")
    ax.axvline(0, color=RED, ls="--"); ax.text(0.2, 0.1, "today", color=RED)
    ax.axhline(1, color=MUTED, ls=":"); ax.text(-20, 1.03, "shortest path radiation → Λ (geodesic, π)", color=MUTED)
    ax.set_xlabel("ln a"); ax.set_ylabel("Fisher–Rao distance travelled / π")
    ax.set_title("7. The information clock: distance travelled on the composition simplex", fontsize=13)
    ax.legend(fontsize=11, loc="upper left")
    return _finish(fig, str(out / "co07_fisher_rao.jpg"))


def make_all(out):
    out = Path(out)
    R = json.loads((out / "results.json").read_text())
    fd = dict(np.load(out / "figdata.npz"))
    curves4 = json.loads((out / "curves4.json").read_text())
    p = np.array(R["p_lcdm"])
    return [fig_simplex(R, p, out), fig_q(R, fd, out), fig_entropy(R, p, curves4, out), fig_multidim(R, fd, out),
            fig_cep(R, out), fig_ledger(R, p, out), fig_fisher(R, out)]


def paper_figs(results_dir, out="docs/paper/entropy-optimisation/figs"):
    """Light-background vector figures for the C2 paper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    src = Path(results_dir)
    R = json.loads((src / "results.json").read_text())
    fd = dict(np.load(src / "figdata.npz"))
    curves4 = json.loads((src / "curves4.json").read_text())
    p = np.array(R["p_lcdm"])
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    col = {"lcdm": "k", "w0wa": "#d55e00"}
    # fig 1: q(z) bands
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, combo in zip(axes, ("BAO+CMB+SN", "BAO+CMB")):
        for m in ("lcdm", "w0wa"):
            b = fd.get(f"qband|{combo}|{m}")
            if b is None:
                continue
            ax.fill_between(O.ZGRID, b[1], b[3], color=col[m], alpha=0.25, lw=0)
            ax.plot(O.ZGRID, b[2], color=col[m], lw=1.2, label={"lcdm": r"$\Lambda$CDM", "w0wa": r"$w_0w_a$"}[m])
        ax.axhline(0, color="grey", lw=0.6, ls=":")
        ax.set_xlim(0, 3); ax.set_xlabel("$z$"); ax.set_title(combo, fontsize=8)
    axes[0].set_ylabel("$q(z)$"); axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig1_q.pdf"); plt.close(fig)
    # fig 2: S_H(t) and greedy vs bounded
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    f = C.future_history("lcdm", p, amax=30, n=4000)
    c = O.composition("lcdm", p, np.log(f["a"]))
    ax.plot(f["t"], f["S"] / f["S"][-1], "k", lw=1.2)
    i = int(np.argmin(np.abs(c["Ode"] - 1 / 3)))
    ax.axvline(f["t"][i], color="#d55e00", ls="--", lw=0.8)
    ax.axvline(float(np.interp(1.0, f["a"], f["t"])), color="grey", ls=":", lw=0.8)
    ax.set_xlim(0, 50); ax.set_xlabel("$t$ [Gyr]"); ax.set_ylabel(r"$S_H/S_{\rm dS}$")
    for w, cv in curves4.items():
        bx.plot(cv["t"], np.exp(cv["lnS"]), lw=1.1, label=f"$w={float(w):.2f}$")
    bx.set_yscale("log"); bx.set_xlabel("Gyr after today"); bx.set_ylabel(r"$S_H/S_H(t_0)$")
    bx.legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(out / "fig2_entropy.pdf"); plt.close(fig)
    # fig 3: CEP and Fisher-Rao length
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ce = R["R8_cep"]
    x = np.array(ce["log10_L_over_obs"])
    ax.plot(x, ce["A_diamond_only"]["pdf"], color="#0072b2", lw=1.2, label="A: diamond only")
    ax.plot(x, ce["B_diamond_and_halos"]["pdf"], color="#d55e00", lw=1.2, label="B: diamond + halos")
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.set_xlabel(r"$\log_{10}(\Lambda/\Lambda_{\rm obs})$"); ax.set_ylabel("probability per decade")
    ax.legend(frameon=False, fontsize=6)
    for m in ("lcdm", "w0wa"):
        fr = O.fisher_rao(m, np.median(np.array([p]), axis=0) if m == "lcdm" else np.array(R["p_w0wa"]))
        bx.plot(fr["curve"]["lna"], np.array(fr["curve"]["L"]) / math.pi, color=col[m], lw=1.2,
                label={"lcdm": r"$\Lambda$CDM", "w0wa": r"$w_0w_a$ (CPL continued)"}[m])
    bx.axhline(1, color="grey", ls=":", lw=0.8); bx.axvline(0, color="grey", ls="--", lw=0.8)
    bx.set_xlabel(r"$\ln a$"); bx.set_ylabel(r"Fisher–Rao length $/\pi$"); bx.legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(out / "fig3_cep_fr.pdf"); plt.close(fig)
    return str(out)
