"""Figures t01-t09 for study K1 (turbulence intermittency). Gallery palette + watermark."""
from __future__ import annotations

import glob
import os

import numpy as np

from ..explained import _plt, _finish, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from . import analysis as A

PURPLE = "#b48ce8"
YELLOW = "#e5b53b"
DCOL = {"NREL 256^3 (public DNS)": BLUE, "Own DNS 128^3": ORANGE, "Own DNS 256^3": AQUA}
MCOL = {"K41": MUTED, "K62 log-normal": YELLOW, "She-Leveque": RED, "log-Poisson (beta, C free)": AQUA,
        "beta-model": "#6c7489", "p-model": PURPLE}


def _lbl(tag):
    return tag.replace("^3", "³")


def chi_pred(zfun, p=4):
    """Multifractal 'bridge': growth exponent of the gradient flatness with Re, from inertial exponents."""
    hs = np.linspace(-0.5, 1.5, 2001)
    ps = np.linspace(0, 30, 3001)
    C = np.array([np.max(zfun(ps) - ps * h) for h in hs])

    def m(q):
        return np.min((q * (hs - 1) + C) / (1 + hs))

    return -(m(p) - (p / 2) * m(2))


def t01_flow(res, path):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), dpi=110)
    for tag, c in res["fields"].items():
        E = np.array(c["E"])
        k = np.arange(len(E))
        eta = c["eta"]
        m = k > 0
        ax[0].loglog(k[m] * eta, E[m] * k[m] ** (5 / 3) / c["eps"] ** (2 / 3), color=DCOL.get(tag, INK), lw=2,
                     label=f"{_lbl(tag)}, Re$_\\lambda$≈{c['Re_lam']:.0f}")
        rr = np.array(c["rr"]) / eta
        ax[1].semilogx(rr, c["four_fifths"], "o-", color=DCOL.get(tag, INK), ms=4, lw=1.6, label=_lbl(tag))
    ax[0].axhline(1.6, color=MUTED, ls=":", lw=1)
    ax[0].text(2e-2, 1.75, "Kolmogorov constant ≈ 1.6", color=MUTED, fontsize=11)
    ax[0].set_xlabel("wavenumber × Kolmogorov length  kη")
    ax[0].set_ylabel("E(k) k$^{5/3}$ / ε$^{2/3}$")
    ax[0].set_title("Energy spectra, compensated")
    ax[0].legend(loc="lower left")
    ax[1].axhline(1, color=MUTED, ls=":", lw=1)
    ax[1].text(1.5, 1.03, "exact 4/5 law (needs infinite Re)", color=MUTED, fontsize=11)
    ax[1].set_ylim(0, 1.15)
    ax[1].set_xlabel("separation r / η")
    ax[1].set_ylabel("−S₃(r) / (4/5 ε r)")
    ax[1].set_title("Kolmogorov's 4/5 law")
    fig.tight_layout()
    return _finish(fig, path)


def t02_exponents(res, path):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.4), dpi=110)
    p = np.linspace(0, 8.5, 200)
    for name in ("K41", "She-Leveque"):
        f, _ = A.MODELS[name]
        ax[0].plot(p, f(p), color=MCOL[name], lw=1.6, ls="--" if name == "K41" else "-", label=name)
        ax[1].plot(p, f(p) - p / 3, color=MCOL[name], lw=1.6, ls="--" if name == "K41" else "-")
    for tag, c in res["fields"].items():
        for which, mk in (("L", "o"), ("T", "s")):
            z = np.array(c["zeta_" + which])
            dz = np.array(c["dzeta_" + which])
            lab = f"{_lbl(tag)} {'longitudinal' if which == 'L' else 'transverse'}"
            col = DCOL.get(tag, INK)
            ax[0].errorbar(A.PS, z, dz, fmt=mk, color=col, mfc=col if which == "L" else BG, ms=7, label=lab)
            ax[1].errorbar(A.PS, z - A.PS / 3, dz, fmt=mk, color=col, mfc=col if which == "L" else BG, ms=7)
    s = res["sabra"]["1e-09"]
    ax[0].errorbar(A.PS, s["zeta"], s["dzeta"], fmt="D", color=PURPLE, ms=6, label="Sabra shell model, Re≈10⁹")
    ax[1].errorbar(A.PS, np.array(s["zeta"]) - A.PS / 3, s["dzeta"], fmt="D", color=PURPLE, ms=6)
    ax[0].set_xlabel("moment order p")
    ax[0].set_ylabel("ζₚ  (extended self-similarity, ζ₃ = 1)")
    ax[0].set_title("Scaling exponents of velocity differences")
    ax[0].legend(fontsize=10, loc="upper left")
    ax[1].set_xlabel("moment order p")
    ax[1].set_ylabel("ζₚ − p/3   (0 = Kolmogorov 1941)")
    ax[1].set_title("The anomaly ζₚ − p/3")
    fig.tight_layout()
    return _finish(fig, path)


def t03_scoreboard(res, path):
    plt = _plt()
    rows = []
    for tag, c in res["fields"].items():
        rows.append((_lbl(tag) + " L", c["fits_L"]))
        rows.append((_lbl(tag) + " T", c["fits_T"]))
    for tag in ("1e-06", "1e-09"):
        if "fits" in res["sabra"][tag]:
            rows.append((f"Sabra ν={tag}", res["sabra"][tag]["fits"]))
    names = list(A.MODELS)
    M = np.array([[r[1][n]["rms"] for n in names] for r in rows])
    fig, ax = plt.subplots(figsize=(14, 0.55 * len(rows) + 2.5), dpi=110)
    im = ax.imshow(np.log10(M), cmap="viridis_r", aspect="auto", vmin=-3.3, vmax=-0.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color=BG if np.log10(M[i, j]) < -1.7 else INK, fontsize=11)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(" (beta, C free)", "\n(β, C fitted)") for n in names], fontsize=11)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=11)
    ax.set_title("Model scoreboard: rms error of each model's ζₚ (p = 1…8), lower is better")
    fig.colorbar(im, ax=ax, label="log₁₀ rms error")
    fig.tight_layout()
    return _finish(fig, path)


def t04_sabra(res, path):
    plt = _plt()
    s = res["sabra"]
    tags = [t for t in s if s[t].get("zeta")]
    re = np.array([1 / float(t) for t in tags])
    Z = np.array([s[t]["zeta"] for t in tags])
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), dpi=110)
    cm = plt.get_cmap("viridis")
    for i, p in enumerate(A.PS):
        ax[0].semilogx(re, Z[:, i] - p / 3, "o-", color=cm(i / 7), label=f"p={int(p)}")
    ax[0].axhline(0, color=MUTED, ls=":")
    ax[0].set_xlabel("Reynolds number 1/ν")
    ax[0].set_ylabel("ζₚ − p/3")
    ax[0].set_title("Sabra: anomaly vs Reynolds number")
    ax[0].legend(ncol=4, fontsize=10)
    nsh = np.array([len(s[t]["idx"]) for t in tags])
    d6 = 2 - Z[:, 5]
    ax[1].plot(nsh, d6, "o-", color=PURPLE, lw=2, label="μ₆ = 2 − ζ₆ (Sabra)")
    ax[1].axhline(2 - A.m_sl(6), color=RED, ls="--", label="She-Leveque 2 − ζ₆ = 0.222")
    ax[1].set_xlabel("number of shells in the inertial range")
    ax[1].set_ylabel("intermittency μ₆ = 2 − ζ₆")
    ax[1].set_ylim(0, 0.4)
    ax[1].set_title("Anomaly vs length of the cascade")
    ax[1].legend()
    fig.tight_layout()
    return _finish(fig, path)


def t05_bridge(res, path):
    plt = _plt()
    s = res["sabra"]
    tags = list(s)
    nu = np.array([float(t) for t in tags])
    Fg = np.array([s[t]["F_grad"] for t in tags])
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.4), dpi=110)
    ax[0].loglog(1 / nu, Fg, "o", color=PURPLE, ms=8, label="Sabra: flatness of the gradient signal")
    b = res["bridge"]
    m = nu <= 1e-3
    x = 1 / nu[m]
    x0, y0 = x[-1], Fg[m][-1]
    for name, chi in b["sabra_pred"].items():
        ax[0].loglog(x, y0 * (x / x0) ** chi, color=MCOL[name], lw=1.8, label=f"{name}: Re^{chi:.3f}")
    ax[0].text(1.2, 120, f"measured slope {b['sabra_slope']:.3f} ± {b['sabra_slope_err']:.3f}", color=INK, fontsize=12)
    ax[0].axhline(3, color=MUTED, ls=":")
    ax[0].set_xlabel("Reynolds number 1/ν")
    ax[0].set_ylabel("gradient flatness")
    ax[0].set_title("Bridge test (Sabra)")
    ax[0].legend(fontsize=9.5, loc="lower right")
    # DNS: derivative flatness vs Re_lambda
    em = res.get("emergence_dns", [])
    if em:
        R = np.array([e["Re_lam"] for e in em])
        F4 = np.array([e["M"]["4"] for e in em])
        dF = np.array([e["Msd"]["4"] for e in em])
        S3 = np.array([-e["M"]["3"] for e in em])
        ax[1].errorbar(R, F4, dF, fmt="o", color=ORANGE, ms=7, label="own DNS series: flatness of ∂u/∂x")
        ax[1].plot(R, S3 * 10, "^", color=YELLOW, ms=7, label="−skewness × 10")
    for tag, c in res["fields"].items():
        ax[1].plot(c["Re_lam"], c["grad"]["4"], "s", color=DCOL.get(tag, INK), ms=10, label=f"{_lbl(tag)}")
    ax[1].axhline(3, color=MUTED, ls=":")
    ax[1].text(3.2, 3.1, "Gaussian = 3", color=MUTED, fontsize=11)
    if b.get("dns_onset"):
        ax[1].axvline(b["dns_onset"], color=RED, ls="--", lw=1.2)
        ax[1].text(b["dns_onset"] * 1.05, 4.3, f"onset Re$_\\lambda$≈{b['dns_onset']:.1f}", color=RED)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Taylor Reynolds number Re$_\\lambda$")
    ax[1].set_ylabel("flatness of ∂u/∂x")
    ax[1].set_title("Onset in a real flow (DNS)")
    ax[1].legend(fontsize=9.5, loc="upper left")
    fig.tight_layout()
    return _finish(fig, path)


def t06_entropy(res, path):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), dpi=110)
    for tag, c in res["fields"].items():
        ax[0].semilogx(np.array(c["rr"]) / c["eta"], c["KL"], "o-", color=DCOL.get(tag, INK), ms=4, label=_lbl(tag))
        ax[1].loglog(np.array(c["F"]) - 3, c["KL"], "o", color=DCOL.get(tag, INK), ms=6, label=_lbl(tag))
    for t in ("1e-05", "1e-07", "1e-09"):
        s = res["sabra"][t]
        F = np.array(s["F"])
        kl = np.array(s["KL"])
        ok = np.zeros(len(F), bool)
        ok[s["idx"]] = True
        ok &= np.isfinite(F) & np.isfinite(kl) & (F > 3.01)
        ax[1].loglog(F[ok] - 3, kl[ok], "D", color=PURPLE, ms=5, alpha=0.6, label="Sabra shells" if t == "1e-05" else None)
    cK = np.array(res["castaing"])
    ax[1].loglog(cK[:, 1] - 3, cK[:, 0], color=INK, lw=2, label="Castaing log-normal mixture (no fit)")
    ax[0].set_xlabel("separation r / η")
    ax[0].set_ylabel("relative entropy D(P‖Gauss)  [nats]")
    ax[0].set_title("Relative entropy vs separation")
    ax[0].legend()
    ax[1].set_xlabel("excess flatness F − 3")
    ax[1].set_ylabel("relative entropy D(P‖Gauss)")
    ax[1].set_title("Relative entropy vs flatness")
    ax[1].legend(fontsize=10)
    fig.tight_layout()
    return _finish(fig, path)


def t07_network(res, path):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.0), dpi=110)
    c = res["fields"]["NREL 256^3 (public DNS)"]
    k = np.arange(len(c["hvg"]["u"]))
    lam = np.log(1.5)
    for i, (key, title) in enumerate((("u", "velocity along a line"), ("eps", "log dissipation along a line"))):
        d = np.array(c["hvg"][key], float)
        sd = np.array(c["hvg"][key + "_sur"], float)
        ax[i].semilogy(k[2:], d[2:] / d.sum(), "o-", color=BLUE, label="DNS data")
        ax[i].semilogy(k[2:], sd[2:] / sd.sum(), "s--", color=ORANGE, mfc=BG, label="same spectrum, random phases")
        ax[i].semilogy(k[2:], (1 / 3) * (2 / 3) ** (k[2:] - 2), ":", color=MUTED, label="uncorrelated noise (exact)")
        ax[i].set_xlim(1.5, 25)
        ax[i].set_xlabel("visibility-graph degree k")
        ax[i].set_ylabel("P(k)")
        ax[i].set_title(f"Network view: {title}")
        ax[i].legend(fontsize=10)
    fig.tight_layout()
    return _finish(fig, path)


def t08_geometry(res, path, work):
    plt = _plt()
    from . import analysis as A2
    fn = sorted(glob.glob(os.path.join(work, "nrel", "r00_t*.npy")))[-1]
    u = np.load(fn)
    g = A2.gradients(u - u.mean(axis=(1, 2, 3), keepdims=True))
    en = g["enst"] / g["enst"].mean()
    ep = g["eps_over_nu"] / g["eps_over_nu"].mean()
    fig = plt.figure(figsize=(17, 6.6), dpi=110)
    a1 = fig.add_axes([0.01, 0.08, 0.27, 0.78])
    a2 = fig.add_axes([0.30, 0.08, 0.27, 0.78])
    a3 = fig.add_axes([0.76, 0.2, 0.22, 0.66])
    a1.imshow(np.log10(en[:, :, 100:132].max(2)).T, origin="lower", cmap="magma", vmin=0, vmax=2)
    a1.set_title("Intense vorticity (max over a slab)\nthin tubes", fontsize=14)
    a2.imshow(np.log10(ep[:, :, 100:132].max(2)).T, origin="lower", cmap="viridis", vmin=0, vmax=1.8)
    a2.set_title("Intense dissipation (same slab)\nsheets wrapped around the tubes", fontsize=14)
    for a in (a1, a2):
        a.set_xticks([])
        a.set_yticks([])
    geo = res["fields"]["NREL 256^3 (public DNS)"]["geometry"]
    labs, lin, pla = [], [], []
    for key in ("enst>8", "enst>16", "eps>8", "eps>16"):
        labs.append(key.replace("enst", "vorticity²").replace("eps", "dissipation").replace(">", " > ") + "×mean")
        lin.append(geo[key]["linearity"])
        pla.append(geo[key]["planarity"])
    y = np.arange(len(labs))
    a3.barh(y - 0.18, lin, 0.36, color=RED, label="line-likeness 1 − λ₂/λ₁")
    a3.barh(y + 0.18, pla, 0.36, color=AQUA, label="flatness 1 − λ₃/λ₂")
    a3.set_yticks(y)
    a3.set_yticklabels(labs, fontsize=11)
    a3.set_xlim(0, 1)
    a3.set_title("Shape of intense structures\n(median)", fontsize=14)
    a3.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=1)
    return _finish(fig, path)


def t09_memory(res, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 6), dpi=110)
    for t, col in (("1e-06", BLUE), ("1e-09", PURPLE)):
        mi = np.array(res["sabra"][t]["mi"])
        n = np.arange(len(mi))
        ax.plot(n, mi[:, 0] - mi[:, 1], "o-", color=col, label=f"Sabra ν={t}: mutual information (bias removed)")
        ax.plot(n, mi[:, 2], "s--", color=col, mfc=BG, label=f"ν={t}: correlation of successive log-multipliers")
    ax.axhline(0, color=MUTED, ls=":")
    ax.set_xlabel("step down the cascade (inertial shells)")
    ax.set_ylabel("bits / correlation")
    ax.set_title("Does the cascade remember? successive multipliers")
    ax.legend(fontsize=10)
    fig.tight_layout()
    return _finish(fig, path)


def make_all(res, out, work):
    paths = [t01_flow(res, os.path.join(out, "t01_flow_checks.jpg")),
             t02_exponents(res, os.path.join(out, "t02_exponents.jpg")),
             t03_scoreboard(res, os.path.join(out, "t03_model_scoreboard.jpg")),
             t04_sabra(res, os.path.join(out, "t04_sabra_reynolds.jpg")),
             t05_bridge(res, os.path.join(out, "t05_bridge_and_onset.jpg")),
             t06_entropy(res, os.path.join(out, "t06_entropy.jpg")),
             t07_network(res, os.path.join(out, "t07_network.jpg")),
             t08_geometry(res, os.path.join(out, "t08_geometry.jpg"), work),
             t09_memory(res, os.path.join(out, "t09_cascade_memory.jpg"))]
    for p in paths:
        print(p)
    return paths
