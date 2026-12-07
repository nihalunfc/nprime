"""Figures for study C1 (``nprime cosmo``). Same palette and watermark as the gallery."""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .explained import _plt, _finish, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from . import cosmo as C

YELLOW = "#e5b53b"
MCOL = {"lcdm": INK, "wcdm": AQUA, "w0wa": ORANGE, "hde": BLUE, "thde": YELLOW, "lscdm": RED}
MNAME = {"lcdm": "ΛCDM (Einstein's Λ)", "wcdm": "wCDM (constant w)", "w0wa": "w0waCDM (DESI form)",
         "hde": "holographic DE (Li 2004)", "thde": "Tsallis/Barrow horizon entropy",
         "lscdm": "sign-switching Λ (ΛsCDM)"}


def _best(R, combo, m):
    return np.array(list(R["fits"][combo][m]["best"].values()))


def fig_hubble(R, out, sn):
    plt = _plt()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 9), dpi=110, sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 1.2]))
    combo = "BAO+CMB+SN"
    ref = _best(R, combo, "lcdm")
    z, DC, E = C.background("lcdm", ref)
    zs = np.geomspace(0.01, 2.3, 300)
    mu_ref = 5 * np.log10((1 + zs) * np.interp(zs, z, DC)) + 25
    hf = ~sn["iscal"]
    zsn = sn["zhd"][hf]
    mu_ref_sn = 5 * np.log10((1 + sn["zhel"][hf]) * np.interp(zsn, z, DC)) + 25
    res = sn["mb"][hf] - mu_ref_sn
    off = np.median(res)
    res -= off
    ax.scatter(zsn, sn["mb"][hf] - off, s=4, color=MUTED, alpha=0.5, lw=0)
    ax.plot(zs, mu_ref, color=INK, lw=1.5)
    ax.set_xscale("log"); ax.set_ylabel("distance modulus μ")
    ax.set_title("1. 1,580 supernovae (Pantheon+) against Einstein's Λ")
    bins = np.geomspace(0.01, 2.3, 16)
    k = np.digitize(zsn, bins)
    for i in range(1, len(bins)):
        s = k == i
        if s.sum() > 3:
            bx.errorbar(np.exp(np.log(zsn[s]).mean()), res[s].mean(), yerr=res[s].std() / math.sqrt(s.sum()),
                        fmt="o", color=INK, ms=5, capsize=2)
    for m in ("wcdm", "w0wa", "hde", "thde", "lscdm"):
        p = _best(R, combo, m)
        z2, D2, _ = C.background(m, p)
        mu = 5 * np.log10((1 + zs) * np.interp(zs, z2, D2)) + 25
        d = mu - mu_ref
        d -= np.interp(0.05, zs, d)          # absolute magnitude is free: compare shapes
        bx.plot(zs, d, color=MCOL[m], lw=2, label=MNAME[m])
    bx.axhline(0, color=INK, lw=1, ls=":")
    bx.set_ylim(-0.15, 0.15); bx.set_xlabel("redshift z (log scale)")
    bx.set_ylabel("μ − μ(ΛCDM)  [mag]")
    bx.legend(loc="lower left", fontsize=11)
    return _finish(fig, os.path.join(out, "cs01_hubble.jpg"))


def _main(R):
    return "BAO+CMB+SN" if "BAO+CMB+SN" in R["fits"] else "BAO+CMB"


def fig_bao(R, out, desi):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=110)
    combo = _main(R)
    ref = _best(R, combo, "lcdm")
    z, DC, E = C.background("lcdm", ref)
    t_ref = C.desi_theory(desi, ref, z, DC, E)
    ratio = desi["v"] / t_ref
    err = desi["sig"] / t_ref
    sym = {"DM_over_rs": ("o", "transverse D_M/r_d"), "DH_over_rs": ("s", "radial D_H/r_d"),
           "DV_over_rs": ("D", "averaged D_V/r_d")}
    for kind, (mk, lab) in sym.items():
        s = np.array([k == kind for k in desi["kind"]])
        dx = {"DM_over_rs": -0.015, "DH_over_rs": 0.015, "DV_over_rs": 0}[kind]
        ax.errorbar(desi["z"][s] + dx, ratio[s], yerr=err[s], fmt=mk, color=INK, ms=7, capsize=3, label=lab,
                    mfc=BG if kind == "DH_over_rs" else INK)
    zz = np.linspace(0.1, 2.5, 200)
    for m in ("w0wa", "hde"):
        p = _best(R, combo, m)
        z2, D2, E2 = C.background(m, p)
        r2, r1 = C.rd_drag(p), C.rd_drag(ref)
        dm = np.interp(zz, z2, D2) / r2 / (np.interp(zz, z, DC) / r1)
        dh = (1 / np.interp(zz, z2, E2) / p[1] / r2) / (1 / np.interp(zz, z, E) / ref[1] / r1)
        ax.plot(zz, dm, color=MCOL[m], lw=2, label=f"{MNAME[m]}: D_M")
        ax.plot(zz, dh, color=MCOL[m], lw=2, ls="--", label=f"{MNAME[m]}: D_H")
    ax.axhline(1, color=INK, lw=1, ls=":")
    ax.set_xlabel("redshift z"); ax.set_ylabel("measured / ΛCDM best fit")
    ax.set_title("2. DESI DR2 baryon acoustic oscillations relative to ΛCDM")
    ax.legend(ncol=2, fontsize=10, loc="lower right")
    return _finish(fig, os.path.join(out, "cs02_bao.jpg"))


def fig_w0wa(R, out, chains):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 8), dpi=110)
    for combo, col in (("BAO+CMB", BLUE), ("BAO+CMB+SN", ORANGE)):
        if combo not in R["fits"]:
            continue
        ch = chains[f"{combo}|w0wa"]
        ax.scatter(ch[:, 3], ch[:, 4], s=3, color=col, alpha=0.25, lw=0)
        b = R["fits"][combo]["w0wa"]
        ax.plot([], [], "o", color=col, label=f"{combo}: Δχ² = {b['dchi2_vs_lcdm']:.1f} vs ΛCDM")
    ax.plot(-1, 0, "*", color=INK, ms=18, label="Einstein's Λ (w0 = −1, wa = 0)")
    w = np.linspace(-1.6, 0.2, 10)
    ax.plot(w, -1 - w, color=RED, lw=1.2, ls="--", label="w0 + wa = −1 (phantom line in the past)")
    ax.set_xlim(-1.6, 0.0); ax.set_ylim(-3.5, 1.0)
    ax.set_xlabel("w0  (dark-energy pressure/density today)"); ax.set_ylabel("wa  (how fast it changes)")
    ax.set_title("3. Is Einstein's constant constant? The evolving-dark-energy plane")
    ax.legend(loc="lower left", fontsize=11)
    return _finish(fig, os.path.join(out, "cs03_w0wa.jpg"))


def fig_h0(R, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 8), dpi=110)
    rows = []
    for i, m in enumerate(MCOL):
        for j, (combo, col) in enumerate((("SN+SH0ES", RED), ("BAO+CMB", BLUE), ("BAO+CMB+SN", ORANGE))):
            h = R["fits"][combo][m]["H0"]
            y = i * 4 + j
            ax.errorbar(h["median"], y, xerr=[[h["lo"]], [h["hi"]]], fmt="o", color=col, ms=7, capsize=3,
                        label=combo if i == 0 else None)
        t = R["tension"][m]["BAO+CMB+SN"]["sigma"]
        ax.text(76.2, i * 4 + 1, f"{t:.1f}σ", color=INK, va="center", fontsize=13)
        rows.append((i * 4 + 1, MNAME[m]))
    ax.set_yticks([r[0] for r in rows]); ax.set_yticklabels([r[1] for r in rows])
    ax.invert_yaxis(); ax.set_xlim(60, 78)
    ax.set_xlabel("H0  [km/s/Mpc]")
    ax.set_title("4. The Hubble tension, model by model (gap: SH0ES vs BAO+CMB+SN)")
    ax.legend(loc="lower left", fontsize=11)
    fig.subplots_adjust(left=0.30, right=0.97)
    return _finish(fig, os.path.join(out, "cs04_hubble_tension.jpg"))


def fig_entropy_clock(R, out):
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.5), dpi=110)
    fut = R["entropy"]["futures"]
    cols = {"LCDM": INK, "HDE": BLUE, "w0wa (CPL continued)": ORANGE, "w0wa (w frozen at w0)": YELLOW,
            "wCDM": AQUA, "Tsallis/Barrow HDE": "#b48ae6"}
    for lab, f in fut.items():
        c = f["curve"]
        a, t, S, q = map(np.array, (c["a"], c["t"], c["S"], c["q"]))
        ax.plot(t, np.log10(S), color=cols[lab], lw=2, label=lab)
        bx.plot(a, q, color=cols[lab], lw=2, label=lab)
    t0 = np.interp(1.0, np.array(fut["LCDM"]["curve"]["a"]), np.array(fut["LCDM"]["curve"]["t"]))
    ax.axvline(t0, color=MUTED, ls=":", lw=1); ax.text(t0, 120.2, " today", color=MUTED)
    ax.axhline(R["entropy"]["log10_S_dS"], color=RED, lw=1, ls="--")
    ax.text(2, R["entropy"]["log10_S_dS"] + 0.08, "de Sitter maximum (ΛCDM)", color=RED, fontsize=11)
    ax.set_xlim(0, 120); ax.set_ylim(120, 124.5)
    ax.set_xlabel("cosmic time  [billion years]"); ax.set_ylabel("log10 horizon entropy S/k_B")
    ax.set_title("5. The horizon-entropy clock")
    ax.legend(fontsize=10, loc="lower right")
    bx.axhline(-1, color=RED, lw=1, ls="--"); bx.text(1.2e-3, -1.12, "q = −1: second-law boundary", color=RED, fontsize=11)
    bx.axvline(1, color=MUTED, ls=":", lw=1)
    bx.set_xscale("log"); bx.set_ylim(-1.6, 1.1)
    bx.set_xlabel("scale factor a (today = 1)"); bx.set_ylabel("deceleration q")
    bx.set_title("   ... and its rate: q < −1 shrinks it")
    return _finish(fig, os.path.join(out, "cs05_entropy_clock.jpg"))


def fig_ledger(R, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=110)
    e = R["entropy"]
    items = [("stars", e["contents"]["stars"], MUTED), ("relic neutrinos", e["contents"]["relic_neutrinos"], MUTED),
             ("CMB photons", e["contents"]["cmb_photons"], MUTED), ("stellar black holes", e["contents"]["stellar_bh"], MUTED),
             ("supermassive black holes", e["contents"]["supermassive_bh"], AQUA),
             ("Hubble horizon today", e["S_H_today"], BLUE), ("de Sitter maximum", e["S_dS"], RED)]
    y = np.arange(len(items))
    ax.barh(y, [math.log10(v) for _, v, _ in items], color=[c for *_, c in items])
    for i, (n, v, c) in enumerate(items):
        ax.text(math.log10(v) + 0.5, i, f"10^{math.log10(v):.1f}", va="center", color=INK, fontsize=12)
    ax.set_yticks(y); ax.set_yticklabels([n for n, *_ in items]); ax.set_xlim(70, 132)
    ax.set_xlabel("log10 entropy (units of Boltzmann's constant)")
    ax.set_title("6. Boltzmann's ledger: how far from maximum entropy the universe is")
    return _finish(fig, os.path.join(out, "cs06_entropy_ledger.jpg"))


def make_all(out, results="cosmo.json"):
    R = json.load(open(os.path.join(out, results)))
    chains = dict(np.load(os.path.join(out, "chains.npz")))
    desi = C.load_desi()
    paths = [fig_bao(R, out, desi), fig_w0wa(R, out, chains), fig_entropy_clock(R, out), fig_ledger(R, out)]
    if "tension" in R:
        sn = C.load_pantheon()
        paths += [fig_hubble(R, out, sn), fig_h0(R, out)]
    return paths


COMBOS = ["BAO+BBN", "BAO+CMB", "CMB+SN", "BAO+BBN+SN", "BAO+CMB+SN", "BAO+CMB+SN+SH0ES", "SN+SH0ES"]
ORDER = ["lcdm", "wcdm", "w0wa", "hde", "thde", "lscdm"]
PLAIN = {"lcdm": "ΛCDM", "wcdm": "wCDM", "w0wa": "w0waCDM", "hde": "HDE (Li)", "thde": "Tsallis/Barrow",
         "lscdm": "ΛsCDM"}
TEXN = {"lcdm": r"$\Lambda$CDM", "wcdm": "$w$CDM", "w0wa": "$w_0w_a$CDM", "hde": "HDE",
        "thde": "THDE", "lscdm": r"$\Lambda_s$CDM"}
PTEX = {"Om": r"\Omega_m", "h": "h", "ob": r"\omega_b", "w": "w", "w0": "w_0", "wa": "w_a", "c": "c",
        "delta": r"\delta", "zdag": r"z_\dagger", "M": "M_B"}


def tables(R):
    """Markdown and LaTeX tables of the fits (used by the write-up, the site page and the paper)."""
    md, tex = [], []
    combos = [c for c in COMBOS if c in R["fits"]]
    md.append("| Data | " + " | ".join(PLAIN[m] for m in ORDER) + " |")
    md.append("|---" * (len(ORDER) + 1) + "|")
    tex.append(r"\begin{tabular}{l" + "r" * len(ORDER) + "}\\toprule")
    tex.append("Data & " + " & ".join(TEXN[m] for m in ORDER) + r"\\\midrule")
    for c in combos:
        f = R["fits"][c]
        cells, tcells = [], []
        for m in ORDER:
            e = f[m]
            if m == "lcdm":
                cells.append(f"χ² {e['chi2']:.1f}")
                tcells.append(f"{e['chi2']:.1f}")
            else:
                cells.append(f"{e['dchi2_vs_lcdm']:+.1f} ({e['daic_vs_lcdm']:+.1f})")
                tcells.append(f"${e['dchi2_vs_lcdm']:+.1f}$ (${e['daic_vs_lcdm']:+.1f}$)")
        md.append(f"| {c} | " + " | ".join(cells) + " |")
        tex.append(c.replace("+", "+") + " & " + " & ".join(tcells) + r"\\")
    tex.append(r"\bottomrule\end{tabular}")
    # H0 table
    h0md = ["| Data | " + " | ".join(PLAIN[m] for m in ORDER) + " |", "|---" * (len(ORDER) + 1) + "|"]
    h0tex = [r"\begin{tabular}{l" + "c" * len(ORDER) + "}\\toprule",
             "Data & " + " & ".join(TEXN[m] for m in ORDER) + r"\\\midrule"]
    for c in combos:
        f = R["fits"][c]
        h0md.append(f"| {c} | " + " | ".join(f"{f[m]['H0']['median']:.1f} ± {f[m]['H0']['sd']:.1f}" for m in ORDER) + " |")
        h0tex.append(c + " & " + " & ".join(f"${f[m]['H0']['median']:.1f}\\pm{f[m]['H0']['sd']:.1f}$" for m in ORDER) + r"\\")
    if "tension" in R:
        h0md.append("| tension SH0ES vs BAO+CMB+SN | " + " | ".join(f"{R['tension'][m]['BAO+CMB+SN']['sigma']:.1f}σ" for m in ORDER) + " |")
        h0tex.append(r"\midrule Tension$^a$ & " + " & ".join(f"${R['tension'][m]['BAO+CMB+SN']['sigma']:.1f}\\sigma$" for m in ORDER) + r"\\")
    h0tex.append(r"\bottomrule\end{tabular}")
    # parameters for the main combination
    main = "BAO+CMB+SN" if "BAO+CMB+SN" in R["fits"] else "BAO+CMB"
    pmd, ptex = [], [r"\begin{tabular}{ll}\toprule Model & Posterior (median, 68\%)\\\midrule"]
    for m in ORDER:
        post = R["fits"][main][m]["post"]
        s = ", ".join(f"{n} = {v['median']:.4g} ± {v['sd']:.2g}" for n, v in post.items())
        t = ", ".join(f"${PTEX.get(n, n)}={v['median']:.4g}\\pm{v['sd']:.2g}$" for n, v in post.items())
        pmd.append(f"- **{PLAIN[m]}**: {s}")
        ptex.append(f"{TEXN[m]} & {t}\\\\")
    ptex.append(r"\bottomrule\end{tabular}")
    return dict(md_dchi2="\n".join(md), tex_dchi2="\n".join(tex), md_h0="\n".join(h0md), tex_h0="\n".join(h0tex),
                md_params="\n".join(pmd), tex_params="\n".join(ptex))


def paper_figs(results, chains_path, out="docs/paper/cosmology/figs"):
    """Light, vector figures for the paper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    os.makedirs(out, exist_ok=True)
    R = json.load(open(results))
    ch = dict(np.load(chains_path))
    col = {"lcdm": "k", "wcdm": "#00a888", "w0wa": "#e76624", "hde": "#338ced", "thde": "#8a5cc7", "lscdm": "#eb6263"}
    # fig 1: w0-wa
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for combo, c in (("BAO+CMB", "#338ced"), ("BAO+CMB+SN", "#e76624")):
        s = ch[f"{combo}|w0wa"]
        ax.scatter(s[:, 3], s[:, 4], s=1, color=c, alpha=0.2, lw=0, rasterized=True)
        ax.plot([], [], "o", color=c, ms=3, label=f"{combo} ($\\Delta\\chi^2={R['fits'][combo]['w0wa']['dchi2_vs_lcdm']:.1f}$)")
    ax.plot(-1, 0, "k*", ms=9, label=r"$\Lambda$")
    w = np.linspace(-1.6, 0.2, 10); ax.plot(w, -1 - w, "k--", lw=0.7)
    ax.set_xlim(-1.4, -0.2); ax.set_ylim(-3.2, 1.0); ax.set_xlabel("$w_0$"); ax.set_ylabel("$w_a$")
    ax.legend(loc="lower left", fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_w0wa.pdf")); plt.close(fig)
    # fig 2: H0
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for i, m in enumerate(ORDER):
        for j, (combo, c) in enumerate((("SN+SH0ES", "#eb6263"), ("BAO+CMB", "#338ced"), ("BAO+CMB+SN", "#e76624"))):
            h = R["fits"][combo][m]["H0"]
            ax.errorbar(h["median"], i * 4 + j, xerr=h["sd"], fmt="o", color=c, ms=3, capsize=1.5, lw=1,
                        label=combo if i == 0 else None)
    ax.set_yticks([i * 4 + 1 for i in range(len(ORDER))]); ax.set_yticklabels([TEXN[m] for m in ORDER])
    ax.invert_yaxis(); ax.set_xlabel(r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]"); ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_h0.pdf")); plt.close(fig)
    # fig 3: entropy clock and q
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    cl = {"LCDM": "k", "HDE": "#338ced", "w0wa (CPL continued)": "#e76624", "w0wa (w frozen at w0)": "#e5b53b",
          "wCDM": "#00a888", "Tsallis/Barrow HDE": "#8a5cc7"}
    lab = {"LCDM": r"$\Lambda$CDM", "HDE": "HDE", "w0wa (CPL continued)": r"$w_0w_a$ (CPL continued)",
           "w0wa (w frozen at w0)": r"$w_0w_a$ ($w=w_0$ after today)", "wCDM": "$w$CDM", "Tsallis/Barrow HDE": "THDE"}
    for k, f in R["entropy"]["futures"].items():
        c = f["curve"]
        a, t, S, q = map(np.array, (c["a"], c["t"], c["S"], c["q"]))
        ok = S > 0
        ax.plot(t[ok], np.log10(S[ok]), color=cl[k], lw=1.1, label=lab[k], ls="--" if k == "Tsallis/Barrow HDE" else "-")
        bx.plot(a, q, color=cl[k], lw=1.1, ls="--" if k == "Tsallis/Barrow HDE" else "-")
    ax.axhline(R["entropy"]["log10_S_dS"], color="0.5", lw=0.6, ls=":")
    ax.set_xlim(0, 100); ax.set_ylim(120, 124.5); ax.set_xlabel("cosmic time [Gyr]"); ax.set_ylabel(r"$\log_{10} S_H/k_B$")
    ax.legend(fontsize=6.5, loc="lower right")
    bx.axhline(-1, color="0.5", lw=0.6, ls=":"); bx.axvline(1, color="0.5", lw=0.6, ls=":")
    bx.set_xscale("log"); bx.set_ylim(-1.6, 1.0); bx.set_xlabel("scale factor $a$"); bx.set_ylabel("deceleration $q$")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_clock.pdf")); plt.close(fig)
    T = tables(R)
    for k in ("tex_dchi2", "tex_h0", "tex_params"):
        open(os.path.join(out, "..", k[4:] + ".tex"), "w").write(T[k] + "\n")
    return out
