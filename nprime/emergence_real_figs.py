"""Figures for ``nprime emergence-real``. Same palette and watermark as the gallery."""
from __future__ import annotations

import os

import numpy as np

from .explained import _plt, _finish, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED

YELLOW = "#e5b53b"


def fig_fireflies(res, path):
    plt = _plt()
    ff = res["fireflies"]
    iv = {int(k): np.array(v) for k, v in res["firefly_intervals"].items()}
    Ns = sorted(iv)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.2), dpi=110)
    # left: where the intervals sit, per group size
    for i, n in enumerate(Ns):
        x = iv[n]
        y = i + np.random.default_rng(n).uniform(-0.18, 0.18, len(x))
        a.scatter(x, y, s=7, color=MUTED, alpha=0.45, lw=0)
        q25, q50, q75 = np.percentile(x, [25, 50, 75])
        a.plot([q25, q75], [i, i], color=ORANGE, lw=7, solid_capstyle="butt")
        a.plot([q50], [i], "o", color=INK, ms=6)
        if "min_of_N" in ff:
            m = ff["min_of_N"][str(n)]
            a.plot([m["q25"], m["q75"]], [i + 0.32, i + 0.32], color=BLUE, lw=3)
    a.set_xscale("log")
    a.set_yticks(range(len(Ns)), [f"{n} firefl{'y' if n == 1 else 'ies'}" for n in Ns])
    a.set_xlabel("time between collective flash bursts (s)")
    a.set_title("Fireflies in a tent: the beat sharpens with group size", color=INK, fontsize=13)
    a.plot([], [], color=ORANGE, lw=7, label="middle half of the data")
    a.plot([], [], color=BLUE, lw=3, label="'fastest firefly sets the beat' baseline")
    a.legend(loc="upper right", frameon=False, fontsize=10)
    # right: relative width vs N, log-log
    big = [n for n in Ns if n > 1]
    rw = [ff["per_N"][str(n)]["rel_width"] for n in big]
    b.loglog(big, rw, "o-", color=ORANGE, lw=2.2, ms=8, label=f"data, slope {ff['fits_N5_to_20']['rel_width']['slope']:.2f}")
    if "min_of_N" in ff:
        b.loglog(big, [ff["min_of_N"][str(n)]["rel_width"] for n in big], "s--", color=BLUE, lw=1.6,
                 label=f"fastest-firefly baseline, slope {ff['min_of_N_slope']['rel_width']:.2f}")
    ref = rw[0] * (np.array(big) / big[0]) ** -0.5
    b.loglog(big, ref, ":", color=AQUA, lw=2, label="mean-field crowd noise, slope −0.50")
    b.set_xlabel("number of fireflies N")
    b.set_ylabel("spread of the beat (IQR / median)")
    lo, hi = ff["fits_N5_to_20"]["rel_width"]["ci95"]
    b.set_title(f"Spread falls as N^{ff['fits_N5_to_20']['rel_width']['slope']:.2f} (95% CI {lo:.2f} to {hi:.2f})", color=INK, fontsize=13)
    from matplotlib.ticker import NullFormatter, FixedLocator
    b.yaxis.set_major_locator(FixedLocator([0.2, 0.3, 0.5, 0.7, 1.0]))
    b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    b.yaxis.set_minor_formatter(NullFormatter())
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xticks(big, [str(n) for n in big])
    b.legend(frameon=False, fontsize=10, loc="lower left")
    b.grid(color=FAINT, lw=0.6)
    fig.text(0.5, 0.01, "Data: Sarfati, Joshi, Martin, Hayes, Iyer-Biswas, Peleg, eLife 2023 (github.com/owingit/emergent_periodicity)",
             ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(fig, path)
    return path


def fig_neurons(res, path, key="dt50ms"):
    plt = _plt()
    sess = res["neurons"]["sessions"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.2), dpi=110)
    for s in sess:
        r = s[key]
        a.loglog(r["Ns"], r["chi_wake"], color=BLUE, alpha=0.55, lw=1.2)
        a.loglog(r["Ns"], r["chi_sws"], color=ORANGE, alpha=0.55, lw=1.2)
    Ns = np.logspace(np.log10(2), np.log10(1e4), 60)
    sm = res["neurons"]["summary"][key]
    for rho, c in ((sm["rho_wake_median"], BLUE), (sm["rho_sws_median"], ORANGE)):
        a.loglog(Ns, np.sqrt(rho + (1 - rho) / Ns), "--", color=c, lw=2)
    a.plot([], [], color=ORANGE, label="slow-wave sleep (14 sessions)")
    a.plot([], [], color=BLUE, label="awake, exploring (same neurons)")
    a.plot([], [], "--", color=MUTED, label="mean-field form √(ρ + (1−ρ)/N), median ρ")
    a.set_xlabel("neurons in the sample N")
    a.set_ylabel("population synchrony χ(N)")
    a.set_title("Synchrony never falls to zero, even awake", color=INK, fontsize=13)
    from matplotlib.ticker import NullFormatter, FixedLocator
    a.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.3, 0.5, 0.7]))
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.legend(frameon=False, fontsize=10, loc="lower left")
    a.grid(color=FAINT, lw=0.6)
    for s in sess:
        r = s[key]
        line, = b.semilogx(r["Ns"], r["ratio"], color=INK, alpha=0.5, lw=1.1)
        Ne = np.logspace(np.log10(r["Ns"][-1]), 4, 40)
        ra, rb = r["rho_ordered"], r["rho_disordered"]
        b.semilogx(Ne, np.sqrt((ra + (1 - ra) / Ne) / (rb + (1 - rb) / Ne)), ":", color=MUTED, lw=1.0)
    for f, c in ((2, AQUA), (4, RED)):
        b.axhline(f, color=c, lw=1.8, ls="--")
        b.text(2.2, f + 0.08, f"{f}× (twin test)", color=c, fontsize=11)
    b.set_xlim(2, 1e4)
    b.set_ylim(0.8, 4.6)
    b.set_xlabel("neurons in the sample N")
    b.set_ylabel("χ asleep / χ awake")
    b.set_title(f"Twin test: 4× never reached; 2× needs {sm['Nstar_2x_range'][0]:.0f}–{sm['Nstar_2x_range'][1]:.0f} neurons",
                color=INK, fontsize=13)
    b.grid(color=FAINT, lw=0.6)
    b.text(60, 1.0, "dotted: mean-field extrapolation of each session;\nit levels off at √(ρ_asleep / ρ_awake)", color=MUTED, fontsize=10)
    fig.text(0.5, 0.01, "Data: DANDI:000987, mouse retrosplenial cortex (Peyrache lab). 50 ms bins.",
             ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(fig, path)
    return path


def make_all(res, out):
    os.makedirs(out, exist_ok=True)
    return [fig_fireflies(res, os.path.join(out, "r01_fireflies.jpg")),
            fig_neurons(res, os.path.join(out, "r02_neurons.jpg"))]
