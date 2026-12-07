"""Figures, number macros and table for the Z2 paper (docs/paper/zero-entropy) from rzeros.json."""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .theory import density
from .stats import BINS, Neff

INK, BLUE, ORANGE, GREEN, RED, GREY = "#222222", "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555",
                     "axes.labelcolor": INK, "xtick.color": "#444", "ytick.color": "#444", "legend.frameon": False})


def _lab(n0):
    e = int(math.floor(math.log10(n0) + 1e-9)); m = round(n0 / 10 ** e)
    return f"$10^{{{e}}}$" if m == 1 else f"${m}\\times10^{{{e}}}$"


def _save(fig, out, name):
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    fig.savefig(os.path.join(out, "figs", name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "figs", name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(results, out):
    R = json.load(open(results))
    W = [w for w in R["windows"]]
    Wf = [w for w in W if w["Neff"] >= 2.5]
    kap = R["constants"]["kappa"]
    F = R["fits"]
    c3 = F["c3_only"]["c3"]
    N = np.array([w["Neff"] for w in W]); dH = np.array([w["dH"] for w in W]); se = np.array([w["seH"] for w in W])
    dA = np.array([w["dH_A"] for w in W]); dB = np.array([w["dH_B"] for w in W])
    lab = [_lab(w["n0"]) for w in W]

    # Figure 1: deficit vs Neff, and N^2 dH vs 1/N
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    g = np.linspace(1.5, 12, 300)
    ax[0].axhline(0, color=GREY, lw=0.8)
    ax[0].plot(g, -kap / g ** 2, color=BLUE, lw=1.2, ls="--", label=r"CUE($N_{\rm eff}$) to $O(N^{-2})$ (A)")
    ax[0].plot(N, dB, "s", ms=3.5, mfc="none", color=ORANGE, label="Bogomolny rescaled (B)")
    ax[0].plot(g, -kap / g ** 2 + c3 / g ** 3, color=GREEN, lw=1.2, label=rf"$-\kappa/N^2+{c3:.2f}/N^3$ (fit)")
    lo = N < 2.5
    ax[0].errorbar(N[~lo], dH[~lo], yerr=2 * se[~lo], fmt="o", ms=3.5, color=INK, label="zeta zeros")
    ax[0].errorbar(N[lo], dH[lo], yerr=2 * se[lo], fmt="o", ms=3.5, mfc="white", color=INK, label=r"$N_{\rm eff}<2.5$ (not fitted)")
    for x, y, l, w in zip(N, dH, lab, W):
        if not (w["n0"] in (1e4, 1e6, 1e8, 1e10, 1e13)):
            continue
        ax[0].annotate(l, (x, y), textcoords="offset points", xytext=(3, -10), fontsize=6.5, color="#555")
    ax[0].set_xlabel(r"effective size $N_{\rm eff}=\log(T/2\pi)/\sqrt{12\Lambda}$")
    ax[0].set_ylabel(r"$H(T)-H_{\rm GUE}$ (nats)")
    ax[0].set_ylim(-0.1, 0.01); ax[0].set_xlim(1.4, 12)
    ax[0].legend(fontsize=6.5, loc="lower right")
    x = 1 / N
    ax[1].axhline(-kap, color=BLUE, ls="--", lw=1)
    xx = np.linspace(0, 0.75, 100)
    ax[1].plot(xx, -kap + c3 * xx, color=GREEN, lw=1.2)
    ax[1].errorbar(x[~lo], (N ** 2 * dH)[~lo], yerr=(2 * N ** 2 * se)[~lo], fmt="o", ms=3.5, color=INK)
    ax[1].errorbar(x[lo], (N ** 2 * dH)[lo], yerr=(2 * N ** 2 * se)[lo], fmt="o", ms=3.5, mfc="white", color=INK)
    ax[1].plot(x, N ** 2 * dB, "s", ms=3.5, mfc="none", color=ORANGE)
    ax[1].annotate(rf"$-\kappa=-{kap:.5f}$", (0.01, -kap), xytext=(0.02, -kap - 0.035), fontsize=7, color=BLUE)
    ax[1].set_xlabel(r"$1/N_{\rm eff}$"); ax[1].set_ylabel(r"$N_{\rm eff}^2\,(H-H_{\rm GUE})$")
    ax[1].set_xlim(0, 0.75)
    _save(fig, out, "fig1_entropy")

    # Figure 2: Lehmer ratio, gap ratio, MI
    fig, ax = plt.subplots(1, 3, figsize=(8.2, 2.6), gridspec_kw=dict(wspace=0.5))
    L = np.array([w["lehmer_0.2"]["ratio"] for w in W]); Ls = np.array([w["lehmer_0.2"]["se"] for w in W])
    ax[0].plot(g, 1 - 1 / g ** 2, color=BLUE, ls="--", lw=1.2, label=r"$1-1/N_{\rm eff}^2$")
    ax[0].plot(N, [w["lehmer_0.2"]["B"] for w in W], "s", ms=3.5, mfc="none", color=ORANGE, label="B")
    ax[0].errorbar(N, L, yerr=2 * Ls, fmt="o", ms=3.5, color=INK, label="zeros")
    ax[0].set_ylabel(r"$P(s<0.2)\,/\,P_{\rm GUE}(s<0.2)$"); ax[0].set_xlabel(r"$N_{\rm eff}$"); ax[0].legend(fontsize=6.5)
    ax[0].set_ylim(0.6, 1.05)
    r = np.array([w["rmean"] for w in W]); rs = np.array([w["se_rmean"] for w in W])
    r0 = 0.59975
    ax[1].plot(g, 0.1896 * g ** -3.081, color=BLUE, ls="--", lw=1.2, label="Nishigaki 2025 fit")
    ax[1].errorbar(N, r / r0 - 1, yerr=2 * rs / r0, fmt="o", ms=3.5, color=INK)
    ax[1].set_xlabel(r"$N_{\rm eff}$"); ax[1].set_ylabel(r"$\langle\tilde r\rangle/0.59975-1$"); ax[1].legend(fontsize=6.5)
    ax[1].set_ylim(-0.005, 0.03)
    cue = R["cue_reference"]; mi = F["MI_excess"]; I0 = mi["MI_inf_cue60"]
    cn = [c for c in cue if c["N"] <= 20]
    ax[2].loglog([c["N"] for c in cn], [c["MI"] - I0 for c in cn], "^", ms=4, color=BLUE, label="CUE($N$), simulated")
    xx = np.linspace(3, 20, 50)
    ax[2].loglog(xx, mi["cue_amp"] * xx ** -mi["cue_power"], color=BLUE, lw=1, ls="--", label=rf"$\propto N^{{-{mi['cue_power']:.1f}}}$")
    ee = np.array([w["MI"] for w in Wf]) - I0
    ax[2].errorbar([w["Neff"] for w in Wf], ee, yerr=[2 * w["se_MI"] for w in Wf], fmt="o", ms=3.5, color=INK, label="zeros")
    xx = np.linspace(2.5, 20, 50)
    ax[2].loglog(xx, mi["zeros_amp"] * xx ** -mi["zeros_power"], color=INK, lw=1, label=rf"$\propto N_{{\rm eff}}^{{-{mi['zeros_power']:.2f}}}$")
    ax[2].set_xlabel(r"$N$ or $N_{\rm eff}$"); ax[2].set_ylabel(r"$I(s_i;s_{i+1})-I_\infty$ (nats)"); ax[2].legend(fontsize=6)
    ax[2].set_ylim(1e-3, 0.2)
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    ax[2].xaxis.set_major_locator(FixedLocator([3, 5, 10, 20])); ax[2].xaxis.set_minor_locator(NullLocator())
    ax[2].xaxis.set_major_formatter(ScalarFormatter())
    _save(fig, out, "fig2_other")

    # Figure 3: density deviation at lowest and highest analysed RS windows
    pinf = density(None)
    p60, p120 = density(60.0), density(120.0)
    r2 = lambda x: (4 * 14400 * (p120(x) - pinf(x)) - 3600 * (p60(x) - pinf(x))) / 3
    mid = 0.5 * (BINS[1:] + BINS[:-1]); h = BINS[1] - BINS[0]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    hi = max([w for w in Wf if w["n"] >= 150000], key=lambda w: w["Neff"])
    for a, w in zip(ax, [Wf[0], hi]):
        c = np.array(w["hist"]); n = c.sum(); Nw = w["Neff"]
        dens = c / n / h
        k = 5  # merge to bins of 0.1 for display
        mm = mid.reshape(-1, k).mean(1); dd = dens.reshape(-1, k).mean(1); pp = pinf(mm)
        err = np.sqrt(c.reshape(-1, k).sum(1)) / n / (h * k)
        a.axhline(0, color=GREY, lw=0.8)
        a.errorbar(mm, Nw ** 2 * (dd - pp), yerr=2 * Nw ** 2 * err, fmt="o", ms=2.5, color=INK, label="zeros")
        xs = np.linspace(0, 4, 400)
        al = 1 + 1.4720 / w["log_T_2pi"]
        a.plot(xs, r2(xs), color=BLUE, ls="--", lw=1.2, label=r"$r_2(s)$ (A)")
        a.plot(xs, r2(al * xs), color=ORANGE, lw=1.2, label=r"$r_2(\alpha s)$ (B)")
        a.set_title(f"zeros from n = {_lab(w['n0'])}, $N_{{\\rm eff}}={Nw:.2f}$", fontsize=8)
        a.set_xlabel("normalised spacing $s$")
    ax[0].set_ylabel(r"$N_{\rm eff}^2\,(p(s)-p_{\rm GUE}(s))$"); ax[0].legend(fontsize=6.5)
    _save(fig, out, "fig3_density")

    # numbers + table
    def m(name, v):
        return f"\\newcommand{{\\{name}}}{{{v}}}\n"
    C = R["constants"]
    s = ""
    s += m("numHGUE", f"{C['H_GUE']:.8f}") + m("numkappa", f"{C['kappa']:.5f}") + m("numkappaL", f"{C['kappa_in_L']:.3f}")
    s += m("numcuefour", f"{C['cue_c4']:.3f}")
    s += m("numcthreeL", f"{F['c3_only']['c3'] * (12 * 1.57314) ** 1.5:.1f}")
    s += m("numcthree", f"{F['c3_only']['c3']:.3f}") + m("numcthreese", f"{F['c3_only']['se']:.3f}")
    s += m("numchithree", f"{F['c3_only']['chi2']:.1f}") + m("numdofthree", f"{F['c3_only']['dof']}")
    s += m("numctwothree", f"{F['c3_c4']['c3']:.2f}") + m("numctwothreese", f"{F['c3_c4']['se3']:.2f}")
    s += m("numctwofour", f"{F['c3_c4']['c4']:.2f}") + m("numctwofourse", f"{F['c3_c4']['se4']:.2f}")
    s += m("numchiA", f"{F['chi2_modelA']:.0f}") + m("numchiB", f"{F['chi2_modelB']:.0f}") + m("numchiG", f"{F['chi2_GUE']:.0f}") + m("numdofmod", f"{F['dof_models']}")
    s += m("numnzeros", f"{sum(w['n'] for w in W):,}".replace(",", "{,}"))
    s += m("numnwin", f"{len(W)}")
    zg = [abs(w["z_GUE"]) for w in Wf]
    s += m("numzGmin", f"{min(zg):.0f}") + m("numzGmax", f"{max(zg):.0f}")
    ra = [w["dH"] / w["dH_A"] for w in Wf]
    s += m("numratioAmin", f"{min(ra):.2f}") + m("numratioAmax", f"{max(ra):.2f}")
    mi = F["MI_excess"]
    s += m("numMIinf", f"{mi['MI_inf_cue60']:.4f}") + m("numMIamp", f"{mi['zeros_amp']:.3f}") + m("numMIpow", f"{mi['zeros_power']:.2f}")
    s += m("numMIcueamp", f"{mi['cue_amp']:.2f}") + m("numMIcuepow", f"{mi['cue_power']:.2f}")
    s += m("numMIcross", f"{(mi['cue_amp'] / mi['zeros_amp']) ** (1 / (mi['cue_power'] - mi['zeros_power'])):.0f}")
    pre = [w for w in W if 1e8 <= w["n0"] <= 1e12]
    s += m("numpreAlo", f"{min(abs(w['z_A']) for w in pre):.1f}") + m("numpreAhi", f"{max(abs(w['z_A']) for w in pre):.1f}")
    s += m("numpreBlo", f"{min(abs(w['z_B']) for w in pre):.1f}") + m("numpreBhi", f"{max(abs(w['z_B']) for w in pre):.1f}")
    N23 = math.log(1.3e22 / (2 * math.pi)) / math.sqrt(12 * 1.57314)
    s += m("numNtt", f"{N23:.1f}") + m("numpredA", f"{-kap / N23 ** 2:.5f}") + m("numpredfit", f"{-kap / N23 ** 2 + c3 / N23 ** 3:.5f}")
    s += m("numpreddiff", f"{c3 / N23 ** 3:.5f}")
    open(os.path.join(out, "numbers.tex"), "w").write(s)
    rows = []
    for w in W:
        rows.append(f"{_lab(w['n0'])} & {w['T']:.3e} & {w['Neff']:.3f} & {w['n']:,} & {w['H']:.5f}({int(round(w['seH']*1e5))}) & {w['dH']:+.5f} & {w['dH_A']:+.5f} & {w['dH_B']:+.5f} & {w['lehmer_0.2']['ratio']:.3f}({int(round(w['lehmer_0.2']['se']*1e3))}) & {1-1/w['Neff']**2:.3f} & {w['rmean']:.4f} & {w['MI']:.4f} \\\\")
    tab = "\n".join(rows).replace("e+", "e").replace(",", "{,}")
    open(os.path.join(out, "table.tex"), "w").write(tab + "\n\\bottomrule\n")
