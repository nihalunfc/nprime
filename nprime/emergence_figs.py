"""Figures for the emergence study (``nprime emergence``).  Same palette and watermark as the gallery."""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image

from .explained import _plt, _finish, _note, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from .export import save_gif
from . import emergence as E

YELLOW = "#e5b53b"
SCHEME_COL = {"random": RED, "regular": BLUE, "golden": AQUA, "sqrtp": YELLOW}
SCHEME_NAME = {"random": "random draws (nature)", "regular": "evenly spaced (planned)",
               "golden": "golden-ratio spacing", "sqrtp": "spacing from √prime"}


def _ncol(i, n):
    import matplotlib
    cm = matplotlib.colormaps["viridis"]
    return cm(0.3 + 0.7 * i / max(1, n - 1))


def _fmtN(n):
    e = math.log10(n)
    if abs(e - round(e)) < 1e-9:
        return f"$10^{{{int(round(e))}}}$" if n >= 1e4 else f"{int(n):,}"
    return f"{int(round(n)):,}"


# --------------------------------------------------------------------------- tiny graph layout


def _layout(n, edges, rng, iters=300):
    pos = rng.uniform(-1, 1, (n, 2))
    k = 1.6 / math.sqrt(n)
    t = 0.1
    for _ in range(iters):
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((d**2).sum(-1)) + 1e-3
        disp = (d * (k * k / dist**2)[..., None]).sum(1)
        a, b = edges[:, 0], edges[:, 1]
        dd = pos[a] - pos[b]
        L = np.sqrt((dd**2).sum(-1)) + 1e-3
        f = dd * (L / k)[:, None]
        np.add.at(disp, a, -f)
        np.add.at(disp, b, f)
        disp -= 0.02 * pos * n / 50  # gravity keeps small clusters on screen
        ln = np.sqrt((disp**2).sum(-1)) + 1e-9
        pos += disp / ln[:, None] * np.minimum(ln, t)[:, None]
        t *= 0.985
    return pos


def _components(n, edges):
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in edges:
        ra, rb = f(a), f(b)
        if ra != rb:
            par[ra] = rb
    roots = np.array([f(i) for i in range(n)])
    lab, cnt = np.unique(roots, return_counts=True)
    big = lab[np.argmax(cnt)]
    return roots == big, cnt.max()


def fig_clusters(path):
    plt = _plt()
    n = 260
    rng = np.random.default_rng(4)
    fig, axs = plt.subplots(1, 3, figsize=(16, 6.2), dpi=110)
    allpairs = rng.integers(0, n, (int(2.0 * n / 2), 2))
    allpairs = allpairs[allpairs[:, 0] != allpairs[:, 1]]
    for ax, c, lab in zip(axs, (0.6, 1.0, 2.0), ("Below the tipping point", "At the tipping point", "Above the tipping point")):
        m = int(c * n / 2)
        ed = allpairs[:m]
        inbig, size = _components(n, ed)
        pos = _layout(n, ed, np.random.default_rng(1))
        for a, b in ed:
            col = ORANGE if inbig[a] else FAINT
            ax.plot(*pos[[a, b]].T, color=col, lw=1.0 if inbig[a] else 0.8, alpha=0.9, zorder=1)
        ax.scatter(*pos[~inbig].T, s=14, color=MUTED, zorder=2)
        ax.scatter(*pos[inbig].T, s=22, color=ORANGE, zorder=3)
        ax.set_title(f"{lab}\n{c:g} link{"" if c == 1 else "s"} per dot  ·  biggest group = {size} of {n}", fontsize=14)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("Same dots, same rule (join two random dots), only the number of links changes",
                 color=INK, fontsize=17, fontweight="bold", x=0.02, ha="left")
    fig.text(0.02, 0.02, "Orange = the biggest connected group.  Past one link per dot, a single giant group suddenly "
             "takes over: that is emergence.", color=MUTED, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    return _finish(fig, path)


def fig_percolation(res, path):
    p = res["percolation"]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 6.8), dpi=110)
    c = np.array(p["curve_c"])
    Ns = p["N"][::2]
    for i, n in enumerate(Ns):
        j = p["N"].index(n)
        ax.plot(c, p["curve"][j], color=_ncol(i, len(Ns)), lw=2, label=f"N = {_fmtN(n)}")
    ax.plot(c, p["curve_inf"], color=INK, lw=2.4, ls="--", label="infinitely many (exact)")
    ax.axvline(1, color=MUTED, lw=1, ls=":")
    ax.set_xlabel("average links per dot  (c)")
    ax.set_ylabel("share of all dots in the biggest group")
    ax.set_title("Bigger groups make the switch sharper:\nthe sharp corner at c = 1 only exists for huge groups")
    _note(ax, "small groups: blurry,\nno clear 'moment'", (0.8, p["curve"][0][16]), (0.15, 0.45), color=MUTED)
    _note(ax, "tipping point c = 1", (1.0, 0.02), (1.25, 0.12))
    ax.legend(loc="lower right")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    return _finish(fig, path)


def _ring_frames(n_small=24, n_big=2400, K=1.3 * E.KC, T=60.0, dt=0.1, every=4, seed=3):
    rng = np.random.default_rng(seed)
    sims = []
    for n in (n_small, n_big):
        w = E.frequencies(n, "random", rng)
        th = rng.uniform(0, 2 * np.pi, n)
        traj = []
        for s in range(int(T / dt)):
            z = np.exp(1j * th).mean()
            th = th + dt * (w + K * np.abs(z) * np.sin(np.angle(z) - th))
            if s % every == 0:
                traj.append(th.copy())
        sims.append(traj)
    return sims


def ring_gif(path, still_path):
    plt = _plt()
    sims = _ring_frames()
    frames = []
    nfr = len(sims[0])
    rs = [[], []]
    for f in range(nfr):
        fig, axs = plt.subplots(1, 2, figsize=(10, 5.4), dpi=80)
        for k, (ax, traj, lab) in enumerate(zip(axs, sims, ("24 fireflies", "2,400 fireflies"))):
            th = traj[f]
            z = np.exp(1j * th).mean()
            rs[k].append(abs(z))
            ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=FAINT, lw=1.5))
            ax.scatter(np.cos(th), np.sin(th), s=60 if k == 0 else 6, color=YELLOW, alpha=0.85 if k == 0 else 0.5)
            ax.annotate("", xy=(z.real, z.imag), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=AQUA, lw=3))
            ax.set_xlim(-1.25, 1.25)
            ax.set_ylim(-1.25, 1.25)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{lab}\nteamwork arrow = {abs(z):.2f}", fontsize=13)
        fig.suptitle("Same coupling, same kind of fireflies: who flashes together?", color=INK, fontsize=14,
                     fontweight="bold")
        fig.text(0.5, 0.03, "Each dot = one firefly's flash cycle. Long green arrow = flashing in step.",
                 ha="center", color=MUTED, fontsize=10)
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        plt.close(fig)
        frames.append(img)
    save_gif(frames, path, fps=12)
    frames[-1].save(still_path, quality=88)
    return path


def fig_twin(res, ana, path):
    plt = _plt()
    p, k = res["percolation"], res["kuramoto"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 7.6), dpi=110)
    fig.subplots_adjust(top=0.84, bottom=0.2, left=0.07, right=0.86, wspace=0.22)
    items = [
        (axs[0], p["N"], p["eps"], *E.split_sides(p["c"], p["S"], 1.0, p["eps"]), ana["percolation"]["R4"]["nstar"],
         "Giant cluster (percolation)", "distance above tipping point  ε  (c = 1 + ε)"),
        (axs[1], k["N"], k["eps"], *E.split_sides(k["K"], k["r"]["random"], k["Kc"], k["eps"], rel=True),
         ana["kuramoto"]["random"]["R4"]["nstar"], "Flashing in step (Kuramoto)", "distance above tipping point  ε  (K = Kc·(1 + ε))"),
    ]
    for ax, Ns, eps, up, dn, ns, title, xl in items:
        R = np.log2(np.maximum(up / np.maximum(dn, 1e-12), 1.0))
        X, Y = np.meshgrid(np.log10(eps), np.log10(Ns))
        im = ax.pcolormesh(X, Y, np.clip(R, 0, 4), cmap="magma", shading="nearest", vmin=0, vmax=4)
        pts = [(math.log10(e), math.log10(n)) for e, n in zip(eps, ns) if n]
        if pts:
            ax.plot(*np.array(pts).T, color=AQUA, lw=3, marker="o", label="group size where emergence begins  N*")
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel("group size N")
        ax.set_xticks(np.log10([0.01, 0.03, 0.1, 0.3]) if min(eps) < 0.02 else np.log10([0.05, 0.1, 0.2, 0.5]))
        ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3"] if min(eps) < 0.02 else ["0.05", "0.1", "0.2", "0.5"])
        yt = [t for t in range(2, 8) if math.log10(min(Ns)) - 0.1 <= t <= math.log10(max(Ns)) + 0.1]
        ax.set_yticks(yt)
        ax.set_yticklabels([f"$10^{{{t}}}$" for t in yt])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=11)
    cb = fig.colorbar(im, ax=axs, shrink=0.85, pad=0.02)
    cb.set_label("how many times more order just above vs just below  (log₂)")
    cb.set_ticks([0, 1, 2, 3, 4])
    cb.set_ticklabels(["same", "2×", "4×", "8×", "16×"])
    fig.suptitle("The twin test: build two groups, one a little above the tipping point and one a little below.\n"
                 "Emergence begins at the size where the one above is clearly (4×) more ordered.", color=INK, fontsize=14,
                 fontweight="bold", x=0.02, ha="left")
    return _finish(fig, path)


def fig_rule(res, ana, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 7.4), dpi=110)
    rows = [("percolation", ana["percolation"]["eps"], ana["percolation"]["R4"], ORANGE, "giant cluster (prediction 3)", "s"),
            ("random", ana["kuramoto"]["random"]["eps"], ana["kuramoto"]["random"]["R4"], YELLOW,
             "fireflies flashing in step (prediction 2)", "o")]
    for key, eps, a, col, lab, mk in rows:
        ns = a["nstar"]
        pts = np.array([(e, n) for e, n in zip(eps, ns) if n])
        if len(pts) == 0:
            continue
        f = a["fit"]
        txt = f"  ν̄ = {f['nu_bar']:.2f} ± {f['se']:.2f}" if f else ""
        ax.loglog(pts[:, 0], pts[:, 1], mk, color=col, ms=8, label=lab + txt)
        if f:
            xx = np.geomspace(pts[:, 0].min(), pts[:, 0].max(), 20)
            ax.loglog(xx, f["C"] * xx ** (-f["nu_bar"]), color=col, lw=1.6, alpha=0.8)
    ax.set_xlabel("how far above the tipping point  ε")
    ax.set_ylabel("group size where the new behaviour shows up  N*")
    ax.set_title("The rule: N* ≈ C · ε^(−ν̄).  Halve the distance to the tipping point\nand you need 2^ν̄ times more members (ν̄ = 3 → 8×, ν̄ = 2 → 4×)")
    ax.title.set_fontsize(14)
    ax.legend(loc="upper right", fontsize=11)
    fig.subplots_adjust(bottom=0.2)
    fig.text(0.07, 0.02, "Prediction ν̄ = 2β + γ from the big-crowd curve alone: 3 for clusters, 2 for random fireflies.\n"
            "Each point: the size where the twin test first shows 4× more order. Straight line = power law.", color=MUTED, fontsize=11)
    return _finish(fig, path)


def fig_schemes(res, path):
    plt = _plt()
    k = res["kuramoto"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), dpi=110)
    K = np.array(k["K"])
    eps = np.array(k["eps"])
    j_up = int(np.argmin(np.abs(K - k["Kc"] * (1 + eps[len(eps) // 2]))))
    j_dn = int(np.argmin(np.abs(K - k["Kc"] * (1 - eps[len(eps) // 2]))))
    for sc, vals in k["r"].items():
        v = np.array(vals)
        axs[0].loglog(k["N"], v[:, j_up], "-o", color=SCHEME_COL[sc], label=SCHEME_NAME[sc])
        axs[0].loglog(k["N"], v[:, j_dn], "--", color=SCHEME_COL[sc], alpha=0.7)
    axs[0].axhline(k["r_inf"][j_up], color=INK, ls=":", lw=1.5)
    axs[0].text(k["N"][0], k["r_inf"][j_up] * 1.08, "infinite crowd, just above", color=INK, fontsize=11)
    axs[0].set_xlabel("number of fireflies N")
    axs[0].set_ylabel("teamwork arrow r")
    axs[0].set_title(f"Solid: {100 * eps[len(eps) // 2]:.0f}% above the tipping point\nDashed: {100 * eps[len(eps) // 2]:.0f}% below")
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    for axis in (axs[0].xaxis, axs[0].yaxis):
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    axs[0].title.set_fontsize(13)
    axs[0].legend(fontsize=10, loc="lower left")
    axs[0].set_yticks([0.03, 0.05, 0.1, 0.2, 0.4, 0.8])
    # right: frequencies drawn four ways, n = 40, shown as tick marks
    rng = np.random.default_rng(2)
    for y, sc in enumerate(("random", "regular", "golden", "sqrtp")):
        w = E.frequencies(40, sc, rng)
        axs[1].scatter(w, np.full_like(w, -y), marker="|", s=380, color=SCHEME_COL[sc], lw=2)
        axs[1].text(-3.4, -y + 0.28, SCHEME_NAME[sc], color=SCHEME_COL[sc], fontsize=12)
    axs[1].set_yticks([])
    axs[1].set_xlim(-3.5, 3.5)
    axs[1].set_ylim(-3.6, 0.7)
    axs[1].set_xlabel("each firefly's own natural rhythm (40 fireflies)")
    axs[1].set_title("Same bell curve, four ways to fill it")
    axs[1].spines["left"].set_visible(False)
    fig.suptitle("Starting conditions matter: how the members' differences are handed out changes the size needed",
                 color=INK, fontsize=15, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _finish(fig, path)


def fig_cascades(res, ana, path):
    plt = _plt()
    c = res["cascades"]
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.0), dpi=100)
    for i, n in enumerate(c["N"]):
        axs[0].plot(c["z"], c["p_global"][i], color=_ncol(i, len(c["N"])), lw=2, label=f"N = {_fmtN(n)}")
    axs[0].set_xlabel("average friends per person  z")
    axs[0].set_ylabel("chance one person starts a craze")
    axs[0].set_title("One trend-setter: a window of opportunity")
    axs[0].axvspan(*[w for w in (ana["cascades"]["window"][-1]["z_low"], ana["cascades"]["window"][-1]["z_high"])],
                   color=AQUA, alpha=0.12)
    axs[0].legend(fontsize=10)
    _note(axs[0], "too few friends:\nnews can't travel", (1.0, 0.02), (0.6, 0.55), color=MUTED, fontsize=10)
    _note(axs[0], "too many friends:\neveryone waits for others", (9.5, 0.02), (6.3, 0.55), color=MUTED, fontsize=10)
    rho = np.array(c["rho"])
    zkey = "11.0"
    for i, n in enumerate(c["N"]):
        axs[1].semilogx(rho, c["cm"][zkey][i], color=_ncol(i, len(c["N"])), lw=2, label=f"N = {_fmtN(n)}")
    axs[1].set_xlabel("share of people who start it  (seed)")
    axs[1].set_ylabel("share who end up joining")
    axs[1].set_title(f"Outside the window (z = 11): critical mass")
    axs[1].legend(fontsize=10, loc="upper left")
    cm = ana["cascades"]["critical_mass"][zkey]
    if cm[-1]:
        _note(axs[1], f"tips at ≈{100 * cm[-1]:.0f}% for every N", (cm[-1], 0.5), (cm[-1] * 3, 0.25))
    m = res["kuramoto_memory"]
    Kr = np.array(m["K"]) / res["kuramoto"]["Kc"]
    axs[2].plot(Kr, m["scattered"], "-o", color=YELLOW, label="start scattered")
    axs[2].plot(Kr, m["aligned"], "--", color=AQUA, lw=2.5, label="start all in step")
    axs[2].set_xlabel("coupling, in units of the tipping point")
    axs[2].set_ylabel("teamwork arrow r (fireflies)")
    axs[2].set_title("Fireflies forget how they started")
    axs[2].legend(fontsize=10)
    fig.suptitle("Two kinds of emergence: gradual ones forget their start, sudden ones need a big enough push",
                 color=INK, fontsize=16, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _finish(fig, path)


def fig_erdos_kac(res, ana, path):
    from scipy.stats import norm
    plt = _plt()
    e = res["erdos_kac"]
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.4), dpi=105)
    show = [k for k in ("4", "10", "18") if k in e["hist"]]
    cols = [BLUE, ORANGE, AQUA]
    for col, k in zip(cols, show):
        h = np.array(e["hist"][k], float)
        h /= h.sum()
        x = np.arange(len(h))
        axs[0].bar(x + (show.index(k) - 1) * 0.27, h, width=0.27, color=col, label=f"numbers near $10^{{{k}}}$")
        mu = e["loglog"][e["k"].index(int(k))]
        xx = np.linspace(0, 9, 300)
        axs[0].plot(xx, norm.pdf(xx, mu, math.sqrt(mu)), color=col, lw=1.5, ls="--")
    axs[0].set_xlim(-0.5, 9)
    axs[0].set_xlabel("how many different primes divide the number")
    axs[0].set_ylabel("share of numbers")
    axs[0].set_title("Bars = real counts.\nDashed = the bell curve the theorem promises")
    axs[0].title.set_fontsize(13)
    axs[0].legend()
    ll = np.array(e["loglog"])
    axs[1].plot(ll, e["ks_normal"], "o", color=RED, ms=7, label="gap to the bell curve (measured)")
    axs[1].plot(ll, e["ks_sathe"], "s", color=BLUE, ms=6, label="gap to the Sathe–Selberg law")
    xx = np.linspace(ll.min(), 26, 300)
    a = ana["erdos_kac"]["a"]
    axs[1].plot(xx, a / np.sqrt(xx), color=RED, lw=1.5, alpha=0.8, label=f"proven shape  {a:.2f}/√(log log x)")
    axs[1].axhline(0.05, color=MUTED, lw=1, ls=":")
    axs[1].axvspan(ll.min(), ll.max(), color=AQUA, alpha=0.12)
    axs[1].text(ll.max() + 0.3, 0.185, "measured here\n(10³ to 10¹⁸)", color=AQUA, fontsize=11)
    L10 = math.log(10)
    ticks = [(math.log(18 * L10), "$10^{18}$"), (math.log(1e3 * L10), "$10^{1000}$"), (math.log(1e6 * L10), "$10^{10^6}$"), (math.log(1e10 * L10), "$10^{10^{10}}$")]
    axs[1].set_xticks([t for t, _ in ticks])
    axs[1].set_xticklabels([s for _, s in ticks])
    s = ana["erdos_kac"]["scale_for"]["0.05"]["log10_log10_x"]
    axs[1].set_xlabel("size of the numbers x  (axis squeezed twice by logarithms)")
    axs[1].set_ylabel("largest gap between the two curves")
    axs[1].set_title(f"How far from the bell curve?\nWithin 5% needs numbers near $10^{{10^{{{s:.0f}}}}}$")
    axs[1].title.set_fontsize(13)
    axs[1].set_ylim(0, 0.22)
    axs[1].legend(fontsize=10)
    fig.suptitle("Emergence in the primes: a bell curve that is proven to appear, but only at absurd scales",
                 color=INK, fontsize=16, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _finish(fig, path)


def fig_layouts(res, ana, path):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.6), dpi=105)
    for sc in ("random", "sqrtp", "golden", "regular"):
        a = ana["kuramoto"][sc]["R2"]
        eps = ana["kuramoto"][sc]["eps"]
        pts = np.array([(e, n) for e, n in zip(eps, a["nstar"]) if n])
        f = a["fit"]
        lab = SCHEME_NAME[sc] + (f"   ν̄ = {f['nu_bar']:.2f} ± {f['se']:.2f}" if f else "")
        axs[0].loglog(pts[:, 0], pts[:, 1], "o", color=SCHEME_COL[sc], ms=8, label=lab)
        if f:
            xx = np.geomspace(pts[:, 0].min(), pts[:, 0].max(), 20)
            axs[0].loglog(xx, f["C"] * xx ** (-f["nu_bar"]), color=SCHEME_COL[sc], lw=1.5)
    axs[0].set_xlabel("how far above the tipping point  ε")
    axs[0].set_ylabel("fireflies needed  N*  (twin test, 2×)")
    axs[0].set_title("Same bell curve of rhythms, four layouts:\nmore even spread, smaller group needed")
    axs[0].title.set_fontsize(13)
    axs[0].legend(fontsize=10, loc="lower left")
    d = res["discrepancy"]
    sl = ana["discrepancy_slope"]
    for sc in ("random", "sqrtp", "golden", "regular"):
        lab = SCHEME_NAME[sc] + (f"   gap shrinks like N^−{sl[sc]:.2f}" if sc in sl else "   gap = 1/(2N), the best possible")
        axs[1].loglog(d["N"], np.array(d[sc]) / np.array(d["N"]), "-o", color=SCHEME_COL[sc], label=lab)
    axs[1].set_xlabel("number of fireflies N")
    axs[1].set_ylabel("largest gap from a perfectly even spread  (discrepancy)")
    axs[1].set_title("How unevenly each layout fills the bell curve\n(√prime is almost as uneven as random)")
    axs[1].title.set_fontsize(13)
    axs[1].legend(fontsize=10, loc="lower left")
    fig.suptitle("Starting layout sets the size needed, in the same order as its unevenness",
                 color=INK, fontsize=16, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _finish(fig, path)


def make_all(res, ana, out, quick=False):
    os.makedirs(out, exist_ok=True)
    files = [
        fig_clusters(os.path.join(out, "e01_clusters.jpg")),
        fig_percolation(res, os.path.join(out, "e02_percolation.jpg")),
        fig_twin(res, ana, os.path.join(out, "e04_twin_test.jpg")),
        fig_rule(res, ana, os.path.join(out, "e05_rule.jpg")),
        fig_schemes(res, os.path.join(out, "e06_starting_conditions.jpg")),
        fig_cascades(res, ana, os.path.join(out, "e07_cascades.jpg")),
        fig_layouts(res, ana, os.path.join(out, "e09_layouts.jpg")),
        fig_erdos_kac(res, ana, os.path.join(out, "e08_erdos_kac.jpg")),
    ]
    if not quick:
        files.append(ring_gif(os.path.join(out, "e03_fireflies.gif"), os.path.join(out, "e03_fireflies.jpg")))
    return files
