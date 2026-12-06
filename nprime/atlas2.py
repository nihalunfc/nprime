"""Phase 2a: distribution statistics to 10^12 and model comparisons.

    nprime atlas2 --out atlas/ [--upto 1e12]

Twin primes vs Hardy-Littlewood, maximal gaps vs Cramér/Granville, Chebyshev
races, Goldbach comet vs Hardy-Littlewood, Cramér-Granville gap model (H4),
calibrated permutation test for H3, and Gaussian primes.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .atlas import _plt, _save, _dump, INK, INK2, GRID, S1, S2, S3, S4, S5, S6, S7, S8


def checkpoints_from_segments(seg, segsz):
    """Exact pi(10^k) and twin counts at every power of ten that is a segment
    boundary, rebuilt from per-segment rows (twins across a boundary are
    recovered from each segment's first and last prime)."""
    cnt = seg[:, 0]; first = seg[:, 1]; last = seg[:, 2]; tw = seg[:, 3]
    cross = np.zeros(len(seg), np.int64)
    cross[1:] = ((first[1:] - last[:-1]) == 2) & (cnt[1:] > 0) & (cnt[:-1] > 0)
    pi = 1 + np.cumsum(cnt)
    twins = np.cumsum(tw + cross)
    out = []
    k = 7
    while True:
        x = 10**k
        if x % segsz or x // segsz > len(seg):
            if x // segsz > len(seg):
                break
            k += 1
            continue
        i = x // segsz - 1
        out.append(dict(k=k, pi=int(pi[i]), twins=int(twins[i])))
        k += 1
    return out


def build(out="atlas", upto=10**12, stats_json=None, seg_npy=None, log=print):
    from . import experiments as E, stats_pass as SP
    from .known import TWINS_POW10, PI_POW10, MAXIMAL_GAPS
    from .formulas.counting import twin_hl
    from .export import save_png
    from .render import Canvas
    R = os.path.join(out, "results"); F = os.path.join(out, "figures"); V = os.path.join(out, "visuals")
    for d in (R, F, V):
        os.makedirs(d, exist_ok=True)
    plt = _plt()
    T0 = time.time()

    # ---- one statistics pass ---------------------------------------------
    if stats_json and os.path.exists(stats_json):
        st = json.load(open(stats_json))
        seg = np.load(seg_npy)
    else:
        log(f"[A] statistics pass to {upto:.0e}")
        st = SP.run(upto)
        seg = st.pop("per_segment")
    st["checkpoints"] = checkpoints_from_segments(seg, st["segment"])
    st["checks"] = []
    for c in st["checkpoints"]:
        k = c["k"]
        st["checks"].append(dict(k=k, pi=c["pi"], pi_ok=c["pi"] == PI_POW10.get(k),
                                 twins=c["twins"], twins_published=TWINS_POW10.get(k),
                                 twins_ok=c["twins"] == TWINS_POW10.get(k),
                                 twins_hl=twin_hl(10**k)))
    known = {g: p for g, p in MAXIMAL_GAPS}
    st["maximal_gaps_match_published"] = all(known.get(g) == p for g, p in st["maximal_gaps"] if g in known)
    _dump({k: v for k, v in st.items()}, os.path.join(R, "P2_statistics_pass.json"))

    # twins figure
    ch = st["checks"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ks = [c["k"] for c in ch]
    axs[0].semilogy(ks, [c["twins"] for c in ch], "o-", color=S1, label="twin pairs counted (exact)")
    axs[0].semilogy(ks, [c["twins_hl"] for c in ch], "s--", color=S2, label="Hardy–Littlewood 2C₂∫dt/ln²t")
    axs[0].set_xlabel("log10 x"); axs[0].set_title("Fig. 13a  Twin primes to 10^%d" % ks[-1]); axs[0].legend()
    axs[1].plot(ks, [(c["twins_hl"] - c["twins"]) / c["twins"] * 100 for c in ch], "o-", color=S2)
    axs[1].axhline(0, color=INK2, lw=0.8)
    axs[1].set_xlabel("log10 x"); axs[1].set_ylabel("prediction error, %")
    axs[1].set_title("13b  Hardy–Littlewood error shrinks")
    _save(fig, os.path.join(F, "fig13_twin_primes.png"),
          "Counts match OEIS A007508 at every power of ten: %s." % ("yes" if all(c["twins_ok"] for c in ch) else "NO"))

    # maximal gaps
    mg = np.array(st["maximal_gaps"], dtype=float)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    p = mg[:, 1]; g = mg[:, 0]
    xx = np.logspace(1, math.log10(upto), 200)
    axs[0].loglog(p, g, "o", color=S1, ms=4, label="record (maximal) gaps")
    axs[0].loglog(xx, np.log(xx) ** 2, color=S2, label="Cramér: ln² p")
    axs[0].loglog(xx, 2 * math.exp(-0.5772156649) * np.log(xx) ** 2, color=S7, ls="--", label="Granville: 2e^−γ ln² p")
    axs[0].set_xlabel("p (start of gap)"); axs[0].set_ylabel("gap"); axs[0].legend(loc="upper left")
    axs[0].set_title("Fig. 14a  %d record gaps below 10^%d" % (len(g), round(math.log10(upto))))
    sel = p > 100
    axs[1].semilogx(p[sel], g[sel] / np.log(p[sel]) ** 2, "o-", color=S1, ms=4)
    axs[1].axhline(1, color=S2, lw=1, label="Cramér limit 1")
    axs[1].axhline(2 * math.exp(-0.5772156649), color=S7, ls="--", lw=1, label="Granville 1.1229")
    axs[1].set_xlabel("p"); axs[1].set_ylabel("g / ln² p (Cramér–Shanks–Granville ratio)")
    axs[1].set_title("14b  How close records come to ln² p"); axs[1].legend()
    _save(fig, os.path.join(F, "fig14_maximal_gaps.png"),
          "Every record matches OEIS A005250/A002386 (published list to 10^10): %s. Largest below 10^%d: %d after %d." % (
              st["maximal_gaps_match_published"], round(math.log10(upto)), int(g[-1]), int(p[-1])))

    # races from per-segment data
    segsz = st["segment"]
    xs = (np.arange(seg.shape[0]) + 1) * segsz
    r4 = np.cumsum(seg[:, 7] - seg[:, 6])           # #3 mod 4 - #1 mod 4
    r3 = np.cumsum(seg[:, 9] - seg[:, 8])           # #2 mod 3 - #1 mod 3
    norm = np.sqrt(xs) / np.log(xs)
    idx = np.unique(np.logspace(0, math.log10(len(xs) - 1), 3000).astype(int))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.semilogx(xs[idx], (r4 / norm)[idx], color=S1, lw=1.2, label="π(x;4,3) − π(x;4,1)")
    ax.semilogx(xs[idx], (r3 / norm)[idx], color=S2, lw=1.2, label="π(x;3,2) − π(x;3,1)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("x"); ax.set_ylabel("lead ÷ (√x / ln x)")
    ax.set_title("Fig. 15  Chebyshev's bias: the non-residue class stays ahead")
    ax.legend()
    sc = [v for v in st["race_mod4_sign_changes"] if v > 0]
    _save(fig, os.path.join(F, "fig15_chebyshev_races.png"),
          "Mod 4: 1 mod 4 takes the lead first at x = %s; %d lead changes up to 10^%d (exact, prime by prime)." % (
              f"{sc[0]:,}" if sc else "never", st["race_mod4_n_sign_changes"], round(math.log10(upto))))

    # ---- Goldbach comet ----------------------------------------------------
    log("[B] Goldbach comet")
    gb, gbd = E.goldbach_comet(2_000_000)
    _dump(gb, os.path.join(R, "P2_goldbach.json"))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ev = gbd["evens"]; r = gbd["r"]
    sub = np.arange(0, ev.size, 7)
    m3 = (ev[sub] % 3 == 0)
    ax.scatter(ev[sub][~m3], r[sub][~m3], s=0.6, color=S1, alpha=0.5, label="2n not divisible by 3")
    ax.scatter(ev[sub][m3], r[sub][m3], s=0.6, color=S2, alpha=0.5, label="2n divisible by 3")
    ax.scatter(gbd["sample"], gbd["pred"], s=1.5, color=INK, label="Hardy–Littlewood prediction")
    ax.set_xlabel("2n"); ax.set_ylabel("ways to write 2n = p + q")
    ax.set_title("Fig. 16  Goldbach's comet to 2 × 10^6"); ax.legend(markerscale=12, loc="upper left")
    _save(fig, os.path.join(F, "fig16_goldbach_comet.png"),
          "No even number in [4, 2·10^6] lacks a representation. Observed / Hardy–Littlewood = %.3f ± %.3f." % (gb["ratio_mean"], gb["ratio_sd"]))

    # ---- H4: Cramér-Granville --------------------------------------------
    log("[C] H4 Cramér–Granville")
    cg, cgd = E.h4_cramer_granville()
    _dump(cg, os.path.join(R, "P2_H4_cramer_granville.json"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    t = np.linspace(0, 6, 400)
    for a, lab, col, ls in ((cgd["gp"], "primes near 10^9", S1, "-"), (cgd["gc"], "Cramér model", S2, "--"),
                            (cgd["gg"], "Granville model (y = 13)", S7, ":")):
        s = np.sort(a)
        axs[0].plot(t, np.searchsorted(s, t, side="right") / s.size, color=col, ls=ls, label=lab)
    axs[0].set_xlabel("g / ln p"); axs[0].set_ylabel("cumulative share")
    axs[0].set_title("Fig. 17a  H4: gap distributions"); axs[0].legend(loc="lower right")
    names = ["primes", "cramer", "granville"]
    vals = [cg[f"share_gap_mult6_{n}"] * 100 for n in names]
    axs[1].bar(range(3), vals, color=[S1, S2, S7], width=0.55)
    for i, v in enumerate(vals):
        axs[1].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
    axs[1].set_xticks(range(3), ["primes", "Cramér", "Granville"]); axs[1].set_ylabel("gaps divisible by 6, %")
    axs[1].set_title("17b  The small-prime effect Cramér misses"); axs[1].set_ylim(0, 55)
    _save(fig, os.path.join(F, "fig17_H4_cramer_granville.png"),
          "KS distance of prime gaps to: Exp(1) %.3f, Cramér %.3f, Granville %.4f (window [10^9, 10^9 + 2·10^7])." % (
              cg["ks_primes_vs_exp"], cg["ks_primes_vs_cramer"], cg["ks_primes_vs_granville"]))

    # ---- H3 calibrated -------------------------------------------------------
    log("[D] H3 permutation test")
    h3p, sims = E.h3_permutation()
    _dump(h3p, os.path.join(R, "P2_H3_permutation.json"))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(sims, bins=40, color=S1, alpha=0.85, label="χ² of 500 random sets from the residue model")
    ax.axvline(h3p["observed_chi2"], color=S2, lw=2, label="χ² of the real primes")
    ax.set_xlabel("χ² over 7,100 angle bins"); ax.set_title("Fig. 18  H3 calibrated: primes look like the residue model")
    ax.legend(fontsize=8)
    _save(fig, os.path.join(F, "fig18_H3_permutation.png"),
          "Two-sided Monte Carlo p = %.3f. Bernoulli null keeps the residue classes and the 1/ln n density." % (2 * min(h3p["p_lower"], h3p["p_upper"])))

    # ---- visuals -------------------------------------------------------------
    log("[E] visuals")
    g = E.gaussian_primes(220)
    from PIL import Image
    img = np.zeros(g.shape + (3,), np.uint8)
    img[:] = (8, 10, 18)
    img[g] = (235, 228, 210)
    img = np.flipud(img)
    save_png(Image.fromarray(img).resize((441 * 5, 441 * 5), Image.NEAREST), os.path.join(V, "gaussian_primes.png"))
    # comet as a visual
    c = Canvas(2400, 1350, theme="night")
    xs_ = ev.astype(float)
    yy = r.astype(float) / r.max() * xs_.max() * 1350 / 2400
    c.fit(xs_, yy)
    c.points(xs_, yy, "prime", radius=0.7)
    save_png(c.image(), os.path.join(V, "goldbach_comet.png"))
    log(f"phase 2a done in {time.time() - T0:.0f}s")
    return st, gb, cg, h3p
