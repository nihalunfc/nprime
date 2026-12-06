"""Phase 2b: new ways of seeing the primes ("Seeing primes" page on the site).

    nprime creative --out creative/ [--quick]

Writes creative/*.png and creative/*.gif plus creative/facts.json (every number quoted
in the captions, so the site text can be checked against the code). Each visual
answers one question a school student could ask, and labels whether the pattern
is a proven theorem, a well-tested conjecture, or a coincidence.

Colour rules used throughout (same order as the rest of the atlas):
  * primes of the two classes 6k+1 / 6k+5 -> blue / orange
  * "can never hold a prime" (shares a factor with the wheel) -> pale grey
  * above / below what chance predicts -> blue / orange with grey in the middle
  * up to eight categories -> the fixed categorical order S1..S8, never cycled
"""
from __future__ import annotations

import io
import json
import math
import os
import time

import numpy as np

from .atlas import _plt, INK, INK2, GRID, S1, S2, S3, S4, S5, S6, S7, S8

NIGHT = "#0b0f17"
NIGHT_INK = "#e8ecf3"
NIGHT_DIM = "#8a93a6"
PALE = "#d9dde3"
CATS = [S1, S2, S3, S4, S5, S6, S7, S8]


# ---------------------------------------------------------------- helpers --
def _fig_to_img(fig, face="white", dpi=150):
    from PIL import Image
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=face, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _save(img, out, name, desc):
    from .export import save_png
    p = os.path.join(out, name + ".png")
    save_png(img, p, meta={"Description": desc})
    return p


def _diverging(lo=S2, hi=S1, mid="#eceef1"):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("nprime_div", [lo, mid, hi])


def _night(ax):
    ax.set_facecolor(NIGHT)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])


def ulam_coords(N):
    """(x, y) of 1..N on the square Ulam spiral, 1 at the origin."""
    x = np.zeros(N + 1, np.int64); y = np.zeros(N + 1, np.int64)
    cx = cy = 0; n = 1; step = 1; d = 0
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    x[1], y[1] = 0, 0
    while n < N:
        for _ in range(2):
            dx, dy = dirs[d % 4]
            for _ in range(step):
                if n >= N:
                    break
                cx += dx; cy += dy; n += 1
                x[n], y[n] = cx, cy
            d += 1
        step += 1
    return x[1:], y[1:]


def hilbert_d2xy(order, d):
    """Vectorised Hilbert curve index -> (x, y) on a 2^order grid."""
    n = 1 << order
    x = np.zeros_like(d); y = np.zeros_like(d); t = d.copy(); s = 1
    while s < n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        swap = ry == 0
        flip = swap & (rx == 1)
        x = np.where(flip, s - 1 - x, x); y = np.where(flip, s - 1 - y, y)
        x, y = np.where(swap, y, x), np.where(swap, x, y)
        x = x + s * rx; y = y + s * ry
        t //= 4; s *= 2
    return x, y


# ----------------------------------------------------------- the visuals --
def v_wheel(out, F, plt):
    """Primes in rows of 210: only 48 of 210 columns can ever hold a prime."""
    from .sieve import is_prime_table
    W, R = 210, 120
    t = is_prime_table(W * R)
    allowed = np.array([math.gcd(c, W) == 1 for c in range(W)])
    img = np.ones((R, W, 3))
    img[:, ~allowed] = np.array([0.93, 0.93, 0.94])
    img[:, allowed] = np.array([0.76, 0.86, 0.98])
    g = t.reshape(R, W)
    img[g] = np.array([0.098, 0.098, 0.098])
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.imshow(img, aspect="auto", interpolation="nearest", extent=(-0.5, W - 0.5, R * W, 0))
    ax.grid(False)
    ax.set_xlabel("remainder after dividing by 210 (the column)")
    ax.set_ylabel("start of the row")
    ax.set_title("Primes in rows of 210: they only ever land in 48 columns")
    early = [p for p in (2, 3, 5, 7) if t[p]]
    F["wheel"] = dict(width=W, rows=R, allowed_columns=int(allowed.sum()),
                      primes_in_forbidden=int(g[:, ~allowed].sum()), small_exceptions=early,
                      primes_shown=int(g.sum()))
    _save(_fig_to_img(fig), out, "wheel210", "Primes in rows of 210")


def v_terrain(out, F, plt, quick=False):
    """Ulam spiral turned into a landscape: height and colour = prime density vs expectation."""
    from scipy.ndimage import gaussian_filter
    from .sieve import is_prime_table
    side = 201 if quick else 281
    N = side * side
    t = is_prime_table(N + 1)
    x, y = ulam_coords(N)
    n = np.arange(1, N + 1)
    grid = np.zeros((side, side)); expv = np.zeros((side, side))
    h = side // 2
    grid[y + h, x + h] = t[n]
    # fair comparison: chance of a prime is 2/ln n for odd n and 0 for even n
    expv[y + h, x + h] = np.where(n % 2 == 1, 2 / np.log(np.maximum(n, 3)), 0.0)
    # average along both diagonals (length L): Ulam's diagonal
    # streaks become ridges, then a light blur so the surface reads as terrain
    from scipy.ndimage import convolve
    L = 21
    kd = np.eye(L) / L
    sig = 1.0
    dens = convolve(grid, kd, mode="constant") + convolve(grid, kd[::-1], mode="constant")
    expd = convolve(expv, kd, mode="constant") + convolve(expv, kd[::-1], mode="constant")
    ratio = gaussian_filter(dens, sig) / np.maximum(gaussian_filter(expd, sig), 1e-9)
    Z = np.clip(ratio, 0, 3)
    k = 1
    Zs = Z[::k, ::k]
    X, Y = np.meshgrid(np.arange(Zs.shape[1]), np.arange(Zs.shape[0]))
    cmap = _diverging()
    from matplotlib.colors import TwoSlopeNorm
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=2.5)
    views = [(62, -60, "high, from the south-west"), (28, 30, "low, from the south-east"),
             (12, 135, "almost ground level, from the north-east"), (88, -90, "straight down (the flat spiral)")]
    fig = plt.figure(figsize=(12, 10.5))
    for i, (el, az, lab) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        ax.plot_surface(X, Y, Zs, facecolors=cmap(norm(Zs)), rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)
        ax.view_init(elev=el, azim=az)
        ax.set_zlim(0, 3.2)
        ax.set_axis_off()
        ax.set_title(f"View {i + 1}: {lab}\n(elevation {el}°, azimuth {az}°)", fontsize=9.5)
    fig.suptitle("The Ulam spiral as a landscape: hills where primes crowd, valleys where they are scarce",
                 x=0.02, ha="left", fontweight="bold", fontsize=12)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=fig.axes, shrink=0.45, location="bottom", pad=0.03)
    cb.set_label("primes found ÷ primes expected among random odd numbers of that size (1 = as expected)")
    F["terrain"] = dict(side=side, integers=N, primes=int(t[1:].sum()),
                        max_ratio=round(float(ratio.max()), 2), smoothing_sigma=sig)
    _save(_fig_to_img(fig), out, "terrain_4views", "Ulam terrain from four angles")
    # orbit animation
    frames = []
    nfr = 24 if quick else 48
    for j in range(nfr):
        fig = plt.figure(figsize=(6.4, 5.2))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(X, Y, Zs, facecolors=cmap(norm(Zs)), rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)
        ax.view_init(elev=35 + 20 * math.sin(2 * math.pi * j / nfr), azim=-60 + 360 * j / nfr)
        ax.set_zlim(0, 3.2); ax.set_axis_off()
        ax.set_title("Prime landscape, one full orbit", fontsize=10)
        frames.append(_fig_to_img(fig, dpi=90))
    from .export import save_gif
    save_gif(frames, os.path.join(out, "terrain_orbit.gif"), fps=12)


def v_cylinder(out, F, plt, quick=False):
    """Wrap the integers around a cylinder of circumference 30: primes stand on 8 vertical lines."""
    from .sieve import primes_between
    M = 30
    top = 3000 if quick else 6000
    p = primes_between(7, top)
    cls = [r for r in range(M) if math.gcd(r, M) == 1]
    col = {r: CATS[i] for i, r in enumerate(cls)}
    th = 2 * np.pi * (p % M) / M
    X, Y, Z = np.cos(th), np.sin(th), p
    C = [col[int(r)] for r in p % M]
    # faint helix of all integers
    n = np.arange(0, 600)
    views = [(20, 0), (20, 90), (55, 200), (90, 0)]
    names = ["side, azimuth 0°", "side, azimuth 90°", "tilted, azimuth 200°", "from the top"]
    fig = plt.figure(figsize=(12, 10))
    for i, (el, az) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        for r in range(M):
            a_ = 2 * np.pi * r / M
            ax.plot([math.cos(a_)] * 2, [math.sin(a_)] * 2, [0, top], color=PALE, lw=0.6)
        ax.scatter(X, Y, Z, c=C, s=4, depthshade=False, linewidths=0)
        ax.view_init(elev=el, azim=az)
        ax.set_axis_off()
        ax.set_title(names[i], fontsize=9.5)
    fig.suptitle(f"Integers wound round a cylinder 30 around: every prime above 5 sits on one of 8 lines",
                 x=0.02, ha="left", fontweight="bold", fontsize=12)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", ls="", color=col[r]) for r in cls],
               [f"30k + {r}" for r in cls], ncol=8, loc="lower center", fontsize=9)
    counts = {int(r): int((p % M == r).sum()) for r in cls}
    F["cylinder"] = dict(modulus=M, lines=len(cls), up_to=top, counts=counts)
    _save(_fig_to_img(fig), out, "cylinder30_4views", "Residue cylinder mod 30 from four angles")
    frames = []
    nfr = 24 if quick else 40
    for j in range(nfr):
        fig = plt.figure(figsize=(5.6, 5.6))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(X, Y, Z, c=C, s=3, depthshade=False, linewidths=0)
        ax.view_init(elev=90 - 75 * (0.5 - 0.5 * math.cos(2 * math.pi * j / nfr)), azim=360 * j / nfr)
        ax.set_axis_off()
        frames.append(_fig_to_img(fig, dpi=85))
    from .export import save_gif
    save_gif(frames, os.path.join(out, "cylinder30_orbit.gif"), fps=10)


def v_lastdigit(out, F, plt, quick=False):
    """Which last digit follows which: consecutive primes avoid repeating their last digit."""
    from .sieve import primes_between
    top = 10**7 if quick else 10**8
    p = primes_between(7, top)
    d = p % 10
    idx = {1: 0, 3: 1, 7: 2, 9: 3}
    a = np.vectorize(idx.get)(d[:-1]); b = np.vectorize(idx.get)(d[1:])
    T = np.zeros((4, 4))
    np.add.at(T, (a, b), 1)
    P = 100 * T / T.sum()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    from matplotlib.colors import TwoSlopeNorm
    im = ax.imshow(P, cmap=_diverging(), norm=TwoSlopeNorm(vmin=3.5, vcenter=6.25, vmax=9.0))
    lab = ["1", "3", "7", "9"]
    ax.set_xticks(range(4), lab); ax.set_yticks(range(4), lab); ax.grid(False)
    ax.set_xlabel("last digit of the NEXT prime"); ax.set_ylabel("last digit of a prime")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{P[i, j]:.2f}%", ha="center", va="center", fontsize=10, color=INK)
    ax.set_title(f"Last-digit pairs of {len(p) - 1:,} consecutive primes")
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("% of pairs (6.25% = fair dice)")
    F["lastdigit"] = dict(up_to=top, pairs=int(len(p) - 1), percent=np.round(P, 3).tolist())
    _save(_fig_to_img(fig), out, "lastdigit_pairs", "Last digit transitions of consecutive primes")


def v_race(out, F, plt, quick=False):
    """Prime race as a film: 4k+3 vs 4k+1, and the four last digits."""
    from .sieve import primes_between
    top = 2 * 10**5 if quick else 10**6
    p = primes_between(3, top)
    lead = np.cumsum(np.where(p % 4 == 3, 1, -1))
    first_flip = int(p[np.argmax(lead < 0)]) if (lead < 0).any() else None
    neg_count = int((lead < 0).sum())
    nfr = 40 if quick else 72
    xs = np.unique(np.geomspace(30, top, nfr).astype(int))
    frames = []
    for x in xs:
        m = p <= x
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
        a1.fill_between(p[m], 0, lead[m], where=lead[m] >= 0, color=S2, alpha=0.35, lw=0, step="post")
        a1.fill_between(p[m], 0, lead[m], where=lead[m] < 0, color=S1, alpha=0.5, lw=0, step="post")
        a1.plot(p[m], lead[m], color=INK, lw=0.8, drawstyle="steps-post")
        a1.axhline(0, color=INK2, lw=0.8)
        a1.set_xscale("log"); a1.set_xlim(3, top); a1.set_ylim(min(-5, lead.min() - 2), lead.max() + 5)
        a1.set_title("Team 4k+3 lead over team 4k+1"); a1.set_xlabel("how far we have counted (log scale)")
        a1.text(0.02, 0.92, "orange = team 3 ahead", transform=a1.transAxes, color=INK, fontsize=8.5)
        a1.text(0.02, 0.84, "blue = team 1 ahead", transform=a1.transAxes, color=INK, fontsize=8.5)
        cnt = [int(((p % 10) == d)[m].sum()) for d in (1, 3, 7, 9)]
        a2.bar(["ends in 1", "3", "7", "9"], cnt, color=[S1, S2, S3, S4], width=0.6)
        for i, c in enumerate(cnt):
            a2.text(i, c, f"{c:,}", ha="center", va="bottom", fontsize=8.5)
        a2.set_ylim(0, max(cnt) * 1.15 + 1); a2.set_title("Primes by last digit")
        fig.suptitle(f"Counting up to {x:,}", x=0.02, ha="left", fontweight="bold")
        frames.append(_fig_to_img(fig, dpi=80))
    frames += [frames[-1]] * 18
    from .export import save_gif
    save_gif(frames, os.path.join(out, "prime_race.gif"), fps=10)
    F["race"] = dict(up_to=top, first_time_team1_leads=first_flip, primes_with_team1_ahead=neg_count,
                     final_lead=int(lead[-1]),
                     last_digit_counts={d: int((p % 10 == d).sum()) for d in (1, 3, 7, 9)})


def v_ridgeline(out, F, plt, quick=False):
    """Gap shapes at seven sizes of number, all rescaled by log p: one curve, e^{-x}."""
    from .sieve import primes_between
    ks = range(4, 9) if quick else range(4, 11)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("b", ["#a9cdf5", "#0b3f7a"])
    xg = np.linspace(0, 5, 501)
    off = 0
    stats = {}
    ks = list(ks)
    for i, k in enumerate(ks):
        lo = 10**k
        p = primes_between(lo, lo + min(10**k, 2 * 10**7))
        g = np.sort(np.diff(p) / np.log(p[:-1]))
        surv = 1 - np.searchsorted(g, xg, side="right") / len(g)
        c = cm(i / (len(ks) - 1))
        ax.fill_between(xg, off, off + surv, color=c, alpha=0.9, lw=0)
        ax.plot(xg, off + np.exp(-xg), color=S2, lw=1.4)
        ax.text(-0.1, off + 0.15, f"near 10^{k}", ha="right", fontsize=9, color=INK)
        stats[k] = dict(primes=int(len(p)), mean=round(float(g.mean()), 3),
                        share_longer_than_2x_average=round(float((g > 2).mean()), 4))
        off += 1.15
    ax.set_xlim(-1.3, 5); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("gap ÷ ln p   (1 = an average-sized gap)")
    ax.set_title(f"Share of prime gaps longer than x, at {len(ks)} sizes of number: one shape every time")
    ax.plot([], [], color=S2, label="e^(−x): waiting times between random events"); ax.legend(loc="upper right")
    F["ridgeline"] = stats
    _save(_fig_to_img(fig), out, "gap_ridgeline", "Normalised prime gap distribution at many scales")


def v_spectrum(out, F, plt, quick=False):
    """Fourier spectrum of the prime indicator: the primes 'hum' at fractions with small denominators."""
    from .sieve import is_prime_table
    N = 1 << (18 if quick else 21)
    s = is_prime_table(N).astype(np.float64)
    s -= s.mean()
    P = np.abs(np.fft.rfft(s)) ** 2
    f = np.fft.rfftfreq(N)
    P /= P.max()
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(f, np.maximum(P, 1e-7), color=S1, lw=0.4)
    ax.set_yscale("log")
    peaks = {}
    for q in range(2, 13):
        for a in range(1, q):
            if math.gcd(a, q) == 1 and a / q <= 0.5:
                i = int(round(a / q * N))
                v = P[max(0, i - 2): i + 3].max()
                peaks[f"{a}/{q}"] = float(v)
                if v > 0.01:
                    ax.annotate(f"{a}/{q}", (a / q, v), xytext=(0, 4), textcoords="offset points",
                                ha="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 0.505); ax.set_ylim(1e-5, 3)
    ax.set_xlabel("rhythm (1/2 = every 2nd number, 1/3 = every 3rd …)")
    ax.set_ylabel("strength (tallest = 1, log scale)")
    ax.set_title(f"The 'sound' of the primes: the spectrum of which of the first {N:,} numbers are prime")
    F["spectrum"] = dict(N=N, top_peaks=dict(sorted(peaks.items(), key=lambda kv: -kv[1])[:8]))
    _save(_fig_to_img(fig), out, "prime_spectrum", "Fourier power spectrum of the primes")


def v_hilbert(out, F, plt, quick=False):
    from .sieve import is_prime_table
    order = 8 if quick else 9
    n = 1 << order
    N = n * n
    t = is_prime_table(N + 1)
    d = np.arange(N, dtype=np.int64)
    x, y = hilbert_d2xy(order, d)
    v = d + 1
    img = np.zeros((n, n, 3)); img[:] = np.array([11, 15, 23]) / 255
    from matplotlib.colors import to_rgb
    m1 = t[v] & (v % 6 == 1); m5 = t[v] & (v % 6 == 5)
    img[y[m1], x[m1]] = to_rgb(S1); img[y[m5], x[m5]] = to_rgb(S2)
    sp = t[v] & (v < 5)
    img[y[sp], x[sp]] = (1, 1, 1)
    fig, ax = plt.subplots(figsize=(9, 9), facecolor=NIGHT)
    _night(ax)
    ax.imshow(img, interpolation="nearest", origin="lower")
    ax.set_title(f"1 to {N:,} laid along a Hilbert curve", color=NIGHT_INK, loc="left", fontweight="bold")
    F["hilbert"] = dict(order=order, N=N, primes_6k1=int(m1.sum()), primes_6k5=int(m5.sum()))
    _save(_fig_to_img(fig, face=NIGHT), out, "hilbert_curve", "Primes along a Hilbert curve")


def v_clock(out, F, plt):
    """24-hour clock: which times HH:MM read as a prime number HHMM."""
    from .sieve import is_prime_table
    t = is_prime_table(2400)
    G = np.zeros((24, 60), int)
    for h in range(24):
        for m in range(60):
            v = h * 100 + m
            G[h, m] = 2 if t[v] else (0 if m % 2 == 0 or m % 5 == 0 else 1)
    from matplotlib.colors import ListedColormap
    cm = ListedColormap(["#eef0f3", "#d6e6f8", S1])
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.imshow(G, cmap=cm, aspect="auto", interpolation="nearest", vmin=0, vmax=2)
    ax.set_xticks(range(0, 60, 5)); ax.set_yticks(range(0, 24, 2), [f"{h:02d}:" for h in range(0, 24, 2)])
    ax.set_xlabel("minute"); ax.set_ylabel("hour"); ax.grid(False)
    ax.set_xticks(np.arange(-0.5, 60, 1), minor=True); ax.set_yticks(np.arange(-0.5, 24, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.6); ax.tick_params(which="minor", length=0)
    n_prime = int((G == 2).sum())
    ax.set_title(f"Prime time: {n_prime} of the 1,440 minutes in a day read as a prime (09:07 → 907)")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=S1), Patch(color="#d6e6f8"), Patch(color="#eef0f3")],
              ["prime minute", "could be prime (ends in 1, 3, 7, 9)", "never prime (ends in 0, 2, 4, 5, 6, 8)"],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=9)
    first = [f"{h:02d}:{m:02d}" for h in range(24) for m in range(60) if G[h, m] == 2][:6]
    F["clock"] = dict(prime_minutes=n_prime, first=first,
                      longest_run_without=_longest_gap_minutes(G))
    _save(_fig_to_img(fig), out, "prime_clock", "Prime times of day")


def _longest_gap_minutes(G):
    flat = (G == 2).ravel()
    idx = np.flatnonzero(flat)
    gaps = np.diff(idx)
    i = int(np.argmax(gaps))
    a, b = idx[i], idx[i + 1]
    return dict(minutes=int(gaps[i]), from_=f"{a // 60:02d}:{a % 60:02d}", to=f"{b // 60:02d}:{b % 60:02d}")


def v_calendar(out, F, plt):
    """Prime dates: YYYYMMDD read as one number, 2026 and 2027."""
    import datetime as dt
    from sympy import isprime as isp
    years = (2026, 2027)
    fig, axes = plt.subplots(len(years), 1, figsize=(13, 4.8))
    allp = {}
    for ax, Y in zip(axes, years):
        d0 = dt.date(Y, 1, 1)
        days = [(d0 + dt.timedelta(i)) for i in range((dt.date(Y + 1, 1, 1) - d0).days)]
        G = np.full((7, 54), np.nan)
        pr = []
        for d in days:
            wk = int(d.strftime("%U")); wd = (d.weekday() + 1) % 7
            v = int(d.strftime("%Y%m%d"))
            ok = isp(v)
            if ok:
                pr.append(d.isoformat())
            G[wd, wk] = 2 if ok else (0 if v % 2 == 0 or v % 5 == 0 else 1)
        allp[Y] = pr
        from matplotlib.colors import ListedColormap
        cm = ListedColormap(["#eef0f3", "#d6e6f8", S1]); cm.set_bad("white")
        ax.imshow(np.ma.masked_invalid(G), cmap=cm, vmin=0, vmax=2, aspect="equal", interpolation="nearest")
        ax.set_yticks(range(7), ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"], fontsize=7.5)
        mstart = [int(dt.date(Y, m, 1).strftime("%U")) for m in range(1, 13)]
        ax.set_xticks(mstart, [dt.date(Y, m, 1).strftime("%b") for m in range(1, 13)], fontsize=8)
        ax.set_xticks(np.arange(-0.5, 54, 1), minor=True); ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
        ax.grid(False); ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
        ax.set_title(f"{Y}: {len(pr)} prime days", fontsize=10)
    fig.suptitle("Prime days: write the date as one number, YYYYMMDD (2026-12-07 → 20261207)",
                 x=0.02, ha="left", fontweight="bold")
    F["calendar"] = {str(k): dict(count=len(v), first=v[:5]) for k, v in allp.items()}
    F["calendar"]["after_2026_12_06"] = [d for d in allp[2026] + allp[2027] if d > "2026-12-06"][:5]
    _save(_fig_to_img(fig), out, "prime_days", "Prime dates 2026 and 2027")


def v_cicadas(out, F, plt):
    """Periodical cicadas: a 13- or 17-year cycle rarely meets a short predator cycle."""
    broods = np.arange(10, 19)
    preds = np.arange(2, 10)
    L = np.array([[math.lcm(int(b), int(q)) for q in preds] for b in broods])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1, 1.35]))
    im = a1.imshow(L, cmap="Blues", aspect="auto")
    a1.set_xticks(range(len(preds)), preds); a1.set_yticks(range(len(broods)), broods)
    a1.grid(False)
    for i, b in enumerate(broods):
        for j, q in enumerate(preds):
            a1.text(j, i, L[i, j], ha="center", va="center", fontsize=8,
                    color="white" if L[i, j] > 90 else INK)
        if b in (11, 13, 17):
            a1.add_patch(plt.Rectangle((-0.5, i - 0.5), len(preds), 1, fill=False, ec=S2, lw=2))
    a1.set_xlabel("predator's cycle (years)"); a1.set_ylabel("cicada's cycle (years)")
    a1.set_title("Years until cicada and predator peak together")
    yrs = np.arange(1, 205)
    labs = []
    for row, (c, colr) in enumerate([(12, S7), (13, S2), (17, S3)]):
        e = yrs[yrs % c == 0]
        hit = e[(e % 4 == 0) | (e % 6 == 0)]
        a2.scatter(e, np.full_like(e, row), s=28, color=colr, zorder=3)
        a2.scatter(hit, np.full_like(hit, row), s=110, facecolors="none", edgecolors=INK, lw=1.3, zorder=4)
        labs.append(f"{c}-year cicada\n{len(hit)} of {len(e)} clash")
    a2.set_yticks(range(3), labs); a2.set_xlim(0, 206); a2.set_ylim(-0.8, 2.8)
    a2.set_xlabel("year"); a2.set_title("200 years of emergences; black ring = a 4- or 6-year predator also peaks")
    F["cicadas"] = {str(c): int(((yrs[yrs % c == 0] % 4 == 0) | (yrs[yrs % c == 0] % 6 == 0)).sum())
                    for c in (12, 13, 17)}
    _save(_fig_to_img(fig), out, "cicada_cycles", "Periodical cicada cycles and predators")


def v_sunflower(out, F, plt, quick=False):
    """Integers on a sunflower (golden-angle) spiral, primes lit up."""
    from .sieve import is_prime_table
    N = 20000 if quick else 60000
    t = is_prime_table(N + 1)
    n = np.arange(1, N + 1)
    phi = (1 + 5 ** 0.5) / 2
    ga = 2 * np.pi * (1 - 1 / phi)
    r = np.sqrt(n); th = n * ga
    x, y = r * np.cos(th), r * np.sin(th)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), facecolor=NIGHT)
    for ax in axes:
        _night(ax); ax.set_aspect("equal")
    a, b = axes
    a.scatter(x, y, s=1.2, color="#3a4256", lw=0)
    a.scatter(x[t[n]], y[t[n]], s=2.2, color=S4, lw=0)
    a.set_title(f"Sunflower spiral of 1 to {N:,}: primes in gold", color=NIGHT_INK, loc="left", fontsize=11)
    M = 4000
    m = n <= M
    k = 34
    arm = (n % k)
    allowed = np.array([math.gcd(int(v), k) == 1 for v in range(k)])
    colr = np.where(allowed[arm], "#d6e6f8", "#4b5163")
    b.scatter(x[m], y[m], s=10, c=colr[m], lw=0)
    pm = m & t[n]
    b.scatter(x[pm], y[pm], s=14, color=S4, lw=0)
    b.set_title(f"Centre, 1 to {M:,}: dark arms are even numbers mod 34, so they hold no primes",
                color=NIGHT_INK, loc="left", fontsize=11)
    F["sunflower"] = dict(N=N, golden_angle_deg=round(math.degrees(ga), 4), arms_shown=k)
    _save(_fig_to_img(fig, face=NIGHT), out, "sunflower_primes", "Primes on a golden-angle sunflower spiral")


def v_degrees(out, F, plt, quick=False):
    """Primes on a 360-degree dial: angle = p mod 360 degrees, radius grows with p; colour = gap to next prime."""
    from .sieve import primes_between
    p = primes_between(7, 60000 if quick else 200000)
    gap = np.diff(p); p = p[:-1]
    th = np.deg2rad(p % 360); r = np.sqrt(p)
    fig, ax = plt.subplots(figsize=(10, 10.4), facecolor=NIGHT)
    _night(ax); ax.set_aspect("equal")
    groups = [(gap == 2, S1, "next prime 2 away (twin primes)"), (gap == 4, S2, "4 away"), (gap == 6, S3, "6 away"),
              ((gap >= 8) & (gap <= 12), S4, "8 to 12 away"), (gap > 12, S5, "14 or more away")]
    for mask, c, lab in groups:
        ax.scatter(r[mask] * np.cos(th[mask]), r[mask] * np.sin(th[mask]), s=1.1, color=c, lw=0, label=lab)
    used = np.unique(p % 360)
    R = r.max() * 1.03
    ax.scatter(R * np.cos(np.deg2rad(used)), R * np.sin(np.deg2rad(used)), s=7, color=NIGHT_INK)
    for d in range(0, 360, 30):
        ax.text(R * 1.07 * math.cos(math.radians(d)), R * 1.07 * math.sin(math.radians(d)), f"{d}°",
                color=NIGHT_DIM, ha="center", va="center", fontsize=8)
    ax.set_xlim(-R * 1.15, R * 1.15); ax.set_ylim(-R * 1.15, R * 1.3)
    lg = ax.legend(loc="upper center", ncol=3, fontsize=8.5, labelcolor=NIGHT_INK, markerscale=6,
                   bbox_to_anchor=(0.5, 1.0), facecolor=NIGHT)
    ax.set_title(f"{len(p):,} primes on a 360° dial: they only ever point in {len(used)} directions",
                 color=NIGHT_INK, loc="left", fontweight="bold")
    F["degrees"] = dict(primes=int(len(p)), degrees_used=int(len(used)), phi_360=96)
    _save(_fig_to_img(fig, face=NIGHT), out, "degree_dial", "Primes on a 360 degree dial")


def _sieve_small(n):
    from .sieve import primes_between
    return primes_between(2, n).astype(np.float64)


def v_constants(out, F, plt, quick=False):
    """Six places where π, e and γ come out of the primes, each a theorem."""
    LIM = 10**6 if quick else 10**7
    p = _sieve_small(LIM)
    gamma = 0.5772156649015329
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.4))
    k = np.arange(1, len(p) + 1)
    # (a) Euler product for zeta(2)
    e1 = np.cumprod(1 / (1 - p ** -2.0))
    ax = axs[0, 0]
    ax.plot(k, e1, color=S1); ax.axhline(math.pi ** 2 / 6, color=S2, ls="--", lw=1.2)
    ax.set_xscale("log"); ax.set_title("a) Multiply p²/(p²−1) over primes → π²/6")
    ax.set_xlabel("number of primes used"); ax.text(0.98, 0.08, "THEOREM · Euler 1737", transform=ax.transAxes, ha="right", fontsize=8.5, color=S6, fontweight="bold")
    # (b) pi/4 product
    odd = p[1:]
    chi = np.where(odd % 4 == 1, 1.0, -1.0)
    e2 = np.cumprod(1 / (1 - chi / odd))
    ax = axs[0, 1]
    ax.plot(np.arange(1, len(odd) + 1), e2, color=S1, lw=0.8); ax.axhline(math.pi / 4, color=S2, ls="--", lw=1.2)
    ax.set_xscale("log"); ax.set_title("b) 3/4 · 5/4 · 7/8 · 11/12 · 13/12 ⋯ → π/4")
    ax.set_xlabel("number of primes used"); ax.set_ylim(0.70, 0.86)
    ax.text(0.98, 0.08, "THEOREM · Euler / Dirichlet", transform=ax.transAxes, ha="right", fontsize=8.5, color=S6, fontweight="bold")
    # (c) coprime probability
    rng = np.random.default_rng(1)
    A = rng.integers(1, 10**9, 200000); B = rng.integers(1, 10**9, 200000)
    cop = (np.gcd(A, B) == 1).astype(float)
    run = np.cumsum(cop) / np.arange(1, len(cop) + 1)
    ax = axs[0, 2]
    ax.plot(np.arange(1, len(run) + 1), run, color=S1); ax.axhline(6 / math.pi ** 2, color=S2, ls="--", lw=1.2)
    ax.set_xscale("log"); ax.set_ylim(0.45, 0.8)
    ax.set_title("c) Pick two random whole numbers:\nchance they share no prime factor → 6/π²")
    ax.set_xlabel("number of random pairs tried")
    ax.text(0.98, 0.08, "THEOREM · Dirichlet 1849", transform=ax.transAxes, ha="right", fontsize=8.5, color=S6, fontweight="bold")
    # (d) Mertens' third theorem
    e4 = np.cumprod(1 - 1 / p) * np.log(p)
    ax = axs[1, 0]
    ax.plot(p, e4, color=S1); ax.axhline(math.exp(-gamma), color=S2, ls="--", lw=1.2)
    ax.set_xscale("log"); ax.set_title("d) ∏(1 − 1/p) × ln x → e^(−γ) = 0.5615")
    ax.set_xlabel("x (primes up to x)")
    ax.text(0.98, 0.08, "THEOREM · Mertens 1874", transform=ax.transAxes, ha="right", fontsize=8.5, color=S6, fontweight="bold")
    # (e) PNT
    ax = axs[1, 1]
    xs = np.unique(np.geomspace(10, p[-1], 300).astype(int))
    pix = np.searchsorted(p, xs, side="right")
    ax.plot(xs, pix * np.log(xs) / xs, color=S1); ax.axhline(1, color=S2, ls="--", lw=1.2)
    ax.set_xscale("log"); ax.set_title("e) How many primes below x?  π(x) ÷ (x / ln x) → 1")
    ax.set_xlabel("x"); ax.text(0.98, 0.08, "THEOREM · Hadamard, de la Vallée Poussin 1896", transform=ax.transAxes, ha="right", fontsize=8.5, color=S6, fontweight="bold")
    # (f) sum of reciprocals
    ax = axs[1, 2]
    srec = np.cumsum(1 / p) - np.log(np.log(p))
    M = 0.2614972128476428
    ax.plot(p, srec, color=S1); ax.axhline(M, color=S2, ls="--", lw=1.2)
    ax.set_xscale("log"); ax.set_title("f) 1/2 + 1/3 + 1/5 + ⋯ − ln ln x → 0.2615")
    ax.set_xlabel("x"); ax.set_ylim(0.15, 0.6)
    ax.text(0.98, 0.85, "THEOREM · Mertens 1874", transform=ax.transAxes, ha="right", fontsize=8.5, color=S6, fontweight="bold")
    for a in axs.ravel():
        a.title.set_fontsize(10)
    fig.legend([plt.Line2D([], [], color=S1), plt.Line2D([], [], color=S2, ls="--")],
               ["what the primes give", "the constant"], loc="lower center", ncol=2)
    fig.suptitle(f"Where π, e and γ come out of the primes (all {len(p):,} primes below {LIM:,})",
                 x=0.02, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    F["constants"] = dict(
        primes=int(len(p)),
        euler_zeta2=dict(value=float(e1[-1]), target=math.pi ** 2 / 6),
        pi_over_4=dict(value=float(e2[-1]), target=math.pi / 4),
        coprime=dict(value=float(run[-1]), target=6 / math.pi ** 2, pairs=len(run)),
        mertens3=dict(value=float(e4[-1]), target=math.exp(-gamma)),
        pnt=dict(value=float(pix[-1] * math.log(xs[-1]) / xs[-1])),
        meissel_mertens=dict(value=float(srec[-1]), target=M))
    _save(_fig_to_img(fig), out, "constants_from_primes", "Constants pi, e, gamma emerging from primes")
    # animation: product (a) and (b) growing prime by prime
    frames = []
    K = np.unique(np.geomspace(1, 2000, 60).astype(int))
    for kk in K:
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.plot(np.arange(1, kk + 1), e1[:kk], color=S1, marker="o" if kk < 30 else None, ms=3, label="∏ p²/(p²−1)")
        ax.plot(np.arange(1, kk + 1), e2[:kk], color=S3, marker="o" if kk < 30 else None, ms=3, label="∏ over odd primes (b)")
        ax.axhline(math.pi ** 2 / 6, color=S1, ls="--", lw=1); ax.axhline(math.pi / 4, color=S3, ls="--", lw=1)
        ax.text(2000, math.pi ** 2 / 6 + 0.02, "π²/6 = 1.6449", ha="right", fontsize=9)
        ax.text(2000, math.pi / 4 + 0.02, "π/4 = 0.7854", ha="right", fontsize=9)
        ax.set_xscale("log"); ax.set_xlim(1, 2000); ax.set_ylim(0.6, 1.8)
        ax.set_xlabel("primes multiplied in"); ax.legend(loc="center right")
        ax.set_title(f"Building π out of primes: {kk} prime{'s' if kk > 1 else ''} (last one: {int(p[kk - 1]):,})")
        frames.append(_fig_to_img(fig, dpi=80))
    frames += [frames[-1]] * 15
    from .export import save_gif
    save_gif(frames, os.path.join(out, "pi_from_primes.gif"), fps=8)


def v_digit_prefixes(out, F, plt):
    """Coincidence check: which starting chunks of π, e, φ, √2 are prime, vs what chance predicts."""
    import mpmath as mp
    import sympy
    D = 300
    mp.mp.dps = D + 10
    consts = {"π": mp.pi, "e": mp.e, "φ (golden ratio)": (1 + mp.sqrt(5)) / 2, "√2": mp.sqrt(2)}
    fig, ax = plt.subplots(figsize=(11, 4.4))
    res = {}
    for row, (name, v) in enumerate(consts.items()):
        s = mp.nstr(v, D + 5, strip_zeros=False).replace(".", "")[:D]
        hits = [d for d in range(1, D + 1) if sympy.isprime(int(s[:d]))]
        # chance a random d-digit number ending in a usable digit (not fixed) is prime ~ 1/ln(10^d)
        exp = sum(1 / ((d - 0.5) * math.log(10)) for d in range(1, D + 1))
        res[name] = dict(prime_prefix_lengths=hits, expected_by_chance=round(exp, 2))
        ax.scatter(hits, [row] * len(hits), s=60, color=CATS[row], zorder=3)
        for i, h in enumerate(hits):
            ax.text(h, row + (0.2 if i % 2 == 0 else -0.32), str(h), ha="center", fontsize=8)
        ax.text(D * 1.15, row, f"{len(hits)} found / {exp:.1f} expected", va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    ax.set_yticks(range(len(consts)), list(consts)); ax.set_xlim(0.8, D * 4.5); ax.set_ylim(-0.6, len(consts) - 0.3)
    ax.set_xlabel("how many leading digits are kept, log scale (π → 3, 31, 314, 3141 …)")
    ax.set_title(f"Which starting chunks of famous constants are prime? (first {D} digits)")
    ax.text(0.0, -0.32, "COINCIDENCE: about as many as random digits would give. No theorem links them.",
            transform=ax.transAxes, color=S8, fontsize=9, fontweight="bold")
    F["digit_prefixes"] = res
    _save(_fig_to_img(fig), out, "constant_prefixes", "Prime prefixes of pi, e, phi, sqrt2")


def v_spacings(out, F, plt, quick=False):
    """Raindrops, energy levels and primes: three kinds of spacing side by side."""
    from .sieve import primes_between
    from .formulas.counting import zeta_zeros
    rng = np.random.default_rng(7)
    lo = 10**9
    p = primes_between(lo, lo + 2 * 10**7)
    gp = np.diff(p) / np.log(p[:-1])
    K = 1000 if quick else 2000
    g = zeta_zeros(K)
    # unfold zeros with the Riemann–von Mangoldt density
    Nsm = g / (2 * np.pi) * np.log(g / (2 * np.pi * np.e)) + 7 / 8
    sz = np.diff(Nsm)
    # GUE simulation
    ev = []
    n = 200
    for _ in range(40 if quick else 120):
        A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        H = (A + A.conj().T) / 2
        e = np.linalg.eigvalsh(H)
        mid = e[n // 4: 3 * n // 4]
        s = np.diff(mid); ev.append(s / s.mean())
    sg = np.concatenate(ev)
    rain = rng.exponential(size=200000)
    s = np.linspace(0, 4, 400)
    gue = 32 / np.pi ** 2 * s ** 2 * np.exp(-4 * s ** 2 / np.pi)
    poi = np.exp(-s)
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    bins = np.linspace(0, 4, 41)
    panels = [
        (rain, S7, "Raindrops / Geiger clicks\n(simulated random arrivals)", "SIMULATED"),
        (gp, S1, f"Gaps between primes near 10⁹\n({len(gp):,} gaps, real)", "DATA"),
        (sz, S2, f"Gaps between zeta zeros\n(first {K:,} zeros, real)", "DATA"),
        (sg, S3, "Energy levels of a heavy nucleus\n(random-matrix model, simulated)", "SIMULATED"),
    ]
    # prime gaps are even numbers, so give each possible gap its own bar (no aliasing)
    pbins = (np.arange(0, 4 * np.log(lo) + 2, 2) - 1) / np.log(lo)
    pbins = pbins[pbins >= 0] if pbins[0] >= 0 else np.r_[0, pbins[pbins > 0]]
    for ax, (d, c, t, tag) in zip(axs, panels):
        ax.hist(d, bins=pbins if d is gp else bins, density=True, color=c, alpha=0.75, rwidth=0.9)
        ax.plot(s, poi, color=INK, lw=1.3, ls=":", label="random arrivals e^(−s)")
        ax.plot(s, gue, color=INK, lw=1.3, label="'repelling' spacing (GUE)")
        ax.set_title(t, fontsize=9.5); ax.set_xlabel("spacing ÷ average spacing")
        ax.text(0.97, 0.93, tag, transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
    axs[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.85), fontsize=8)
    fig.suptitle("Two kinds of randomness: primes space out like raindrops, zeta zeros space out like atomic energy levels",
                 x=0.02, ha="left", fontweight="bold", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    small = lambda d: float((d < 0.25).mean())
    F["spacings"] = dict(prime_gaps=int(len(gp)), zeros=K, gue_samples=int(len(sg)),
                         frac_below_quarter=dict(rain=small(rain), primes=small(gp), zeros=small(sz), gue=small(sg)))
    _save(_fig_to_img(fig), out, "spacing_nature", "Spacing statistics: primes vs zeta zeros vs nature")


ALL = ["wheel", "terrain", "cylinder", "lastdigit", "race", "ridgeline", "spectrum", "hilbert", "clock",
       "calendar", "cicadas", "sunflower", "degrees", "constants", "prefixes", "spacings"]


def build(out="creative", quick=False, only=None, log=print):
    os.makedirs(out, exist_ok=True)
    plt = _plt()
    F = {}
    fp = os.path.join(out, "facts.json")
    if os.path.exists(fp):
        F.update(json.load(open(fp)))
    fns = {
        "wheel": lambda: v_wheel(out, F, plt), "terrain": lambda: v_terrain(out, F, plt, quick),
        "cylinder": lambda: v_cylinder(out, F, plt, quick), "lastdigit": lambda: v_lastdigit(out, F, plt, quick),
        "race": lambda: v_race(out, F, plt, quick), "ridgeline": lambda: v_ridgeline(out, F, plt, quick),
        "spectrum": lambda: v_spectrum(out, F, plt, quick), "hilbert": lambda: v_hilbert(out, F, plt, quick),
        "clock": lambda: v_clock(out, F, plt), "calendar": lambda: v_calendar(out, F, plt),
        "cicadas": lambda: v_cicadas(out, F, plt), "sunflower": lambda: v_sunflower(out, F, plt, quick),
        "degrees": lambda: v_degrees(out, F, plt, quick), "constants": lambda: v_constants(out, F, plt, quick),
        "prefixes": lambda: v_digit_prefixes(out, F, plt), "spacings": lambda: v_spacings(out, F, plt, quick),
    }
    for k in (only or ALL):
        t = time.time()
        fns[k]()
        log(f"  {k:10s} {time.time() - t:6.1f} s")
        with open(fp, "w") as f:
            json.dump(F, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return F
