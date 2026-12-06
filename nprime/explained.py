"""Explained gallery: every gallery visual redrawn so a school student can read it.

Each figure carries plain-language titles, labelled axes, a legend, and a few
arrows that point at the thing to notice. Distinct regions get distinct
colours from one validated palette (colour-blind safe on the dark surface):

* primes (the ground truth)         cream  #ebe4d2
* class A / formula gives a prime   blue   #338ced
* class B                           orange #e76624
* class C / the "special" case      aqua   #00a888
* formula gives a composite         red    #eb6263  (never shown next to orange)

``nprime gallery --out DIR`` writes every figure as a web-size JPG (plus the
two GIFs). The earlier, unlabelled gallery scenes stay in ``scenes.py``: the
CLI ``render``/``wallpaper`` commands still use them for clean wallpapers.
"""
from __future__ import annotations

import io
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from .export import watermark, _font, save_gif
from .layouts import ulam_xy, hex_xy
from .render import Canvas
from .sieve import primes_between, is_prime_array

BG = "#0b0e17"
INK = "#ebe4d2"
MUTED = "#9096a6"
FAINT = "#2a3040"
BLUE = "#338ced"
ORANGE = "#e76624"
AQUA = "#00a888"
RED = "#eb6263"

DIGIT_COL = {1: BLUE, 3: ORANGE, 7: AQUA, 9: INK}


def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans",
        "font.size": 13, "axes.titlesize": 17, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 12, "axes.grid": False,
    })
    return plt


def _finish(fig, path, quality=88):
    plt = _plt()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=fig.dpi)
    plt.close(fig)
    buf.seek(0)
    img = watermark(Image.open(buf).convert("RGB"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img.save(path, quality=quality, optimize=True, progressive=True)
    return path


def _note(ax, text, xy, xytext, color=INK, **kw):
    ax.annotate(text, xy=xy, xytext=xytext, color=color, fontsize=kw.pop("fontsize", 12),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.4), **kw)


def _euler(K):
    m = np.arange(K, dtype=np.int64)
    return m * m + m + 41


# ---------------------------------------------------------------- spirals
def ulam_how(path):
    """Left: how the spiral is built (numbers 1-81). Right: 160,801 numbers,
    with Euler's n^2 + n + 41 on its diagonal."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(16, 8.6), dpi=100)
    a = fig.add_axes([0.02, 0.06, 0.40, 0.80])
    b = fig.add_axes([0.46, 0.04, 0.52, 0.84])
    ns = np.arange(1, 82)
    x, y = ulam_xy(ns)
    isp = is_prime_array(ns)
    eul = set(_euler(10).tolist())
    for n, xi, yi, pr in zip(ns, x, y, isp):
        face = INK if pr else BG
        a.add_patch(Rectangle((xi - 0.46, yi - 0.46), 0.92, 0.92, facecolor=face,
                              edgecolor=FAINT, lw=1))
        a.text(xi, yi, str(n), ha="center", va="center", fontsize=12,
               color=BG if pr else MUTED, weight="bold" if pr else "normal", zorder=4)
    a.plot(x, y, color=ORANGE, lw=1.3, alpha=0.6, zorder=3)
    a.annotate("", xy=(x[4], y[4]), xytext=(x[3], y[3]),
               arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2))
    a.set_xlim(-4.7, 4.7); a.set_ylim(-4.7, 4.7); a.set_aspect("equal"); a.axis("off")
    a.set_title("1. How it is built: write 1, 2, 3 … in a square spiral", fontsize=15, loc="left")
    a.text(-4.6, -5.25, "orange line = the path of counting (start at 1, step right, then turn left\n"
           "whenever you can).  cream = prime.  dark = not prime.",
           fontsize=11.5, color=MUTED, va="top")

    M = 201
    N = M * M
    p = primes_between(0, N + 1)
    px, py = ulam_xy(p)
    b.scatter(px, py, s=5, c=INK, marker="s", linewidths=0)
    v = _euler(400)
    v = v[v <= N]
    ok = is_prime_array(v)
    ex, ey = ulam_xy(v)
    b.scatter(ex[ok], ey[ok], s=12, c=BLUE, marker="s", linewidths=0, label="Euler's n² + n + 41 gives a prime")
    b.scatter(ex[~ok], ey[~ok], s=40, c=RED, marker="x", linewidths=1.6, label="Euler's n² + n + 41 gives a non-prime")
    b.set_aspect("equal"); b.axis("off")
    b.set_xlim(-M / 2, M / 2); b.set_ylim(-M / 2, M / 2)
    b.set_title("2. Zoom out to 40,401 numbers: primes crowd onto diagonals", fontsize=15)
    b.legend(loc="lower right", markerscale=2.2, fontsize=11.5, facecolor=BG, framealpha=0.85, frameon=True,
             edgecolor=FAINT)
    k = int(np.argmax(~ok))
    box = dict(boxstyle="round,pad=0.3", fc=BG, ec=FAINT, alpha=1)
    _note(b, "Euler's first non-prime:\n1,681 = 41 × 41", (ex[k], ey[k]), (-95, 70), color=RED, bbox=box)
    _note(b, "1 is at the centre", (0, 0), (-95, -75), color=INK, fontsize=11.5, bbox=box)
    _note(b, "a diagonal much denser\nthan its neighbours", (ex[-1] + 2, ey[-1] - 2), (5, -88), color=BLUE, bbox=box)
    return _finish(fig, path)


def ulam_numbers(path, M=43):
    """Every cell numbered, so a reader can check each prime by hand."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(14, 15.2), dpi=100)
    ax = fig.add_axes([0.01, 0.08, 0.98, 0.85])
    ns = np.arange(1, M * M + 1)
    x, y = ulam_xy(ns)
    isp = is_prime_array(ns)
    ev = _euler(41)
    eul = set(ev.tolist())
    h = M // 2
    for n, xi, yi, pr in zip(ns, x, y, isp):
        if n in eul:
            face = BLUE if pr else RED
        else:
            face = INK if pr else BG
        ax.add_patch(Rectangle((xi - 0.5, yi - 0.5), 1, 1, facecolor=face, edgecolor=FAINT, lw=0.4))
        ax.text(xi, yi, str(n), ha="center", va="center", fontsize=5.2 if n >= 1000 else 6,
                color=BG if (pr or n in eul) else "#5b6273")
    ax.set_xlim(-h - 0.6, h + 0.6); ax.set_ylim(-h - 0.6, h + 0.6); ax.set_aspect("equal"); ax.axis("off")
    fig.text(0.01, 0.975, "Close-up of the centre: every number from 1 to 1,849 in its cell",
             fontsize=19, weight="bold", va="top")
    fig.text(0.01, 0.945, "cream = prime    dark = not prime    blue = Euler's n² + n + 41 gives a prime    "
             "red = Euler's formula gives a non-prime", fontsize=13, color=MUTED, va="top")
    fig.text(0.01, 0.068, "The blue cells are Euler's outputs 41, 43, 47, 53, 61 … 1,601: all 40 of them are prime, and they "
             "line up along diagonal lines.\nThe 41st output, 1,681 = 41 × 41 (red, near the bottom-right corner), is "
             "the formula's first failure.\nTry checking any cream cell: it has no divisor except 1 and itself.",
             fontsize=13, va="top")
    return _finish(fig, path)


def sacks(path, n=250_000):
    plt = _plt()
    fig = plt.figure(figsize=(12, 12.6), dpi=100)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.88])
    p = primes_between(0, n + 1)
    r = np.sqrt(p.astype(float))
    ax.scatter(r * np.cos(2 * np.pi * r), r * np.sin(2 * np.pi * r), s=1.6, c=INK, linewidths=0)
    R = math.sqrt(n)
    ax.plot([0, R], [0, 0], color=AQUA, lw=1.6, alpha=0.9)
    ax.text(R * 0.55, R * 0.03, "perfect squares 1, 4, 9, 16 … all sit on this line (no primes here)",
            color=AQUA, fontsize=11.5, ha="center")
    v = _euler(int(R) + 5)
    v = v[v <= n]
    ok = is_prime_array(v)
    rv = np.sqrt(v.astype(float))
    ax.scatter(rv[ok] * np.cos(2 * np.pi * rv[ok]), rv[ok] * np.sin(2 * np.pi * rv[ok]), s=14, c=BLUE,
               linewidths=0, label="n² + n + 41 gives a prime")
    ax.scatter(rv[~ok] * np.cos(2 * np.pi * rv[~ok]), rv[~ok] * np.sin(2 * np.pi * rv[~ok]), s=30, c=RED,
               marker="x", linewidths=1.2, label="n² + n + 41 gives a non-prime")
    ax.set_aspect("equal"); ax.axis("off")
    ax.legend(loc="lower left", markerscale=1.6, fontsize=12)
    fig.text(0.02, 0.975, "Sacks spiral: one full turn for every perfect square", fontsize=19, weight="bold", va="top")
    fig.text(0.02, 0.945, "Each number n sits √n away from the centre; the spiral turns once between "
             "1, 4, 9, 16 … so squares line up on the right.\nCream dots = the 22,044 primes below 250,000. "
             "The blue curve is Euler's formula: it sweeps through a dense lane of primes.",
             fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


def hexagon(path, n=40_000):
    plt = _plt()
    fig = plt.figure(figsize=(12, 12.6), dpi=100)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.86])
    p = primes_between(5, n + 1)
    x, y = hex_xy(p)
    for res, col, lab in ((1, BLUE, "prime that is 1 more than a multiple of 6 (7, 13, 19 …)"),
                          (5, ORANGE, "prime that is 1 less than a multiple of 6 (5, 11, 17 …)")):
        m = p % 6 == res
        ax.scatter(x[m], y[m], s=5, c=col, linewidths=0, label=lab)
    ax.set_aspect("equal"); ax.axis("off")
    ax.legend(loc="lower left", markerscale=3, fontsize=12)
    fig.text(0.02, 0.975, "Hexagonal spiral: the same counting idea on a honeycomb", fontsize=19,
             weight="bold", va="top")
    fig.text(0.02, 0.945, "Numbers wind outward in hexagonal rings. Every prime above 3 is one more or one less "
             "than a multiple of 6,\nso there are only two colours. The streaks run at new angles compared with "
             "the square spiral:\npart of any spiral's pattern comes from the grid, not the primes.",
             fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


# ---------------------------------------------------------------- polar
def _digit_scatter(ax, p, s):
    for d in (1, 3, 7, 9):
        m = p % 10 == d
        ax.scatter(p[m] * np.cos(p[m]), p[m] * np.sin(p[m]), s=s, c=DIGIT_COL[d], linewidths=0,
                   label=f"prime ending in {d}")


def polar_rays(path, R=200_000):
    plt = _plt()
    fig = plt.figure(figsize=(12, 12.8), dpi=100)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.85])
    p = primes_between(7, R + 1)
    _digit_scatter(ax, p, 2.2)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-R, R); ax.set_ylim(-R, R)
    ax.legend(loc="lower left", markerscale=4, fontsize=12, facecolor=BG, frameon=True, edgecolor=FAINT)
    fig.text(0.02, 0.975, "Primes as points (distance p, angle p): straight rays appear", fontsize=19,
             weight="bold", va="top")
    fig.text(0.02, 0.945, "Each prime p is placed p units from the centre, turned p radians (1 radian ≈ 57°). "
                          "710 radians is almost exactly 113 full turns,\nso numbers 710 apart land on nearly the "
                          "same ray. Each ray holds numbers with the same remainder after dividing by 710.\n"
                          "Colour = last digit. Each ray has one colour; the dark gaps are rays of even numbers "
                          "and multiples\nof 5 or 71, where no prime can live.",
             fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


def polar_spirals(path, R=6_000):
    plt = _plt()
    fig = plt.figure(figsize=(12, 12.8), dpi=100)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.85])
    p = primes_between(3, int(R * 1.45) + 1)
    for res, col, lab in ((1, BLUE, "prime = 4k + 1  (5, 13, 17, 29 …)"), (3, ORANGE, "prime = 4k + 3  (3, 7, 11, 19 …)")):
        m = p % 4 == res
        ax.scatter(p[m] * np.cos(p[m]), p[m] * np.sin(p[m]), s=9, c=col, linewidths=0, label=lab)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-R, R); ax.set_ylim(-R, R)
    ax.legend(loc="lower left", markerscale=1.8, fontsize=12, facecolor=BG, frameon=True, edgecolor=FAINT)
    fig.text(0.02, 0.975, "The same plot zoomed in: the rays become spiral arms", fontsize=19, weight="bold", va="top")
    fig.text(0.02, 0.945, "Up close, the trick is 44 radians ≈ 7 full turns, so numbers 44 apart sit side by side "
                          "and curl into 44 arms.\nPrimes avoid the arms of even numbers and multiples of 11, so only "
                          "20 arms carry primes. Colour = remainder after dividing by 4:\nblue and orange arms "
                          "alternate, and both kinds have about the same number of primes (Dirichlet's theorem).",
             fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


def polar_zoom_gif(path, size=480, frames=84, start=200, end=2_000_000, video=None):
    """Zoom from radius 30 to 2 million, coloured by last digit, with a caption
    that says which pattern is on screen."""
    p = primes_between(7, int(end * 1.45) + 1)
    x, y = p * np.cos(p.astype(float)), p * np.sin(p.astype(float))
    dig = p % 10
    stages = [(0, "Close in: primes curl along spiral arms"),
              (900, "44 spiral arms (44 radians ≈ 7 turns)"),
              (30_000, "710 straight rays (710 radians ≈ 113 turns)"),
              (900_000, "Far out: every ray keeps one last digit")]
    f_cap = _font(int(size * 0.034))
    f_small = _font(int(size * 0.027))
    out = []
    H = size + int(size * 0.17)
    for i in range(frames):
        t = i / (frames - 1)
        R = start * (end / start) ** (0.5 - 0.5 * math.cos(math.pi * t))
        k = int(np.searchsorted(p, R * 1.45))
        c = Canvas(size, size, theme="night")
        c.theme = dict(c.theme, bg=_hex(BG))
        c.set_view(0, 0, 2.05 * R)
        px_per = size * size / max(k, 1)
        rad = float(np.clip(0.45 * math.sqrt(px_per) / 4, 0.6, 2.4))
        for d in (1, 3, 7, 9):
            m = dig[:k] == d
            c.points(x[:k][m], y[:k][m], _hex(DIGIT_COL[d]), radius=rad, mode="splat" if k < 3e6 else "density")
        frame = Image.new("RGB", (size, H), _hex(BG))
        frame.paste(c.image(), (0, int(size * 0.17)))
        d_ = ImageDraw.Draw(frame)
        cap = [s for r0, s in stages if R >= r0][-1]
        d_.text((12, 8), cap, font=f_cap, fill=_hex(INK))
        d_.text((12, 12 + int(size * 0.045)), f"showing primes up to radius {int(R):,}", font=f_small, fill=_hex(MUTED))
        xx = 12
        yy = 16 + int(size * 0.09)
        for dgt in (1, 3, 7, 9):
            d_.ellipse((xx, yy + 3, xx + 12, yy + 15), fill=_hex(DIGIT_COL[dgt]))
            d_.text((xx + 18, yy), f"ends in {dgt}", font=f_small, fill=_hex(MUTED))
            xx += int(size * 0.24)
        out.append(frame)
    out = out + [out[-1]] * 12
    if video:
        from .export import save_video
        save_video(iter(out), video, fps=12, crf=30)
    return save_gif(out, path, fps=12)


# ---------------------------------------------------------------- counting
def counting_errors(path, N=10**7):
    plt = _plt()
    from mpmath import li, riemannr
    p = primes_between(0, N + 1)
    xs = np.unique(np.logspace(1, 7, 400).astype(int))
    pix = np.searchsorted(p, xs, side="right")
    e1 = xs / np.log(xs) - pix
    e2 = np.array([float(li(int(v))) - 1.0451637801174927 for v in xs]) - pix
    e3 = np.array([float(riemannr(int(v))) for v in xs]) - pix
    fig, ax = plt.subplots(figsize=(14, 7.6), dpi=100)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.11)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
    ax.axhspan(0, 1e5, color=BLUE, alpha=0.07)
    ax.axhspan(-1e5, 0, color=ORANGE, alpha=0.07)
    ax.text(12, 3e4, "ABOVE the line: the formula guesses TOO MANY primes", color=BLUE, fontsize=12)
    ax.text(8e6, -6e4, "BELOW the line: the formula guesses TOO FEW primes", color=ORANGE, fontsize=12, ha="right")
    ax.axhline(0, color=MUTED, lw=1)
    ax.plot(xs, e1, color=ORANGE, lw=2.2, label="x / ln x   (Gauss's first guess)")
    ax.plot(xs, e2, color=BLUE, lw=2.2, label="Li(x)   (Gauss's better guess)")
    ax.plot(xs, e3, color=AQUA, lw=2.2, label="R(x)   (Riemann's guess)")
    ax.set_ylim(-1e5, 1e5); ax.set_xlim(10, N)
    ax.set_xlabel("x: count the primes up to this number (log scale: each step is 10 times bigger)")
    ax.set_ylabel("guess minus true count")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), fontsize=12.5)
    _note(ax, "at 10 million: guesses 44,158 too few\n(true count 664,579)", (N, e1[-1]), (2.2e3, -1.5e4), color=ORANGE)
    _note(ax, "338 too many", (N, e2[-1]), (8e5, 3e3), color=BLUE)
    _note(ax, "88 off, and it keeps\nflipping sign", (N, e3[-1]), (1.2e4, 1.2e3), color=AQUA)
    fig.text(0.02, 0.97, "How many primes are there up to x? Three famous shortcut formulas, and how wrong they are",
             fontsize=17, weight="bold", va="top")
    fig.text(0.02, 0.915, "Counting primes one by one is slow, so mathematicians built formulas that estimate the count. "
             "The line at 0 means a perfect guess.", fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


def explicit_psi(path, zeros):
    plt = _plt()
    X = np.linspace(2, 60, 3000)
    p = primes_between(0, 61)
    pe = np.zeros_like(X)
    for q in p:
        pk = q
        while pk <= 60:
            pe += np.where(X >= pk, math.log(q), 0)
            pk *= q

    def approx(K):
        r = X - math.log(2 * math.pi) - 0.5 * np.log(1 - X ** -2.0)
        for g in zeros[:K]:
            rho = complex(0.5, g)
            r = r - 2 * np.real(np.exp(rho * np.log(X)) / rho)
        return r
    fig, ax = plt.subplots(figsize=(14, 7.6), dpi=100)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.82, bottom=0.11)
    ax.plot(X, pe, color=INK, lw=2.6, label="true staircase ψ(x): jumps at every prime (and prime power)")
    for K, col in ((3, ORANGE, ), (20, AQUA), (100, BLUE)):
        ax.plot(X, approx(K), color=col, lw=1.6, label=f"rebuilt from {K} zeta zeros (waves)")
    for q in p:
        ax.axvline(q, color=FAINT, lw=0.8, zorder=0)
    ax.set_xlabel("x   (thin vertical lines mark the primes 2, 3, 5, 7, 11 …)")
    ax.set_ylabel("ψ(x): add ln p for each prime power up to x")
    ax.legend(loc="upper left", fontsize=12)
    ax.set_xlim(2, 60)
    _note(ax, "with only 3 waves: a smooth wobble", (50, approx(3)[2500]), (40, 18), color=ORANGE)
    _note(ax, "with 100 waves: sharp steps,\nbut a small ripple stays at each jump", (31, approx(100)[1500]),
          (36, 12), color=BLUE)
    fig.text(0.02, 0.97, "Building the prime staircase out of waves (Riemann's explicit formula)", fontsize=17,
             weight="bold", va="top")
    fig.text(0.02, 0.915, "Riemann showed the primes can be rebuilt by adding waves, one wave per zero of the zeta "
             "function. More waves, sharper steps.", fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


def explicit_pi_gif(path, zeros, xmax=60, Ks=(0, 1, 2, 3, 5, 10, 20, 35, 50, 100, 200, 300)):
    plt = _plt()
    from .formulas.counting import explicit_pi, riemann_R
    xs = np.linspace(1.5, xmax, 900)
    pr = primes_between(0, xmax + 1)
    stair = np.searchsorted(pr, xs, side="right")
    frames = []
    for K in Ks:
        y = explicit_pi(xs, zeros[:K]) if K else np.array([riemann_R(v) for v in xs])
        fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=80)
        fig.subplots_adjust(left=0.07, right=0.97, top=0.8, bottom=0.12)
        ax.fill_between(xs, stair, y, color=RED, alpha=0.28, lw=0, label="error: gap between formula and truth")
        ax.step(xs, stair, where="post", color=INK, lw=2.4, label="true count of primes up to x")
        ax.plot(xs, y, color=BLUE, lw=2, label="Riemann's formula")
        ax.scatter(pr, np.zeros_like(pr) - 0.3, marker="|", s=120, color=AQUA, label="the primes")
        ax.set_xlim(1.5, xmax); ax.set_ylim(-1, stair[-1] + 2)
        ax.set_xlabel("x"); ax.set_ylabel("how many primes ≤ x")
        ax.legend(loc="upper left", fontsize=12)
        err = float(np.mean(np.abs(y - stair)))
        fig.text(0.02, 0.96, "Counting primes with waves", fontsize=18, weight="bold", va="top")
        fig.text(0.02, 0.9, (f"Now using {K} zeta zeros (each adds one wave)" if K else
                             "No waves yet: only the smooth average R(x)") + f"   ·   average error {err:.2f}",
                 fontsize=14, color=BLUE, va="top")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=fig.dpi)
        plt.close(fig)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
        frames += [im] * (4 if K < 300 else 12)
    return save_gif(frames, path, fps=3)


# ---------------------------------------------------------------- formulas, gaps
def euler_purity(path, K=3000):
    plt = _plt()
    from matplotlib.patches import Rectangle
    m = np.arange(K)
    v = _euler(K)
    ok = is_prime_array(v)
    cum = np.cumsum(ok) / np.arange(1, K + 1)
    first = int(np.argmax(~ok))
    fig = plt.figure(figsize=(14, 8.4), dpi=100)
    a = fig.add_axes([0.07, 0.62, 0.9, 0.17])
    b = fig.add_axes([0.07, 0.1, 0.9, 0.42])
    for i in range(100):
        a.add_patch(Rectangle((i, 0), 0.9, 1, color=BLUE if ok[i] else RED))
    a.set_xlim(0, 100); a.set_ylim(0, 1); a.set_yticks([])
    a.set_xlabel("n = 0 … 99: one bar per output of n² + n + 41 (blue = prime, red = not prime)", fontsize=12)
    for s in ("left",):
        a.spines[s].set_visible(False)
    a.annotate("n = 40: 1,681 = 41 × 41", xy=(40.45, 1), xytext=(44, 1.35), color=RED, fontsize=12,
               arrowprops=dict(arrowstyle="->", color=RED), annotation_clip=False)
    b.axvspan(0, first, color=AQUA, alpha=0.18)
    b.text(first + 25, 0.97, "← perfect zone: n = 0 … 39, every output prime", color=AQUA, fontsize=12, va="center")
    b.plot(m, cum, color=BLUE, lw=2.4, label="share of outputs so far that are prime")
    typ = np.minimum(1, 1 / np.log(v.astype(float)))
    b.plot(m, typ, color=MUTED, lw=1.6, ls="--", label="share for an ordinary number that size (1 / ln n)")
    b.fill_between(m, typ, cum, color=BLUE, alpha=0.1)
    b.text(1900, 0.33, "Euler's advantage:\nstill about 8 times\nbetter than chance", color=BLUE, fontsize=12)
    b.set_ylim(0, 1.05); b.set_xlim(0, K)
    b.set_xlabel("n (how many outputs we have tried)"); b.set_ylabel("share that are prime")
    b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v_, _: f"{v_:.0%}"))
    b.legend(loc="upper right", fontsize=12)
    _note(b, f"after 3,000 tries: {cum[-1]:.1%}", (K - 1, cum[-1]), (2200, 0.75), color=BLUE)
    fig.text(0.02, 0.97, "Euler's prime-making formula n² + n + 41: perfect for 40 steps, then it slips",
             fontsize=17, weight="bold", va="top")
    fig.text(0.02, 0.92, "No simple polynomial can give only primes. This one (Euler, 1772) is famous for how "
             "long it lasts before its first failure.", fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


def gaps(path, N=10**7):
    plt = _plt()
    p = primes_between(0, N + 1)
    g = np.diff(p)
    vals, cnt = np.unique(g, return_counts=True)
    fig, ax = plt.subplots(figsize=(14, 7.4), dpi=100)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.8, bottom=0.12)
    cmap = {0: BLUE, 2: ORANGE, 4: AQUA}
    for r, lab in ((0, "gap is a multiple of 6"), (2, "gap leaves remainder 2 after ÷ 6"),
                   (4, "gap leaves remainder 4 after ÷ 6")):
        m = (vals % 6 == r) & (vals % 2 == 0)
        ax.bar(vals[m], cnt[m], width=1.6, color=cmap[r], label=lab)
    ax.bar([1], [1], width=1.6, color=INK, label="gap of 1 (only 2 → 3)")
    ax.set_yscale("log"); ax.set_xlim(0, 120)
    ax.set_xlabel("gap: how far a prime is from the next prime")
    ax.set_ylabel("how often it happens (log scale)")
    ax.legend(loc="upper right", fontsize=12.5)
    c = dict(zip(vals.tolist(), cnt.tolist()))
    _note(ax, f"gap 6 is the most common\n({c[6]:,} times), more than\ngap 2 ({c[2]:,}) or 4 ({c[4]:,})",
          (6, c[6]), (16, c[6] * 1.2), color=BLUE)
    ax.text(60, 4e4, "Gaps keep growing, but rarely: the longest\ngap below 10 million is 154 (off the right edge).",
            color=MUTED, fontsize=12)
    fig.text(0.02, 0.97, "Gaps between neighbouring primes below 10 million", fontsize=17, weight="bold", va="top")
    fig.text(0.02, 0.915, "Every bar counts how many times two primes in a row are exactly that far apart. Gaps are even "
             "(after 2, every prime is odd),\nand the blue multiples of 6 stand taller than their neighbours.",
             fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


# ---------------------------------------------------------------- beyond
def goldbach(path, N=2_000_000):
    plt = _plt()
    from .experiments import goldbach_comet
    gb, d = goldbach_comet(N)
    ev, r = d["evens"], d["r"]
    sub = np.arange(0, ev.size, 7)  # step 14: coprime to 3 and 5, so every band is sampled
    e, rr = ev[sub], r[sub]
    fig, ax = plt.subplots(figsize=(14, 8.2), dpi=100)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.8, bottom=0.11)
    groups = ((~(e % 3 == 0) & ~(e % 5 == 0), INK, "not divisible by 3 or 5"),
              ((e % 5 == 0) & ~(e % 3 == 0), ORANGE, "divisible by 5 (not 3)"),
              ((e % 3 == 0) & ~(e % 5 == 0), BLUE, "divisible by 3 (not 5)"),
              ((e % 15 == 0), AQUA, "divisible by 15 (both 3 and 5)"))
    for m, col, lab in groups:
        ax.scatter(e[m], rr[m], s=0.9, color=col, alpha=0.7, linewidths=0, label=lab, rasterized=True)
    ax.set_xlabel("even number")
    ax.set_ylabel("number of ways to write it as prime + prime")
    ax.set_xlim(0, N); ax.set_ylim(0, rr.max() * 1.03)
    ax.legend(loc="upper left", markerscale=18, fontsize=12.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e6:g} million" if v else "0"))
    fig.text(0.02, 0.97, "Goldbach's comet: every even number is a sum of two primes (so far)", fontsize=17,
             weight="bold", va="top")
    fig.text(0.02, 0.915, "Example: 100 = 3 + 97 = 11 + 89 = 17 + 83 = 29 + 71 = 41 + 59 = 47 + 53, so 100 has 6 ways. "
             "Each dot is one even number and its count of ways.\nNo dot ever touches 0. Numbers divisible by 3 or 5 "
             "have extra ways, which splits the comet into coloured bands.", fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


def gaussian(path, R=40):
    plt = _plt()
    from .experiments import gaussian_primes
    g = gaussian_primes(R)
    a = np.arange(-R, R + 1)
    A, B = np.meshgrid(a, a)
    axis = (A == 0) | (B == 0)
    norm = A * A + B * B
    fig = plt.figure(figsize=(12, 13), dpi=100)
    ax = fig.add_axes([0.07, 0.05, 0.9, 0.8])
    for m, col, lab in ((g & axis, ORANGE, "ordinary primes 3, 7, 11, 19 … (they stay prime: on the axes)"),
                        (g & ~axis & (norm != 2), BLUE, "new primes a + bi, where a² + b² is a prime like 5, 13, 17 …"),
                        (g & (norm == 2), AQUA, "1 + i and its partners (a² + b² = 2)")):
        ax.scatter(A[m], B[m], s=22 if col != AQUA else 60, c=col, marker="s", linewidths=0, label=lab)
    ax.set_aspect("equal")
    ax.set_xlabel("a  (real part)"); ax.set_ylabel("b  (imaginary part)")
    ax.set_xlim(-R - 1, R + 1); ax.set_ylim(-R - 1, R + 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=12, ncol=1, markerscale=1.4)
    fig.subplots_adjust(bottom=0.15)
    ax.set_position([0.09, 0.16, 0.86, 0.7])
    box = dict(boxstyle="round,pad=0.3", fc=BG, ec=FAINT)
    _note(ax, "2 + i is prime: 2² + 1² = 5", (2, 1), (8, 17), color=BLUE, bbox=box)
    _note(ax, "5 is NOT prime here:\n5 = (2 + i)(2 − i)", (5, 0), (14, -12), color=INK, bbox=box)
    _note(ax, "3 stays prime", (3, 0), (-30, -12), color=ORANGE, bbox=box)
    fig.text(0.02, 0.975, "Gaussian primes: primes on a grid of 'complex' whole numbers a + bi", fontsize=17,
             weight="bold", va="top")
    fig.text(0.02, 0.945, "Allow numbers like 2 + i (where i × i = −1). Some ordinary primes split into smaller pieces, "
             "others stay prime.\nThe picture looks the same after a quarter turn or a flip, because "
             "multiplying by i\n(or swapping a and b) keeps a prime prime.", fontsize=12.5, color=MUTED, va="top")
    return _finish(fig, path)


def build(out, zeros_K=300, log=print):
    os.makedirs(out, exist_ok=True)
    from .formulas.counting import zeta_zeros
    jobs = [
        ("g01_ulam_how.jpg", ulam_how), ("g02_ulam_numbers.jpg", ulam_numbers), ("g03_sacks.jpg", sacks),
        ("g04_hexagon.jpg", hexagon), ("g05_polar_rays.jpg", polar_rays), ("g06_polar_spirals.jpg", polar_spirals),
        ("g08_counting.jpg", counting_errors),
        ("g11_euler_purity.jpg", euler_purity), ("g12_gaps.jpg", gaps), ("g13_goldbach.jpg", goldbach),
        ("g14_gaussian.jpg", gaussian),
    ]
    for name, fn in jobs:
        log(f"  {name}")
        fn(os.path.join(out, name))
    log("  g07_polar_zoom.gif + .mp4")
    polar_zoom_gif(os.path.join(out, "g07_polar_zoom.gif"), video=os.path.join(out, "g07_polar_zoom.mp4"))
    z = zeta_zeros(zeros_K)
    log("  g09_explicit_psi.jpg")
    explicit_psi(os.path.join(out, "g09_explicit_psi.jpg"), z)
    log("  g10_explicit_pi.gif")
    explicit_pi_gif(os.path.join(out, "g10_explicit_pi.gif"), z)
    return out
