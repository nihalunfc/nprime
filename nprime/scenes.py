"""Named scenes: ready-made visuals (stills and animations) built from the
core. Every scene is a function returning a PIL image, or a generator of
frames for animations, so the CLI and the Python API share them exactly.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .layouts import LAYOUTS, ulam_xy
from .render import Canvas, THEMES
from .sieve import primes_between, is_prime_array
from .formulas import generators as G
from .export import _font


def _label(img, text, theme="night", frac=0.022):
    if not text:
        return img
    d = ImageDraw.Draw(img)
    W, H = img.size
    f = _font(max(12, int(H * frac)))
    col = THEMES[theme]["text"]
    d.text((int(0.025 * W), int(0.025 * H)), text, font=f, fill=col + (200,) if len(col) == 3 else col)
    return img


def ulam(width=2048, height=2048, n=None, theme="night", cell=1, overlay=None, label=None):
    """Ulam spiral, one cell per integer. ``overlay`` = generator key
    (e.g. 'euler'): its outputs are drawn as hits (prime) / false positives
    (composite) over the primes."""
    cols, rows = width // cell, height // cell
    side = min(cols, rows) | 1
    N = n or side * side
    p = primes_between(0, N + 1)
    x, y = ulam_xy(p)
    c = Canvas(width, height, 0, 0, span=width / cell, theme=theme)
    # one integer per cell: centre on lattice
    c.x0 -= 0.5
    c.y0 += 0.5
    c.points(x, y, "prime", radius=max(0.55, 0.5 * cell))
    if overlay:
        v = G.GENERATORS[overlay].fn(int(math.isqrt(N)) * 2 + 10)
        v = v[(v > 0) & (v <= N)]
        ok = is_prime_array(v.astype(np.int64))
        for mask, col in ((ok, "hit"), (~ok, "false")):
            xs, ys = ulam_xy(v[mask].astype(np.int64))
            c.points(xs, ys, col, radius=max(1.4, 0.9 * cell))
    return _label(c.image(), label, theme)


def sacks(width=2048, height=2048, n=1_000_000, theme="night", label=None, overlay=None):
    p = primes_between(0, n + 1)
    x, y = LAYOUTS["sacks"](p)
    c = Canvas(width, height, theme=theme)
    R = math.sqrt(n)
    c.set_view(0, 0, 2.08 * R * width / height)
    c.points(x, y, "prime")
    if overlay:
        v = G.GENERATORS[overlay].fn(int(math.isqrt(n)) + 10)
        v = v[(v > 0) & (v <= n)]
        ok = is_prime_array(v.astype(np.int64))
        for mask, col in ((ok, "hit"), (~ok, "false")):
            xs, ys = LAYOUTS["sacks"](v[mask])
            c.points(xs, ys, col, radius=2.2)
    return _label(c.image(), label, theme)


def polar(width=2048, height=2048, n=20_000, theme="night", label=None, radius=None, integers=False):
    """(p, p radians). ``n`` is the radius of the view."""
    p = primes_between(0, int(n * 1.5) + 1)
    x, y = LAYOUTS["polar"](p)
    c = Canvas(width, height, theme=theme)
    c.set_view(0, 0, 2.05 * n * width / height)
    if integers:
        a = np.arange(1, int(n * 1.5))
        xi, yi = LAYOUTS["polar"](a)
        c.points(xi, yi, (60, 70, 95), radius=radius)
    c.points(x, y, "prime", radius=radius)
    return _label(c.image(), label, theme)


def polar_zoom(width=1280, height=1280, start=30, end=2_000_000, frames=240, theme="night"):
    """Zoom out on the polar plot: spirals -> 6 arms -> 44 arms -> 710 rays."""
    p = primes_between(0, int(end * 1.5) + 1)
    x, y = LAYOUTS["polar"](p)
    for i in range(frames):
        t = i / (frames - 1)
        R = start * (end / start) ** (0.5 - 0.5 * math.cos(math.pi * t))
        k = np.searchsorted(p, R * 1.5)
        c = Canvas(width, height, theme=theme)
        c.set_view(0, 0, 2.05 * R)
        px_per = width * height / max(k, 1)
        rad = float(np.clip(0.9 * math.sqrt(px_per) / 4, 0.6, 5))
        c.points(x[:k], y[:k], "prime", radius=rad, mode="splat" if k < 3e6 else "density")
        yield _label(c.image(), f"primes in polar coordinates (p, p)   r ≤ {int(R):,}", theme, 0.02)


def residue_wheel(width=2048, height=2048, n=100_000, m=10, theme="aurora", label=None):
    p = primes_between(0, n + 1)
    th = 2 * np.pi * (p % m) / m
    r = np.sqrt(p.astype(float))
    c = Canvas(width, height, theme=theme)
    c.set_view(0, 0, 2.1 * math.sqrt(n))
    c.points(r * np.cos(th), r * np.sin(th), "prime")
    return _label(c.image(), label or f"primes mod {m}: Dirichlet's theorem made visible", theme)


def density_strip(width=3840, height=2160, n=10**9, theme="night", label=None):
    """Prime density heat-map: each pixel is a block of consecutive integers,
    shaded by how many primes it holds relative to 1/ln n (so the decline in
    density is removed and only fluctuations remain)."""
    cells = width * height
    block = max(2, n // cells)
    counts = np.zeros(cells, np.float64)
    from .sieve import SEG
    step = 10**8
    lo = 0
    while lo < n:
        hi = min(lo + step, n)
        pr = primes_between(lo, hi)
        np.add.at(counts, np.minimum(pr // block, cells - 1), 1)
        lo = hi
    mids = (np.arange(cells) + 0.5) * block
    expect = block / np.log(np.maximum(mids, 3))
    z = (counts - expect) / np.sqrt(np.maximum(expect, 1e-9))
    img = np.clip(0.5 + z / 6, 0, 1).reshape(height, width)
    from matplotlib import colormaps
    rgb = (colormaps["magma"](img)[..., :3] * 255).astype(np.uint8)
    return _label(Image.fromarray(rgb), label, theme)


def explicit_formula_frames(width=1280, height=720, xmax=60, zeros=(0, 1, 2, 3, 5, 10, 20, 35, 50, 100, 200, 500, 1000), theme="paper"):
    """pi(x) rebuilt from zeta zeros, wave by wave (Riemann's explicit formula)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .formulas.counting import explicit_pi, zeta_zeros
    g = zeta_zeros(max(zeros))
    xs = np.linspace(1.5, xmax, 1400)
    pr = primes_between(0, xmax + 1)
    stair = np.searchsorted(pr, xs, side="right")
    for K in zeros:
        y = explicit_pi(xs, g[:K]) if K else np.array([float(sum(m / n for m, n in [])) for _ in xs])
        if K == 0:
            from .formulas.counting import riemann_R
            y = np.array([riemann_R(v) for v in xs])
        fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
        ax = fig.add_axes([0.07, 0.1, 0.9, 0.8])
        ax.step(xs, stair, where="post", color="#222", lw=1.6, label="π(x), exact")
        ax.plot(xs, y, color="#c47800", lw=1.4, label=f"explicit formula, {K} zero pairs" if K else "R(x), no zeros")
        ax.set_xlim(1.5, xmax)
        ax.set_ylim(-0.5, stair[-1] + 2)
        ax.set_xlabel("x")
        ax.legend(loc="upper left", frameon=False)
        ax.set_title("π(x) rebuilt from the zeros of ζ(s)", loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        yield img


def hexagonal(width=2048, height=2048, n=None, theme="night", label=None):
    """Primes on a hexagonal spiral (triangular lattice): which patterns depend on the grid."""
    n = n or int(width * height / 9)
    p = primes_between(0, n + 1)
    x, y = LAYOUTS["hex"](p)
    c = Canvas(width, height, theme=theme)
    R = math.sqrt(n / 2.6)
    c.set_view(0, 0, 2.0 * R * width / height)
    c.points(x, y, "prime")
    return _label(c.image(), label, theme)


SCENES = {"hex": hexagonal, "ulam": ulam, "sacks": sacks, "polar": polar, "wheel": residue_wheel,
          "density": density_strip}
ANIMATIONS = {"polar-zoom": polar_zoom, "explicit": explicit_formula_frames}
