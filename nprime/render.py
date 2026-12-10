"""Point clouds -> pixels.

Up to ~10^7 points the renderer splats each point; beyond that the same code
simply accumulates counts per pixel (a density image), so billions of primes
render in constant memory by streaming segments through ``accumulate``.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from PIL import Image

# One fixed visual grammar (proposal §Method): background, primes, and the
# three overlay states hit / miss / false positive.
THEMES = {
    "night": {"bg": (8, 10, 18), "prime": (235, 228, 210), "hit": (255, 196, 64),
              "miss": (70, 120, 200), "false": (240, 64, 64), "text": (255, 255, 255)},
    "paper": {"bg": (250, 249, 245), "prime": (20, 24, 34), "hit": (196, 120, 0),
              "miss": (60, 110, 190), "false": (210, 40, 40), "text": (0, 0, 0)},
    "aurora": {"bg": (4, 8, 16), "prime": (120, 255, 200), "hit": (255, 210, 90),
               "miss": (90, 140, 255), "false": (255, 80, 120), "text": (255, 255, 255)},
}


@njit(cache=True)
def accumulate(grid, x, y, x0, y0, scale, w=1.0):
    H, W = grid.shape
    for i in range(x.shape[0]):
        c = int((x[i] - x0) * scale)
        r = int((y0 - y[i]) * scale)
        if 0 <= r < H and 0 <= c < W:
            grid[r, c] += w


@njit(cache=True)
def splat(grid, x, y, x0, y0, scale, radius):
    H, W = grid.shape
    rr = radius * radius
    R = int(radius + 1)
    for i in range(x.shape[0]):
        cx = (x[i] - x0) * scale
        cy = (y0 - y[i]) * scale
        ci = int(cx)
        ri = int(cy)
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                r = ri + dr
                c = ci + dc
                if 0 <= r < H and 0 <= c < W:
                    d = (c + 0.5 - cx) ** 2 + (r + 0.5 - cy) ** 2
                    if d <= rr:
                        a = 1.0 - d / (rr + 1e-9) * 0.6
                        if a > grid[r, c]:
                            grid[r, c] = a


class Canvas:
    last = None
    """A fixed viewport [x0, x0+span] x [y0-span*H/W, y0] in layout units."""

    def __init__(self, width, height, cx=0.0, cy=0.0, span=None, theme="night"):
        self.W, self.H = int(width), int(height)
        self.theme = THEMES[theme] if isinstance(theme, str) else theme
        self.set_view(cx, cy, span or 1.0)
        self.layers = []  # (grid, color, mode)
        self.vec = []     # per layer: (px, py, color, radius or None) for SVG export
        Canvas.last = self

    def set_view(self, cx, cy, span):
        self.scale = self.W / span
        self.x0 = cx - span / 2
        self.y0 = cy + span * self.H / self.W / 2

    def fit(self, x, y, margin=0.03):
        span = max(np.ptp(x), np.ptp(y) * self.W / self.H) * (1 + 2 * margin) or 1.0
        self.set_view((x.max() + x.min()) / 2, (y.max() + y.min()) / 2, span)

    def points(self, x, y, color="prime", radius=None, mode="auto"):
        g = np.zeros((self.H, self.W), np.float32)
        n = x.shape[0]
        px_per_pt = self.W * self.H / max(n, 1)
        if mode == "auto":
            mode = "splat" if (radius or px_per_pt > 30) else "density"
        if mode == "splat":
            if radius is None:
                radius = float(np.clip(0.35 * np.sqrt(px_per_pt) / 3, 0.6, 6))
            splat(g, x.astype(np.float64), y.astype(np.float64), self.x0, self.y0, self.scale, radius)
        else:
            accumulate(g, x.astype(np.float64), y.astype(np.float64), self.x0, self.y0, self.scale, 1.0)
            if g.max() > 0:
                g = np.log1p(g) / np.log1p(np.percentile(g[g > 0], 99.5))
                g = np.clip(g, 0, 1) ** 0.8
        self.layers.append((g, color))
        px = (x.astype(np.float64) - self.x0) * self.scale
        py = (self.y0 - y.astype(np.float64)) * self.scale
        keep = (px >= 0) & (px < self.W) & (py >= 0) & (py < self.H)
        self.vec.append((px[keep], py[keep], color, radius if mode == "splat" else None, len(self.layers) - 1))
        return self

    def image(self) -> Image.Image:
        bg = np.array(self.theme["bg"], np.float32)
        out = np.broadcast_to(bg, (self.H, self.W, 3)).copy()
        for g, color in self.layers:
            col = np.array(self.theme[color] if isinstance(color, str) else color, np.float32)
            a = g[..., None]
            out = out * (1 - a) + col * a
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
