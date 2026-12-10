"""Exporters (PNG, SVG, GIF, MP4/WebM, wallpapers) and the light watermark.

Watermark policy (proposal §Watermark):
* a small "N Prime · nihalsulaiman.com" mark, ~1.5% of image height, ~18%
  opacity, in whichever corner is emptiest (lowest local detail), so it never
  covers the structure;
* the same credit is always written into file metadata (PNG tEXt chunks,
  MP4/WebM tags), so attribution survives cropping;
* ``academic=True`` drops the visible mark and keeps metadata only.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from . import __version__

MARK = "N Prime · nihalsulaiman.com"
CREDIT = {
    "Title": "N Prime: A Visual Atlas of the Primes",
    "Author": "Nihal Sulaiman",
    "Source": "https://nihalsulaiman.com",
    "Copyright": "CC BY 4.0, Nihal Sulaiman",
    "Software": f"nprime {__version__}",
}

WALLPAPERS = {
    "4k": (3840, 2160), "1440p": (2560, 1440), "1080p": (1920, 1080),
    "ultrawide": (3440, 1440), "macbook": (2880, 1800), "8k": (7680, 4320),
    "iphone": (1179, 2556), "android": (1080, 2400), "ipad": (2048, 2732),
    "square": (2048, 2048), "instagram": (1080, 1350),
}

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


def _font(px):
    for f in _FONT_CANDIDATES:
        if os.path.exists(f):
            return ImageFont.truetype(f, px)
    try:
        import matplotlib
        return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf"), px)
    except Exception:
        return ImageFont.load_default()


def emptiest_corner(img: Image.Image, box_w: int, box_h: int) -> str:
    a = np.asarray(img.convert("L"), np.float32)
    H, W = a.shape
    pad = int(0.02 * min(H, W))
    regions = {
        "br": a[H - box_h - pad:H - pad, W - box_w - pad:W - pad],
        "bl": a[H - box_h - pad:H - pad, pad:pad + box_w],
        "tr": a[pad:pad + box_h, W - box_w - pad:W - pad],
        "tl": a[pad:pad + box_h, pad:pad + box_w],
    }
    # detail = std + distance of mean from overall background median
    bgv = np.median(a)
    score = {k: float(r.std() + abs(r.mean() - bgv)) for k, r in regions.items() if r.size}
    order = ["br", "bl", "tr", "tl"]  # tie-break preference
    return min(order, key=lambda k: (round(score.get(k, 1e9), 1), order.index(k)))


def watermark(img: Image.Image, opacity: float = 0.18, height_frac: float = 0.015,
              corner: str = "auto", academic: bool = False, text: str = MARK) -> Image.Image:
    if academic:
        return img
    img = img.convert("RGB")
    W, H = img.size
    px = max(10, int(round(H * height_frac)))
    font = _font(px)
    l, t, r, b = font.getbbox(text)
    tw, th = r - l, b - t
    if corner == "auto":
        corner = emptiest_corner(img, tw, th)
    pad = int(0.02 * min(W, H))
    x = W - tw - pad if corner[1] == "r" else pad
    y = H - th - pad if corner[0] == "b" else pad
    # text colour: contrast with local background
    region = np.asarray(img.crop((x, y, x + tw, y + th)).convert("L"))
    col = (255, 255, 255) if region.mean() < 128 else (0, 0, 0)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((x - l, y - t), text, font=font, fill=col + (int(255 * opacity),))
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def save_png(img: Image.Image, path: str, meta: dict | None = None, **wm):
    img = watermark(img, **wm)
    info = PngImagePlugin.PngInfo()
    for k, v in {**CREDIT, **(meta or {})}.items():
        info.add_text(k, str(v))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img.save(path, pnginfo=info, optimize=True)
    return path


def save_gif(frames: Iterable[Image.Image], path: str, fps: int = 12, **wm):
    fr = [watermark(f, **wm).convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=int(1000 / fps), loop=0,
               optimize=True, comment=f"{CREDIT['Title']} | {CREDIT['Author']} | {CREDIT['Copyright']}".encode())
    return path


def save_video(frames: Iterable[Image.Image], path: str, fps: int = 30, crf: int = 20, **wm):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found: install it to export MP4/WebM (GIF and PNG still work)")
    frames = iter(frames)
    first = watermark(next(frames), **wm)
    W, H = first.size
    W -= W % 2
    H -= H % 2
    codec = ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(crf + 12)] if path.endswith(".webm") \
        else ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium",
              "-movflags", "+faststart"]
    meta = []
    for k, v in (("title", CREDIT["Title"]), ("artist", CREDIT["Author"]),
                 ("copyright", CREDIT["Copyright"]), ("comment", CREDIT["Source"])):
        meta += ["-metadata", f"{k}={v}"]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", *codec, *meta, path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.stdin.write(np.asarray(first.convert("RGB"))[:H, :W].tobytes())
    for f in frames:
        p.stdin.write(np.asarray(watermark(f, **wm).convert("RGB"))[:H, :W].tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")
    return path


def save_svg(canvas, path: str, label: str | None = None, academic: bool = False, corner: str = "auto",
             max_points: int = 250_000, meta: dict | None = None):
    """Vector export of a rendered Canvas.

    Point layers become one <circle> per point (exact positions, so the file scales without loss).
    A layer with more than ``max_points`` points, or one drawn as a density map, is embedded as a
    PNG image inside the SVG instead, because a browser cannot draw millions of circles. The credit
    goes into <metadata> and, unless ``academic``, a light text mark in the emptiest corner."""
    import base64, io, html
    W, H = canvas.W, canvas.H
    th = canvas.theme
    rgb = lambda c: "#%02x%02x%02x" % tuple(int(v) for v in (th[c] if isinstance(c, str) else c)[:3])
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             "<metadata>" + html.escape("; ".join(f"{k}: {v}" for k, v in {**CREDIT, **(meta or {})}.items())) + "</metadata>",
             f'<rect width="{W}" height="{H}" fill="{rgb("bg")}"/>']
    raster_layers = 0
    for px, py, color, radius, li in canvas.vec:
        if radius is None or px.size > max_points:
            g = canvas.layers[li][0]
            col = np.array(th[color] if isinstance(color, str) else color, np.float32)[:3]
            rgba = np.zeros((H, W, 4), np.uint8)
            rgba[..., :3] = col.astype(np.uint8)
            rgba[..., 3] = np.clip(g * 255, 0, 255).astype(np.uint8)
            buf = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
            parts.append(f'<image width="{W}" height="{H}" href="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>')
            raster_layers += 1
            continue
        r = max(0.3, float(radius) * 0.85)
        parts.append(f'<g fill="{rgb(color)}">')
        parts.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="{r:.2f}"/>' for a, b in zip(px.tolist(), py.tolist()))
        parts.append("</g>")
    fs = max(10, int(round(H * 0.015)))
    if label:
        parts.append(f'<text x="{0.025 * W:.0f}" y="{0.025 * H + fs * 1.5:.0f}" font-family="DejaVu Sans, Arial, sans-serif" '
                     f'font-size="{int(H * 0.022)}" fill="{rgb("text") if "text" in th else "#ccc"}" fill-opacity="0.8">{html.escape(label)}</text>')
    if not academic:
        img = canvas.image()
        tw = int(0.55 * fs * len(MARK))
        c = emptiest_corner(img, tw, fs) if corner == "auto" else corner
        pad = int(0.02 * min(W, H))
        x = W - pad if c[1] == "r" else pad
        y = H - pad if c[0] == "b" else pad + fs
        bgl = np.mean(th["bg"][:3])
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{"end" if c[1] == "r" else "start"}" font-family="DejaVu Sans, Arial, sans-serif" '
                     f'font-size="{fs}" fill="{"#fff" if bgl < 128 else "#000"}" fill-opacity="0.18">{html.escape(MARK)}</text>')
    parts.append("</svg>")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return dict(path=path, raster_layers=raster_layers, vector_points=int(sum(v[0].size for v in canvas.vec if v[3] is not None and v[0].size <= max_points)))
