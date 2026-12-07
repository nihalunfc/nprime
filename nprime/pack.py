"""``nprime pack``: one command that renders a ready-made set of stills,
wallpapers, GIFs and videos, each with the light watermark and the credit
in its metadata. The GitHub release attaches this pack."""
from __future__ import annotations

import os
import shutil
import time

from .export import WALLPAPERS, save_png, save_gif, save_video
from .scenes import SCENES, ANIMATIONS
from . import __version__

# (file, kind, scene, size, kwargs)
FULL = [
    ("ulam-euler-4096.png", "still", "ulam", (4096, 4096), {"overlay": "euler"}),
    ("twin-primes-ulam-4096.png", "still", "twins", (4096, 4096), {}),
    ("sacks-4096.png", "still", "sacks", (4096, 4096), {"n": 2_000_000}),
    ("polar-4096.png", "still", "polar", (4096, 4096), {"n": 60_000}),
    ("hex-spiral-4096.png", "still", "hex", (4096, 4096), {}),
    ("last-digit-wheel-4096.png", "still", "wheel", (4096, 4096), {"n": 400_000}),
    ("gaussian-primes-4096.png", "still", "gaussian", (4096, 4096), {"n": 400}),
    ("wallpaper-4k-sacks.png", "still", "sacks", "4k", {"n": 800_000}),
    ("wallpaper-4k-polar.png", "still", "polar", "4k", {"n": 40_000}),
    ("wallpaper-4k-ulam-euler.png", "still", "ulam", "4k", {"overlay": "euler", "cell": 3}),
    ("wallpaper-iphone-sacks.png", "still", "sacks", "iphone", {"n": 300_000}),
    ("wallpaper-android-polar.png", "still", "polar", "android", {"n": 15_000}),
    ("wallpaper-ultrawide-gaussian.png", "still", "gaussian", "ultrawide", {"n": 280}),
    ("polar-zoom.mp4", "movie", "polar-zoom", (1080, 1080), {"frames": 300}),
    ("sacks-grow.mp4", "movie", "sacks-grow", (1080, 1080), {"frames": 240, "n": 2_000_000}),
    ("ulam-grow.mp4", "movie", "ulam-grow", (1080, 1080), {"frames": 240}),
    ("explicit-formula.mp4", "movie", "explicit", (1280, 720), {"hold": 30}),
    ("polar-zoom.gif", "gif", "polar-zoom", (480, 480), {"frames": 120}),
    ("ulam-grow.gif", "gif", "ulam-grow", (400, 400), {"frames": 60}),
]

QUICK = [
    ("ulam-euler.png", "still", "ulam", (256, 256), {"overlay": "euler"}),
    ("twins.png", "still", "twins", (256, 256), {}),
    ("gaussian.png", "still", "gaussian", (256, 256), {}),
    ("wallpaper-sacks.png", "still", "sacks", (320, 180), {"n": 50_000}),
    ("polar-zoom.gif", "gif", "polar-zoom", (160, 160), {"frames": 8, "end": 20_000}),
    ("sacks-grow.mp4", "movie", "sacks-grow", (160, 160), {"frames": 8, "n": 20_000}),
]


def build_pack(out: str, quick: bool = False, theme: str = "night") -> list[str]:
    os.makedirs(out, exist_ok=True)
    made, lines = [], []
    for name, kind, scene, size, kw in (QUICK if quick else FULL):
        if kind == "movie" and not shutil.which("ffmpeg"):
            print(f"skip {name}: ffmpeg not installed")
            continue
        W, H = WALLPAPERS[size] if isinstance(size, str) else size
        path = os.path.join(out, name)
        t = time.time()
        if kind == "still":
            img = SCENES[scene](width=W, height=H, theme=theme, **kw)
            save_png(img, path, meta={"Description": f"nprime pack: {scene} {W}x{H}"})
        else:
            frames = ANIMATIONS[scene](width=W, height=H, theme="paper" if scene == "explicit" else theme, **kw)
            (save_gif if kind == "gif" else save_video)(frames if kind == "movie" else list(frames), path,
                                                         fps=12 if kind == "gif" else 30)
        mb = os.path.getsize(path) / 1e6
        print(f"{name:34} {W}x{H}  {mb:6.1f} MB  {time.time() - t:5.1f} s")
        lines.append(f"{name:34} {scene:11} {W}x{H}")
        made.append(path)
    with open(os.path.join(out, "README.txt"), "w") as f:
        f.write(f"N Prime: A Visual Atlas of the Primes. Render pack, nprime {__version__}.\n"
                "By Nihal Sulaiman, https://nihalsulaiman.com/n-prime/\n"
                "Licence: CC BY 4.0. Free to use, share and adapt with credit:\n"
                "  \"N Prime by Nihal Sulaiman, nihalsulaiman.com\"\n"
                "Every file carries a small, light 'N Prime · nihalsulaiman.com' mark in its emptiest corner.\n"
                "Make your own at any size: pip install git+https://github.com/nihalunfc/nprime, then `nprime list`.\n\n"
                + "\n".join(lines) + "\n")
    return made
