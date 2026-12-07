import os

import numpy as np
from PIL import Image

from nprime import scenes as S
from nprime.export import watermark, save_png
from nprime.pack import build_pack


def test_every_still_renders():
    for k, fn in S.SCENES.items():
        if k == "density":
            continue
        img = fn(width=200, height=120)
        assert img.size == (200, 120)
        assert np.asarray(img.convert("L")).std() > 1, k


def test_animations_yield_frames():
    fr = list(S.ulam_grow(96, 96, frames=3))
    assert len(fr) == 3 and fr[-1].size == (96, 96)
    fr = list(S.sacks_grow(96, 96, n=5000, frames=3))
    assert len(fr) == 3


def test_twins_marks_only_twin_primes():
    from nprime.layouts import ulam_xy
    # 41 x 41 integers, 5 px per cell; 23 is prime but not a twin, 29 and 5 are twins
    img = np.asarray(S.twins(width=205, height=205, n=41 * 41, theme="paper")).astype(int)
    x, y = ulam_xy(np.array([23, 29, 5]))
    px = [img[int((21 - y[i]) * 5), int((x[i] + 21) * 5)] for i in range(3)]
    gold, ink = np.array([196, 120, 0]), np.array([20, 24, 34])
    assert np.abs(px[0] - ink).sum() < 60
    assert np.abs(px[1] - gold).sum() < 60 and np.abs(px[2] - gold).sum() < 60


def test_watermark_is_light_and_academic_removes_it():
    base = Image.new("RGB", (800, 600), (8, 10, 18))
    wm = np.asarray(watermark(base)).astype(int)
    diff = np.abs(wm - np.asarray(base).astype(int)).sum(axis=2)
    changed = diff > 0
    assert 0 < changed.mean() < 0.01            # a tiny area
    assert diff.max() < 0.25 * 255 * 3           # light (18% opacity)
    assert (np.asarray(watermark(base, academic=True)) == np.asarray(base)).all()


def test_png_carries_credit(tmp_path):
    p = save_png(Image.new("RGB", (64, 64)), str(tmp_path / "a.png"))
    assert Image.open(p).text["Author"] == "Nihal Sulaiman"


def test_quick_pack(tmp_path):
    made = build_pack(str(tmp_path / "pack"), quick=True)
    assert len(made) >= 5
    assert os.path.exists(tmp_path / "pack" / "README.txt")
