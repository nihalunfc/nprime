"""Light-theme, unwatermarked figures for the Collatz paper (docs/paper/collatz/figs)."""
from __future__ import annotations

import json
import os


def build(raw, out):
    from . import explained as EX
    from . import collatz_figs as CF
    light = dict(BG="#ffffff", INK="#1a1a1a", MUTED="#555555", FAINT="#cccccc")
    for k, v in light.items():
        setattr(EX, k, v)
        if hasattr(CF, k):
            setattr(CF, k, v)
    EX.watermark = lambda img: img
    with open(raw) as f:
        R = json.load(f)
    os.makedirs(out, exist_ok=True)
    paths = []
    for fn, name in ((CF.k03_family, "family"), (CF.k04_fall, "fall"), (CF.k05_cycles, "cycles"),
                     (CF.k09_resonance, "resonance"), (CF.k06_information, "information"), (CF.k07_tree, "tree"), (CF.k10_resonances, "resonances21")):
        paths.append(fn(R, os.path.join(out, name + ".jpg")))
    return paths
