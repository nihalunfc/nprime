"""Collect the Erdős runs into docs/results/erdos.json and write the paper's numbers.tex."""
from __future__ import annotations

import json
import os
import shutil


def _fmt(n):
    return f"{n:,}".replace(",", "{,}")


def _sci(x):
    import math
    e = int(math.floor(math.log10(x)))
    m = x / 10 ** e
    ms = f"{m:.3f}".rstrip("0").rstrip(".")
    return f"{ms}\\times10^{{{e}}}" if ms != "1" else f"10^{{{e}}}"


def collect(grimm_lo, grimm_hi_jsonl, e458, woods_pairs, woods_triples_jsonl, blocks, figinfo):
    hi = [json.loads(l) for l in open(grimm_hi_jsonl)]
    hi.sort(key=lambda r: r["lo"])
    # contiguous coverage from 1e12
    end = hi[0]["lo"]
    used = []
    for r in hi:
        if r["lo"] != end:
            break
        used.append(r)
        end = r["hi"]
    G = dict(lo=used[0]["lo"], hi=end, chunks=len(used),
             runs=sum(r["runs"] for r in used), smooth=sum(r["smooth_members"] for r in used),
             matching=sum(r["runs_needing_matching"] for r in used),
             max_smooth=max(r["max_smooth_in_run"] for r in used),
             max_run=max(r["max_run"] for r in used), failures=sum(r["failures"] for r in used),
             seconds=sum(r["seconds"] for r in used))
    tri = [json.loads(l) for l in open(woods_triples_jsonl)] if os.path.exists(woods_triples_jsonl) else []
    tri.sort(key=lambda r: r["lo"])
    tend = 1
    for r in tri:
        if r["lo"] > tend + 1:
            break
        assert not r["hits"]
        tend = r["hi"]
    return dict(grimm_low=grimm_lo, grimm_high=G, grimm_high_chunks=used,
                lcm_gap=e458, woods_pairs=woods_pairs, woods_triples=dict(upto=tend, chunks=tri),
                lcm_blocks=blocks, figures=figinfo)


def numbers_tex(R, path):
    G = R["grimm_high"]
    wp = R["woods_pairs"]
    ks = [h for h in wp["hits"] if h != [75, 1215]]
    kmax = max(int(x + 2).bit_length() - 1 for x, _ in ks)
    lines = {
        "GrimmHi": _sci(G["hi"]),
        "GrimmHiShort": _sci(G["hi"]),
        "GrimmRunsHi": _fmt(G["runs"]),
        "GrimmSmoothHi": _fmt(G["smooth"]),
        "GrimmMatchHi": _fmt(G["matching"]),
        "GrimmMaxSmoothHi": str(G["max_smooth"]),
        "GrimmMaxRunHi": str(G["max_run"]),
        "XB": _sci(int(R["lcm_gap"]["XB"])),
        "GapsA": _fmt(R["lcm_gap"]["gapsA"]),
        "GapsB": _fmt(R["lcm_gap"]["gapsB"]),
        "WoodsPairsN": _sci(wp["hi"]),
        "WoodsPairsShort": _sci(wp["hi"]),
        "WoodsPairsKmax": str(kmax),
        "WoodsTripN": _sci(R["woods_triples"]["upto"]),
    }
    with open(path, "w") as f:
        for k, v in lines.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return lines
