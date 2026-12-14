"""Study TT, test TT9: tree rings as natural records (the linear records law).

Data: ring-width sites bundled with the R package dplR (Bunn 2008; CRAN mirror github.com/cran/dplR,
data/*.rda): ca533 (bristlecone pine), co021, gp.rwl, me044, wa082, anos1, zof.rwl.

Readout A (stamped records): a w-ring segment of one core is dated against the master chronology
built from the other trees of the site (cores of the same tree, same name minus its last character,
are left out). Indices: log ring width minus its 31-year running mean. Dating = position of maximum
Pearson correlation among all positions where the master covers the segment. Accuracy a over every
segment start; count lower bound (Fano) ln N_T >= ln N - h(a) - (1 - a) ln(N - 1), N = positions.
Readout B (counter): ring count alone, a ring missed or doubled with probability eps/2 each per year.

Run: python -m nprime.tt9_treerings --out DIR --data DIR_WITH_RDA
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import warnings

import numpy as np
from scipy.stats import binom


SITES = ["ca533", "co021", "gp.rwl", "me044", "wa082", "anos1", "zof.rwl"]
RAW = "https://raw.githubusercontent.com/cran/dplR/master/data/{}.rda"


def load_site(data, name):
    import rdata
    import urllib.request
    p = os.path.join(data, f"{name}.rda")
    if not os.path.exists(p):
        os.makedirs(data, exist_ok=True)
        urllib.request.urlretrieve(RAW.format(name), p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = list(rdata.read_rda(p).values())[0]
    years = np.array([int(y) for y in df.index])
    order = np.argsort(years)
    return years[order], {c: df[c].to_numpy(float)[order] for c in df.columns}


def indices(x, win=31):
    v = np.full_like(x, np.nan)
    ok = np.isfinite(x)
    lx = np.log(x[ok] + 0.01)
    k = np.ones(win) / win
    pad = np.pad(lx, win // 2, mode="reflect")
    run = np.convolve(pad, k, mode="valid")
    v[ok] = lx - run
    return v


def fano_lnNT(a, N):
    if N <= 1:
        return 0.0
    h = 0.0 if a in (0.0, 1.0) else -(a * math.log(a) + (1 - a) * math.log(1 - a))
    return max(0.0, math.log(N) - h - (1 - a) * math.log(N - 1))


def date_site(years, series, w, min_trees=3):
    ids = {c: c[:-1] for c in series}
    idx = {c: indices(v) for c, v in series.items()}
    accs, Ns = [], []
    for c, v in idx.items():
        others = [o for o in idx if ids[o] != ids[c]]
        M = np.array([idx[o] for o in others])
        cnt = np.isfinite(M).sum(0)
        master = np.where(cnt >= min_trees, np.nanmean(np.where(np.isfinite(M), M, np.nan), axis=0), np.nan)
        ok = np.where(np.isfinite(v))[0]
        if len(ok) < w + 10:
            continue
        # candidate positions: master fully covered
        cov = np.isfinite(master)
        good = np.convolve(cov.astype(int), np.ones(w, int), mode="valid") == w
        pos = np.where(good)[0]
        if len(pos) < 2:
            continue
        # sliding windows of the master (z-scored)
        from numpy.lib.stride_tricks import sliding_window_view
        MW = sliding_window_view(np.nan_to_num(master), w)[pos]
        MW = (MW - MW.mean(1, keepdims=True)) / (MW.std(1, keepdims=True) + 1e-12)
        hit = tot = 0
        for s in range(ok[0], ok[-1] - w + 2):
            seg = v[s:s + w]
            if not np.isfinite(seg).all() or s not in set(pos):
                continue
            z = (seg - seg.mean()) / (seg.std() + 1e-12)
            r = MW @ z / w
            hit += int(pos[np.argmax(r)] == s); tot += 1
        if tot >= 10:
            accs.append(hit / tot); Ns.append(len(pos))
    return accs, Ns


def counter_NT(N, eps=0.01):
    """exp I(t; K_t), t uniform on 1..N, K_t = t - missed + doubled, each Binomial(t, eps/2)."""
    from .tt_common import mi_rows
    off = 60
    P = np.zeros((N, N + 2 * off))
    for i, t in enumerate(range(1, N + 1)):
        m = np.arange(0, min(t, off - 1) + 1)
        pm = binom.pmf(m, t, eps / 2)
        diff = np.convolve(pm, pm[::-1])  # pmf of doubled - missed, support -mmax .. mmax
        mmax = len(m) - 1
        P[i, t - mmax + off: t + mmax + off + 1] += diff
    return math.exp(mi_rows(P))


def run(out, data, log=print):
    R = {"test": "TT9 tree rings", "sites": {}}
    ws = list(range(10, 101, 10))
    for s in SITES:
        years, series = load_site(data, s)
        rows = []
        for w in ws:
            accs, Ns = date_site(years, series, w)
            if not accs:
                continue
            a = float(np.median(accs)); N = int(np.median(Ns))
            rows.append(dict(w=w, n_cores=len(accs), median_acc=a, N=N,
                             NT_over_N=math.exp(fano_lnNT(a, N)) / N))
        R["sites"][s] = dict(n_series=len(series), span=[int(years[0]), int(years[-1])], by_w=rows)
        log(s, [(r["w"], round(r["median_acc"], 3), round(r["NT_over_N"], 3)) for r in rows])
    w50 = [next(r for r in v["by_w"] if r["w"] == 50) for v in R["sites"].values() if any(r["w"] == 50 for r in v["by_w"])]
    R["H9a"] = dict(median_acc_w50=float(np.median([r["median_acc"] for r in w50])),
                    median_NT_over_N_w50=float(np.median([r["NT_over_N"] for r in w50])))
    R["H9a_pass"] = R["H9a"]["median_acc_w50"] >= 0.8 and R["H9a"]["median_NT_over_N_w50"] >= 0.5
    wstar = {}
    for s, v in R["sites"].items():
        c = [r["w"] for r in v["by_w"] if r["NT_over_N"] >= 0.5]
        wstar[s] = min(c) if c else None
    R["H9c"] = wstar
    R["H9c_pass"] = all(x is not None and 20 <= x <= 80 for x in wstar.values())
    cn = {N: counter_NT(N) for N in (100, 200, 400, 1000)}
    ratio = {N: v / math.sqrt(N) for N, v in cn.items()}
    R["H9b"] = dict(NT=cn, NT_over_sqrtN=ratio)
    R["H9b_pass"] = max(ratio.values()) / min(ratio.values()) <= 1.2
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "TT9_treerings.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    log(json.dumps({k: R[k] for k in R if k.startswith("H9")}, default=float))
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_out")
    ap.add_argument("--data", default="tt_data")
    a = ap.parse_args()
    run(a.out, a.data)
