"""Study LC1: the quantity of time held by living clocks.

The flagship paper "How much time is there?" defines the quantity of time of a clock as
N_T = exp I(t; X_t), t uniform over a history of length T: the number of instants its reading tells
apart. Its companion note (prediction P3) says that a circadian clock read from its phase alone
forgets days, while the same clock with a cycle counter keeps gaining instants. This module tests
that, and three related claims (coupling, tissue vs cell, entrained vs free-running), on public
recordings of living clocks, following the pre-registration docs/research/LIVING_CLOCKS_PREREG.md.

Data (fetched from raw.githubusercontent.com at pinned commits into a cache, never committed):

* SCN neurons: per2py demo slice (J. H. Abel et al., github.com/johnabel/per2py, GPL-3.0),
  single-cell Per2iLuc bioluminescence, two colours, segments Pre / TTX / Wash.
* Fruit flies: VANESSA-DAM example data (A. Ghosh et al., github.com/orijitghosh/VANESSA-DAM,
  MIT), Trikinetics DAM counts, 3 x 32 flies 8 days in darkness + 32 flies 29.5 days in
  shortening photoperiods then 5.5 days of darkness.
* People: pyActigraphy test recordings (G. Hammad et al., github.com/ghammad/pyActigraphy,
  GPL-3.0), five wrist actigraphy records of 12.8-21.7 days.
* Kinesin-1 (comparison only): docs/results/Q1_real_clocks.json (Wolff et al., Science 2023).

Pipeline per individual: detrend (moving average one period wide), Lomb-Scargle rhythmicity
(false-alarm p < 0.01), Butterworth band-pass + Hilbert phase (cycles), straight-line calibration,
structure function S(tau) of the time error, S = s0 + 2 D tau, coherence time t_c = 1/(4 pi^2 D)
cycles. Model time counts: counter reading X ~ N(tau, V(tau)) and phase-only reading
X ~ wrapped N(tau mod 1, V(tau)), V = s0 + 2 D tau, tau uniform on [0, T]; N_T = exp I computed on
a grid. Model-free population counts: plug-in mutual information between instant (0.25 cycle)
and binned phase across individuals, minus a permutation baseline.

Reproduce with `nprime living-clocks --out DIR` (about 3 min; downloads ~70 MB on first use).
"""
from __future__ import annotations

import io
import json
import math
import os
import time
import urllib.parse
import urllib.request

import numpy as np

SOURCES = dict(
    per2py=dict(repo="johnabel/per2py", commit="bd51d6cc6928ef9ce068ed9c77d8c92dc17e5e60",
                licence="GPL-3.0", ref="Abel et al., per2py; Shan et al., Neuron 107, 2020"),
    vanessa=dict(repo="orijitghosh/VANESSA-DAM", commit="7a1fcf94ce06a6714ba32c6aacb13d44f80222b1",
                 licence="MIT", ref="Ghosh et al., J. Biol. Rhythms 2022 (VANESSA-DAM)"),
    pyactigraphy=dict(repo="ghammad/pyActigraphy", commit="c32eb0878857d09806469627a9429059e9b4b13f",
                      licence="GPL-3.0", ref="Hammad et al., PLoS Comput. Biol. 2021 (pyActigraphy)"),
)
SCN_DIR = "Demo/Cellular/scn15_NMSWT_012218/"
SCN_SEGMENTS = ("Pre", "TTX", "Wash")
SCN_COLOURS = ("Green", "Red")
SCN_NOMINAL = 190.0            # frames per cycle (D1 of the pre-registration: unit-free analysis)
FLY_DD = ("Control_1_DD", "Long_1_DD", "Long_2_DD")
FLY_SP = "SP1minCtM027"
PEOPLE = tuple(f"example_0{i}" for i in range(1, 6))
BIN_MIN = 30                   # minutes per bin for flies and people
NOMINAL_H = 24.0


# ----------------------------------------------------------------------------- data
def cache_dir(cache=None):
    d = cache or os.environ.get("NPRIME_CACHE", os.path.expanduser("~/.cache/nprime/living-clocks"))
    os.makedirs(d, exist_ok=True)
    return d


def fetch(source, path, cache=None):
    s = SOURCES[source]
    local = os.path.join(cache_dir(cache), source, path.replace("/", "__"))
    if not os.path.exists(local):
        os.makedirs(os.path.dirname(local), exist_ok=True)
        url = f"https://raw.githubusercontent.com/{s['repo']}/{s['commit']}/{urllib.parse.quote(path)}"
        req = urllib.request.Request(url, headers={"User-Agent": "nprime-living-clocks"})
        with urllib.request.urlopen(req, timeout=300) as r, open(local + ".part", "wb") as f:
            f.write(r.read())
        os.replace(local + ".part", local)
    return local


def load_scn(cache=None, min_cover=0.9):
    """{segment: {colour: array (cells, frames)}} of track intensities, gaps interpolated."""
    import pandas as pd
    out = {}
    for seg in SCN_SEGMENTS:
        out[seg] = {}
        for col in SCN_COLOURS:
            p = fetch("per2py", f"{SCN_DIR}012218NMS_{col}_{seg}_Spots in tracks statistics.csv", cache)
            d = pd.read_csv(p, usecols=["TRACK_ID", "FRAME", "MEAN_INTENSITY"])
            f0, f1 = int(d.FRAME.min()), int(d.FRAME.max())
            n = f1 - f0 + 1
            rows = []
            for _, g in d.groupby("TRACK_ID"):
                g = g.groupby("FRAME").MEAN_INTENSITY.mean()
                if len(g) < min_cover * n:
                    continue
                fr = g.index.values - f0
                y = np.interp(np.arange(n), fr, g.values)
                rows.append(y)
            out[seg][col] = np.array(rows)
    return out


def read_dam(path):
    """DAM monitor file -> (minutes since start, light, counts (minutes, 32)); status-1 rows only."""
    from datetime import datetime
    ts, light, counts = [], [], []
    with open(path) as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 42 or c[3].strip() != "1":
                continue
            ts.append(datetime.strptime(c[1] + " " + c[2], "%d %b %y %H:%M:%S"))
            light.append(int(c[9]))
            counts.append([float(v) for v in c[10:42]])
    t0 = ts[0]
    mins = np.array([(t - t0).total_seconds() / 60 for t in ts])
    return mins, np.array(light), np.array(counts), t0


def bin_minutes(mins, values, width=BIN_MIN):
    """Sum 1-minute values into bins of `width` minutes on a regular grid (missing minutes = 0)."""
    idx = (mins // width).astype(int)
    nb = idx.max() + 1
    v = np.atleast_2d(values.T).T if values.ndim == 1 else values
    out = np.zeros((nb,) + v.shape[1:])
    np.add.at(out, idx, v)
    return out


def load_flies(cache=None):
    """Free-running files (8 d DD) and the photoperiod file split into LD 8:16 and DD blocks."""
    res = {}
    for name in FLY_DD:
        mins, light, cnt, t0 = read_dam(fetch("vanessa", f"VANESSA-DAM-CRA/{name}.txt", cache))
        res[name] = dict(bins=bin_minutes(mins, cnt).T, light_on=int(light.sum()), start=str(t0))
    mins, light, cnt, t0 = read_dam(fetch("vanessa", f"VANESSA-DAM-CRA/{FLY_SP}.txt", cache))
    day = (mins // 1440).astype(int)
    on = np.bincount(day, weights=light)
    regime = np.where(on > 600, "LD12:12", np.where(on > 400, "LD8:16", np.where(on > 200, "LD4:20", "DD")))
    for reg in ("LD8:16", "DD"):
        days = np.where(regime == reg)[0]
        days = days[(days >= days[0]) & (np.diff(np.r_[days[0] - 1, days]) == 1).cumprod().astype(bool)]
        m = np.isin(day, days)
        mm = mins[m] - days[0] * 1440
        b = bin_minutes(mm, cnt[m]).T
        res[f"SP_{reg}"] = dict(bins=b, days=[int(days[0]), int(days[-1])], start=str(t0))
    res["SP_regimes"] = [str(r) for r in regime]
    return res


def load_people(cache=None):
    res = {}
    for name in PEOPLE:
        with open(fetch("pyactigraphy", f"pyActigraphy/tests/data/{name}.AWD", cache)) as f:
            lines = [ln.strip() for ln in f]
        hhmm = lines[2]
        start_min = int(hhmm[:2]) * 60 + int(hhmm[3:5])
        vals = np.array([float(v.replace(",", " ").split()[0]) for v in lines[7:] if v.strip()])
        mins = np.arange(len(vals)) + start_min           # minutes since the first midnight
        b = bin_minutes(mins, vals).ravel()
        b = b[start_min // BIN_MIN:]                        # first bin is partial: start at the record
        res[name] = dict(bins=b[None, :], offset_bins=start_min // BIN_MIN, epochs=len(vals))
    return res


# ----------------------------------------------------------------------------- phase pipeline
def moving_detrend(y, width):
    from scipy.ndimage import uniform_filter1d
    w = max(3, int(round(width)))
    return y - uniform_filter1d(y, w, mode="nearest")


def lomb(y, lo, hi, n=400):
    """Peak period (samples) and Scargle false-alarm probability of the detrended signal."""
    from scipy.signal import lombscargle
    t = np.arange(len(y), dtype=float)
    yy = y - y.mean()
    var = yy.var()
    if var <= 0:
        return float("nan"), 1.0
    P = np.linspace(lo, hi, n)
    pw = lombscargle(t, yy, 2 * np.pi / P) / var
    k = int(np.argmax(pw))
    M = len(y) / 2
    fap = 1 - (1 - math.exp(-pw[k])) ** M if pw[k] < 700 else 0.0
    return float(P[k]), float(min(1.0, max(0.0, fap)))


def phase_of(y, P0):
    """Unwrapped Hilbert phase in cycles of the band-passed signal; edges of 0.5 P0 removed."""
    from scipy.signal import butter, hilbert, sosfiltfilt
    lo, hi = 1 / (1.6 * P0), 1 / (0.6 * P0)
    sos = butter(4, [lo / 0.5, min(hi / 0.5, 0.99)], btype="band", output="sos")
    z = sosfiltfilt(sos, y)
    ph = np.unwrap(np.angle(hilbert(z))) / (2 * np.pi)
    e = int(round(0.5 * P0))
    return ph[e:len(ph) - e], e


def structure(x, max_lag):
    lags = np.arange(1, max_lag + 1)
    return lags, np.array([np.mean((x[k:] - x[:-k]) ** 2) for k in lags])


_G_CACHE: dict = {}


def calibrated_brownian_S(n, max_lag):
    """Exact E[S(k)] of a unit phase diffusion (variance 1 per sample) after the straight-line
    calibration x = phase - (a + b t) is removed (amendment A1: the calibration lowers S at lags
    comparable to the record, by up to a factor ~6 at T/2)."""
    key = (n, max_lag)
    if key not in _G_CACHE:
        i = np.arange(1, n + 1, dtype=float)
        C = np.minimum.outer(i, i)
        A = np.vstack([np.ones(n), i]).T
        Hm = A @ np.linalg.solve(A.T @ A, A.T)
        P = np.eye(n) - Hm
        M = P @ C @ P
        d = np.diag(M)
        _G_CACHE[key] = np.array([np.mean(d[k:] + d[:-k] - 2 * np.diagonal(M, k)) for k in range(1, max_lag + 1)])
    return _G_CACHE[key]


def analyse_individual(y, nominal, detrend=True):
    """Everything the hypotheses need for one clock record (samples on a regular grid)."""
    yd = moving_detrend(y, nominal) if detrend else y - y.mean()
    sd = yd.std()
    yd = yd / sd if sd > 0 else yd
    P0, fap = lomb(yd, 0.6 * nominal, 1.6 * nominal)
    r = dict(P0=P0, fap=fap, rhythmic=bool(fap < 0.01), n=len(y))
    if not r["rhythmic"]:
        return r
    ph, edge = phase_of(yd, P0)
    t = np.arange(len(ph), dtype=float)
    b, a = np.polyfit(t, ph, 1)
    if b <= 0:
        r["rhythmic"] = False
        r["reason"] = "phase runs backwards"
        return r
    x = ph - (a + b * t)                      # time error, cycles
    T = len(ph) * b                           # record length, cycles
    lags, S = structure(x, max(2, int(len(ph) / 2)))
    tau = lags * b
    m = (tau >= 0.25) & (tau <= T / 2)
    if m.sum() < 3:
        m = tau <= T / 2
    D_naive = float(np.polyfit(tau[m], S[m], 1)[0] / 2)
    g = calibrated_brownian_S(len(ph), len(lags)) * 2 * b      # E[S] per unit D (cycles^2 / cycle)
    A = np.vstack([np.ones(m.sum()), g[m]]).T
    s0, D = np.linalg.lstsq(A, S[m], rcond=None)[0]
    S025 = float(np.interp(0.25, tau, S))
    s0f = max(s0, 0.5 * S025, 1e-5)
    ma = (tau >= 1) & (tau <= T / 2)
    alpha = float(np.polyfit(np.log(tau[ma]), np.log(S[ma]), 1)[0]) if (T >= 3 and ma.sum() >= 3) else None
    r.update(n_phase=int(len(ph)), period=float(1 / b), T_cycles=float(T), D=float(D), D_naive=D_naive, s0=float(s0), s0_used=float(s0f),
             tc=float(1 / (4 * math.pi ** 2 * D)) if D > 0 else float("inf"), alpha=alpha,
             phase=ph, edge=edge, rate=float(b), offset=float(a), S_tau=tau.tolist()[:: max(1, len(tau) // 60)],
             S=S.tolist()[:: max(1, len(tau) // 60)])
    return r


# ----------------------------------------------------------------------------- time counts
def nt_model(T, s0, D, wrapped, G=2000, dx=0.002):
    """N_T = exp I(tau; X), tau uniform on [0, T]; X ~ N(tau, V) (counter) or its wrap mod 1."""
    tau = (np.arange(G) + 0.5) / G * T
    V = s0 + 2 * max(D, 0.0) * tau
    sig = np.sqrt(V)
    if not wrapped:
        x = np.arange(-6 * sig.max(), T + 6 * sig.max(), dx)
        px = np.zeros_like(x)
        for i in range(0, G, 200):          # mixture density in blocks to bound memory
            d = (x[None, :] - tau[i:i + 200, None]) / sig[i:i + 200, None]
            px += (np.exp(-0.5 * d * d) / (sig[i:i + 200, None] * math.sqrt(2 * math.pi))).sum(0)
        px /= G
        Hx = -np.sum(px[px > 0] * np.log(px[px > 0])) * dx
        Hxt = np.mean(0.5 * np.log(2 * math.pi * math.e * V))
        return float(math.exp(max(Hx - Hxt, 0.0)))
    B = int(round(1 / dx))
    x = (np.arange(B) + 0.5) / B
    px = np.zeros(B)
    Hxt = 0.0
    for i in range(0, G, 200):
        mu = (tau[i:i + 200] % 1.0)[:, None]
        s = sig[i:i + 200, None]
        K = int(math.ceil(6 * float(s.max()))) + 1
        p = np.zeros((len(mu), B))
        for k in range(-K, K + 1):
            d = (x[None, :] - mu + k) / s
            p += np.exp(-0.5 * d * d)
        p /= p.sum(1, keepdims=True) * dx
        with np.errstate(divide="ignore", invalid="ignore"):
            Hxt += float(-np.nansum(np.where(p > 0, p * np.log(p), 0.0)) * dx)
        px += p.sum(0)
    px /= G
    Hxt /= G
    Hx = -np.sum(px[px > 0] * np.log(px[px > 0])) * dx
    return float(math.exp(max(Hx - Hxt, 0.0)))


def model_counts(r, Tmax=None):
    Tend = int(math.floor(r["T_cycles"])) if Tmax is None else int(Tmax)
    rows = []
    for T in range(1, max(1, Tend) + 1):
        rows.append(dict(T=T, counter=nt_model(T, r["s0_used"], r["D"], False),
                         phase=nt_model(T, r["s0_used"], r["D"], True)))
    return rows


def mi_corrected(lab, val, nperm=50, rng=None):
    """Plug-in I(label; value bin) minus the mean over label permutations (nats)."""
    rng = rng or np.random.default_rng(0)
    lab = np.asarray(lab)
    val = np.asarray(val)

    def mi(a, b):
        _, ia = np.unique(a, return_inverse=True)
        _, ib = np.unique(b, return_inverse=True)
        J = np.zeros((ia.max() + 1, ib.max() + 1))
        np.add.at(J, (ia, ib), 1)
        J /= J.sum()
        pa = J.sum(1, keepdims=True)
        pb = J.sum(0, keepdims=True)
        nz = J > 0
        return float(np.sum(J[nz] * np.log(J[nz] / (pa @ pb)[nz])))

    raw = mi(lab, val)
    base = np.mean([mi(rng.permutation(lab), val) for _ in range(nperm)])
    return raw - base, raw


def population_counts(phases, starts, nominal, T_list, per_cycle=4, bins=8, seed=0):
    """Model-free counts across individuals sharing one clock.

    phases: list of unwrapped phase arrays (cycles); starts: index (in the common sample grid) of
    each array's first sample. Instants are 1/per_cycle of the nominal period."""
    rng = np.random.default_rng(seed)
    step = nominal / per_cycle
    t0 = max(starts)
    t1 = min(s + len(p) for s, p in zip(starts, phases))
    centres = np.arange(t0 + step / 2, t1, step)
    vals = np.array([[p[int(c) - s] for c in centres] for p, s in zip(phases, starts)])
    ref = np.median(vals[:, 0] % 1.0)
    vals = vals - np.round(vals[:, :1] - ref)       # count cycles from the population's first instant
    out = []
    for T in T_list:
        k = int(T * per_cycle)
        if k > vals.shape[1]:
            break
        lab = np.repeat(np.arange(k)[None, :], vals.shape[0], 0).ravel()
        v = vals[:, :k].ravel()
        Iph, Iph_raw = mi_corrected(lab, np.floor((v % 1.0) * bins), rng=rng)
        Ict, Ict_raw = mi_corrected(lab, np.floor((v - ref) * bins), rng=rng)
        out.append(dict(T=T, phase=math.exp(max(Iph, 0)), counter=math.exp(max(Ict, 0)),
                        I_phase=Iph, I_counter=Ict, I_phase_raw=Iph_raw, I_counter_raw=Ict_raw,
                        ceiling=k, n=vals.shape[0]))
    return out


def order_parameter(phases, starts):
    t0 = max(starts)
    t1 = min(s + len(p) for s, p in zip(starts, phases))
    Z = np.array([np.exp(2j * np.pi * p[t0 - s:t1 - s]) for p, s in zip(phases, starts)])
    return np.abs(Z.mean(0))


def validate(Ds=(0.0005, 0.002, 0.005, 0.02), cycles=(3, 8, 20), per_cycle=48, reps=40, noise=0.5, seed=1):
    """Recovery of D (and so t_c) on synthetic phase-diffusing oscillators with white reporter noise
    and a slow trend, analysed by exactly the pipeline used on the data. Returns median and IQR of
    D_est / D_true."""
    rng = np.random.default_rng(seed)
    rows = []
    for nc in cycles:
        for D in Ds:
            e = []
            n = per_cycle * (nc + 1)
            b = 1 / per_cycle
            for _ in range(reps):
                phi = np.cumsum(b + math.sqrt(2 * D * b) * rng.standard_normal(n))
                y = np.cos(2 * np.pi * phi) + noise * rng.standard_normal(n) + np.linspace(0, 1, n)
                r = analyse_individual(y, per_cycle)
                if r.get("rhythmic"):
                    e.append(r["D"] / D)
            rows.append(dict(cycles=nc, D=D, tc=1 / (4 * math.pi ** 2 * D), n_ok=len(e),
                             ratio_median=float(np.median(e)) if e else None,
                             ratio_iqr=[float(np.percentile(e, 25)), float(np.percentile(e, 75))] if e else None))
    return rows


# ----------------------------------------------------------------------------- groups
def strip(r):
    return {k: v for k, v in r.items() if k not in ("phase",)}


def analyse_group(signals, nominal, label, with_model=True, Tmax=None):
    inds = []
    for i, y in enumerate(signals):
        if np.all(y == 0) or y.std() == 0:
            inds.append(dict(index=i, rhythmic=False, reason="flat"))
            continue
        r = analyse_individual(np.asarray(y, float), nominal)
        r["index"] = i
        if r["rhythmic"] and with_model:
            r["counts"] = model_counts(r, Tmax)
        inds.append(r)
    return dict(label=label, individuals=inds, n=len(inds), n_rhythmic=sum(1 for r in inds if r["rhythmic"]))


def h1_individual(group, Tend):
    """Tend = number: that many cycles (individuals with shorter records are skipped);
    Tend = None: each individual's own whole cycles (the pre-registration's definition)."""
    ok, n, skipped = 0, 0, 0
    for r in group["individuals"]:
        if not r.get("rhythmic") or "counts" not in r:
            continue
        Te = len(r["counts"]) if Tend is None else Tend
        if len(r["counts"]) < Te or Te < 2:
            skipped += 1
            continue
        c = {row["T"]: row for row in r["counts"]}
        n += 1
        if c[Te]["phase"] <= 1.3 * c[1]["phase"] and c[Te]["counter"] / c[Te]["phase"] >= 0.5 * Te:
            ok += 1
    return dict(n=n, ok=ok, skipped=skipped, frac=ok / n if n else None, passed=bool(n and ok / n >= 0.8),
                T_end=Tend if Tend is not None else "own record")


def alpha_expected(r):
    """Growth exponent the pipeline would report for a pure phase diffusion plus white phase noise
    with this individual's fitted s0, D and record length (exploratory check of H4's design)."""
    n, b = r["n_phase"], r["rate"]
    g = calibrated_brownian_S(n, max(2, n // 2)) * 2 * b
    tau = np.arange(1, len(g) + 1) * b
    S = max(r["s0"], 1e-6) * (1 - 1 / n) * 2 + max(r["D"], 0) * g   # white noise: S = 2 s_white
    m = (tau >= 1) & (tau <= r["T_cycles"] / 2)
    if m.sum() < 3:
        return None
    return float(np.polyfit(np.log(tau[m]), np.log(S[m]), 1)[0])


def scn_quality(scn):
    """How much of each segment's detrended signal is shared by all cells (common mode) and the
    largest frame-to-frame jump of the slice mean, in units of its own SD."""
    out = {}
    for seg in SCN_SEGMENTS:
        Z = []
        raw = np.vstack([scn[seg][c] for c in SCN_COLOURS])
        for y in raw:
            z = moving_detrend(y, SCN_NOMINAL)
            Z.append(z / z.std() if z.std() > 0 else z)
        Z = np.array(Z)
        m = Z.mean(0)
        shared = float(np.mean([np.corrcoef(z, m)[0, 1] ** 2 for z in Z]))
        mr = raw.mean(0)
        jumps = np.abs(np.diff(mr))
        out[seg] = dict(cells=int(len(Z)), common_mode_R2=shared,
                        max_jump_sd=float(jumps.max() / np.std(np.diff(mr))),
                        slice_mean_raw=mr[::2].tolist(), detrended_mean=m[::2].tolist(),
                        relative_amplitude=float(np.median([np.std(moving_detrend(y, SCN_NOMINAL)) / y.mean() for y in raw])))
    return out


def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def summary(group):
    rr = [r for r in group["individuals"] if r.get("rhythmic")]
    return dict(n=group["n"], n_rhythmic=len(rr), period=med([r["period"] for r in rr]),
                tc=med([r["tc"] for r in rr]), tc_iqr=[float(np.percentile([min(r["tc"], 1e6) for r in rr], q)) for q in (25, 75)] if rr else None,
                D=med([r["D"] for r in rr]), alpha=med([r["alpha"] for r in rr]),
                sigma_cycle_floor=med([1 / r["D"] if r["D"] > 0 else None for r in rr]),
                T_cycles=med([r["T_cycles"] for r in rr]))


def run(out="living-clocks", cache=None, log=print, quick=False):
    from scipy.stats import mannwhitneyu
    t_start = time.time()
    os.makedirs(out, exist_ok=True)
    res = dict(study="LC1 living clocks", prereg="docs/research/LIVING_CLOCKS_PREREG.md", sources=SOURCES,
               bin_minutes=BIN_MIN, scn_nominal_frames=SCN_NOMINAL)
    # --- SCN
    log("SCN slice ...")
    scn = load_scn(cache)
    res["scn"] = {}
    slice_phases = {}
    for seg in SCN_SEGMENTS:
        res["scn"][seg] = {}
        allz = []
        for col in SCN_COLOURS:
            X = scn[seg][col]
            g = analyse_group(X, SCN_NOMINAL, f"SCN {seg} {col}", Tmax=3)
            res["scn"][seg][col] = g
            for y in X:
                yd = moving_detrend(y, SCN_NOMINAL)
                allz.append(yd / yd.std() if yd.std() > 0 else yd)
        cells = [r for col in SCN_COLOURS for r in res["scn"][seg][col]["individuals"] if r.get("rhythmic")]
        res["scn"][seg]["summary"] = summary(dict(n=sum(res["scn"][seg][c]["n"] for c in SCN_COLOURS),
                                                  individuals=cells))
        res["scn"][seg]["summary_by_colour"] = {c: summary(res["scn"][seg][c]) for c in SCN_COLOURS}
        tissue = analyse_individual(np.mean(allz, 0), SCN_NOMINAL, detrend=False)
        if tissue.get("rhythmic"):
            tissue["counts"] = model_counts(tissue, 3)
        res["scn"][seg]["tissue"] = strip(tissue)
        ph = [r["phase"] for r in cells]
        st = [r["edge"] for r in cells]
        if len(ph) >= 3:
            R = order_parameter(ph, st)
            res["scn"][seg]["R_median"] = float(np.median(R))
            res["scn"][seg]["R_series"] = R[:: 4].tolist()
            res["scn"][seg]["population"] = population_counts(ph, st, SCN_NOMINAL, [1, 2, 3])
        slice_phases[seg] = (ph, st)
        log(f"  {seg}: {len(cells)} rhythmic cells, tc median {res['scn'][seg]['summary']['tc']}")
    # --- flies
    log("flies ...")
    flies = load_flies(cache)
    res["flies"] = dict(SP_regimes=flies["SP_regimes"])
    nominal = NOMINAL_H * 60 / BIN_MIN
    fly_pop = {}
    for name in list(FLY_DD) + ["SP_LD8:16", "SP_DD"]:
        B = flies[name]["bins"]
        alive = [i for i in range(B.shape[0]) if B[i, -int(nominal):].sum() > 0]
        g = analyse_group(B[alive], nominal, f"flies {name}")
        for r, i in zip(g["individuals"], alive):
            r["fly"] = int(i)
        g["n_dead"] = int(B.shape[0] - len(alive))
        g["summary"] = summary(g)
        rr = [r for r in g["individuals"] if r.get("rhythmic")]
        if len(rr) >= 3:
            g["population"] = population_counts([r["phase"] for r in rr], [r["edge"] for r in rr], nominal,
                                                list(range(1, 31)))
        res["flies"][name] = g
        fly_pop[name] = rr
        log(f"  {name}: {g['n_rhythmic']}/{g['n']} rhythmic (dead {g['n_dead']}), tc {g['summary']['tc']}, alpha {g['summary']['alpha']}")
    # --- people
    log("people ...")
    ppl = load_people(cache)
    inds = []
    for name in PEOPLE:
        r = analyse_individual(ppl[name]["bins"][0], nominal)
        r["name"] = name
        r["offset_bins"] = ppl[name]["offset_bins"]
        if r.get("rhythmic"):
            r["counts"] = model_counts(r)
        inds.append(r)
    gp = dict(label="people", individuals=inds, n=len(inds), n_rhythmic=sum(1 for r in inds if r.get("rhythmic")))
    gp["summary"] = summary(gp)
    rr = [r for r in inds if r.get("rhythmic")]
    if len(rr) >= 3:   # common clock = local time of day: align on each record's first midnight
        starts = [r["edge"] + r["offset_bins"] for r in rr]
        gp["population"] = population_counts([r["phase"] for r in rr], starts, nominal, list(range(1, 31)))
    res["people"] = gp
    log(f"  people: {gp['n_rhythmic']}/5 rhythmic, tc {gp['summary']['tc']}, alpha {gp['summary']['alpha']}")
    # --- kinesin (comparison from Q1)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    kp = os.path.join(here, "docs", "results", "Q1_real_clocks.json")
    if os.path.exists(kp):
        k = json.load(open(kp))["kinesin"]
        res["kinesin"] = dict(n_conditions=len(k["conditions"]), r_range=k["r_range"], eta_max=k["eta_max"],
                              rows=[dict(condition=c["condition"], r=c["r"], NT_mean_run=c["NT_mean_run"],
                                         ATP_mean_run=c["ATP_mean_run"], eta=c["eta"],
                                         ceiling_20kT=math.sqrt(c["ATP_mean_run"] * 20 / (4 * math.pi)))
                                    for c in k["conditions"]])
    # --- hypotheses
    H = {}
    scn_pre = dict(individuals=[r for c in SCN_COLOURS for r in res["scn"]["Pre"][c]["individuals"]])
    scn_wash = dict(individuals=[r for c in SCN_COLOURS for r in res["scn"]["Wash"][c]["individuals"]])
    fl_dd = dict(individuals=[r for n in FLY_DD for r in res["flies"][n]["individuals"]])
    H["H1"] = dict(SCN_Pre=h1_individual(scn_pre, None), SCN_Wash=h1_individual(scn_wash, None),
                   flies_DD=h1_individual(fl_dd, None), people=h1_individual(gp, None),
                   as_numbered=dict(SCN_Pre=h1_individual(scn_pre, 3), SCN_Wash=h1_individual(scn_wash, 3),
                                    flies_DD=h1_individual(fl_dd, 7), people=h1_individual(gp, 12)))
    popchk = {}
    for name in list(FLY_DD) + ["people"]:
        pop = res["flies"][name].get("population") if name != "people" else gp.get("population")
        if not pop:
            popchk[name] = dict(passed=False, reason="fewer than 3 rhythmic")
            continue
        Tend = 7 if name != "people" else 12
        c = {row["T"]: row for row in pop}
        Te = min(Tend, max(c))
        popchk[name] = dict(T_end=Te, phase_1=c[1]["phase"], phase_end=c[Te]["phase"], counter_end=c[Te]["counter"],
                            passed=bool(c[Te]["phase"] <= 1.3 * c[1]["phase"] and c[Te]["counter"] >= 2 * c[Te]["phase"]))
    H["H1"]["population"] = popchk
    groups_ok = [H["H1"][k]["passed"] for k in ("SCN_Pre", "SCN_Wash", "flies_DD", "people")] + [v["passed"] for v in popchk.values()]
    H["H1"]["verdict"] = "supported" if all(groups_ok) else ("partly" if any(groups_ok) else "not supported")

    def tcs(seg):
        return [min(r["tc"], 1e6) for c in SCN_COLOURS for r in res["scn"][seg][c]["individuals"] if r.get("rhythmic")]
    h2 = {}
    for a in ("Pre", "Wash"):
        x, y = tcs(a), tcs("TTX")
        if len(x) >= 3 and len(y) >= 3:
            p = float(mannwhitneyu(x, y, alternative="greater").pvalue)
            ratio = float(np.median(x) / np.median(y))
            h2[f"{a}_vs_TTX"] = dict(ratio=ratio, p=p, n=[len(x), len(y)], passed=bool(ratio >= 1.5 and p < 0.01))
        else:
            h2[f"{a}_vs_TTX"] = dict(passed=False, reason="too few rhythmic cells", n=[len(x), len(y)])
    h2["passed"] = all(v["passed"] for v in h2.values())
    H["H2"] = h2
    h3 = {}
    for seg in ("Pre", "Wash"):
        tis = res["scn"][seg]["tissue"]
        cell = res["scn"][seg]["summary"]["tc"]
        h3[seg] = dict(tissue_tc=tis.get("tc"), cell_tc=cell,
                       passed=bool(tis.get("rhythmic") and cell and tis["tc"] >= 2 * cell))
    Rm = {s: res["scn"][s].get("R_median") for s in SCN_SEGMENTS}
    h3["R_median"] = Rm
    h3["R_passed"] = bool(all(v is not None for v in Rm.values()) and Rm["Pre"] > Rm["TTX"] and Rm["Wash"] > Rm["TTX"])
    h3["passed"] = bool(h3["Pre"]["passed"] and h3["Wash"]["passed"] and h3["R_passed"])
    H["H3"] = h3
    a_ppl = gp["summary"]["alpha"]
    a_ld = res["flies"]["SP_LD8:16"]["summary"]["alpha"]
    a_dd = med([r["alpha"] for n in FLY_DD for r in res["flies"][n]["individuals"] if r.get("rhythmic")])
    pair = []
    ld = {r["fly"]: r for r in res["flies"]["SP_LD8:16"]["individuals"] if r.get("rhythmic") and r.get("alpha") is not None}
    for r in res["flies"]["SP_DD"]["individuals"]:
        if r.get("rhythmic") and r.get("alpha") is not None and r["fly"] in ld:
            pair.append(r["alpha"] > ld[r["fly"]]["alpha"])
    H["H4"] = dict(alpha_people=a_ppl, alpha_SP_LD=a_ld, alpha_flies_DD=a_dd, SP_pairs=len(pair),
                   SP_DD_gt_LD=float(np.mean(pair)) if pair else None,
                   passed=bool(a_ppl is not None and a_ld is not None and a_dd is not None and a_ppl < 0.5
                               and a_ld < 0.5 and a_dd >= 0.7 and pair and np.mean(pair) >= 0.7))
    res["hypotheses"] = H
    # --- exploratory checks (not pre-registered; labelled as such in the write-up)
    ex = {}
    ex["scn_quality"] = scn_quality(scn)
    ae = {}
    for name, grp in [("flies_DD", fl_dd), ("SP_LD8:16", res["flies"]["SP_LD8:16"]), ("SP_DD", res["flies"]["SP_DD"]),
                      ("people", gp)]:
        pairs = [(r["alpha"], alpha_expected(r)) for r in grp["individuals"]
                 if r.get("rhythmic") and r.get("alpha") is not None]
        pairs = [(a, e) for a, e in pairs if e is not None]
        ae[name] = dict(n=len(pairs), alpha_data=med([a for a, _ in pairs]), alpha_expected=med([e for _, e in pairs]))
    ex["alpha_expected"] = ae
    ex["tc_by_group"] = {k: res["flies"][k]["summary"]["tc"] for k in list(FLY_DD) + ["SP_LD8:16", "SP_DD"]}
    ex["tc_by_group"]["people"] = gp["summary"]["tc"]
    res["exploratory"] = ex
    log("validation on synthetic clocks ...")
    res["validation"] = validate(reps=10 if quick else 40)
    res["runtime_s"] = time.time() - t_start
    # drop raw phases before saving
    for seg in SCN_SEGMENTS:
        for col in SCN_COLOURS:
            res["scn"][seg][col]["individuals"] = [strip(r) for r in res["scn"][seg][col]["individuals"]]
    for k, v in res["flies"].items():
        if isinstance(v, dict) and "individuals" in v:
            v["individuals"] = [strip(r) for r in v["individuals"]]
    gp["individuals"] = [strip(r) for r in gp["individuals"]]
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    log(f"done in {res['runtime_s']:.0f} s; H1 {H['H1']['verdict']}, H2 {h2['passed']}, H3 {h3['passed']}, H4 {H['H4']['passed']}")
    return res


# ----------------------------------------------------------------------------- figures
BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a"


def figures(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(out, exist_ok=True)
    files = []
    # Fig 1: phase-only reading forgets days (model-free fly populations + per-individual model)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for name, mk in zip(FLY_DD, ("o", "s", "^")):
        pop = res["flies"][name].get("population") or []
        T = [p["T"] for p in pop]
        ax[0].plot(T, [p["counter"] for p in pop], marker=mk, ms=4, lw=1.5, color=BLUE)
        ax[0].plot(T, [p["phase"] for p in pop], marker=mk, ms=4, lw=1.5, color=ORANGE)
    ax[0].plot([], [], color=BLUE, label="with a cycle counter")
    ax[0].plot([], [], color=ORANGE, label="phase only")
    ax[0].set_xlabel("record length T (cycles)")
    ax[0].set_ylabel("N_T (instants told apart)")
    ax[0].set_title("(a) fly populations, model-free", fontsize=9)
    ax[0].legend(frameon=False, fontsize=8)
    for grp, col, lab in [("flies", BLUE, "flies (8 d dark)"), ("people", GREEN, "people")]:
        inds = ([r for n in FLY_DD for r in res["flies"][n]["individuals"]] if grp == "flies"
                else res["people"]["individuals"])
        for r in inds:
            if r.get("rhythmic") and r.get("counts"):
                c = r["counts"]
                ax[1].plot([q["T"] for q in c], [q["counter"] / q["phase"] for q in c], color=col, lw=0.6, alpha=0.35)
        ax[1].plot([], [], color=col, label=lab)
    Tm = np.arange(1, 22)
    ax[1].plot(Tm, Tm, color=GREY, ls="--", lw=1, label="ratio = T (days forgotten)")
    ax[1].set_xlabel("record length T (cycles)")
    ax[1].set_ylabel("N_T counter / N_T phase only")
    ax[1].set_title("(b) each clock, fitted noise model", fontsize=9)
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"lc1_forget.{ext}"), dpi=200)
    plt.close(fig)
    files.append("lc1_forget")
    # Fig 2: SCN slice fault map
    q = res["exploratory"]["scn_quality"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
    for a, seg in zip(ax, SCN_SEGMENTS):
        y = np.array(q[seg]["slice_mean_raw"])
        a.plot(np.arange(len(y)) * 2 / SCN_NOMINAL, y, color=BLUE, lw=1.2)
        a.set_title(f"{seg}: shared {100 * q[seg]['common_mode_R2']:.0f} %, amp {100 * q[seg]['relative_amplitude']:.2f} %", fontsize=8)
        a.set_xlabel("time (cycles of 190 frames)")
    ax[0].set_ylabel("slice mean intensity (raw)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"lc1_scn_fault.{ext}"), dpi=200)
    plt.close(fig)
    files.append("lc1_scn_fault")
    # Fig 3: estimator validation + H4 design check
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for nc, col, mk in zip((3, 8, 20), (RED, BLUE, GREEN), ("o", "s", "^")):
        rows = [v for v in res["validation"] if v["cycles"] == nc and v["ratio_median"]]
        x = [v["tc"] for v in rows]
        ax[0].errorbar(x, [v["ratio_median"] for v in rows],
                       yerr=[[v["ratio_median"] - v["ratio_iqr"][0] for v in rows], [v["ratio_iqr"][1] - v["ratio_median"] for v in rows]],
                       color=col, marker=mk, ms=4, lw=1.2, capsize=2, label=f"{nc}-cycle records")
    ax[0].axhline(1, color=GREY, ls="--", lw=1)
    ax[0].set_xscale("log")
    ax[0].set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    ax[0].minorticks_off()
    ax[0].set_xlabel("true coherence time t_c (cycles)")
    ax[0].set_ylabel("estimated / true D (median, IQR)")
    ax[0].set_title("(a) synthetic clocks, same pipeline", fontsize=9)
    ax[0].legend(frameon=False, fontsize=8)
    ae = res["exploratory"]["alpha_expected"]
    names = list(ae)
    xs = np.arange(len(names))
    ax[1].bar(xs - 0.18, [ae[n]["alpha_data"] or 0 for n in names], 0.34, color=BLUE, label="measured")
    ax[1].bar(xs + 0.18, [ae[n]["alpha_expected"] or 0 for n in names], 0.34, color=ORANGE, label="pure diffusion + noise")
    ax[1].axhline(0.7, color=RED, ls=":", lw=1)
    ax[1].text(len(names) - 0.5, 0.72, "pre-registered free-running bar", ha="right", fontsize=7, color="#444")
    ax[1].set_xticks(xs, [n.replace("_", " ") for n in names], fontsize=8)
    ax[1].set_ylabel("growth exponent alpha of S(tau)")
    ax[1].set_title("(b) why H4 could not pass", fontsize=9)
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"lc1_checks.{ext}"), dpi=200)
    plt.close(fig)
    files.append("lc1_checks")
    return files


def figures_only(results, out):
    with open(results) as f:
        return figures(json.load(f), out)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="living-clocks")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.out, a.cache, quick=a.quick)
    figures(res, a.out)


if __name__ == "__main__":
    main()
