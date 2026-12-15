"""Study BC1, data part: design rules of the time-count theory tested on real clock noise.

Pre-registration: docs/research/BETTER_CLOCK_PREREG.md (D1-D4, amendment A2).
Data: AllanTools test records (Wallin et al., commit cb1db07), loaded with nprime.clockdata:
HP 5071A caesium 1 PPS, GPS receiver 1 PPS, 10 MHz OCXO, all measured against an H-maser.

A steered clock is built from two independent measured error records x_short (OCXO) and x_long
(caesium or GPS) with a first-order complementary filter of time constant tau_c:
    x_c = x_short + LP_tau_c (x_long - x_short),
which is what a phase-locked (disciplined) oscillator does to the two noises. tau_c is fixed in
advance as the crossing of the two Allan deviations on the first halves. N_T at horizon T comes
from the time-error structure function exactly as in clockdata.nt_gaussian.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from scipy.optimize import nnls

from nprime import clockdata as cd

KB, TR = cd.KB, cd.T_ROOM
T_H = 2400.0          # horizon (amendment A2)
ALPHAS = [2, 1, 0, -1, -2]   # S_y(f) = h_a f^a : WPM, FPM, WFM, FFM, RWFM
FH = 0.5


def load(cid):
    c = [x for x in cd.CLOCKS if x["id"] == cid][0]
    x = cd.phase_from(cd.read_numbers(cd.fetch(cd.ALLAN_RAW + c["file"], "allan_" + c["file"].replace("/", "_"))),
                      c["kind"], c["tau0"], c.get("f0"))
    return c, x


def adev(x, m):
    d2 = x[2 * m:] - 2 * x[m:-m] + x[:-2 * m]
    return math.sqrt(0.5 * np.mean(d2 ** 2)) / m


def adev_curve(x, taus):
    return np.array([adev(x, int(t)) for t in taus])


def crossing(t, a1, a2):
    """First tau where a1 (short-term clock) rises above a2 (long-term clock), log-interpolated."""
    d = np.log(a1) - np.log(a2)
    for i in range(1, len(t)):
        if d[i - 1] < 0 <= d[i]:
            w = -d[i - 1] / (d[i] - d[i - 1])
            return float(math.exp(math.log(t[i - 1]) + w * (math.log(t[i]) - math.log(t[i - 1]))))
    return float(t[-1]) if d[-1] < 0 else float(t[0])


def lowpass(x, tau_c):
    a = 1.0 / tau_c
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


def lowpass_fast(x, tau_c):
    from scipy.signal import lfilter
    a = 1.0 / tau_c
    y, _ = lfilter([a], [1, -(1 - a)], x - x[0], zi=[0.0])
    return y + x[0]


def nt_at(x, T, detrend_order=1, tau0=1.0):
    xd = cd.detrend(x, tau0, detrend_order)
    lags = np.unique(np.round(np.logspace(0, math.log10(len(x) // 2), 120)).astype(int))
    S = cd.structure(xd, lags)
    return cd.nt_gaussian(T, lags * tau0, S), lags, S


def nt_curve(x, Ts, detrend_order=1):
    xd = cd.detrend(x, 1.0, detrend_order)
    lags = np.unique(np.round(np.logspace(0, math.log10(len(x) // 2), 160)).astype(int))
    S = cd.structure(xd, lags)
    return np.array([cd.nt_gaussian(T, lags.astype(float), S) for T in Ts]), lags, S


# ------------------------------------------------------------------ power-law noise model

def avar_kernel(taus, alpha, nf=4000):
    f = np.logspace(-7, math.log10(FH), nf)
    out = []
    for t in taus:
        k = 2 * np.sin(np.pi * f * t) ** 4 / (np.pi * f * t) ** 2 * f ** alpha
        out.append(np.trapezoid(k, f))
    return np.array(out)


def fit_noise(x, taus):
    a = adev_curve(x, taus) ** 2
    A = np.stack([avar_kernel(taus, al) for al in ALPHAS], 1)
    w = 1 / a
    B = A * w[:, None]
    sc = np.linalg.norm(B, axis=0)
    h, _ = nnls(B / sc, a * w, maxiter=5000)
    return h / sc


def model_structure(h, lags, H2=None, nf=20000, flow=None):
    """Time-error structure function D_x(tau) = 4 int S_x(f) sin^2(pi f tau) df, S_x = S_y/(2 pi f)^2.
    H2(f) optional |filter|^2. flow: low-frequency cutoff standing in for the linear detrending of a
    record of length 1/flow (flicker and random-walk FM have no stationary time-error increments)."""
    f = np.logspace(math.log10(flow) if flow else -8, math.log10(FH), nf)
    Sy = sum(hh * f ** al for hh, al in zip(h, ALPHAS))
    Sx = Sy / (2 * np.pi * f) ** 2
    if H2 is not None:
        Sx = Sx * H2(f)
    return np.array([4 * np.trapezoid(Sx * np.sin(np.pi * f * t) ** 2, f) for t in lags])


def run(out):
    os.makedirs(out, exist_ok=True)
    R = {"prereg": "docs/research/BETTER_CLOCK_PREREG.md (D1-D4, amendment A2)", "T_horizon": T_H}
    clocks = {cid: load(cid) for cid in ["cs5071a", "gps", "ocxo"]}
    # OCXO: remove quadratic ageing over the whole record (as Q1), then halves
    halves = {}
    for cid, (c, x) in clocks.items():
        x = cd.detrend(x, 1.0, c["detrend"])
        n = len(x) // 2
        halves[cid] = (x[:n], x[n:])
    taus = np.unique(np.round(np.logspace(0, 3.4, 30)).astype(int)).astype(float)
    ad = {cid: adev_curve(halves[cid][0], taus) for cid in halves}
    R["adev_first_half"] = {cid: dict(tau=taus.tolist(), adev=ad[cid].tolist()) for cid in ad}
    fits = {cid: fit_noise(halves[cid][0], taus) for cid in halves}
    R["noise_fits"] = {cid: dict(zip(["WPM", "FPM", "WFM", "FFM", "RWFM"], map(float, fits[cid]))) for cid in fits}

    def steer(short, long_, tag):
        tau_c = crossing(taus, ad[short], ad[long_])
        xs = halves[short][1]
        xl = halves[long_][1][: len(xs)]
        xc = xs + lowpass_fast(xl - xs, tau_c)
        res = {}
        for name, x in [(short, xs), (long_, xl), ("steered", xc)]:
            nt, _, _ = nt_at(x, T_H, detrend_order=1)
            res[name] = nt
        # forecast from first-half models
        a = 1.0 / tau_c
        def Hlp2(f):
            z = np.exp(-2j * np.pi * f)
            H = a / (1 - (1 - a) / z)
            return np.abs(H) ** 2
        lags = np.unique(np.round(np.logspace(0, math.log10(T_H), 80)).astype(float))
        fl = 1.0 / len(xs)
        Sm = (model_structure(fits[long_], lags, Hlp2, flow=fl)
              + model_structure(fits[short], lags, lambda f: np.abs(1 - _H(f, a)) ** 2, flow=fl))
        fc = cd.nt_gaussian(T_H, lags, Sm)
        Ss = model_structure(fits[short], lags, flow=fl); Sl = model_structure(fits[long_], lags, flow=fl)
        best = max(res[short], res[long_])
        return dict(tau_c=tau_c, NT=res, forecast_steered=fc,
                    forecast_parts={short: cd.nt_gaussian(T_H, lags, Ss), long_: cd.nt_gaussian(T_H, lags, Sl)},
                    gain_over_best=res["steered"] / best, forecast_error=res["steered"] / fc - 1)

    d1 = steer("ocxo", "cs5071a", "D1")
    d1["pass_"] = bool(d1["gain_over_best"] > 1 and abs(d1["forecast_error"]) <= 0.25)
    R["D1"] = d1
    d2 = steer("ocxo", "gps", "D2")
    d2["pass_"] = bool(d2["gain_over_best"] > 1)
    R["D2"] = d2
    # D4: instants per nat, steered OCXO+Cs vs Cs alone at wall power (Cs 50 W, OCXO 2 W)
    sig_cs = 50.0 * T_H / (KB * TR); sig_st = 52.0 * T_H / (KB * TR)
    sh_cs = 4 * math.pi * d1["NT"]["cs5071a"] ** 2 / sig_cs
    sh_st = 4 * math.pi * d1["NT"]["steered"] ** 2 / sig_st
    R["D4"] = dict(share_cs=sh_cs, share_steered=sh_st, ratio=sh_st / sh_cs, pass_=bool(sh_st > sh_cs),
                   power_W=dict(cs=50.0, ocxo=2.0, range_ocxo=[1.0, 4.0]))
    # D3: local growth exponents vs Allan slope, full records
    d3 = {}
    for cid, (c, x) in clocks.items():
        xx = cd.detrend(x, 1.0, c["detrend"])
        n = len(xx)
        Ts = np.logspace(1, math.log10(n / 4), 24)
        NT, lags, S = nt_curve(xx, Ts, detrend_order=1)
        tt = np.unique(np.round(np.logspace(0, math.log10(n / 8), 40)).astype(int)).astype(float)
        a = adev_curve(xx, tt)
        sl = np.gradient(np.log(a), np.log(tt))
        loc = np.diff(np.log(NT)) / np.diff(np.log(Ts))
        mid = np.sqrt(Ts[1:] * Ts[:-1])
        rows = []
        for m_, e in zip(mid, loc):
            win = (tt >= m_ / 10) & (tt <= m_)
            if win.sum() < 3:
                continue
            s_ = sl[win]
            regime = "WPM" if np.all(np.abs(s_ + 1) < 0.2) else ("WFM" if np.all(np.abs(s_ + 0.5) < 0.15) else None)
            rows.append(dict(T=float(m_), exponent=float(e), slope_mean=float(s_.mean()), regime=regime))
        wpm = [r["exponent"] for r in rows if r["regime"] == "WPM"]
        wfm = [r["exponent"] for r in rows if r["regime"] == "WFM"]
        d3[cid] = dict(rows=rows, wpm=wpm, wfm=wfm,
                       ok_wpm=bool(all(0.8 <= e <= 1.1 for e in wpm)) if wpm else None,
                       ok_wfm=bool(all(0.35 <= e <= 0.65 for e in wfm)) if wfm else None,
                       adev=dict(tau=tt.tolist(), adev=a.tolist()), NT_curve=dict(T=Ts.tolist(), NT=NT.tolist()))
    checks = [v for c_ in d3.values() for v in (c_["ok_wpm"], c_["ok_wfm"]) if v is not None]
    R["D3"] = dict(by_clock=d3, n_regimes=len(checks), pass_=bool(checks and all(checks)))
    with open(os.path.join(out, "BC1_better_clock_data.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    return R


def _H(f, a):
    z = np.exp(-2j * np.pi * f)
    return a / (1 - (1 - a) / z)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bc1_out")
    a = ap.parse_args(argv)
    R = run(a.out)
    for k in ["D1", "D2", "D4"]:
        print(k, {kk: v for kk, v in R[k].items()})
    print("D3", {c: (v["wpm"], v["wfm"]) for c, v in R["D3"]["by_clock"].items()}, R["D3"]["pass_"])


if __name__ == "__main__":
    main()
