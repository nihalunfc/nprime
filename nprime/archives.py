"""Study K2: the records law in ice cores (and varved lake sediments).

Pre-registration: docs/research/ARCHIVES_PREREG.md (with amendment A1). Theory and the exact
time count: nprime/archives_theory.py.

Data (downloaded into a cache directory on first use, never committed). The primary data sets
are PANGAEA exports mirrored unchanged in the public BICC repository (github.com/qmackay/BICC):

* GICC05 annual-layer markers, NGRIP1/NGRIP2/GRIP/DYE-3 depths and maximum counting error (MCE),
  4-60,202 a b2k: Rasmussen, Svensson & Vinther (2022), PANGAEA 10.1594/PANGAEA.943193.
* WD2014 (WAIS Divide) depth-age with the 2-sigma layer-count uncertainty: Sigl et al. (2019),
  PANGAEA 10.1594/PANGAEA.902577 (annual layer counting to 31.2 ka).
* WAIS Divide - Greenland volcanic tie tables with WD2014 and GICC ages at each tie (Holocene:
  GICC05 and GICC21), and NGRIP-WDC bipolar volcanic ties (Svensson et al. 2020 + 2025 links).

`nprime archives --cache DIR --out DIR` runs everything (~1 min).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.parse
import urllib.request

import numpy as np
from scipy import optimize, stats

from .archives_theory import CEIL_S, theory_table, time_count

BICC = "https://raw.githubusercontent.com/qmackay/BICC/HEAD/"
FILES = {
    "gicc05": "Data Storage/Chronologies/GICC05_time_scale.tab",
    "wd2014": "Data Storage/Chronologies/WD2014 Layer Count.tab",
    "tie_gicc05": "Holcene Revision Work/Old Code or Files/WDC_GICC05_Compare.tab",
    "tie_gicc21": "Holcene Revision Work/WD LC/Data Files/WDC_GICC21_Compare.tab",
    "ngrip_wdc": "Paleochrono BICC Work/Paleochrono BICC Experiment/BICC2025/NGRIP-WDC/iceice_synchro_horizons.txt",
    "wd_accum": "Data Storage/WDC/WD2014_Accumulation.txt",
}
WD_COUNTED_KA = 31.2  # WD2014 is annual-layer counted to 31.2 ka BP


def fetch(cache: str) -> dict:
    os.makedirs(cache, exist_ok=True)
    out = {}
    for k, rel in FILES.items():
        p = os.path.join(cache, k + ".txt")
        if not os.path.exists(p) or os.path.getsize(p) < 100:
            url = BICC + urllib.parse.quote(rel)
            with urllib.request.urlopen(url, timeout=120) as r:
                b = r.read()
            with open(p, "wb") as f:
                f.write(b)
        out[k] = {"path": p, "source": "github.com/qmackay/BICC/" + rel,
                  "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    return out


# ---------------------------------------------------------------- loaders

def load_gicc05(p: str) -> dict:
    lines = open(p, encoding="utf-8", errors="replace").read().splitlines()
    i0 = next(i for i, l in enumerate(lines) if l.startswith("*/")) + 2
    age, ng1, ng2, grip, dye, mce = [], [], [], [], [], []
    f = lambda s: float(s) if s.strip() else np.nan
    for l in lines[i0:]:
        c = l.split("\t")
        if len(c) < 7:
            continue
        age.append(float(c[0])); ng1.append(f(c[2])); ng2.append(f(c[3]))
        grip.append(f(c[4])); dye.append(f(c[5])); mce.append(f(c[6]))
    a = {k: np.array(v) for k, v in dict(age=age, ngrip1=ng1, ngrip2=ng2, grip=grip, dye3=dye, mce=mce).items()}
    # NGRIP depth: NGRIP1 above 1372 m, NGRIP2 below (A1)
    ng = np.where(np.isfinite(a["ngrip1"]), a["ngrip1"], a["ngrip2"])
    a["ngrip"] = ng
    return a


def load_wd2014(p: str) -> dict:
    d, age, s2 = [], [], []
    for l in open(p, encoding="utf-8", errors="replace"):
        if l.startswith("#") or l.startswith("=") or not l.strip():
            continue
        c = l.rstrip("\n").split("\t")
        try:
            dd, aa = float(c[0]), float(c[1])
        except (ValueError, IndexError):
            continue
        d.append(dd); age.append(aa * 1000.0)
        s2.append(float(c[2]) * 1000.0 if len(c) > 2 and c[2].strip() else np.nan)
    return {"depth": np.array(d), "age": np.array(age), "sig2": np.array(s2)}


def load_ties(p: str) -> dict:
    a = np.loadtxt(p, skiprows=1)
    return {"wd_age": a[:, 2], "gicc_age": a[:, 3], "D": a[:, 4]}


def load_sync(p: str) -> np.ndarray:
    rows = []
    for l in open(p):
        if l.startswith("#") or l.startswith("depth"):
            continue
        c = l.split("\t")
        try:
            rows.append((float(c[0]), float(c[1])))
        except (ValueError, IndexError):
            pass
    return np.array(rows)


# ---------------------------------------------------------------- P1: random walk vs drift

def fit_increments(t: np.ndarray, D: np.ndarray) -> dict:
    """Pre-registered P1 model: dD ~ N(b dt, q dt + 2 s^2), independent increments."""
    o = np.argsort(t); t, D = t[o], D[o]
    dt, dD = np.diff(t), np.diff(D)

    def nll(b, q, s2):
        v = q * dt + 2 * s2
        return 0.5 * np.sum(np.log(2 * np.pi * v) + (dD - b * dt) ** 2 / v)

    best = None
    for lq0 in (-8, -5, -3, -1, 1):
        for ls0 in (-3, 0, 1):
            r = optimize.minimize(lambda p: nll(p[0], math.exp(p[1]), math.exp(2 * p[2])),
                                  [0.0, lq0, ls0], method="Nelder-Mead",
                                  options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-10})
            if best is None or r.fun < best.fun:
                best = r
    b0 = None
    for ls0 in (-2, 0, 1, 2):
        r = optimize.minimize(lambda p: nll(p[0], 0.0, math.exp(2 * p[1])), [0.0, ls0],
                              method="Nelder-Mead", options={"maxiter": 20000})
        if b0 is None or r.fun < b0.fun:
            b0 = r
    LR = max(0.0, 2 * (b0.fun - best.fun))
    b, q, s = best.x[0], math.exp(best.x[1]), math.exp(best.x[2])
    # profile 95% interval for q
    def prof(lq):
        r = optimize.minimize(lambda p: nll(p[0], math.exp(lq), math.exp(2 * p[1])), [b, best.x[2]],
                              method="Nelder-Mead", options={"maxiter": 5000})
        return r.fun - best.fun - 1.92
    lo = hi = None
    try:
        lo = math.exp(optimize.brentq(prof, best.x[1] - 12, best.x[1]))
    except ValueError:
        lo = 0.0
    try:
        hi = math.exp(optimize.brentq(prof, best.x[1], best.x[1] + 8))
    except ValueError:
        hi = float("inf")
    return {"n_ties": int(len(t)), "t_min": float(t.min()), "t_max": float(t.max()),
            "b": b, "q": q, "q_ci95": [lo, hi], "s": s, "nll": best.fun,
            "drift_only": {"b": b0.x[0], "s": math.exp(b0.x[1]), "nll": b0.fun},
            "LR": LR, "p": float(stats.chi2.sf(LR, 1)), "pass": bool(stats.chi2.sf(LR, 1) < 0.05 and q > 0)}


def fit_levels(t: np.ndarray, D: np.ndarray) -> dict:
    """Check: D = a + b t + W(t - t0) + eps, W random walk from the first tie, eps iid (exact GLS)."""
    o = np.argsort(t); t, D = t[o], D[o]
    tau = t - t[0]

    def nll(a, b, q, s2):
        C = q * np.minimum.outer(tau, tau) + s2 * np.eye(len(t)) + 1e-9 * np.eye(len(t))
        r = D - a - b * tau
        L = np.linalg.cholesky(C)
        z = np.linalg.solve(L, r)
        return 0.5 * z @ z + np.log(np.diag(L)).sum() + 0.5 * len(t) * math.log(2 * math.pi)

    best = None
    for lq0 in (-6, -3, -1, 1):
        r = optimize.minimize(lambda p: nll(p[0], p[1], math.exp(p[2]), math.exp(2 * p[3])),
                              [D[0], 0.0, lq0, 0.0], method="Nelder-Mead", options={"maxiter": 20000})
        if best is None or r.fun < best.fun:
            best = r
    r0 = None
    for ls0 in (0, 1, 2, 3):
        r = optimize.minimize(lambda p: nll(p[0], p[1], 0.0, math.exp(2 * p[2])), [D[0], 0.0, ls0],
                              method="Nelder-Mead", options={"maxiter": 20000})
        if r0 is None or r.fun < r0.fun:
            r0 = r
    LR = max(0.0, 2 * (r0.fun - best.fun))
    return {"b": best.x[1], "q": math.exp(best.x[2]), "s": math.exp(best.x[3]), "LR": LR,
            "p": float(stats.chi2.sf(LR, 1))}


def fit_exponent(t: np.ndarray, D: np.ndarray) -> dict:
    """Exploratory: dD ~ N(b dt, q dt^a + 2 s^2); a = 1 random walk, a = 2 locally systematic.
    Returns a, its profile-likelihood 95% interval, and AIC of drift-only / random walk / free a."""
    o = np.argsort(t); t, D = t[o], D[o]
    dt, dD = np.diff(t), np.diff(D)

    def nll(b, q, a, s2):
        v = q * dt ** a + 2 * s2
        return 0.5 * np.sum(np.log(2 * np.pi * v) + (dD - b * dt) ** 2 / v)

    def fit_a(a):
        best = None
        for lq0 in (-8, -5, -2, 0, 2):
            r = optimize.minimize(lambda p: nll(p[0], math.exp(p[1]), a, math.exp(2 * p[2])), [0.0, lq0, 0.0],
                                  method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-10})
            if best is None or r.fun < best.fun:
                best = r
        return best
    grid = np.linspace(0.2, 2.6, 49)
    prof = np.array([fit_a(a).fun for a in grid])
    i = int(np.argmin(prof))
    r = optimize.minimize_scalar(lambda a: fit_a(a).fun, bracket=(grid[max(i - 1, 0)], grid[i], grid[min(i + 1, 48)]))
    a_hat = float(r.x); f_hat = float(r.fun)
    inside = grid[prof - f_hat <= 1.92]
    r1 = fit_a(1.0)
    best = fit_a(a_hat)
    q_hat = math.exp(best.x[1])
    return {"a": a_hat, "a_ci95": [float(inside.min()), float(inside.max())], "q": q_hat,
            "H": a_hat / 2, "aic_free": 2 * f_hat + 2 * 4, "aic_rw": 2 * r1.fun + 2 * 3}


def increment_scaling(t, D, nbins=4) -> dict:
    """Exploratory: mean squared drift-free increment against interval length."""
    o = np.argsort(t); t, D = t[o], D[o]
    out = []
    for lag in (1, 2, 4, 8):
        if lag >= len(t):
            break
        dt = t[lag:] - t[:-lag]; dD = D[lag:] - D[:-lag]
        out.append({"lag": lag, "mean_dt": float(dt.mean()), "msd": float(np.mean(dD ** 2))})
    return out


# ---------------------------------------------------------------- helpers

def interp_age(depth_grid, age_grid, d):
    ok = np.isfinite(depth_grid)
    x, y = depth_grid[ok], age_grid[ok]
    o = np.argsort(x)
    return np.interp(d, x[o], y[o], left=np.nan, right=np.nan)


def loglog_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0)
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0])


def nt_curve(Ts, sigma_fn):
    return [math.exp(time_count(int(T), sigma_fn)) for T in Ts]


# ---------------------------------------------------------------- the study

def run(cache: str, out: str, quick: bool = False) -> dict:
    os.makedirs(out, exist_ok=True)
    src = fetch(cache)
    res: dict = {"data": src}
    g = load_gicc05(src["gicc05"]["path"])
    w = load_wd2014(src["wd2014"]["path"])
    res["theory"] = theory_table() if not quick else {}

    # ---- P1: independent counts (Holocene tables)
    p1 = {}
    for key in ("tie_gicc05", "tie_gicc21"):
        tt = load_ties(src[key]["path"])
        t = 0.5 * (tt["wd_age"] + tt["gicc_age"]) + 50.0  # years since 2000 CE (b2k)
        p1[key] = fit_increments(t, tt["D"])
        p1[key]["levels_check"] = fit_levels(t, tt["D"])
        p1[key]["scaling"] = increment_scaling(t, tt["D"])
        p1[key]["exponent"] = fit_exponent(t, tt["D"])
        p1[key]["series"] = {"t": t.tolist(), "D": tt["D"].tolist()}
    # ---- P1g: glacial bipolar ties NGRIP-WDC, where WD2014 is layer counted
    sync = load_sync(src["ngrip_wdc"]["path"])
    a_ng = interp_age(g["ngrip"], g["age"], sync[:, 0])            # b2k
    a_wd = interp_age(w["depth"], w["age"], sync[:, 1]) + 50.0     # BP1950 -> b2k
    ok = np.isfinite(a_ng) & np.isfinite(a_wd) & (a_wd <= WD_COUNTED_KA * 1000 + 50) & (a_ng > 11700)
    tg = 0.5 * (a_ng[ok] + a_wd[ok]); Dg = a_wd[ok] - a_ng[ok]
    # duplicate ties (same depth pair) would give zero-length increments; drop dt < 1 yr
    o = np.argsort(tg); tg, Dg = tg[o], Dg[o]
    keep = np.r_[True, np.diff(tg) >= 1.0]
    tg, Dg = tg[keep], Dg[keep]
    p1["ngrip_wdc_glacial"] = fit_increments(tg, Dg)
    p1["ngrip_wdc_glacial"]["levels_check"] = fit_levels(tg, Dg)
    p1["ngrip_wdc_glacial"]["scaling"] = increment_scaling(tg, Dg)
    p1["ngrip_wdc_glacial"]["exponent"] = fit_exponent(tg, Dg)
    p1["ngrip_wdc_glacial"]["series"] = {"t": tg.tolist(), "D": Dg.tolist()}
    p1["ngrip_wdc_glacial"]["n_ties_total"] = int(len(sync))
    # also the whole NGRIP-WDC tie list on the Holocene, as an extra independent set
    okh = np.isfinite(a_ng) & np.isfinite(a_wd) & (a_ng <= 11700)
    if okh.sum() > 5:
        th = 0.5 * (a_ng[okh] + a_wd[okh]); Dh = a_wd[okh] - a_ng[okh]
        o = np.argsort(th); th, Dh = th[o], Dh[o]
        k2 = np.r_[True, np.diff(th) >= 1.0]
        p1["ngrip_wdc_holocene"] = fit_increments(th[k2], Dh[k2])
    res["P1"] = p1
    res["P1_pass"] = bool(p1["tie_gicc05"]["pass"])
    res["P1g_pass"] = bool(p1["ngrip_wdc_glacial"]["pass"])

    # ---- P2: time count of one chronology from the fitted random walk (half of q, no drift)
    qh = p1["tie_gicc05"]["q"] / 2
    Ts = np.unique(np.geomspace(2000, 11500, 8).astype(int))
    nt = nt_curve(Ts, lambda t: np.sqrt(qh * t))
    sl = loglog_slope(Ts, nt)
    res["P2"] = {"q_one": qh, "T": Ts.tolist(), "N_T": nt, "slope": sl,
                 "closed_11500": math.sqrt(11500 / (2 * math.pi * qh)),
                 "pass": bool(0.35 <= sl <= 0.65)}
    # exploratory: with the fitted error exponent a (sigma^2 = q/2 t^a), N_T ~ T^(1 - a/2)
    ex = p1["tie_gicc05"]["exponent"]
    ntx = nt_curve(Ts, lambda t: np.sqrt(ex["q"] / 2 * t ** ex["a"]))
    res["P2_exponent"] = {"a": ex["a"], "N_T": ntx, "slope": loglog_slope(Ts, ntx), "predicted_slope": 1 - ex["a"] / 2}
    # the same with the glacial q, to 31 ka
    qg = p1["ngrip_wdc_glacial"]["q"] / 2
    Tg = np.unique(np.geomspace(2000, 31000, 9).astype(int))
    res["P2_glacial_q"] = {"q_one": qg, "T": Tg.tolist(), "N_T": nt_curve(Tg, lambda t: np.sqrt(qg * t))}

    # ---- P3: reported GICC05 MCE
    m_ok = np.isfinite(g["mce"])
    age, mce = g["age"][m_ok], g["mce"][m_ok]
    sel = (age >= 1000) & (age <= 60000)
    s3 = loglog_slope(age[sel], mce[sel])
    sig_mce = lambda t: np.maximum(np.interp(t, age, mce) / 2.0, 1e-6)
    T3 = np.array([1000, 2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000, 60000])
    nt3 = nt_curve(T3, sig_mce)
    s3b = loglog_slope(T3[T3 >= 20000], np.array(nt3)[T3 >= 20000])
    c60 = float(np.interp(60000, age, mce) / 2 / 60000)
    res["P3"] = {"mce_slope_1_60ka": s3, "T": T3.tolist(), "N_T": nt3, "nt_slope_20_60ka": s3b,
                 "c_at_60ka": c60, "ceiling_0658_over_c": CEIL_S / c60,
                 "mce_at": {str(int(x)): float(np.interp(x, age, mce)) for x in (1000, 5000, 11700, 20000, 30000, 41800, 60000)},
                 "pass": bool(0.8 <= s3 <= 1.2 and s3b < 0.3)}
    # same for WD2014 (2 sigma column)
    wok = np.isfinite(w["sig2"]) & (w["age"] > 0) & (w["age"] <= WD_COUNTED_KA * 1000)
    wa, ws = w["age"][wok], w["sig2"][wok]
    o = np.argsort(wa); wa, ws = wa[o], ws[o]
    Tw = np.array([1000, 2000, 5000, 10000, 20000, 31000])
    ntw = nt_curve(Tw, lambda t: np.maximum(np.interp(t, wa, ws) / 2, 1e-6))
    res["P3_wd2014"] = {"sig2_slope_1_31ka": loglog_slope(wa[wa >= 1000], ws[wa >= 1000]), "T": Tw.tolist(), "N_T": ntw,
                        "sig2_at": {str(int(x)): float(np.interp(x, wa, ws)) for x in (1000, 5000, 11700, 20000, 31000)}}

    # ---- P4: reported errors vs observed discrepancy (GICC05 Holocene ties)
    tt = load_ties(src["tie_gicc05"]["path"])
    t4 = 0.5 * (tt["wd_age"] + tt["gicc_age"]) + 50
    b = p1["tie_gicc05"]["b"]
    resid = tt["D"] - b * t4
    resid = resid - resid.mean()
    sg = np.interp(t4, age, mce) / 2
    sw = np.interp(t4 - 50, wa, ws) / 2
    rms_obs = float(np.sqrt(np.mean(resid ** 2)))
    rms_raw = float(np.sqrt(np.mean(tt["D"] ** 2)))
    rms_rep = float(np.sqrt(np.mean(sg ** 2 + sw ** 2)))
    res["P4"] = {"rms_detrended": rms_obs, "rms_raw": rms_raw, "rms_reported_sigma": rms_rep,
                 "pass": bool(rms_obs < rms_rep)}
    # glacial version
    sgg = np.interp(tg, age, mce) / 2; swg = np.interp(tg - 50, wa, ws) / 2
    rg = Dg - p1["ngrip_wdc_glacial"]["b"] * tg; rg = rg - rg.mean()
    res["P4_glacial"] = {"rms_detrended": float(np.sqrt(np.mean(rg ** 2))), "rms_raw": float(np.sqrt(np.mean(Dg ** 2))),
                         "rms_reported_sigma": float(np.sqrt(np.mean(sgg ** 2 + swg ** 2)))}

    # ---- P5: degradation by thinning (GICC05, 1 kyr sections, NGRIP thickness)
    edges = np.arange(1000, 60001, 1000)
    lam, rate, mid = [], [], []
    ng_ok = np.isfinite(g["ngrip"])
    for a0, a1 in zip(edges[:-1], edges[1:]):
        z0 = np.interp(a0, g["age"][ng_ok], g["ngrip"][ng_ok]); z1 = np.interp(a1, g["age"][ng_ok], g["ngrip"][ng_ok])
        m0 = np.interp(a0, age, mce); m1 = np.interp(a1, age, mce)
        lam.append((z1 - z0) / (a1 - a0)); rate.append((m1 - m0) / (a1 - a0)); mid.append(0.5 * (a0 + a1))
    lam, rate, mid = np.array(lam), np.array(rate), np.array(mid)
    rho, pv = stats.spearmanr(rate, lam)
    hol = mid < 11700
    rh = stats.spearmanr(rate[hol], lam[hol]); rgl = stats.spearmanr(rate[~hol], lam[~hol])
    res["P5"] = {"mid": mid.tolist(), "lambda_m": lam.tolist(), "rate": rate.tolist(),
                 "rho": float(rho), "p": float(pv), "rho_holocene": float(rh[0]), "p_holocene": float(rh[1]),
                 "rho_glacial": float(rgl[0]), "p_glacial": float(rgl[1]), "pass": bool(rho < -0.3 and pv < 0.05)}
    # WD2014 exploratory
    wl, wr, wm = [], [], []
    for a0 in np.arange(1000, 31000, 1000):
        a1 = a0 + 1000
        z0, z1 = np.interp(a0, w["age"], w["depth"]), np.interp(a1, w["age"], w["depth"])
        s0, s1 = np.interp(a0, wa, ws) / 2, np.interp(a1, wa, ws) / 2
        wl.append((z1 - z0) / 1000); wr.append((s1 - s0) / 1000); wm.append(a0 + 500)
    rw = stats.spearmanr(wr, wl)
    res["P5_wd2014"] = {"mid": wm, "lambda_m": wl, "rate": wr, "rho": float(rw[0]), "p": float(rw[1])}

    # ---- what the archives hold: time count by regime at 11.7 ka and at the counted limit
    res["summary"] = {
        "layers_holocene": 11700,
        "N_T_holocene_independent_counts": nt[-1] if Ts[-1] == 11500 else None,
        "N_T_gicc05_reported_60ka": nt3[-1],
        "N_T_wd2014_reported_31ka": ntw[-1],
    }
    res["P6"] = {"status": "not tested", "reason": "NOAA/NCEI varve files not reachable from the analysis environment (network policy)"}
    with open(os.path.join(out, "K2_archives.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res
