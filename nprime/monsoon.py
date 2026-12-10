"""Study GE1, part M: is the Indian summer monsoon an emergent state of the rainfall field?

Pre-registration: docs/research/MONSOON_CITY_PREREG.md (fixed before any data were analysed).
Data: PERSIANN-CDR daily 0.25 deg, 1983-2025, 1 March - 31 October (see geo_data.py).

    nprime monsoon --cache DIR [--out DIR]
"""
from __future__ import annotations
import datetime as dt
import json
import math
import os

import numpy as np

from . import geo_data as G

YEARS = list(G.YEARS_RAIN)
NDAY = 245                     # 1 March .. 31 October
D0 = dt.date(2001, 3, 1)       # day index 0 = 1 March


def doy(month, day):
    """index of a calendar day in the 1 March-based season (same for every year)."""
    return (dt.date(2001, month, day) - D0).days


# IMD-declared onset dates that could be checked from news coverage of IMD statements (imd.gov.in itself is
# not reachable from the analysis machine). Exploratory spot check only.
IMD_SPOT = {2000: "06-01", 2013: "06-01", 2019: "06-08", 2020: "06-01", 2024: "05-30", 2025: "05-24"}

PM = (doy(3, 1), doy(4, 30) + 1)
JJAS = (doy(6, 1), doy(9, 30) + 1)
PRE = (doy(3, 1), doy(5, 9) + 1)
MAY10 = doy(5, 10)


def gauss_C(R):
    return 0.5 * (R - 1 - math.log(R))


def kl_hist(a, b, bins):
    pa = np.histogram(a, bins)[0] + 0.5
    pb = np.histogram(b, bins)[0] + 0.5
    pa /= pa.sum()
    pb /= pb.sum()
    return float((pa * np.log(pa / pb)).sum())


def collective(X, rng, nshift=20, nfloor=10, nbins=12):
    """X: (parts, T) anomalies. Plug-in C (circular-shift null, minus floor) and Gaussian grade."""
    P, T = X.shape
    S = X.sum(0)
    shifts = [np.array([np.roll(x, rng.integers(T)) for x in X]).sum(0) for _ in range(nshift)]
    null = np.concatenate(shifts)
    lo, hi = min(S.min(), null.min()), max(S.max(), null.max())
    bins = np.linspace(lo, hi, nbins + 1)
    C = kl_hist(S, null, bins)
    fl = []
    for _ in range(nfloor):
        one = np.array([np.roll(x, rng.integers(T)) for x in X]).sum(0)
        fl.append(kl_hist(one, null, bins))
    R = S.var() / X.var(1).sum()
    return dict(C=C - float(np.mean(fl)), C_raw=C, floor=float(np.mean(fl)), R=float(R), G=gauss_C(R))


# ------------------------------------------------------------------ loading
def load(cache, log=print):
    from shapely import contains_xy
    lats, lons = G.rain_grid()
    A = np.stack([np.load(os.path.join(cache, "persiann", f"{y}.npy")) for y in YEARS])  # (Y, 245, lat, lon)
    LON, LAT = np.meshgrid(lons, lats)
    india = G.india_outline(cache)
    kerala = G.states(cache)["Kerala"]
    land = contains_xy(india, LON, LAT)
    ker = contains_xy(kerala, LON, LAT)
    log(f"rain array {A.shape}, land cells {land.sum()}, Kerala cells {ker.sum()}, nan {np.isnan(A).mean():.2e}")
    return A, lats, lons, land, ker


def to_1deg(A, land):
    """mean of valid land sub-cells -> 1 deg; keep cells with >= 8 land sub-cells; a cell-day with < 8 valid
    land sub-cells is nan. Returns (Y, days, cells), centres, keep mask."""
    Y, D, nla, nlo = A.shape
    a = A.reshape(Y, D, nla // 4, 4, nlo // 4, 4)
    lm = land.reshape(nla // 4, 4, nlo // 4, 4)
    keep = lm.sum((1, 3)) >= 8
    valid = np.isfinite(a) & lm[None, None]
    cnt = valid.sum((3, 5))
    s = np.where(valid, a, 0.0).sum((3, 5))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(cnt >= 8, s / np.maximum(cnt, 1), np.nan)
    lat1 = np.arange(G.LAT0 + 0.5, G.LAT1, 1.0)
    lon1 = np.arange(G.LON0 + 0.5, G.LON1, 1.0)
    iy, ix = np.where(keep)
    return m[:, :, iy, ix].astype(np.float32), np.c_[lat1[iy], lon1[ix]], keep


def climatology(X):
    """X (Y, D, P) -> smoothed day-of-season climatology (D, P), 31-day running mean."""
    c = np.nanmean(X, 0)
    k = 15
    pad = np.concatenate([np.repeat(c[:1], k, 0), c, np.repeat(c[-1:], k, 0)])
    cs = np.cumsum(np.vstack([np.zeros((1, c.shape[1])), pad]), 0)
    return (cs[2 * k + 1:] - cs[:-2 * k - 1]) / (2 * k + 1)


# ------------------------------------------------------------------ onset
def onset_day(ker_rain, strict=True):
    """ker_rain (D, cells) mm/day on Kerala 0.25 cells. Returns day index or None."""
    wet = (ker_rain >= 2.5).mean(1)
    mean = np.nanmean(ker_rain, 1)
    for d in range(MAY10, NDAY - 15):
        if wet[d] >= 0.6 and wet[d + 1] >= 0.6:
            if not strict or mean[d:d + 15].mean() >= 6.0:
                return d
    return None


def gauss_kl(a, b):
    """KL(N_a || N_b) from samples."""
    ma, va = a.mean(), max(a.var(ddof=1), 1e-9)
    mb, vb = b.mean(), max(b.var(ddof=1), 1e-9)
    return 0.5 * (va / vb + (ma - mb) ** 2 / vb - 1 + math.log(vb / va))


def twin(x, d, n=15):
    return gauss_kl(x[d:d + n], x[d - n:d])


def logistic_fit(t, y):
    from scipy.optimize import curve_fit
    f = lambda t, a, b, t0, w: a + b / (1 + np.exp(np.clip(-(t - t0) / w, -500, 500)))
    n = len(t)
    best = None
    for t0 in np.linspace(t.min() + 5, t.max() - 5, 9):
        for w in (1.0, 4.0, 12.0):
            try:
                p, _ = curve_fit(f, t, y, p0=[y[:5].mean(), y[-5:].mean() - y[:5].mean(), t0, w],
                                 bounds=([-np.inf, -np.inf, t.min() - 30, 0.2], [np.inf, np.inf, t.max() + 30, 200]),
                                 maxfev=20000)
            except Exception:
                continue
            rss = float(((f(t, *p) - y) ** 2).sum())
            if best is None or rss < best[1]:
                best = (p, rss)
    p, rss = best
    A = np.c_[np.ones(n), t]
    co = np.linalg.lstsq(A, y, rcond=None)[0]
    rss_lin = float(((A @ co - y) ** 2).sum())
    bic = lambda r, k: n * math.log(max(r, 1e-300) / n) + k * math.log(n)
    return dict(a=float(p[0]), b=float(p[1]), t0=float(p[2]), w=float(p[3]),
                rise_10_90=float(4.394 * p[3]), dBIC=float(bic(rss_lin, 2) - bic(rss, 4)))


# ------------------------------------------------------------------ entropy production
def sigma_irrev(x, edges, rng, nperm=50):
    s = np.digitize(x, edges)
    K = len(edges) + 1

    def kl(s):
        J = np.zeros((K, K)) + 0.5
        np.add.at(J, (s[:-1], s[1:]), 1)
        J /= J.sum()
        return float((J * np.log(J / J.T)).sum())

    return kl(s) - float(np.mean([kl(rng.permutation(s)) for _ in range(nperm)]))


# ------------------------------------------------------------------ time count
def mi_confusion(M):
    P = M / M.sum()
    px, py = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    nz = P > 0
    return float((P[nz] * np.log(P[nz] / (px @ py)[nz])).sum())


def time_count(X1, rng, K=12, L=10, nperm=20):
    """X1 (Y, D, P) sqrt-rain on 1 deg land cells. Leave-one-year-out LDA decoding of 10-day instants."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    d0 = JJAS[0]
    days = np.arange(d0, d0 + K * L)
    lab = np.repeat(np.arange(K), L)
    out = []
    for i in range(len(YEARS)):
        tr = [j for j in range(len(YEARS)) if j != i]
        Xtr = np.concatenate([X1[j, days] for j in tr])
        ytr = np.tile(lab, len(tr))
        clf = LDA(solver="lsqr", shrinkage="auto").fit(Xtr, ytr)
        pred = clf.predict(X1[i, days])
        M = np.zeros((K, K))
        np.add.at(M, (lab, pred), 1)
        I = mi_confusion(M)
        perm = []
        for _ in range(nperm):
            lp = rng.permutation(lab)
            Mp = np.zeros((K, K))
            np.add.at(Mp, (lp, pred), 1)
            perm.append(mi_confusion(Mp))
        out.append(dict(year=YEARS[i], I_raw=I, I_perm=float(np.mean(perm)), lnNT=I - float(np.mean(perm)),
                        acc=float((pred == lab).mean())))
    return out


# ------------------------------------------------------------------ helpers
def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b)
    return float(r.statistic), float(r.pvalue)


def partial_spearman(a, b, c):
    """Spearman partial correlation of a and b controlling for c (rank-residual method), with p (t test)."""
    from scipy.stats import rankdata, t as tdist
    ra, rb, rc = (rankdata(v) for v in (a, b, c))
    res = lambda y: y - np.polyval(np.polyfit(rc, y, 1), rc)
    ea, eb = res(ra), res(rb)
    r = float(np.corrcoef(ea, eb)[0, 1])
    n = len(a)
    tt = r * math.sqrt((n - 3) / max(1 - r * r, 1e-12))
    return r, float(2 * tdist.sf(abs(tt), n - 3))


def _fill(z):
    z = np.asarray(z, float).copy()
    bad = ~np.isfinite(z)
    if bad.any():
        z[bad] = np.interp(np.where(bad)[0], np.where(~bad)[0], z[~bad])
    return z


# ------------------------------------------------------------------ main
def run(cache, out="monsoon", log=print, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    A, lats, lons, land, ker = load(cache, log)
    X1raw, centres, keep1 = to_1deg(A, land)                       # mm/day, (Y, D, P)
    X1 = np.sqrt(np.clip(X1raw, 0, None))
    nanfrac = np.isnan(X1).mean((1, 2))
    clim = climatology(X1)
    Xa = X1 - clim[None]
    Xa = np.where(np.isfinite(Xa), Xa, 0.0)                         # missing -> neutral anomaly
    X1 = np.where(np.isfinite(X1), X1, clim[None])                  # missing -> climatology
    X1raw = np.where(np.isfinite(X1raw), X1raw, clim[None] ** 2)
    # data-gap years (amendment A1): > 5 % of days 1 May-31 Jul with < 50 % valid Kerala cells
    kv = np.isfinite(A[:, :, ker]).mean(2)
    gap = (kv[:, doy(5, 1):doy(7, 31) + 1] < 0.5).mean(1) > 0.05
    log(f"missing 1-deg cell-days per year (max) {nanfrac.max():.3f}; data-gap years {[YEARS[i] for i in np.where(gap)[0]]}")
    P = X1.shape[2]
    log(f"1 deg land cells: {P}")
    Ak = A[:, :, ker]                                              # Kerala 0.25 cells (Y, D, k)
    kx = np.nanmean(np.sqrt(np.clip(Ak, 0, None)), 2)              # Kerala-mean of x = sqrt r (used)
    kx = np.array([_fill(z) for z in kx])
    allx = X1.mean(2)                                              # all-India mean x
    log(f"Kerala days with no valid cell: {int(np.isnan(np.nanmean(Ak, 2)).sum())}; all-India nan {int(np.isnan(allx).sum())}")

    years = []
    for i, y in enumerate(YEARS):
        r = dict(year=y, data_gap=bool(gap[i]), missing_frac=float(nanfrac[i]))
        d = onset_day(Ak[i])
        d_loose = onset_day(Ak[i], strict=False)
        r["onset"] = d
        r["onset_date"] = (D0 + dt.timedelta(d)).strftime("%m-%d") if d is not None else None
        r["onset_loose"] = d_loose
        for name, (a, b) in (("PM", PM), ("JJAS", JJAS)):
            r[name] = collective(Xa[i, a:b].T, rng)
        years.append(r)
        log(f"{y}: onset {r['onset_date']}  C_PM {r['PM']['C']:.3f} (G {r['PM']['G']:.2f})  "
            f"C_JJAS {r['JJAS']['C']:.3f} (G {r['JJAS']['G']:.2f})")

    on = np.array([r["onset"] if r["onset"] is not None and not r["data_gap"] else np.nan for r in years], float)
    med = float(np.nanmedian(on))

    # M2 twin + control, M2b logistic
    for i, r in enumerate(years):
        d = r["onset"]
        if d is None:
            continue
        x = kx[i]
        r["twin"] = twin(x, d)
        lo, hi = doy(4, 15), doy(8, 31)
        cand = np.array([t for t in range(max(lo, 15), min(hi, NDAY - 15) + 1) if abs(t - d) > 20])
        pick = rng.choice(cand, 200, replace=True)
        r["twin_ctrl_share"] = float(np.mean([twin(x, t) >= 1 for t in pick]))
        sm = np.convolve(x, np.ones(5) / 5, mode="same")
        t = np.arange(d - 40, d + 41)
        t = t[(t >= 2) & (t < NDAY - 2)]
        r["logistic"] = logistic_fit((t - d).astype(float), sm[t])
        r["abrupt"] = bool(r["logistic"]["rise_10_90"] <= 10 and r["logistic"]["dBIC"] >= 10)

    # M3 entropy production
    def edges_for(win):
        v = np.concatenate([allx[i, win[0]:win[1]] for i in range(len(YEARS))])
        return np.quantile(v, [0.25, 0.5, 0.75])
    eJ, eP = edges_for(JJAS), edges_for(PRE)
    # land-cell area (km^2) for the physical proxy: 1 deg cell, fraction land
    area_cell = (111.32 ** 2) * np.cos(np.radians(centres[:, 0])) * 1e6  # m^2 of a full 1 deg cell
    Lv = 2.5e6
    for i, r in enumerate(years):
        r["sigma_JJAS"] = sigma_irrev(allx[i, JJAS[0]:JJAS[1]], eJ, rng)
        r["sigma_pre"] = sigma_irrev(allx[i, PRE[0]:PRE[1]], eP, rng)
        mass = float((X1raw[i, JJAS[0]:JJAS[1]].sum(0) * 1e-3 * area_cell).sum() * 1000.0)  # kg
        r["E_phys"] = Lv * mass / 300.0
        r["jjas_rain_mm"] = float(X1raw[i, JJAS[0]:JJAS[1]].mean(1).sum())
        r["Pi"] = -abs(r["onset"] - med) if r["onset"] is not None else None

    # M4 time count
    tc = time_count(X1, rng)
    for r, t in zip(years, tc):
        r["time"] = t

    # ---------------- verdicts
    ok = [r for r in years if r["onset"] is not None and not r["data_gap"]]
    v = {}
    cJ = np.array([r["JJAS"]["C"] for r in years])
    cP = np.array([r["PM"]["C"] for r in years])
    gJ = np.array([r["JJAS"]["G"] for r in years])
    gP = np.array([r["PM"]["G"] for r in years])
    v["M1"] = dict(share_JJAS_ge1=float((cJ >= 1).mean()), share_PM_lt_JJAS=float((cP < cJ).mean()),
                   median_C_JJAS=float(np.median(cJ)), median_C_PM=float(np.median(cP)),
                   median_G_JJAS=float(np.median(gJ)), median_G_PM=float(np.median(gP)),
                   share_G_JJAS_ge1=float((gJ >= 1).mean()), share_G_PM_lt_JJAS=float((gP < gJ).mean()))
    v["M1"]["pass"] = bool(v["M1"]["share_JJAS_ge1"] >= 0.75 and v["M1"]["share_PM_lt_JJAS"] >= 0.75)
    tw = np.array([r["twin"] for r in ok])
    ctl = np.array([r["twin_ctrl_share"] for r in ok])
    v["M2"] = dict(n=len(ok), share_twin_ge1=float((tw >= 1).mean()), median_twin=float(np.median(tw)),
                   control_share_ge1=float(ctl.mean()))
    v["M2"]["pass"] = bool(v["M2"]["share_twin_ge1"] >= 0.75 and v["M2"]["control_share_ge1"] <= 0.25)
    ab = np.array([r["abrupt"] for r in ok])
    v["M2b"] = dict(share_abrupt=float(ab.mean()),
                    median_rise_days=float(np.median([r["logistic"]["rise_10_90"] for r in ok])),
                    median_dBIC=float(np.median([r["logistic"]["dBIC"] for r in ok])))
    v["M2b"]["pass"] = bool(ab.mean() >= 0.75)
    Pi = np.array([r["Pi"] for r in ok])
    sJ = np.array([r["sigma_JJAS"] for r in ok])
    sP = np.array([r["sigma_pre"] for r in ok])
    E = np.array([r["E_phys"] for r in ok])
    rJ, pJ = spearman(sJ, Pi)
    rP, pP = spearman(sP, Pi)
    rE, pE = spearman(E, Pi)
    ps = sorted([pJ, pP])
    holm = [min(1, ps[0] * 2), min(1, max(ps[0] * 2, ps[1]))]
    v["M3"] = dict(rho_sigmaJJAS_Pi=rJ, p_a=pJ, rho_sigmaPre_Pi=rP, p_b=pP, rho_Ephys_Pi=rE, p_E=pE,
                   median_onset=(D0 + dt.timedelta(int(med))).strftime("%m-%d"),
                   sd_onset_days=float(np.nanstd(on)),
                   M3a_pass=bool(rJ > 0 and pJ < 0.025), M3b_pass=bool(rP > 0 and pP < 0.025))
    lnNT = np.array([r["time"]["lnNT"] for r in years])
    sJall = np.array([r["sigma_JJAS"] for r in years])
    rain = np.array([r["jjas_rain_mm"] for r in years])
    r4, p4 = spearman(lnNT, sJall)
    pr4, pp4 = partial_spearman(lnNT, sJall, rain)
    v["M4"] = dict(share_lnNT_ge_0_1=float((lnNT >= 0.1).mean()), median_lnNT=float(np.median(lnNT)),
                   median_NT=float(np.exp(np.median(lnNT))), ceiling_lnNT=math.log(12),
                   median_acc=float(np.median([r["time"]["acc"] for r in years])),
                   rho_lnNT_sigma=r4, p=p4, partial_rho=pr4, partial_p=pp4,
                   rho_lnNT_year=spearman(lnNT, YEARS)[0], p_year=spearman(lnNT, YEARS)[1])
    v["M4"]["M4a_pass"] = bool(v["M4"]["share_lnNT_ge_0_1"] >= 0.75)
    v["M4"]["M4b_pass"] = bool(r4 > 0 and p4 < 0.05 and pr4 > 0 and pp4 < 0.05)

    # ---------------- exploratory
    ex = {}
    # emergent block size: random k x k blocks of 1 deg land cells, median G per season
    grid = np.full(keep1.shape, -1)
    grid[keep1] = np.arange(P)
    blk = {}
    for k in range(1, 9):
        gs = {"PM": [], "JJAS": []}
        for _ in range(50):
            for _try in range(200):
                y0 = rng.integers(0, grid.shape[0] - k + 1)
                x0 = rng.integers(0, grid.shape[1] - k + 1)
                ids = grid[y0:y0 + k, x0:x0 + k].ravel()
                if (ids >= 0).all():
                    break
            else:
                continue
            i = rng.integers(len(YEARS))
            for name, (a, b) in (("PM", PM), ("JJAS", JJAS)):
                Xs = Xa[i, a:b][:, ids].T
                R = Xs.sum(0).var() / Xs.var(1).sum()
                gs[name].append(gauss_C(R))
        blk[k] = {s: float(np.median(g)) if g else None for s, g in gs.items()}
    ex["block_G"] = blk
    # local onset map
    march = X1raw[:, doy(3, 1):doy(4, 1)].mean(1)                  # (Y, P)
    sm5 = np.apply_along_axis(lambda z: np.convolve(z, np.ones(5) / 5, mode="same"), 1, X1raw)
    loc = np.full((len(YEARS), P), np.nan)
    for i in range(len(YEARS)):
        exceed = sm5[i, doy(4, 1):] > (march[i] + 5.0)[None]
        has = exceed.any(0)
        loc[i, has] = exceed.argmax(0)[has] + doy(4, 1)
    ex["local_onset_median"] = np.nanmedian(loc, 0).tolist()
    # neighbour coherence JJAS - PM
    coh = {}
    for name, (a, b) in (("PM", PM), ("JJAS", JJAS)):
        cc = np.zeros(P)
        Z = Xa[:, a:b].reshape(-1, P)
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
        for p in range(P):
            d2 = np.abs(centres - centres[p]).max(1)
            nb = np.where((d2 > 0) & (d2 <= 1.01))[0]
            cc[p] = float(np.mean([np.mean(Z[:, p] * Z[:, q]) for q in nb])) if len(nb) else np.nan
        coh[name] = cc.tolist()
    ex["neighbour_corr"] = coh
    # check: Gaussian-copula grade (ranks per cell), robust to the many dry (zero) days
    from scipy.stats import norm, rankdata
    cop = {"PM": [], "JJAS": []}
    for i in range(len(YEARS)):
        for name, (a, b) in (("PM", PM), ("JJAS", JJAS)):
            Z = Xa[i, a:b]
            Gc = norm.ppf((np.apply_along_axis(rankdata, 0, Z) - 0.5) / Z.shape[0])
            cop[name].append(gauss_C(Gc.sum(1).var() / Gc.var(0).sum()))
    ex["copula_G"] = dict(median_PM=float(np.median(cop["PM"])), median_JJAS=float(np.median(cop["JJAS"])),
                          share_PM_lt_JJAS=float(np.mean(np.array(cop["PM"]) < np.array(cop["JJAS"]))))
    ex["wet_share"] = dict(PM=float((X1raw[:, PM[0]:PM[1]] >= 1).mean()), JJAS=float((X1raw[:, JJAS[0]:JJAS[1]] >= 1).mean()))
    ex["onset_loose_vs_strict_r"] = float(np.corrcoef(
        [r["onset"] for r in ok], [r["onset_loose"] for r in ok])[0, 1])

    spot = []
    for r in years:
        if r["year"] in IMD_SPOT and r["onset"] is not None:
            m, dd = map(int, IMD_SPOT[r["year"]].split("-"))
            spot.append(dict(year=r["year"], imd=IMD_SPOT[r["year"]], rule=r["onset_date"],
                             diff_days=int(r["onset"] - doy(m, dd))))
    ex["imd_spot_check"] = spot
    ex["n_onset_at_may10"] = int(sum(1 for r in ok if r["onset"] == MAY10))
    res = dict(study="GE1 part M (monsoon)", years=years, verdicts=v, exploratory=ex,
               centres=centres.tolist(), n_cells=int(P), kerala_cells=int(ker.sum()),
               kerala_mean_x=kx.tolist(), allindia_mean_x=allx.tolist())
    with open(os.path.join(out, "GE1_monsoon.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    log(json.dumps(v, indent=1))
    return res
