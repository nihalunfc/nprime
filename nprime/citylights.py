"""Study GE1, part U: when does a town become a city? One-nat test on VIIRS night lights.

Pre-registration: docs/research/MONSOON_CITY_PREREG.md. Window W = 8-13 N, 74.5-78.5 E, dry-season nights
(1 Jan - 30 Apr) of 2013-2020, moon-free and clear (see geo_data.fetch_lights).

    nprime citylights --cache DIR [--out DIR]
"""
from __future__ import annotations
import json
import math
import os

import numpy as np

from . import geo_data as G

YEARS = list(G.YEARS_LIGHT)
RES = 15 / 3600.0
RC = 10.0


def grid():
    lon0, lat0, lon1, lat1 = G.W
    ny, nx = int(round((lat1 - lat0) / RES)), int(round((lon1 - lon0) / RES))
    lats = lat1 - (np.arange(ny) + 0.5) * RES        # row 0 = north
    lons = lon0 + (np.arange(nx) + 0.5) * RES
    return lats, lons


def pixel_area(lats):
    return (RES * 111.32) ** 2 * np.cos(np.radians(lats))   # km^2 per row


def load_year(cache, y):
    a = np.load(os.path.join(cache, "viirs", f"{y}.npy"), mmap_mode="r")
    nights = json.load(open(os.path.join(cache, "viirs", f"{y}_nights.json")))
    return a, nights


def composite(a, min_obs=5):
    out = np.full(a.shape[1:], np.nan, np.float32)
    cnt = np.zeros(a.shape[1:], np.int32)
    for r0 in range(0, a.shape[1], 100):
        blk = np.asarray(a[:, r0:r0 + 100], np.float32)
        c = np.isfinite(blk).sum(0)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = np.nanmedian(blk, 0)
        m[c < min_obs] = np.nan
        out[r0:r0 + 100] = m
        cnt[r0:r0 + 100] = c
    return out, cnt


def clusters(comp, rc, min_px=4):
    from scipy import ndimage
    lit = np.nan_to_num(comp, nan=0.0) >= rc
    lab, n = ndimage.label(lit, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = np.where(sizes >= min_px)[0]
    return lab, keep, sizes


def gauss_C(R):
    return 0.5 * (R - 1 - math.log(R))


def kl_hist(a, b, bins):
    pa = np.histogram(a, bins)[0] + 0.5
    pb = np.histogram(b, bins)[0] + 0.5
    pa /= pa.sum()
    pb /= pb.sum()
    return float((pa * np.log(pa / pb)).sum())


def coherence(X, rng, nperm=20, nfloor=10, nbins=12):
    """X (nights, N). Gaussian grade (primary) and plug-in KL vs per-pixel permutation null (secondary)."""
    T, N = X.shape
    S = X.sum(1)
    v = X.var(0)
    R = S.var() / v.sum() if v.sum() > 0 else float("nan")
    out = dict(R=float(R), G=gauss_C(R) if R > 0 else float("nan"),
               rho_bar=float((R - 1) / (N - 1)) if N > 1 else float("nan"))
    perms = [np.array([rng.permutation(X[:, j]) for j in range(N)]).T.sum(1) for _ in range(nperm)]
    null = np.concatenate(perms)
    bins = np.linspace(min(S.min(), null.min()), max(S.max(), null.max()) + 1e-9, nbins + 1)
    C = kl_hist(S, null, bins)
    fl = np.mean([kl_hist(np.array([rng.permutation(X[:, j]) for j in range(N)]).T.sum(1), null, bins)
                  for _ in range(nfloor)])
    out["C"] = float(C - fl)
    return out


def nightly_matrix(a, rows, cols, ref, min_valid=0.8):
    """nights x pixels of ln(1+rad) - ref, nights with >= min_valid pixels valid, gaps filled by pixel median."""
    V = np.asarray(a[:, rows, cols], np.float32)               # (nights, N)
    ok = np.isfinite(V).mean(1) >= min_valid
    ok &= np.isfinite(ref)
    V = V[ok]
    if V.shape[0] == 0:
        return None, ok
    L = np.log1p(np.clip(V, 0, None))
    med = np.nanmedian(L, 0)
    L = np.where(np.isfinite(L), L, med[None])
    L = L - ref[ok][:, None]
    return L, ok


def haversine(lat1, lon1, lat2, lon2):
    p = np.radians
    dlat, dlon = p(lat2 - lat1), p(lon2 - lon1)
    h = np.sin(dlat / 2) ** 2 + np.cos(p(lat1)) * np.cos(p(lat2)) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(h))


def settlements(cache, y, rc, rng, log=print, splice=True):
    a, nights = load_year(cache, y)
    comp, cnt = composite(a)
    lats, lons = grid()
    pa = pixel_area(lats)
    lab, keep, sizes = clusters(comp, rc)
    lit = np.isin(lab, keep)
    # regional reference per night: median ln(1+rad) over lit pixels valid that night
    lr, lc = np.where(lit)
    sub = rng.choice(len(lr), min(len(lr), 20000), replace=False)
    Vr = np.asarray(a[:, lr[sub], lc[sub]], np.float32)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = np.nanmedian(np.log1p(np.clip(Vr, 0, None)), 1)
    from scipy import ndimage
    idx = ndimage.find_objects(lab)
    rows = []
    info = {}
    for k in keep:
        sl = idx[k - 1]
        rr, cc = np.where(lab[sl] == k)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        A = float(pa[rr].sum())
        Ltot = float((comp[rr, cc] * pa[rr]).sum())
        info[k] = (rr, cc)
        rows.append(dict(id=int(k), N=int(len(rr)), A_km2=A, L=Ltot, lat=float(lats[rr].mean()),
                         lon=float(lons[cc].mean()), peak=float(comp[rr, cc].max())))
    # coherence
    for r in rows:
        rr, cc = info[r["id"]]
        X, ok = nightly_matrix(a, rr, cc, ref)
        r["nights"] = int(ok.sum())
        if X is None or X.shape[0] < 15 or r["N"] < 2:
            continue
        r.update(coherence(X, rng))
        r["_ok"] = ok
    # splice control
    if splice:
        cen = np.array([[r["lat"], r["lon"]] for r in rows])
        for i, r in enumerate(rows):
            if "G" not in r or r["N"] < 10:
                continue
            far = np.where(haversine(r["lat"], r["lon"], cen[:, 0], cen[:, 1]) >= 20.0)[0]
            pool_r = np.concatenate([info[rows[j]["id"]][0] for j in far]) if len(far) else np.array([], int)
            pool_c = np.concatenate([info[rows[j]["id"]][1] for j in far]) if len(far) else np.array([], int)
            if len(pool_r) < r["N"]:
                continue
            pick = rng.choice(len(pool_r), r["N"], replace=False)
            V = np.asarray(a[:, pool_r[pick], pool_c[pick]], np.float32)[r["_ok"]]
            L = np.log1p(np.clip(V, 0, None))
            med = np.nanmedian(L, 0)
            med = np.where(np.isfinite(med), med, np.nanmean(med))
            L = np.where(np.isfinite(L), L, med[None]) - ref[r["_ok"]][:, None]
            S = L.sum(1)
            R = S.var() / L.var(0).sum()
            r["G_splice"] = gauss_C(R)
    for r in rows:
        r.pop("_ok", None)
    log(f"{y} rc={rc}: {len(rows)} settlements, nights {len(nights)}, coherence on "
        f"{sum('G' in r for r in rows)}")
    return rows, comp, cnt, lab


def broken_power(x, y):
    n = len(x)
    A = np.c_[np.ones(n), x]
    c1 = np.linalg.lstsq(A, y, rcond=None)[0]
    rss1 = float(((A @ c1 - y) ** 2).sum())
    best = None
    for xb in np.quantile(x, np.linspace(0.1, 0.9, 81)):
        B = np.c_[np.ones(n), x, np.maximum(0, x - xb)]
        c = np.linalg.lstsq(B, y, rcond=None)[0]
        rss = float(((B @ c - y) ** 2).sum())
        if best is None or rss < best[0]:
            best = (rss, xb, c)
    rss2, xb, c = best
    bic = lambda r, k: n * math.log(r / n) + k * math.log(n)
    return dict(slope_single=float(c1[1]), slope_below=float(c[1]), slope_above=float(c[1] + c[2]),
                break_A_km2=float(math.exp(xb)), dBIC=float(bic(rss1, 2) - bic(rss2, 4)),
                slope_change=float(c[2]))


def logistic_size(lnA, hit):
    """logistic P(G>=1) vs ln A; A* = 50 % point; dBIC vs constant."""
    from scipy.optimize import minimize
    y = hit.astype(float)
    n = len(y)

    def nll(p):
        z = p[0] + p[1] * lnA
        return float(np.sum(np.logaddexp(0, z) - y * z))
    res = min((minimize(nll, [b0, 1.0], method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-8, fatol=1e-10))
               for b0 in (-5.0, 0.0, 5.0)), key=lambda r: r.fun)
    p0 = min(max(y.mean(), 1e-9), 1 - 1e-9)
    nll0 = -float(np.sum(y * math.log(p0) + (1 - y) * math.log(1 - p0)))
    Astar = math.exp(-res.x[0] / res.x[1]) if res.x[1] != 0 else float("nan")
    dBIC = (2 * nll0 + math.log(n)) - (2 * res.fun + 2 * math.log(n))
    return dict(b0=float(res.x[0]), b1=float(res.x[1]), A_star_km2=float(Astar), dBIC=float(dBIC))


def percolation(comp, lats, rcs):
    from scipy import ndimage
    pa = pixel_area(lats)[:, None] * np.ones((1, comp.shape[1]))
    out = []
    for rc in rcs:
        lit = np.nan_to_num(comp, nan=0.0) >= rc
        lab, n = ndimage.label(lit, structure=np.ones((3, 3)))
        if n == 0:
            out.append(dict(rc=float(rc), P_inf=0.0, chi=0.0, n=0))
            continue
        s = ndimage.sum(pa, lab, index=np.arange(1, n + 1))
        tot = s.sum()
        big = s.argmax()
        rest = np.delete(s, big)
        chi = float((rest ** 2).sum() / rest.sum()) if rest.size else 0.0
        out.append(dict(rc=float(rc), P_inf=float(s[big] / tot), chi=chi, n=int(n), largest_km2=float(s[big]),
                        areas=s.tolist()))
    return out


def tau_mle(areas, amin=1.0):
    a = np.asarray(areas)
    a = a[a >= amin]
    if len(a) < 10:
        return float("nan"), len(a)
    return float(1 + len(a) / np.log(a / amin).sum()), int(len(a))


def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b)
    return float(r.statistic), float(r.pvalue)


def checks(cache, y, rng, rc=RC):
    """Post-run checks (not pre-registered): (1) correlation against pixel lag inside the five largest
    settlements (the 15" grid oversamples the ~742 m native pixel); (2) coherence on a decimated 3 x 3
    lattice (pixels >= ~1.4 km apart); (3) pair correlations same settlement (>= 2 km) vs different
    settlements (>= 20 km)."""
    import warnings
    warnings.simplefilter("ignore")
    a, nights = load_year(cache, y)
    comp, cnt = composite(a)
    lab, keep, sizes = clusters(comp, rc)
    lit = np.isin(lab, keep)
    lr, lc = np.where(lit)
    ref = np.nanmedian(np.log1p(np.clip(np.asarray(a[:, lr, lc], np.float32), 0, None)), 1)
    lats, lons = grid()
    pa = pixel_area(lats)
    out = {}
    big = keep[np.argsort(sizes[keep])[::-1][:5]]
    lagc = {d: [] for d in (1, 2, 3, 4, 6, 8)}
    for k in big:
        rr, cc = np.where(lab == k)
        X, ok = nightly_matrix(a, rr, cc, ref)
        Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
        pos = {(r, c): i for i, (r, c) in enumerate(zip(rr, cc))}
        for d in lagc:
            pr = [(pos[(r, c)], pos[(r, c + d)]) for (r, c) in pos if (r, c + d) in pos]
            if pr:
                pr = np.array(pr)[rng.choice(len(pr), min(len(pr), 2000), replace=False)]
                lagc[d].append(float(np.mean((Z[:, pr[:, 0]] * Z[:, pr[:, 1]]).mean(0))))
    out["corr_vs_lag_px"] = {d: float(np.mean(v)) for d, v in lagc.items()}
    res = []
    for k in keep:
        rr, cc = np.where(lab == k)
        m = (rr % 3 == 0) & (cc % 3 == 0)
        if m.sum() < 2:
            continue
        X, ok = nightly_matrix(a, rr[m], cc[m], ref)
        if X is None or X.shape[0] < 15:
            continue
        R = X.sum(1).var() / X.var(0).sum()
        res.append((float(pa[rr].sum()), gauss_C(R), int(m.sum())))
    A, Gd, N = np.array(res).T
    lg = logistic_size(np.log(A), Gd >= 1)
    out["decimated"] = dict(n=len(res), rho=spearman(Gd, np.log(A))[0], share_ge1=float((Gd >= 1).mean()),
                            A_star_km2=lg["A_star_km2"], dBIC=lg["dBIC"],
                            rows=[dict(A_km2=a_, G=g_, N=int(n_)) for a_, g_, n_ in res])
    V = np.log1p(np.clip(np.asarray(a[:, lr, lc], np.float32), 0, None)) - ref[:, None]
    okm = np.isfinite(V)
    i = rng.choice(len(lr), 3000, replace=False)
    j = rng.choice(len(lr), 3000, replace=False)
    cs = {"same_ge2km": [], "other_ge20km": [], "other_lt20km": []}
    for p, q in zip(i, j):
        if p == q:
            continue
        m = okm[:, p] & okm[:, q]
        if m.sum() < 15:
            continue
        d = haversine(lats[lr[p]], lons[lc[p]], lats[lr[q]], lons[lc[q]])
        r = float(np.corrcoef(V[m, p], V[m, q])[0, 1])
        same = lab[lr[p], lc[p]] == lab[lr[q], lc[q]]
        if same and d >= 2:
            cs["same_ge2km"].append(r)
        elif not same and d >= 20:
            cs["other_ge20km"].append(r)
        elif not same:
            cs["other_lt20km"].append(r)
    out["pair_corr"] = {k: dict(n=len(v), mean=float(np.mean(v)) if v else None) for k, v in cs.items()}
    return out


def run(cache, out="citylights", log=print, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    lats, lons = grid()
    res = dict(study="GE1 part U (towns and cities)", window=G.W, rc=RC, years={})
    comps = {}
    for y in YEARS:
        if not os.path.exists(os.path.join(cache, "viirs", f"{y}.npy")):
            log(f"missing year {y}")
            continue
        a, nights = load_year(cache, y)
        comp, cnt = composite(a)
        comps[y] = comp
        np.save(os.path.join(out, f"composite_{y}.npy"), comp.astype(np.float32))
        res["years"][y] = dict(nights=len(nights), coverage=float(np.isfinite(comp).mean()),
                               median_obs=float(np.median(cnt)))
        log(f"{y}: {len(nights)} nights, composite coverage {np.isfinite(comp).mean():.3f}, median obs {np.median(cnt)}")

    # ---- U1/U2 on 2019 (primary) and 2016 (replication), sensitivity rc 5, 20
    main = {}
    for y, rc in ((2019, RC), (2016, RC), (2019, 5.0), (2019, 20.0)):
        if y not in comps:
            continue
        rows, comp, cnt, lab = settlements(cache, y, rc, rng, log, splice=(rc == RC))
        if y == 2019 and rc == RC:
            np.save(os.path.join(out, "labels_2019.npy"), lab.astype(np.int32))
        key = f"{y}_rc{int(rc)}"
        main[key] = rows
    res["settlements"] = main

    def u_tests(rows):
        t = {}
        rr = [r for r in rows if "G" in r and np.isfinite(r["G"])]
        A = np.array([r["A_km2"] for r in rr])
        Gv = np.array([r["G"] for r in rr])
        t["n_settlements"] = len(rows)
        t["n_with_coherence"] = len(rr)
        t["U1a_rho"], t["U1a_p"] = spearman(Gv, np.log(A))
        t["U1a_pass"] = bool(t["U1a_rho"] > 0 and t["U1a_p"] < 0.01)
        hit = Gv >= 1.0
        t["share_ge1"] = float(hit.mean())
        lg = logistic_size(np.log(A), hit)
        t["U1b"] = lg
        t["U1b_pass"] = bool(A.min() <= lg["A_star_km2"] <= A.max() and lg["dBIC"] >= 10 and lg["b1"] > 0)
        # medians by size class
        bins = [0, 1, 2, 5, 10, 20, 50, 100, 1e9]
        t["G_by_size"] = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (A >= lo) & (A < hi)
            if m.sum():
                t["G_by_size"].append(dict(lo=lo, hi=hi, n=int(m.sum()), median_G=float(np.median(Gv[m])),
                                           share_ge1=float((Gv[m] >= 1).mean()),
                                           median_C=float(np.median([r["C"] for r, mm in zip(rr, m) if mm])),
                                           median_G_splice=float(np.median([r["G_splice"] for r, mm in zip(rr, m)
                                                                            if mm and "G_splice" in r]))
                                           if any("G_splice" in r for r, mm in zip(rr, m) if mm) else None,
                                           share_real_gt_splice=float(np.mean([r["G"] > r["G_splice"] for r, mm in zip(rr, m)
                                                                               if mm and "G_splice" in r]))
                                           if any("G_splice" in r for r, mm in zip(rr, m) if mm) else None))
        sp = [(r["G"], r["G_splice"]) for r in rr if "G_splice" in r]
        if sp:
            sp = np.array(sp)
            t["U1c_share_real_gt_splice"] = float((sp[:, 0] > sp[:, 1]).mean())
            t["U1c_n"] = len(sp)
            t["U1c_median_real"] = float(np.median(sp[:, 0]))
            t["U1c_median_splice"] = float(np.median(sp[:, 1]))
            t["U1c_pass"] = bool(t["U1c_share_real_gt_splice"] >= 0.75)
        N = np.array([r["N"] for r in rr])
        rho = np.array([r["rho_bar"] for r in rr])
        m = (rho > 0) & (N >= 2)
        x, yv = np.log(N[m]), np.log(rho[m])
        a = -np.polyfit(x, yv, 1)[0]
        boots = []
        for _ in range(1000):
            i = rng.integers(0, m.sum(), m.sum())
            boots.append(-np.polyfit(x[i], yv[i], 1)[0])
        t["U1d"] = dict(a=float(a), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                        n_used=int(m.sum()), n_rho_le0=int((~m).sum()))
        t["U1d_pass"] = bool(t["U1d"]["ci95"][1] < 1)
        L = np.array([r["L"] for r in rows])
        Aall = np.array([r["A_km2"] for r in rows])
        t["U2"] = broken_power(np.log(Aall), np.log(L))
        t["U2_abrupt"] = bool(t["U2"]["dBIC"] >= 10 and abs(t["U2"]["slope_change"]) >= 0.15)
        return t

    res["tests"] = {k: u_tests(v) for k, v in main.items()}

    # ---- U3 percolation per year
    rcs = np.logspace(math.log10(2), math.log10(80), 30)
    rcs_ext = np.logspace(math.log10(0.5), math.log10(80), 40)     # exploratory, wider than pre-registered
    perc = {}
    for y, comp in comps.items():
        p = percolation(comp, lats, rcs)
        i = int(np.argmax([q["chi"] for q in p]))
        tau, nt = tau_mle(p[i]["areas"])
        pe = percolation(comp, lats, rcs_ext)
        ie = int(np.argmax([q["chi"] for q in pe]))
        perc[y] = dict(rc_star=p[i]["rc"], rc_star_at_edge=bool(i in (0, len(rcs) - 1)), tau=tau, n_tau=nt,
                       curve=[{k: v for k, v in q.items() if k != "areas"} for q in p],
                       ext_rc_star=pe[ie]["rc"], ext_at_edge=bool(ie in (0, len(rcs_ext) - 1)),
                       ext_tau=tau_mle(pe[ie]["areas"])[0],
                       ext_curve=[{k: v for k, v in q.items() if k != "areas"} for q in pe])
    res["percolation"] = perc
    ys = sorted(perc)
    if 2019 in perc:
        edge = perc[2019]["rc_star_at_edge"]
        res["U3a"] = dict(tau_2019=perc[2019]["tau"], rc_star_2019=perc[2019]["rc_star"], rc_star_at_edge=edge,
                          verdict="not testable (no interior peak in 2-80)" if edge else
                          ("passed" if abs(perc[2019]["tau"] - 2.05) <= 0.20 else "failed"))
    if len(ys) >= 4:
        r, p = spearman(ys, [perc[y]["rc_star"] for y in ys])
        n_edge = sum(perc[y]["rc_star_at_edge"] for y in ys)
        res["U3b"] = dict(rho=r, p=p, rc_star=[perc[y]["rc_star"] for y in ys], years=ys, n_at_edge=n_edge,
                          verdict="not testable (peak at the range edge in most years)" if n_edge > len(ys) / 2 else
                          ("passed" if (r > 0 and p < 0.05) else "failed"))

    # ---- exploratory: growth of 2019 settlements 2013-2020
    if 2019 in comps:
        lab = np.load(os.path.join(out, "labels_2019.npy"))
        pa = pixel_area(lats)[:, None]
        from scipy import ndimage
        ids = [r["id"] for r in main.get(f"2019_rc{int(RC)}", [])]
        growth = {}
        for y, comp in comps.items():
            growth[y] = ndimage.sum(np.nan_to_num(comp) * pa, lab, index=ids).tolist()
        res["growth_ids"] = ids
        res["growth"] = growth
    res["checks"] = {y: checks(cache, y, rng) for y in (2019, 2016) if y in comps}
    ys_e = sorted(perc)
    if len(ys_e) >= 4:
        r_, p_ = spearman(ys_e, [perc[y]["ext_rc_star"] for y in ys_e])
        res["U3_exploratory"] = dict(rho_year_ext_rc_star=r_, p=p_, ext_rc_star=[perc[y]["ext_rc_star"] for y in ys_e],
                                     ext_tau=[perc[y]["ext_tau"] for y in ys_e])
    with open(os.path.join(out, "GE1_citylights.json"), "w") as f:
        json.dump(res, f, default=float)
    summ = {k: {kk: vv for kk, vv in v.items() if kk != "G_by_size"} for k, v in res["tests"].items()}
    log(json.dumps(dict(tests=summ, U3a=res.get("U3a"), U3b=res.get("U3b")), indent=1, default=float))
    return res
