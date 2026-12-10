"""Figures and GIS maps for study GE1 (monsoon and town-to-city emergence).

    nprime geo-figs --cache DIR --monsoon M.json --city C.json --citydir DIR --out DIR
"""
from __future__ import annotations
import datetime as dt
import json
import math
import os

import numpy as np

BLUE, ORANGE, GREEN, RED, GREY, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a", "#333333"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)


def _draw_geom(ax, g, **kw):
    geoms = getattr(g, "geoms", [g])
    for p in geoms:
        if p.geom_type == "Polygon":
            for ring in [p.exterior] + list(p.interiors):
                x, y = ring.xy
                ax.plot(x, y, **kw)
        elif hasattr(p, "geoms"):
            _draw_geom(ax, p, **kw)


def _boundaries(ax, cache, box, lw=0.4):
    from shapely.geometry import box as sbox
    from . import geo_data as G
    b = sbox(*box)
    for name, g in G.states(cache).items():
        if g.intersects(b):
            _draw_geom(ax, g.intersection(b), color=INK, lw=lw, alpha=0.7)


def _md(d):
    return (dt.date(2001, 3, 1) + dt.timedelta(int(d))).strftime("%d %b")


def monsoon_figs(res, cache, out):
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    Y = res["years"]
    yrs = [r["year"] for r in Y]

    # ---- M1: collective information by season + block size
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    cp = [r["PM"]["C"] for r in Y]
    cj = [r["JJAS"]["C"] for r in Y]
    for x, a, b in zip(yrs, cp, cj):
        ax[0].plot([x, x], [a, b], color=GREY, lw=0.6)
    ax[0].plot(yrs, cp, "o", ms=3.5, color=ORANGE, label="pre-monsoon (Mar-Apr)")
    ax[0].plot(yrs, cj, "s", ms=3.5, color=BLUE, label="monsoon (Jun-Sep)")
    ax[0].axhline(1, color=INK, lw=0.8, ls="--")
    ax[0].text(yrs[0], 1.05, "1 nat", fontsize=8)
    ax[0].set_ylabel("collective information C (nats)")
    ax[0].set_ylim(0, None)
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[0].set_title("All-India rain anomalies, 293 one-degree cells", loc="left", fontsize=9)
    bg = res["exploratory"]["block_G"]
    ks = sorted(int(k) for k in bg)
    ax[1].plot([k * k for k in ks], [bg[str(k)]["PM"] for k in ks], "o-", color=ORANGE, ms=4, lw=1.5, label="pre-monsoon")
    ax[1].plot([k * k for k in ks], [bg[str(k)]["JJAS"] for k in ks], "s-", color=BLUE, ms=4, lw=1.5, label="monsoon")
    ax[1].axhline(1, color=INK, lw=0.8, ls="--")
    ax[1].set_xscale("log")
    ax[1].set_yscale("symlog", linthresh=1)
    ax[1].set_xlabel("block of k x k one-degree cells (number of cells)")
    ax[1].set_ylabel("Gaussian grade G (nats), median")
    ax[1].set_title("Size at which rain becomes collective", loc="left", fontsize=9)
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, out, "ge1_m1_collective")
    plt.close(fig)

    # ---- M2: onset composite and twin test
    kx = np.array(res["kerala_mean_x"])
    ok = [(i, r) for i, r in enumerate(Y) if r.get("twin") is not None]
    lags = np.arange(-40, 41)
    rows = []
    for i, r in ok:
        d = r["onset"]
        t = d + lags
        if t.min() >= 0 and t.max() < kx.shape[1]:
            rows.append(kx[i, t] ** 2)
    rows = np.array(rows)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    q = np.percentile(rows, [25, 50, 75], 0)
    ax[0].fill_between(lags, q[0], q[2], color=BLUE, alpha=0.2, lw=0, label="middle half of years")
    ax[0].plot(lags, q[1], color=BLUE, lw=2, label="median year")
    ax[0].axvline(0, color=INK, lw=0.8, ls="--")
    ax[0].set_xlabel("days from onset (gridded rule)")
    ax[0].set_ylabel("Kerala rain, (mean of sqrt mm/day)^2")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set_title(f"Kerala rain around the onset, {len(rows)} years", loc="left", fontsize=9)
    tw = [r["twin"] for _, r in ok]
    ctl = [r["twin_ctrl_share"] for _, r in ok]
    yy = [r["year"] for _, r in ok]
    ax[1].bar(yy, tw, color=[BLUE if v >= 1 else GREY for v in tw], width=0.8)
    ax[1].axhline(1, color=INK, lw=0.8, ls="--")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("twin KL across the onset (nats)")
    ax[1].set_title(f"Onset as a new phase: {np.mean(np.array(tw) >= 1):.0%} of years reach 1 nat "
                    f"(random dates {np.mean(ctl):.0%})", loc="left", fontsize=9)
    fig.tight_layout()
    _save(fig, out, "ge1_m2_onset")
    plt.close(fig)

    # ---- M3/M4: entropy production vs predictability and time count
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4))
    Pi = np.array([r["Pi"] for _, r in ok])
    for k, (key, lab) in enumerate((("sigma_pre", "before onset (1 Mar-9 May)"), ("sigma_JJAS", "monsoon (Jun-Sep)"))):
        s = [r[key] for _, r in ok]
        ax[k].plot(s, -Pi, "o", ms=4, color=[ORANGE, BLUE][k])
        ax[k].set_xlabel(f"entropy production sigma, {lab} (nats/day)")
        ax[k].set_ylabel("|onset - median onset| (days)")
        from scipy.stats import spearmanr
        rr = spearmanr(s, Pi)
        ax[k].set_title(f"Spearman rho(sigma, predictability) = {rr.statistic:.2f}, p = {rr.pvalue:.2f}",
                        loc="left", fontsize=8.5)
    lnNT = [r["time"]["lnNT"] for r in Y]
    s = [r["sigma_JJAS"] for r in Y]
    ax[2].plot(s, lnNT, "o", ms=4, color=GREEN)
    ax[2].set_xlabel("entropy production sigma, Jun-Sep (nats/day)")
    ax[2].set_ylabel("ln N_T (nats): 10-day instants told apart")
    v = res["verdicts"]["M4"]
    ax[2].set_title(f"Time count vs entropy: rho = {v['rho_lnNT_sigma']:.2f}, p = {v['p']:.2f}", loc="left", fontsize=8.5)
    fig.tight_layout()
    _save(fig, out, "ge1_m3_entropy")
    plt.close(fig)

    # ---- map: local onset and coherence change
    from matplotlib.colors import TwoSlopeNorm
    cen = np.array(res["centres"])
    lo = np.array(res["exploratory"]["local_onset_median"], float)
    nc = res["exploratory"]["neighbour_corr"]
    dcoh = np.array(nc["JJAS"]) - np.array(nc["PM"])
    box = (68, 6, 98, 37)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.2))
    for a in ax:
        _boundaries(a, cache, box, lw=0.3)
        a.set_aspect("equal")
        a.set_xlim(68, 98)
        a.set_ylim(6, 37)
        a.set_xlabel("longitude (deg E)")
    ax[0].set_ylabel("latitude (deg N)")
    sc = ax[0].scatter(cen[:, 1], cen[:, 0], c=lo, cmap="Blues_r", marker="s", s=38, edgecolors="none",
                       vmin=np.nanpercentile(lo, 5), vmax=np.nanpercentile(lo, 95))
    cb = fig.colorbar(sc, ax=ax[0], shrink=0.7)
    ticks = cb.get_ticks()
    cb.set_ticks(ticks)
    cb.set_ticklabels([_md(t) for t in ticks])
    ax[0].set_title("Local rain onset, median 1983-2025", loc="left", fontsize=9)
    sc = ax[1].scatter(cen[:, 1], cen[:, 0], c=dcoh, cmap="RdBu_r", norm=TwoSlopeNorm(0, -0.4, 0.4), marker="s", s=38,
                       edgecolors="none")
    fig.colorbar(sc, ax=ax[1], shrink=0.7, label="neighbour correlation, monsoon minus pre-monsoon")
    ax[1].set_title("Where the monsoon makes rain more shared", loc="left", fontsize=9)
    fig.text(0.01, 0.01, "Boundaries: DataMeet (Survey of India outline). Rain: NOAA PERSIANN-CDR.", fontsize=7, color=GREY)
    fig.tight_layout()
    _save(fig, out, "ge1_map_monsoon")
    plt.close(fig)


def city_figs(res, cache, citydir, out):
    plt = _plt()
    from . import citylights as C
    os.makedirs(out, exist_ok=True)
    lats, lons = C.grid()
    box = C.G.W
    ext = (box[0], box[2], box[1], box[3])
    rows = res["settlements"]["2019_rc10"]
    comp = np.load(os.path.join(citydir, "composite_2019.npy"))

    # ---- map 2019
    fig, ax = plt.subplots(figsize=(6.2, 7.2))
    ax.imshow(np.log10(np.clip(np.nan_to_num(comp), 0.3, 300)), extent=ext, cmap="Greys_r", vmin=-0.5, vmax=2.3,
              origin="upper")
    _boundaries(ax, cache, box, lw=0.6)
    rr = [r for r in rows if "G" in r]
    hi = [r for r in rr if r["G"] >= 1]
    lo = [r for r in rr if r["G"] < 1]
    for grp, col, lab in ((lo, BLUE, "below 1 nat"), (hi, ORANGE, "1 nat or more")):
        ax.scatter([r["lon"] for r in grp], [r["lat"] for r in grp], s=[6 + 4 * math.sqrt(r["A_km2"]) for r in grp],
                   facecolors="none", edgecolors=col, lw=1.0, label=f"settlement, {lab} ({len(grp)})")
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_xlabel("longitude (deg E)")
    ax.set_ylabel("latitude (deg N)")
    ax.legend(frameon=True, fontsize=7.5, loc="lower left")
    ax.set_title("Night lights, Jan-Apr 2019, and settlement coherence", loc="left", fontsize=9)
    fig.text(0.01, 0.005, "VIIRS DNB nightly (EOG / World Bank Light Every Night); boundaries DataMeet.",
             fontsize=6.5, color=GREY)
    fig.tight_layout()
    _save(fig, out, "ge1_map_city_2019")
    plt.close(fig)

    # ---- U1: G vs area
    t = res["tests"]["2019_rc10"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    A = np.array([r["A_km2"] for r in rr])
    Gv = np.array([r["G"] for r in rr])
    sp = [(r["A_km2"], r["G_splice"]) for r in rr if "G_splice" in r]
    ax[0].plot(A, Gv, "o", ms=3.5, color=BLUE, label="real settlement")
    if sp:
        sp = np.array(sp)
        ax[0].plot(sp[:, 0], sp[:, 1], "^", ms=3.5, color=ORANGE, mfc="none", label="spliced control (same size)")
    dec = res.get("checks", {}).get("2019", {}).get("decimated")
    if dec:
        ax[0].plot([q["A_km2"] for q in dec["rows"]], [max(q["G"], 1.1e-2) for q in dec["rows"]], "s", ms=3.5,
                   color=GREEN, mfc="none", label="pixels >= 1.4 km apart (check)")
        ax[0].axvline(dec["A_star_km2"], color=GREEN, lw=0.8, ls=":")
        ax[0].text(dec["A_star_km2"] * 1.1, 0.013, f"{dec['A_star_km2']:.0f} km2", fontsize=8, color=INK)
    ax[0].axhline(1, color=INK, lw=0.8, ls="--")
    ax[0].axvline(t["U1b"]["A_star_km2"], color=GREY, lw=0.8)
    ax[0].text(t["U1b"]["A_star_km2"] * 1.1, 0.013, f"A* = {t['U1b']['A_star_km2']:.1f} km2", fontsize=8)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("lit area A (km2, radiance >= 10 nW/cm2/sr)")
    ax[0].set_ylabel("collective grade G (nats)")
    ax[0].set_ylim(1e-2, None)
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    ax[0].set_title("Do a settlement's lights act as one?", loc="left", fontsize=9)
    Lall = np.array([r["L"] for r in rows])
    Aall = np.array([r["A_km2"] for r in rows])
    ax[1].plot(Aall, Lall, "o", ms=3.5, color=GREEN)
    b = t["U2"]["slope_single"]
    c0 = np.mean(np.log(Lall) - b * np.log(Aall))
    xs = np.logspace(np.log10(Aall.min()), np.log10(Aall.max()), 50)
    ax[1].plot(xs, np.exp(c0) * xs ** b, color=INK, lw=1)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("lit area A (km2)")
    ax[1].set_ylabel("total light L (nW/cm2/sr x km2)")
    ax[1].set_title(f"One smooth law, L ~ A^{b:.2f} (no break, dBIC {t['U2']['dBIC']:.1f})", loc="left", fontsize=9)
    fig.tight_layout()
    _save(fig, out, "ge1_u1_coherence")
    plt.close(fig)

    # ---- U3 percolation
    perc = res["percolation"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ys = sorted(perc, key=int)
    import matplotlib.cm as cm
    for k, y in enumerate(ys):
        col = cm.Blues(0.35 + 0.65 * k / max(1, len(ys) - 1))
        cur = perc[y]["ext_curve"]
        ax[0].plot([q["rc"] for q in cur], [q["P_inf"] for q in cur], color=col, lw=1.4, label=y)
        ax[1].plot([q["rc"] for q in cur], [q["chi"] for q in cur], color=col, lw=1.4)
    for a in ax:
        a.set_xscale("log")
        a.axvspan(2, 80, color=GREY, alpha=0.08, lw=0)
        a.set_xlabel("brightness threshold r_c (nW/cm2/sr)")
    ax[0].set_ylabel("share of lit area in the largest cluster")
    ax[1].set_ylabel("mean cluster area, largest excluded (km2)")
    ax[1].set_yscale("log")
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    ax[0].set_title("Percolation of the lit network (shaded: pre-registered range)", loc="left", fontsize=9)
    fig.tight_layout()
    _save(fig, out, "ge1_u3_percolation")
    plt.close(fig)

    # ---- growth map 2013 -> 2020 (or first -> last available)
    yrs = sorted(int(y) for y in perc)
    a0, a1 = yrs[0], yrs[-1]
    c0 = np.load(os.path.join(citydir, f"composite_{a0}.npy"))
    c1 = np.load(os.path.join(citydir, f"composite_{a1}.npy"))
    from matplotlib.colors import TwoSlopeNorm
    d = np.log2((np.nan_to_num(c1) + 1) / (np.nan_to_num(c0) + 1))
    d[(np.nan_to_num(c1) < 2) & (np.nan_to_num(c0) < 2)] = np.nan
    fig, ax = plt.subplots(figsize=(6.2, 7.2))
    im = ax.imshow(d, extent=ext, cmap="RdBu_r", norm=TwoSlopeNorm(0, -2, 2), origin="upper")
    _boundaries(ax, cache, box, lw=0.6)
    fig.colorbar(im, ax=ax, shrink=0.6, label=f"log2 change in radiance, {a0} to {a1}")
    ax.set_xlabel("longitude (deg E)")
    ax.set_ylabel("latitude (deg N)")
    ax.set_title(f"Where lights grew, Jan-Apr {a0} to {a1}", loc="left", fontsize=9)
    fig.tight_layout()
    _save(fig, out, "ge1_map_city_growth")
    plt.close(fig)


def geojson(res, out):
    """settlements 2019 as GeoJSON points (GIS download)."""
    feats = []
    for r in res["settlements"]["2019_rc10"]:
        props = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("lat", "lon")}
        feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[round(r["lon"], 5), round(r["lat"], 5)]),
                          properties=props))
    g = dict(type="FeatureCollection", name="GE1 settlements 2019 (VIIRS, r_c = 10)", features=feats)
    with open(os.path.join(out, "ge1_settlements_2019.geojson"), "w") as f:
        json.dump(g, f)


def build(cache, monsoon_json, city_json, citydir, out):
    if monsoon_json and os.path.exists(monsoon_json):
        monsoon_figs(json.load(open(monsoon_json)), cache, out)
    if city_json and os.path.exists(city_json):
        r = json.load(open(city_json))
        city_figs(r, cache, citydir, out)
        geojson(r, out)
