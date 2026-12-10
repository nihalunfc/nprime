"""Data access for study GE1 (monsoon and town-to-city emergence).

Rainfall: NOAA CDR PERSIANN-CDR v01r01 daily 0.25 deg, public AWS bucket.
Night lights: VIIRS DNB nightly gridded granules (+ M15, lunar illuminance),
public AWS bucket `globalnightlight` (EOG / World Bank "Light Every Night").
Boundaries: DataMeet `datameet/maps` on GitHub.

Nothing here is committed to the repo: everything goes to a cache directory.
"""
from __future__ import annotations
import datetime as dt
import json
import os
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import threading

import numpy as np

_NC_LOCK = threading.Lock()

PERSIANN = "https://noaa-cdr-precip-persiann-pds.s3.amazonaws.com/"
NIGHT = "https://globalnightlight.s3.amazonaws.com/"
DATAMEET = "https://raw.githubusercontent.com/datameet/maps/master/"

# rainfall box (degrees): 6-37 N, 68-98 E on the 0.25 grid
LAT0, LAT1, LON0, LON1 = 6.0, 37.0, 68.0, 98.0
# night-light window W
W = (74.5, 8.0, 78.5, 13.0)  # lon0, lat0, lon1, lat1
YEARS_RAIN = range(1983, 2026)
YEARS_LIGHT = range(2013, 2021)
MOON_MAX = 0.0005   # lux
BT_MIN = 288.0      # K


def _get(url, timeout=120, tries=5):
    last = None
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=timeout).read()
        except Exception as e:  # network hiccup: retry with backoff
            last = e
            import time
            time.sleep(2 ** k)
    raise last


def s3_list(base, prefix):
    keys, marker = [], ""
    while True:
        x = _get(f"{base}?prefix={prefix}&max-keys=1000&marker={marker}").decode()
        k = re.findall(r"<Key>([^<]*)</Key>", x)
        keys += k
        if "<IsTruncated>true" not in x or not k:
            return keys
        marker = k[-1]


# ---------------------------------------------------------------- rainfall
def rain_grid():
    lats = np.arange(LAT0 + 0.125, LAT1, 0.25)
    lons = np.arange(LON0 + 0.125, LON1, 0.25)
    return lats, lons


def _rain_day(key, tmp):
    import netCDF4
    path = os.path.join(tmp, os.path.basename(key))
    with open(path, "wb") as f:
        f.write(_get(PERSIANN + key))
    with _NC_LOCK, netCDF4.Dataset(path) as d:
        lat = np.asarray(d["lat"][:])
        lon = np.asarray(d["lon"][:])
        v = np.asarray(d["precipitation"][0, :, :], dtype=np.float32)  # (lon, lat)
    os.remove(path)
    li = (lon > LON0) & (lon < LON1)
    la = (lat > LAT0) & (lat < LAT1)
    a = v[np.ix_(li, la)].T  # (lat, lon), lat descending
    a = a[::-1]               # ascending latitude
    a[a < 0] = np.nan
    return a


def fetch_rain(cache, years=YEARS_RAIN, workers=32, log=print):
    """cache/persiann/<year>.npy: (days Mar1..Oct31, lat, lon) float32 mm/day."""
    out = os.path.join(cache, "persiann")
    tmp = os.path.join(cache, "tmp")
    os.makedirs(out, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    for y in years:
        f = os.path.join(out, f"{y}.npy")
        if os.path.exists(f):
            continue
        keys = [k for k in s3_list(PERSIANN, f"data/{y}/") if k.endswith(".nc")]
        bydate = {}
        for k in keys:
            m = re.search(r"_(\d{8})_c", k)
            bydate[m.group(1)] = k
        days = [dt.date(y, 3, 1) + dt.timedelta(i) for i in range(245)]
        want = [bydate.get(d.strftime("%Y%m%d")) for d in days]
        with ThreadPoolExecutor(workers) as ex:
            arr = list(ex.map(lambda k: _rain_day(k, tmp) if k else None, want))
        shape = next(a.shape for a in arr if a is not None)
        A = np.stack([a if a is not None else np.full(shape, np.nan, np.float32) for a in arr])
        np.save(f, A.astype(np.float32))
        log(f"rain {y}: {sum(a is None for a in arr)} missing days")
    return out


# ---------------------------------------------------------------- boundaries
def fetch_boundaries(cache):
    out = os.path.join(cache, "boundaries")
    os.makedirs(out, exist_ok=True)
    for p in ["Country/india-soi.geojson", "States/Admin2.shp", "States/Admin2.shx",
              "States/Admin2.dbf", "States/Admin2.prj"]:
        f = os.path.join(out, os.path.basename(p))
        if not os.path.exists(f):
            with open(f, "wb") as fh:
                fh.write(_get(DATAMEET + p))
    return out


def india_outline(cache):
    """shapely geometry of the Survey of India outline."""
    from shapely.geometry import shape
    from shapely.ops import unary_union
    g = json.load(open(os.path.join(fetch_boundaries(cache), "india-soi.geojson")))
    return unary_union([shape(f["geometry"]) for f in g["features"]])


def states(cache):
    """dict state name -> shapely geometry (DataMeet Admin2)."""
    import shapefile  # pyshp
    from shapely.geometry import shape
    d = fetch_boundaries(cache)
    r = shapefile.Reader(os.path.join(d, "Admin2.shp"))
    names = [f[0] for f in r.fields[1:]]
    i = names.index("ST_NM") if "ST_NM" in names else 0
    return {rec.record[i]: shape(rec.shape.__geo_interface__) for rec in r.shapeRecords()}


# ---------------------------------------------------------------- night lights
def bt_m15(rad):
    """Brightness temperature (K) from M15 radiance (W m-2 sr-1 um-1)."""
    c1, c2, lam = 1.191042e8, 1.4387752e4, 10.763
    with np.errstate(invalid="ignore", divide="ignore"):
        return c2 / (lam * np.log1p(c1 / (lam ** 5 * rad)))


def _month_granules(ym):
    """list of (base id, {'dnb','m15','li'} keys) starting 19:30-21:00 UTC."""
    keys = s3_list(NIGHT, f"npp_{ym}/") or s3_list(NIGHT, f"{ym}/")   # 2017+ / 2012-2016 layouts
    g = {}
    for k in keys:
        m = re.search(r"(npp_d(\d{8})_t(\d{4})\d+_e\d+_b\d+)", k)
        if not m or not k.endswith(".tif"):
            continue
        hhmm = int(m.group(3))
        if not (1930 <= hhmm <= 2100):
            continue
        base = m.group(1)
        kind = ("dnb" if "SVDNB" in k else "m15" if "SVM15" in k
                else "li" if k.endswith(".li.co.tif") else None)
        if kind:
            g.setdefault(base, {})[kind] = k
    return [(b, v) for b, v in sorted(g.items()) if "dnb" in v and "m15" in v]


def _read_window(key, shape=None):
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open("/vsicurl/" + NIGHT + key) as r:
        w = from_bounds(*W, r.transform)
        a = r.read(1, window=w, boundless=True, fill_value=np.nan,
                   out_shape=shape).astype(np.float32)
    return a


def _granule(item):
    base, k = item
    for tries in range(4):
        try:
            dnb = _read_window(k["dnb"])
            shp = dnb.shape
            m15 = _read_window(k["m15"], shp)
            if "li" in k:
                li = _read_window(k["li"], shp)
            else:   # amendment A2: no lunar band (2017 reprocessing) -> computed moon state
                m = re.search(r"d(\d{8})_t(\d{4})", base)
                when = dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M")
                li = np.zeros_like(dnb) if moon_free(when) else np.ones_like(dnb)
            break
        except Exception:
            import time
            time.sleep(2 ** tries)
    else:
        return base, None
    ok = (np.isfinite(dnb) & (dnb > -900) & np.isfinite(li) & (li >= 0)
          & (li <= MOON_MAX) & (bt_m15(m15) >= BT_MIN))
    dnb[~ok] = np.nan
    if not ok.any():
        return base, None
    return base, dnb


def fetch_lights(cache, years=YEARS_LIGHT, workers=24, log=print):
    """cache/viirs/<year>.npy (nights, 1200, 960) float16 valid radiance (nan = invalid),
    cache/viirs/<year>_nights.json night list."""
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
    out = os.path.join(cache, "viirs")
    os.makedirs(out, exist_ok=True)
    for y in years:
        f = os.path.join(out, f"{y}.npy")
        if os.path.exists(f):
            continue
        items = []
        for mth in range(1, 5):
            items += _month_granules(f"{y}{mth:02d}")
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(_granule, items))
        nights = {}
        for base, a in res:
            if a is None:
                continue
            d = base[5:13]
            if d in nights:
                b = nights[d]
                nights[d] = np.where(np.isnan(b), a, np.where(np.isnan(a), b, np.fmax(a, b) * 0 + (a + b) / 2))
            else:
                nights[d] = a
        ds = sorted(nights)
        A = np.stack([nights[d] for d in ds]).astype(np.float16) if ds else np.zeros((0, 1200, 960), np.float16)
        np.save(f, A)
        json.dump(ds, open(os.path.join(out, f"{y}_nights.json"), "w"))
        log(f"lights {y}: {len(items)} granules, {len(ds)} nights with valid pixels")
    return out


# ---------------------------------------------------------------- moon (for granules without the li band)
def moon_state(when, lat, lon):
    """Low-precision lunar altitude (deg) and illuminated fraction (the 'suncalc' algorithm).
    `when` is a UTC datetime."""
    import math
    rad = math.pi / 180
    d = (when - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    e = rad * 23.4397

    def radec(l, b):
        ra = math.atan2(math.sin(l) * math.cos(e) - math.tan(b) * math.sin(e), math.cos(l))
        dec = math.asin(math.sin(b) * math.cos(e) + math.cos(b) * math.sin(e) * math.sin(l))
        return ra, dec
    L = rad * (218.316 + 13.176396 * d)
    M = rad * (134.963 + 13.064993 * d)
    F = rad * (93.272 + 13.229350 * d)
    l = L + rad * 6.289 * math.sin(M)
    b = rad * 5.128 * math.sin(F)
    mdist = 385001 - 20905 * math.cos(M)
    mra, mdec = radec(l, b)
    Ms = rad * (357.5291 + 0.98560028 * d)
    C = rad * (1.9148 * math.sin(Ms) + 0.02 * math.sin(2 * Ms) + 0.0003 * math.sin(3 * Ms))
    Ls = Ms + C + rad * 102.9372 + math.pi
    sra, sdec = radec(Ls, 0.0)
    H = rad * (280.16 + 360.9856235 * d) + rad * lon - mra
    phi = rad * lat
    alt = math.asin(math.sin(phi) * math.sin(mdec) + math.cos(phi) * math.cos(mdec) * math.cos(H))
    ph = math.acos(math.sin(sdec) * math.sin(mdec) + math.cos(sdec) * math.cos(mdec) * math.cos(sra - mra))
    sd = 149598000.0
    inc = math.atan2(sd * math.sin(ph), mdist - sd * math.cos(ph))
    return alt / rad, (1 + math.cos(inc)) / 2


def moon_free(when, lat=10.5, lon=76.5):
    """Amendment A2 rule for granules without the lunar-illuminance band: moon below the horizon
    (altitude < -1 deg) or illuminated fraction < 0.05."""
    alt, fr = moon_state(when, lat, lon)
    return alt < -1.0 or fr < 0.05
