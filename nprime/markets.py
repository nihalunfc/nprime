"""Study MK1: centralised and decentralised adaptation in markets and networks.

Pre-registration: docs/research/MARKETS_PREREG.md (committed before this code was run).
Data (public, GitHub): datasets/exchange-rates (Fed H.10 daily FX), coinmetrics/data (daily).

    python -m nprime.markets --cache DIR --out DIR [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import urllib.request

import numpy as np
import pandas as pd

from .monsoon import collective, mi_confusion

FX_URL = "https://raw.githubusercontent.com/datasets/exchange-rates/main/data/daily.csv"
CM_URL = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/{}.csv"
COINS = ["btc", "eth", "ltc", "xrp", "doge", "bch", "xmr", "usdt", "usdc", "dai"]

CODES = {"Australia": "AUD", "Brazil": "BRL", "Canada": "CAD", "China": "CNY", "Denmark": "DKK",
         "Euro": "EUR", "Hong Kong": "HKD", "India": "INR", "Japan": "JPY", "Malaysia": "MYR",
         "Mexico": "MXN", "New Zealand": "NZD", "Norway": "NOK", "Singapore": "SGD",
         "South Africa": "ZAR", "South Korea": "KRW", "Sweden": "SEK", "Switzerland": "CHF",
         "Taiwan": "TWD", "Thailand": "THB", "United Kingdom": "GBP", "Venezuela": "VES"}

PEGS = [  # id, series, controlled start, controlled end, break
    ("MXN94", "MXN", "1993-11-08", "1994-12-19", "1994-12-20"),
    ("THB97", "THB", "1990-01-01", "1997-07-01", "1997-07-02"),
    ("KRW97", "KRW", "1990-03-02", "1997-11-16", "1997-11-17"),
    ("BRL99", "BRL", "1995-03-06", "1999-01-12", "1999-01-13"),
    ("MYR05", "MYR", "1998-09-02", "2005-07-20", "2005-07-21"),
    ("CNY05", "CNY", "1995-01-01", "2005-07-20", "2005-07-21"),
    ("CNY15", "CNY", "2010-06-21", "2015-08-10", "2015-08-11"),
    ("CHF15", "EURCHF", "2011-09-06", "2015-01-14", "2015-01-15"),
    ("GBP92", "GBP", "1990-10-08", "1992-09-15", "1992-09-16"),
    ("SEK92", "SEK", "1991-05-17", "1992-11-18", "1992-11-19"),
    ("NOK92", "NOK", "1990-10-22", "1992-12-09", "1992-12-10"),
]
FLOATS = {"AUD": None, "CAD": None, "JPY": None, "NZD": None, "EUR": None,
          "GBP": ("1992-09-16", None), "SEK": ("1992-11-19", None), "NOK": ("1992-12-10", None),
          "CHF": "floor"}
FLOAT7 = ["AUD", "CAD", "JPY", "NZD", "GBP", "SEK", "CHF"]
MANAGED = ["HKD", "CNY", "SGD", "INR", "MYR", "TWD", "THB"]
CHF_FLOOR = ("2011-09-06", "2015-01-15")
SHOCKS = {"GFC08": "2008-09-15", "COVID20": "2020-03-09"}
TARGET = {"btc": 144, "bch": 144, "ltc": 576, "doge": 1440}
BPERIOD = {"btc": "2012-01-01", "ltc": "2013-01-01", "doge": "2015-01-01", "bch": "2020-11-16"}


# ------------------------------------------------------------------ data
def fetch(cache, log=print):
    os.makedirs(cache, exist_ok=True)
    jobs = [(FX_URL, "fx_daily.csv")] + [(CM_URL.format(c), f"cm_{c}.csv") for c in COINS]
    for url, name in jobs:
        p = os.path.join(cache, name)
        if not os.path.exists(p):
            for k in range(4):
                try:
                    urllib.request.urlretrieve(url, p)
                    break
                except Exception as e:  # pragma: no cover - network
                    log(f"retry {name}: {e}")
    return cache


def load_fx(cache):
    df = pd.read_csv(os.path.join(cache, "fx_daily.csv"))
    df = df[df["Exchange rate"] > 0]
    W = df.pivot_table(index="Date", columns="Country", values="Exchange rate", aggfunc="last")
    W.index = pd.to_datetime(W.index)
    W = W.rename(columns=CODES).sort_index()
    L = np.log(W)
    # orientation: every series = log USD price of the currency. The Euro is first set to USD per EUR
    # (the mirror quotes every currency per USD: 0.63 EUR per USD in 2008), then the registered rule applies.
    eur_flipped = bool(W["EUR"].loc["2008"].mean() < 1.0)
    if eur_flipped:
        L["EUR"] = -L["EUR"]
    r = L.diff()
    eur = r["EUR"].loc["1999-02-01":]
    flipped = []
    for c in L.columns:
        if c == "EUR":
            continue
        cc = pd.concat([eur, r[c].loc["1999-02-01":]], axis=1).dropna().corr().iloc[0, 1]
        if cc < 0:
            L[c] = -L[c]
            flipped.append(c)
    if eur_flipped:
        flipped.insert(0, "EUR")
    L["EURCHF"] = L["EUR"] - L["CHF"]   # log (CHF per EUR) = ln(USD/EUR) - ln(USD/CHF)
    return L, flipped


def series(L, c, start=None, end=None):
    s = L[c].dropna()
    return s.loc[start:end] if (start or end) else s


def rets(s):
    return s.diff().dropna()


def float_dates(c, s):
    spec = FLOATS[c]
    if spec == "floor":
        return s[(s.index < CHF_FLOOR[0]) | (s.index > CHF_FLOOR[1])]
    if spec is None:
        return s
    return s.loc[spec[0]:]


def load_cm(cache, c):
    df = pd.read_csv(os.path.join(cache, f"cm_{c}.csv"), low_memory=False)
    df["time"] = pd.to_datetime(df["time"].str[:10])
    return df.set_index("time")


# ------------------------------------------------------------------ Part F
def part_f(L, log=print):
    fl = {c: float_dates(c, series(L, c, "1993-01-01")) for c in FLOATS}
    # pooled 20-day absolute log moves of the float panel (registered) and max-within-20 (sensitivity)
    m20, mx20 = [], []
    for c, s in fl.items():
        v = s.values
        m20.append(np.abs(v[20:] - v[:-20]))
        # max |cum| over 1..20 from each start (use only float segments: gaps across the floor are skipped)
        idx = s.index
        st = np.arange(0, len(v) - 20, 5)
        for i in st:
            if (idx[i + 20] - idx[i]).days > 40:
                continue
            mx20.append(np.abs(v[i + 1:i + 21] - v[i]).max())
    m20 = np.concatenate(m20)
    q99, q99m = float(np.quantile(m20, 0.99)), float(np.quantile(mx20, 0.99))
    out = dict(float_q99_20d=q99, float_q99_max20=q99m, breaks=[])
    for pid, c, a, b, br in PEGS:
        s = series(L, c)
        ctrl = s.loc[a:b]
        after = s.loc[br:]
        r_ctrl = rets(ctrl)
        base = ctrl.iloc[-1]
        J = float(np.abs(after.iloc[:20].values - base).max())
        # lifecycle variance concentration
        life = pd.concat([ctrl, after.iloc[:251]])
        rl = rets(life).values
        k = max(1, math.ceil(0.01 * len(rl)))
        share = float(np.sort(rl ** 2)[::-1][:k].sum() / (rl ** 2).sum())
        # F3: SD in control vs float SD over same dates (floats in float status then)
        sds = []
        for f in FLOATS:
            fs = float_dates(f, series(L, f)).loc[a:b]
            if len(fs) > 50:
                sds.append(rets(fs).std())
        out["breaks"].append(dict(id=pid, series=c, n_ctrl=len(ctrl), sd_ctrl=float(r_ctrl.std()),
                                  float_sd_median=float(np.median(sds)), n_floats=len(sds),
                                  J=J, J_over_q99=J / q99, z=J / float(r_ctrl.std()),
                                  life_n=len(rl), top1_share=share))
    # float shares at matched lengths
    fshares = []
    for row in out["breaks"]:
        n = row["life_n"]
        for c, s in fl.items():
            r = rets(s).values
            for i in range(0, len(r) - n + 1, n):
                w = r[i:i + n]
                k = max(1, math.ceil(0.01 * n))
                fshares.append(np.sort(w ** 2)[::-1][:k].sum() / (w ** 2).sum())
    B = out["breaks"]
    nJ = sum(r["J"] > q99 for r in B)
    nJm = sum(r["J"] > q99m for r in B)
    life_med, float_med = float(np.median([r["top1_share"] for r in B])), float(np.median(fshares))
    n3 = sum(r["sd_ctrl"] < r["float_sd_median"] / 3 for r in B)
    out.update(F1=dict(n_exceed=int(nJ), n=len(B), passed=bool(nJ >= 8), n_exceed_max20=int(nJm)),
               F2=dict(life_median=life_med, float_median=float_med, ratio=life_med / float_med,
                       n_float_windows=len(fshares), passed=bool(life_med >= 2 * float_med)),
               F3=dict(n_calm=int(n3), passed=bool(n3 >= 10)))
    log(f"F1 {nJ}/11 breaks exceed float q99 {q99:.4f}; F2 ratio {life_med / float_med:.2f}; F3 {n3}/11")
    return out


def vol20(s):
    r = rets(s)
    return np.sqrt((r ** 2).rolling(20).mean()).dropna()


def halflife(v, t0, pre_n=250, post_n=120, cap=250):
    pre = v.loc[:t0].iloc[-pre_n - 1:-1]
    post = v.loc[t0:]
    if len(pre) < 100 or len(post) < post_n:
        return None
    lp = math.log(max(pre.median(), 1e-12))
    win = post.iloc[:post_n]
    ip = int(np.argmax(win.values))
    lpk = math.log(max(win.iloc[ip], 1e-12))
    half = 0.5 * (lp + lpk)
    lv = np.log(np.maximum(post.values[ip:], 1e-12))
    hit = np.where(lv <= half)[0]
    hl = int(hit[0]) if len(hit) else cap
    return dict(pre=float(math.exp(lp)), peak=float(math.exp(lpk)), peak_ratio=float(math.exp(lpk - lp)),
                peak_day=ip, halflife=min(hl, cap))


def part_f4(L, log=print):
    out = {}
    for sid, t in SHOCKS.items():
        rows = {}
        for grp, cs in (("float", list(FLOATS)), ("managed", MANAGED)):
            for c in cs:
                s = series(L, c)
                if grp == "float":
                    s = float_dates(c, s)
                h = halflife(vol20(s), t)
                if h:
                    rows[c] = dict(group=grp, **h)
        fm = float(np.median([v["halflife"] for v in rows.values() if v["group"] == "float"]))
        mm = float(np.median([v["halflife"] for v in rows.values() if v["group"] == "managed"]))
        out[sid] = dict(rows=rows, float_median=fm, managed_median=mm, passed=bool(fm <= mm),
                        float_peak_ratio=float(np.median([v["peak_ratio"] for v in rows.values() if v["group"] == "float"])),
                        managed_peak_ratio=float(np.median([v["peak_ratio"] for v in rows.values() if v["group"] == "managed"])))
        log(f"F4 {sid}: half-life float {fm} vs managed {mm}")
    out["passed"] = all(out[k]["passed"] for k in SHOCKS)
    return out


# ------------------------------------------------------------------ Part S
def episodes(d, start=0.01, end=0.0025, run=3):
    a = np.abs(d.values)
    eps, i = [], 0
    while i < len(a):
        if a[i] > start:
            j, calm = i, 0
            while j < len(a) and calm < run:
                calm = calm + 1 if a[j] < end else 0
                j += 1
            eps.append(dict(start=str(d.index[i].date()), days=int(j - run - i),
                            max_dev=float(a[i:j].max()), censored=bool(calm < run)))
            i = j
        else:
            i += 1
    return eps


def part_s(cache, log=print):
    D = {}
    for c in ("usdt", "usdc", "dai"):
        p = load_cm(cache, c)["PriceUSD"].dropna()
        D[c] = np.log(p.loc["2019-11-20":])
    out = {c: dict(mean_abs=float(D[c].abs().mean()), max_abs=float(D[c].abs().max()),
                   max_abs_date=str(D[c].abs().idxmax().date()), n=len(D[c])) for c in D}
    s1 = all(out["dai"]["mean_abs"] > out[c]["mean_abs"] for c in ("usdt", "usdc"))
    svb = {c: float(D[c].loc["2023-03-10":"2023-03-14"].abs().max()) for c in D}
    bt = {c: float(D[c].loc["2020-03-12":"2020-03-14"].max()) for c in D}
    btabs = {c: float(D[c].loc["2020-03-12":"2020-03-14"].abs().max()) for c in D}
    E = {c: episodes(D[c]) for c in D}
    dai_med = float(np.median([e["days"] for e in E["dai"]])) if E["dai"] else 0.0
    cen = [e["days"] for c in ("usdt", "usdc") for e in E[c]]
    cen_med = float(np.median(cen)) if cen else 0.0
    out.update(S1=dict(passed=bool(s1)),
               S2=dict(svb_max=svb, ratio=svb["dai"] / svb["usdc"], passed=bool(svb["dai"] >= 0.5 * svb["usdc"])),
               S3=dict(episodes=E, dai_median=dai_med, central_median=cen_med, passed=bool(dai_med > cen_med)),
               S4=dict(max_up=bt, max_abs=btabs,
                       passed=bool(bt["dai"] > math.log(1.02) and btabs["usdt"] < 0.01 and btabs["usdc"] < 0.01)))
    log(f"S1 {s1} mean|d| {[round(out[c]['mean_abs'], 5) for c in D]}; S2 ratio {out['S2']['ratio']:.2f}; "
        f"S3 dai {dai_med} vs {cen_med}; S4 {out['S4']['passed']}")
    return out, D


# ------------------------------------------------------------------ Part B
def part_b(cache, log=print):
    out = {}
    B = {}
    for c, tgt in TARGET.items():
        bc = load_cm(cache, c)["BlkCnt"].dropna()
        bc = bc[bc > 0].loc[BPERIOD[c]:]
        b = np.log(bc / tgt)
        B[c] = b
        x, y = b.values[:-1], b.values[1:]
        A = np.c_[np.ones_like(x), x]
        co = np.linalg.lstsq(A, y, rcond=None)[0]
        phi = float(co[1])
        tau = float(-1 / math.log(phi)) if 0 < phi < 1 else float("inf")
        out[c] = dict(phi=phi, tau=tau, mean_b=float(b.mean()), sd_b=float(b.std()), n=len(b))
    t = {c: out[c]["tau"] for c in TARGET}
    out["B1"] = dict(passed=bool(t["btc"] > t["ltc"] > max(t["doge"], t["bch"])))
    out["B2"] = dict(passed=bool(5 <= t["btc"] <= 30 and 1.5 <= t["ltc"] <= 10 and t["doge"] < 1.5 and t["bch"] < 1.5))
    bc = load_cm(cache, "btc")["BlkCnt"].dropna()
    m7 = bc.rolling(7).mean().loc["2021-05-13":"2021-07-31"]
    tmin = m7.idxmin()
    after = bc.rolling(7).mean().loc[tmin:]
    rec = after[(after - 144).abs() <= 0.05 * 144]
    rec_days = int((rec.index[0] - tmin).days) if len(rec) else None
    out["B3"] = dict(min7=float(m7.min()), min_date=str(tmin.date()), recover_days=rec_days,
                     passed=bool(m7.min() < 115 and rec_days is not None and rec_days <= 45))
    log(f"B taus {', '.join(f'{c} {v:.2f}' for c, v in t.items())}; B3 min {m7.min():.1f} on {tmin.date()} rec {rec_days} d")
    return out, B


# ------------------------------------------------------------------ Part C
def windows_C(R, rng, n=250):
    R = R.dropna()
    rows = []
    for i in range(0, len(R) - n + 1, n):
        w = R.iloc[i:i + n]
        X = ((w - w.mean()) / w.std()).values.T
        c = collective(X, rng)
        rows.append(dict(start=str(w.index[0].date()), end=str(w.index[-1].date()), N=X.shape[0], **c))
    return rows


def part_c(L, cache, rng, log=print):
    fr = pd.concat({c: rets(float_dates(c, series(L, c, "1999-01-01"))) for c in FLOATS}, axis=1)
    c1 = windows_C(fr, rng)
    p1 = np.mean([w["C"] >= 1 for w in c1])
    # crypto
    P = pd.concat({c: load_cm(cache, c)["PriceUSD"] for c in ["btc", "eth", "ltc", "xrp", "doge", "bch", "xmr"]}, axis=1)
    cr = np.log(P).diff()
    late = windows_C(cr.loc["2018-01-01":], rng)
    early_cols = ["btc", "ltc", "xrp", "doge", "xmr"]
    early = windows_C(cr.loc["2015-01-01":"2015-12-31", early_cols], rng, n=200) + \
        windows_C(cr.loc["2016-01-01":"2016-12-31", early_cols + ["eth"]], rng, n=200)
    p2 = np.mean([w["C"] >= 1 for w in late])
    c2 = bool(p2 >= 0.8 and all(w["C"] < 1 for w in early))
    # managed vs float subset, 2010-2026, same windows
    both = pd.concat({**{f"F_{c}": rets(float_dates(c, series(L, c, "2010-01-01"))) for c in FLOAT7},
                      **{f"M_{c}": rets(series(L, c, "2010-01-01")) for c in MANAGED}}, axis=1).dropna()
    pairs = []
    for i in range(0, len(both) - 250 + 1, 250):
        w = both.iloc[i:i + 250]
        Z = (w - w.mean()) / w.std()
        cf = collective(Z[[f"F_{c}" for c in FLOAT7]].values.T, rng)
        cm = collective(Z[[f"M_{c}" for c in MANAGED]].values.T, rng)
        pairs.append(dict(start=str(w.index[0].date()), C_float=cf["C"], C_managed=cm["C"],
                          G_float=cf["G"], G_managed=cm["G"]))
    p3 = np.mean([p["C_managed"] < p["C_float"] for p in pairs])
    # C4 crisis windows
    med = float(np.median([w["C"] for w in c1]))
    crisis = {}
    for sid, t in SHOCKS.items():
        hit = [w for w in c1 if w["start"] <= t <= w["end"]]
        crisis[sid] = hit[0] if hit else None
    c4 = all(crisis[k] is not None and crisis[k]["C"] > med for k in SHOCKS)
    log(f"C1 {p1:.2f} of {len(c1)} windows >= 1 nat; C2 late {p2:.2f}, early {[round(w['C'], 2) for w in early]}; "
        f"C3 {p3:.2f}; C4 {c4}")
    return dict(C1=dict(windows=c1, frac=float(p1), passed=bool(p1 >= 0.8)),
                C2=dict(late=late, early=early, frac_late=float(p2), passed=c2),
                C3=dict(pairs=pairs, frac=float(p3), passed=bool(p3 >= 0.8)),
                C4=dict(median=med, crisis=crisis, passed=bool(c4)))


# ------------------------------------------------------------------ Part T
def features(level, t0, ndays=120):
    """level: series (log price or deviation) ; returns (ndays, 4) features from t0 on."""
    r = level.diff()
    v5 = np.sqrt((r ** 2).rolling(5).mean())
    v20 = np.sqrt((r ** 2).rolling(20).mean())
    pre = level.loc[:t0]
    base = pre.iloc[-2] if len(pre) > 1 else level.iloc[0]
    post = level.loc[t0:].index[:ndays]
    if len(post) < ndays:
        return None
    F = np.c_[np.abs(r.loc[post].values), np.log(v5.loc[post].values + 1e-9),
              np.log(v20.loc[post].values + 1e-9), level.loc[post].values - base]
    return F


def lnNT(F, rng, K=6, nperm=50):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    n = F.shape[0] // K
    lab = np.repeat(np.arange(K), n)
    F = F[:K * n]
    half = np.tile(np.r_[np.zeros(n // 2, bool), np.ones(n - n // 2, bool)], K)
    M = np.zeros((K, K))
    preds, labs = [], []
    for tr in (~half, half):
        te = ~tr
        clf = LDA(solver="lsqr", shrinkage="auto").fit(F[tr], lab[tr])
        p = clf.predict(F[te])
        np.add.at(M, (lab[te], p), 1)
        preds.append(p)
        labs.append(lab[te])
    I = mi_confusion(M)
    pr, lb = np.concatenate(preds), np.concatenate(labs)
    perm = []
    for _ in range(nperm):
        lp = rng.permutation(lb)
        Mp = np.zeros((K, K))
        np.add.at(Mp, (lp, pr), 1)
        perm.append(mi_confusion(Mp))
    return float(I - np.mean(perm)), float(I)


def recovery_len(x, t0, cap=250, tol=0.25):
    """days until x (a positive activity measure) is back within tol of its pre-shock median."""
    pre = x.loc[:t0].iloc[-251:-1]
    if len(pre) < 30:
        pre = x.loc[:t0].iloc[:-1]
    lv = float(pre.median())
    post = x.loc[t0:]
    # start from the peak within 60 days
    ip = int(np.argmax(np.abs(post.values[:60] - lv)))
    ok = np.where(np.abs(post.values[ip:] - lv) <= tol * max(abs(lv), 1e-9))[0]
    return int(min(ip + ok[0], cap)) if len(ok) else cap


def part_t(L, D, B, rng, s_out, log=print):
    eps = []
    for pid, c, a, b, br in PEGS:
        s = series(L, c)
        eps.append(("peg", pid, s, br, vol20(s)))
    for sid, t in SHOCKS.items():
        for c in FLOATS:
            s = float_dates(c, series(L, c))
            eps.append(("float", f"{c}_{sid}", s, t, vol20(s)))
    for c in ("usdt", "usdc", "dai"):
        for e in s_out["S3"]["episodes"][c]:
            d = D[c]
            ad = d.abs().rolling(5).mean().dropna()
            eps.append(("stable", f"{c}_{e['start']}", d, e["start"], ad))
    b = B["btc"]
    eps.append(("pow", "BTC_2021", b, "2021-05-13", b.abs().rolling(7).mean().dropna()))
    rows = []
    for kind, eid, lev, t0, act in eps:
        F = features(lev, pd.Timestamp(t0))
        if F is None or not np.isfinite(F).all():
            continue
        if kind == "stable":
            Lrec = next(e["days"] for e in s_out["S3"]["episodes"][eid.split("_")[0]] if e["start"] == t0)
        else:
            Lrec = recovery_len(act, pd.Timestamp(t0))
        ln, Iraw = lnNT(F, rng)
        rows.append(dict(kind=kind, id=eid, t0=str(t0), L=Lrec, lnNT=ln, I_raw=Iraw))
    from scipy.stats import spearmanr
    sp = spearmanr([r["L"] for r in rows], [r["lnNT"] for r in rows])
    by = {}
    for k in ("peg", "float", "stable", "pow"):
        sub = [r for r in rows if r["kind"] == k]
        if len(sub) >= 4:
            s2 = spearmanr([r["L"] for r in sub], [r["lnNT"] for r in sub])
            by[k] = dict(rho=float(s2.statistic), p=float(s2.pvalue), n=len(sub))
    log(f"T1 Spearman {sp.statistic:.2f} (p {sp.pvalue:.3g}, n {len(rows)})")
    return dict(rows=rows, rho=float(sp.statistic), p=float(sp.pvalue), n=len(rows), by_kind=by,
                passed=bool(sp.statistic >= 0.5))


# ------------------------------------------------------------------ post hoc (labelled exploratory)
def posthoc(B, C, log=print):
    """Not registered. (1) Block-rate memory with Poisson counting noise removed: a daily count of
    n blocks has var(ln n) ~ 1/n, which is white and hides the rule's memory. (2) One-nat fractions
    under the Gaussian grade instead of the plug-in estimator."""
    out = {}
    for c, b in B.items():
        tgt = TARGET[c]
        v = b.values
        lam = tgt * np.exp(v.mean())
        var_sig = v.var() - 1.0 / lam
        ac1 = float(np.mean((v[1:] - v.mean()) * (v[:-1] - v.mean())))
        phi = ac1 / var_sig if var_sig > 0 else float("nan")
        # weekly means (noise / 7)
        w = b.resample("7D").mean().dropna().values
        x, y = w[:-1], w[1:]
        pw = float(np.corrcoef(x, y)[0, 1])
        out[c] = dict(noise_var=1.0 / lam, total_var=float(v.var()), signal_share=float(var_sig / v.var()),
                      phi_corrected=float(phi), tau_corrected=float(-1 / math.log(phi)) if 0 < phi < 1 else None,
                      phi_weekly=pw, tau_weekly_days=float(-7 / math.log(pw)) if 0 < pw < 1 else None)
    out["gauss_frac_C1"] = float(np.mean([w["G"] >= 1 for w in C["C1"]["windows"]]))
    out["gauss_frac_C2_late"] = float(np.mean([w["G"] >= 1 for w in C["C2"]["late"]]))
    out["gauss_C2_early"] = [w["G"] for w in C["C2"]["early"]]
    out["gauss_frac_C3"] = float(np.mean([p["G_managed"] < p["G_float"] for p in C["C3"]["pairs"]]))
    log("post hoc: " + "; ".join(f"{c} tau_corr {out[c]['tau_corrected']} weekly {out[c]['tau_weekly_days']}" for c in B)
        + f"; Gaussian one-nat fractions C1 {out['gauss_frac_C1']:.2f} C2 {out['gauss_frac_C2_late']:.2f} C3 {out['gauss_frac_C3']:.2f}")
    return out


# ------------------------------------------------------------------ main
def run(cache, out="markets", seed=0, log=print):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    fetch(cache, log)
    L, flipped = load_fx(cache)
    log(f"FX series inverted to USD price: {flipped}")
    F = part_f(L, log)
    F4 = part_f4(L, log)
    S, D = part_s(cache, log)
    Bo, B = part_b(cache, log)
    C = part_c(L, cache, rng, log)
    T = part_t(L, D, B, rng, S, log)
    PH = posthoc(B, C, log)
    verdict = {"F1": F["F1"]["passed"], "F2": F["F2"]["passed"], "F3": F["F3"]["passed"], "F4": F4["passed"],
               "S1": S["S1"]["passed"], "S2": S["S2"]["passed"], "S3": S["S3"]["passed"], "S4": S["S4"]["passed"],
               "B1": Bo["B1"]["passed"], "B2": Bo["B2"]["passed"], "B3": Bo["B3"]["passed"],
               "C1": C["C1"]["passed"], "C2": C["C2"]["passed"], "C3": C["C3"]["passed"], "C4": C["C4"]["passed"],
               "T1": T["passed"]}
    res = dict(study="MK1", seed=seed, flipped=flipped, F=F, F4=F4, S=S, B=Bo, C=C, T=T, posthoc=PH, verdict=verdict,
               passed=int(sum(verdict.values())), total=len(verdict))
    with open(os.path.join(out, "MK1_markets.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    log(f"passed {res['passed']}/{res['total']}: {verdict}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="mk_cache")
    ap.add_argument("--out", default="markets")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    run(a.cache, a.out, a.seed)


if __name__ == "__main__":
    main()
