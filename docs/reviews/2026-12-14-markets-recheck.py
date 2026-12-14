# Independent recheck of MK1 headline numbers (plain numpy/csv, no nprime code)
import csv, math, numpy as np, datetime as dt, json, sys
cache = sys.argv[1]
fx = {}
for r in csv.DictReader(open(f"{cache}/fx_daily.csv")):
    v = r["Exchange rate"]
    if v and float(v) > 0: fx.setdefault(r["Country"], []).append((r["Date"], -math.log(float(v))))
def ser(c): return sorted(fx[c])
def after(s, d): return [x for x in s if x[0] >= d]
def before(s, d): return [x for x in s if x[0] < d]
out = {}
for name, c, br in [("MXN94","Mexico","1994-12-20"),("KRW97","South Korea","1997-11-17"),("THB97","Thailand","1997-07-02"),("CNY05","China","2005-07-21")]:
    s = ser(c); base = before(s, br)[-1][1]; a = after(s, br)[:20]
    out[name] = max(abs(v - base) for _, v in a)
# EUR/CHF
eu = dict(ser("Euro")); ch = dict(ser("Switzerland"))
ec = sorted((d, -eu[d] + ch[d]) for d in eu if d in ch)   # ln(USD/EUR) - ln(USD/CHF); stored values are -ln(x per USD)
# careful: stored = ln(USD price); eu stored = -ln(EUR per USD) = ln(USD per EUR)
ec = sorted((d, eu[d] - ch[d]) for d in eu if d in ch)
base = before(ec, "2015-01-15")[-1][1]
out["CHF15"] = max(abs(v - base) for _, v in after(ec, "2015-01-15")[:20])
# stablecoins
def cm(c, col):
    rows = {}
    for r in csv.DictReader(open(f"{cache}/cm_{c}.csv")):
        if r.get(col): rows[r["time"][:10]] = float(r[col])
    return rows
for c in ("usdt","usdc","dai"):
    p = cm(c, "PriceUSD"); d = [abs(math.log(v)) for k, v in p.items() if k >= "2019-11-20"]
    out[f"{c}_mean_abs"] = float(np.mean(d))
    out[f"{c}_svb"] = max(abs(math.log(v)) for k, v in p.items() if "2023-03-10" <= k <= "2023-03-14")
# BTC 2021
b = cm("btc", "BlkCnt"); ks = sorted(b)
m7 = {ks[i]: np.mean([b[k] for k in ks[i-6:i+1]]) for i in range(6, len(ks))}
win = {k: v for k, v in m7.items() if "2021-05-13" <= k <= "2021-07-31"}
kmin = min(win, key=win.get); out["btc_min7"] = win[kmin]; out["btc_min_date"] = kmin
rec = [k for k in sorted(m7) if k >= kmin and abs(m7[k] - 144) <= 7.2][0]
out["btc_recover_days"] = (dt.date.fromisoformat(rec) - dt.date.fromisoformat(kmin)).days
# noise-corrected memory
x = np.array([math.log(b[k] / 144) for k in ks if k >= "2012-01-01" and b[k] > 0])
lam = 144 * math.exp(x.mean()); xc = x - x.mean()
phi = np.mean(xc[1:] * xc[:-1]) / (x.var() - 1 / lam); out["btc_tau_corr"] = -1 / math.log(phi)
print(json.dumps(out, indent=1))
