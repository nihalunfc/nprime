"""Collect every GB1 number into one JSON (docs/results/GB1_goldbach.json)."""
import json, math, os, numpy as np
from nprime.goldbach import *
OUT = {}
def zscores(Gw, Hw):
    idx = np.arange(Gw.size); c = np.polyfit(idx, Gw / Hw, 1)
    mu = np.polyval(c, idx) * Hw
    return (Gw - mu) / np.sqrt(mu)
def Tn(h):  # pair singular series for gap 2h, normalised to mean 1 over even gaps
    v = C2
    for p in primes_between(3, h + 1):
        if h % p == 0: v *= (p - 1) / (p - 2)
    return v
H = 60
T = np.array([Tn(h) for h in range(1, H + 1)])
def window_stats(G, HL, label, x):
    B = G.size; nb = 8
    zs = [zscores(G[k*B//nb:(k+1)*B//nb], HL[k*B//nb:(k+1)*B//nb]) for k in range(nb)]
    Fb = [float(z.var()) for z in zs]
    z = np.concatenate(zs); n = B - H
    rho = np.array([np.corrcoef(z[:n], z[h:h + n])[0, 1] for h in range(1, H + 1)])
    beta, alpha = np.polyfit(T - 1, rho, 1)
    return {"label": label, "x": float(x), "n_values": int(B),
            "mean_ratio": float((G / HL).mean()), "sd_ratio": float((G / HL).std()),
            "F": float(np.mean(Fb)), "F_se": float(np.std(Fb) / math.sqrt(nb)),
            "rho": rho.tolist(), "beta": float(beta), "alpha": float(alpha),
            "pearson": float(np.corrcoef(rho, T - 1)[0, 1])}
G = np.load("G_4e8.npy").astype(float); HL = np.load("HL_4e8.npy")
nmax = G.size - 1
# T1
t1 = []
two_n = 2.0 * np.arange(nmax + 1)
S = HL / np.where(two_n > 6, 1, 1)
for k in range(4, 9):
    lo, hi = 10**k // 2, min(10**(k + 1) // 2, nmax + 1)
    rr = G[lo:hi] / HL[lo:hi]
    t1.append({"decade": f"[1e{k},1e{k+1})" if k < 8 else "[1e8,4e8]", "mean_ratio": float(rr.mean()),
               "sd_ratio": float(rr.std()), "min_ratio": float(rr.min()), "max_ratio": float(rr.max())})
OUT["T1"] = t1
# windows
wins = []
Gr = np.load("Gr.npy").astype(float); Er = np.load("Er.npy").astype(float)
rand = []
for x in np.geomspace(1e5, 3.6e8, 14):
    lo = int(x) // 2; W = int(min(2_000_000, x / 20)); W -= W % 8
    wins.append(window_stats(G[lo:lo + W + H], HL[lo:lo + W + H], "table", x))
    if x < 1.9e8:
        r = window_stats(Gr[lo:lo + W + H], Er[lo:lo + W + H], "random_z13", x)
        rand.append({k: r[k] for k in ("x", "F", "F_se", "beta", "alpha", "pearson")})
del Gr, Er
for x in (10**9, 10**10):
    if os.path.exists(f"W_{x}.npy"):
        Gw = np.load(f"W_{x}.npy").astype(float)
        wins.append(window_stats(Gw, hl_window(x, Gw.size), "window", x))
OUT["windows"] = wins; OUT["random_model_z13"] = rand; OUT["T_norm"] = T.tolist()
# fits: F(x), beta(x)
lx = np.array([w["x"] for w in wins]); F = np.array([w["F"] for w in wins]); be = np.array([w["beta"] for w in wins])
L = np.log(lx)
fits = {}
m = lx >= 1e6
for name, X in (("1/lnx", 1 / L), ("lnlnx/lnx", np.log(L) / L), ("1/sqrt(lnx)", 1 / np.sqrt(L))):
    A = np.vstack([np.ones(m.sum()), X[m]]).T
    coef, res, *_ = np.linalg.lstsq(A, F[m], rcond=None)
    pred = A @ coef
    fits["F~a+b*" + name] = {"a": float(coef[0]), "b": float(coef[1]),
                             "rms": float(np.sqrt(np.mean((pred - F[m]) ** 2)))}
A = np.vstack([np.ones(m.sum()), np.log(L[m])]).T
coef, *_ = np.linalg.lstsq(A, np.log(F[m]), rcond=None)
fits["F~c*(lnx)^g"] = {"c": float(np.exp(coef[0])), "g": float(coef[1]),
                       "rms": float(np.sqrt(np.mean((np.exp(A @ coef) - F[m]) ** 2)))}
coef, *_ = np.linalg.lstsq(A, np.log(be[m]), rcond=None)
fits["beta~c*(lnx)^g"] = {"c": float(np.exp(coef[0])), "g": float(coef[1])}
fits["beta*lnx"] = (be * L).tolist()
OUT["fits"] = fits
# T4 / T5 from analyse3
o3 = json.load(open("gb_out3.json"))
OUT["T4"] = {"records": o3["records"], "decades": o3["decades"], "model": o3["T4_model"]}
OUT["T5"] = json.load(open("gb_t5.json"))
OUT["Fy"] = {X: json.load(open(f"gb_fy_{X}.json")) for X in ("1e7", "1e8", "1e9")}
OUT["Fy_random_z13"] = {"1e8": json.load(open("gb_fy_rand_1e8.json"))}
D = [(float(X), r["y"], r["F"]) for X, v in OUT["Fy"].items() for r in v]
X_, y_, F_ = map(np.array, zip(*D)); u = np.log(y_) / np.log(X_)
c = np.polyfit(u, F_, 1)
OUT["Fy_fit"] = {"form": "F = A - kappa * ln(y)/ln(X)", "A": float(c[1]), "kappa": float(-c[0]),
                 "rms": float(np.sqrt(np.mean((np.polyval(c, u) - F_) ** 2))),
                 "per_height_slope_times_lnX": {X: float(np.polyfit(np.log([r["y"] for r in v]), [r["F"] for r in v], 1)[0] * math.log(float(X))) for X, v in OUT["Fy"].items()}}
OUT["T4"]["model2"] = json.load(open("gb_t4.json"))
OUT["zsweep_1e8"] = {"3": 0.6879, "7": 0.7122, "13": 0.6666, "31": 0.6605, "97": 0.5848}
OUT["zsweep_note"] = "across-n Fano factor of one draw of the sieved random model at 2n ~ 1e8 (window of 1e6 values); z = largest sieving prime"
if False:
    zs = json.load(open("gb_zsweep2.json"))
    OUT["zsweep"] = zs
    OUT["zsweep_1e8"] = {z: [f for s_, x, f in v["across_n"] if x == 1e8][0] for z, v in zs.items()}
    a2 = json.load(open("gb_zsweep.json")) if os.path.exists("gb_zsweep.json") else {}
json.dump(OUT, open("GB1_goldbach.json", "w"), indent=1)
for w in wins: print(w["label"], "%.3g" % w["x"], "F %.4f" % w["F"], "beta %.4f alpha %.5f r %.3f" % (w["beta"], w["alpha"], w["pearson"]), "ratio %.6f" % w["mean_ratio"])
print(rand)
print(json.dumps({k: v for k, v in fits.items() if k != "beta*lnx"}, indent=1))
print("beta*lnx", fits["beta*lnx"])
