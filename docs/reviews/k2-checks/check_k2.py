"""Second, independent checks of study K2 (run: python docs/reviews/k2-checks/check_k2.py)."""
import json, math
import numpy as np
from nprime.archives import fit_increments
from nprime.archives_theory import time_count

out = {}
rng = np.random.default_rng(7)
# 1. Monte Carlo estimate of I(t; t_hat), counted-layer regime, independent of the exact code
T, q = 10000, 0.1
n = 200000
t = rng.integers(1, T + 1, n).astype(float)
th = t + np.sqrt(q * t) * rng.standard_normal(n)
grid = np.arange(1, T + 1, dtype=float)
sig = np.sqrt(q * grid)
def logpost(x):  # log p(t_hat = x) by direct mixture over all T years (continuous density)
    z = (x[:, None] - grid[None, :]) / sig[None, :]
    return np.log(np.mean(np.exp(-0.5 * z * z) / (np.sqrt(2 * np.pi) * sig[None, :]), axis=1))
idx = rng.choice(n, 4000, replace=False)
lp_cond = -0.5 * ((th[idx] - t[idx]) / np.sqrt(q * t[idx])) ** 2 - np.log(np.sqrt(2 * np.pi * q * t[idx]))
I_mc = float(np.mean(lp_cond - logpost(th[idx])))
out["mc_vs_exact"] = {"N_T_mc": math.exp(I_mc), "N_T_exact": math.exp(time_count(T, lambda s: np.sqrt(q * s))),
                      "closed": math.sqrt(T / (2 * math.pi * q))}

r = json.load(open("docs/results/K2_archives.json"))
# 2. calibration: drift-only surrogates on the real tie times -> false-positive rate of P1
cal = {}
for key in ("tie_gicc05", "tie_gicc21", "ngrip_wdc_glacial"):
    tt = np.array(r["P1"][key]["series"]["t"])
    d0 = r["P1"][key]["drift_only"]
    fp = 0
    for k in range(200):
        D = d0["b"] * tt + rng.normal(0, d0["s"], len(tt))
        fp += fit_increments(tt, D)["pass"]
    cal[key] = fp / 200
out["false_positive_rate_drift_only"] = cal
# 3. leave-10%-out jackknife of q
jk = {}
for key in ("tie_gicc05", "tie_gicc21", "ngrip_wdc_glacial"):
    tt = np.array(r["P1"][key]["series"]["t"]); DD = np.array(r["P1"][key]["series"]["D"])
    qs, passes = [], 0
    for k in range(50):
        keep = rng.random(len(tt)) > 0.1
        f = fit_increments(tt[keep], DD[keep]); qs.append(f["q"]); passes += f["pass"]
    jk[key] = {"q_median": float(np.median(qs)), "q_5_95": [float(np.percentile(qs, 5)), float(np.percentile(qs, 95))], "pass_frac": passes / 50}
out["jackknife"] = jk
# 4. a slowly varying rate error (no random walk) also passes P1: the test cannot tell RW from varying drift
tt = np.array(r["P1"]["ngrip_wdc_glacial"]["series"]["t"])
fp = 0
for k in range(100):
    knots = np.arange(tt.min(), tt.max() + 3000, 3000)
    rates = rng.normal(0, 0.03, len(knots))
    rate = np.interp(tt, knots, rates)
    D = np.cumsum(np.r_[0, rate[1:] * np.diff(tt)]) + rng.normal(0, 2, len(tt))
    fp += fit_increments(tt, D)["pass"]
out["smooth_rate_error_passes_P1"] = fp / 100
json.dump(out, open("docs/reviews/k2-checks/K2_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
