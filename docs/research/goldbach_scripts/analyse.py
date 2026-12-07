import json, math, sys, time, numpy as np
from nprime.goldbach import *
t0 = time.time()
N = 400_000_000
G = np.load("/home/claude/work/G_4e8.npy").astype(np.float64)
nmax = G.size - 1
S = singular_factor(nmax)
two_n = 2.0 * np.arange(nmax + 1)
HL = np.load("/home/claude/work/HL_4e8.npy")
print("HL done", time.time() - t0, flush=True)
out = {"N": N}
# T1
t1 = []
for k in range(4, 9):
    lo, hi = 10**k // 2, min(10**(k + 1) // 2, nmax + 1)
    rr = G[lo:hi] / HL[lo:hi]
    t1.append({"decade": f"1e{k}", "mean_ratio": float(rr.mean()), "sd_ratio": float(rr.std()),
               "min_ratio": float(rr.min()), "max_ratio": float(rr.max())})
    # also crude n/ln^2 form
    crude = 2 * C2 * S[lo:hi] * two_n[lo:hi] / np.log(two_n[lo:hi])**2 / 2
    t1[-1]["mean_ratio_crude_form"] = float((G[lo:hi] / crude).mean())
out["T1"] = t1
print(json.dumps(t1, indent=1), flush=True)
# random model
Gr = np.load("Gr.npy").astype(np.float64); Er = np.load("Er.npy").astype(np.float64)
print("random done", time.time() - t0, flush=True)

def windows():
    xs = np.geomspace(1e5, 1.8e8, 12)
    for x in xs:
        lo = int(x) // 2
        w = int(min(1_000_000, x / 20))
        yield x, lo, min(lo + w, nmax - 200)

def zscores(Gw, Hw):
    m = (Gw / Hw).mean()
    # remove slow trend in ratio with a linear fit across the window
    idx = np.arange(Gw.size)
    c = np.polyfit(idx, Gw / Hw, 1)
    mu = np.polyval(c, idx) * Hw
    return (Gw - mu) / np.sqrt(mu), m

t2 = []
for x, lo, hi in windows():
    z, m = zscores(G[lo:hi], HL[lo:hi])
    zr, mr = zscores(Gr[lo:hi], Er[lo:hi])
    t2.append({"x": float(x), "n_values": hi - lo, "mean_ratio": float(m), "F_real": float(z.var()),
               "F_random": float(zr.var()), "mean_HL": float(HL[lo:hi].mean())})
    print(t2[-1], flush=True)
out["T2"] = t2

# T3 neighbour correlation
def pair_ss(h):
    v = 2 * C2
    for p in primes_between(3, h + 1):
        if h % p == 0: v *= (p - 1) / (p - 2)
    return v
H = 60
T = np.array([pair_ss(h) for h in range(1, H + 1)])
t3 = []
for x, lo, hi in list(windows())[-6:]:
    z, _ = zscores(G[lo:hi + H], HL[lo:hi + H])
    zr, _ = zscores(Gr[lo:hi + H], Er[lo:hi + H])
    n = hi - lo
    rho = np.array([np.corrcoef(z[:n], z[h:h + n])[0, 1] for h in range(1, H + 1)])
    rhor = np.array([np.corrcoef(zr[:n], zr[h:h + n])[0, 1] for h in range(1, H + 1)])
    kappa = float(np.dot(rho, T - 1) / np.dot(T - 1, T - 1))
    kappar = float(np.dot(rhor, T - 1) / np.dot(T - 1, T - 1))
    r_p = float(np.corrcoef(rho, T - 1)[0, 1]); r_pr = float(np.corrcoef(rhor, T - 1)[0, 1])
    t3.append({"x": float(x), "pearson_real": r_p, "kappa_real": kappa, "pearson_random": r_pr,
               "kappa_random": kappar, "rho": rho.tolist(), "rho_random": rhor.tolist(),
               "kappa_times_lnx": kappa * math.log(x)})
    print({k: v for k, v in t3[-1].items() if not k.startswith("rho")}, flush=True)
out["T3"] = t3
out["T3_T"] = T.tolist()
json.dump(out, open("/home/claude/work/gb_out1.json", "w"), indent=1)
print("done", time.time() - t0)
