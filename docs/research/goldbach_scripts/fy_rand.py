import json, math, numpy as np, scipy.fft as sf, sys
from nprime.goldbach import sieved_cramer_weights
X = int(float(sys.argv[1])); W = 1 << 20
Ntot = X + 2 * W + 4
w = sieved_cramer_weights(Ntot)          # index k <-> 2k+1
rng = np.random.default_rng(7)
a = (rng.random(w.size) < w).astype(np.float64)
res = []
for y in np.geomspace(1e3, X / 2, 12):
    y = int(y); ky = (y - 1) // 2 + 1
    s0 = X // 2 - 1 - (ky - 1)
    nfft = sf.next_fast_len(W + 2 * ky, real=True)
    out = {}
    for name, arr in (("G", a), ("E", w)):
        A = arr[:ky]; Bv = arr[s0: s0 + W + ky - 1]
        c = sf.irfft(sf.rfft(A, nfft) * sf.rfft(Bv, nfft), nfft)
        out[name] = c[ky - 1: ky - 1 + W]
    G = np.rint(out["G"]); E = out["E"]
    idx = np.arange(W); r = G / E; Fs = []
    for b in range(8):
        sl = slice(b * W // 8, (b + 1) * W // 8)
        cc = np.polyfit(idx[sl], r[sl], 1); mu = np.polyval(cc, idx[sl]) * E[sl]
        Fs.append(float(np.var((G[sl] - mu) / np.sqrt(mu))))
    res.append({"y": y, "F": float(np.mean(Fs)), "F_se": float(np.std(Fs) / math.sqrt(8))})
    print(res[-1], flush=True)
json.dump(res, open(f"gb_fy_rand_{sys.argv[1]}.json", "w"), indent=1)
