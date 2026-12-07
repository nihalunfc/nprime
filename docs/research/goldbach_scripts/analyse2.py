import json, math, numpy as np, time
from nprime.goldbach import *
from nprime.sieve import simple_sieve
t0=time.time()
N = 200_000_000
def zscores(Gw, Hw):
    idx = np.arange(Gw.size)
    c = np.polyfit(idx, Gw / Hw, 1)
    mu = np.polyval(c, idx) * Hw
    return (Gw - mu) / np.sqrt(mu)
wins = [(1e7, 500_000), (1e8, 1_000_000)]
res = {}
for zmax in [13, 31, 97, 199, 499]:
    zp = tuple(int(p) for p in simple_sieve(zmax) if p > 2)
    Fs = []
    for seed in (1,):
        Gr, Er = random_model_table(N, seed=seed, zp=zp)
        for x, W in wins:
            lo = int(x) // 2
            z = zscores(Gr[lo:lo+W].astype(float), Er[lo:lo+W].astype(float))
            Fs.append((seed, x, float(z.var())))
        del Gr
    # ensemble F: 1 - mean of w_p w_q over pairs ~ from exact sums
    w = sieved_cramer_weights(N, zp)
    ww = w * w
    c1 = np.fft  # placeholder
    ens = []
    import scipy.fft as sf
    for x, W in wins:
        m = int(x) // 2 - 1
        # E = sum_i w_i w_{m-i}; S2 = sum_i w_i^2 w_{m-i}^2 at one m (direct, O(m))
        i = np.arange(0, m + 1)
        a = w[i]; b = w[m - i]
        E = float((a * b).sum()); S2 = float((a * a * b * b).sum())
        ens.append((x, 1 - S2 / E))
    del w, ww
    res[zmax] = {"across_n": Fs, "ensemble": ens}
    print(zmax, Fs, ens, time.time()-t0, flush=True)
json.dump(res, open("gb_zsweep2.json","w"), indent=1)
