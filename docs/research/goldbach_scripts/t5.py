import json, numpy as np, math
from numba import njit
from nprime.sieve import is_prime_table
N = 400_000_000
isp = is_prime_table(N + 1)
@njit(cache=True)
def hist_positions(isp, m, nb):
    h = np.zeros(nb)
    for p in range(3, m // 2 + 1, 2):
        if isp[p] and isp[m - p]:
            b = int((p / m) * 2 * nb)
            if b >= nb: b = nb - 1
            h[b] += 1
    return h
nb = 100; sub = 400
rng = np.random.default_rng(5)
out = []
for k in [5, 6, 7, 8]:
    for two_n in (rng.integers(10**k // 2, min(10**(k+1) // 4, N // 2 - 1), 20) * 2):
        two_n = int(two_n)
        h = hist_positions(isp, two_n, nb); G = h.sum(); pr = h / G
        Hd = -np.sum(pr[pr > 0] * np.log(pr[pr > 0]))
        # exact bin masses of the HL density 1/(ln t ln(2n-t)) on t in [3, n]
        edges = np.linspace(0, 0.5, nb + 1) * two_n
        t = np.linspace(3, two_n / 2, nb * sub)
        f = 1 / (np.log(t) * np.log(two_n - t))
        b = np.minimum((t / two_n * 2 * nb).astype(int), nb - 1)
        mass = np.bincount(b, weights=f, minlength=nb); mass /= mass.sum()
        Hm = -np.sum(mass * np.log(mass))
        kl = float(np.sum(pr[pr > 0] * np.log(pr[pr > 0] / mass[pr > 0])))
        out.append({"two_n": two_n, "G": float(G), "H_data": float(Hd), "H_model": float(Hm),
                    "deficit": float(Hm - Hd), "KL": kl, "noise_pred": float((nb - 1) / (2 * G))})
json.dump(out, open("gb_t5.json", "w"), indent=1)
for k in range(4):
    blk = out[20*k:20*k+20]
    print(k+5, "median deficit/noise %.3f  KL/noise %.3f" % (np.median([o["deficit"]/o["noise_pred"] for o in blk]), np.median([o["KL"]/o["noise_pred"] for o in blk])))
