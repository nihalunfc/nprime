import json, math, numpy as np, time
from numba import njit
from nprime.sieve import is_prime_table, simple_sieve
t0 = time.time()
N = 400_000_000
isp = is_prime_table(N + 1)
print("bitmap", time.time()-t0, flush=True)

@njit(cache=True)
def pmin_all(isp, nmax):
    out = np.zeros(nmax + 1, np.int32)
    for n in range(3, nmax + 1):
        m = 2 * n
        p = 3
        while p <= n:
            if isp[p] and isp[m - p]:
                break
            p += 2
        out[n] = p
    return out
pm = np.load('pmin_4e8.npy')
print("pmin", time.time()-t0, flush=True)
# records
rec = []
best = 0
for n in range(2, pm.size):
    if pm[n] > best:
        best = int(pm[n]); rec.append((2 * n, best))
out = {"records": rec}
print(rec[-12:], flush=True)
# decade stats
dec = []
for k in range(3, 9):
    lo, hi = 10**k // 2, min(10**(k+1)//2, pm.size)
    v = pm[lo:hi].astype(float)
    L = math.log(2*hi)
    dec.append({"decade": f"1e{k}", "mean": float(v.mean()), "median": float(np.median(v)),
                "max": int(v.max()), "mean_over_ln": float(v.mean()/L),
                "max_over_ln2lnln": float(v.max()/(L*L*math.log(L)))})
out["decades"] = dec
print(dec, flush=True)
# independence model at 2n ~ 1e8, 200k consecutive 2n
zp = [3, 5, 7, 11, 13]
boost = 2.0
for l in zp: boost *= l / (l - 1)
primes = simple_sieve(20000)[1:]   # odd primes
lo = 50_000_000; W = 200_000
ns = np.arange(lo, lo + W)
xs = np.array([3, 5, 11, 23, 47, 97, 199, 401, 797, 1601])
act = np.array([(pm[lo:lo+W] > x).mean() for x in xs])
pred_surv = np.zeros(xs.size); pred_mean = 0.0
# survival per n: product over p<=x of (1 - P(2n-p prime))
logsurv = np.zeros(W)
ptr = 0
cum_at = {}
mean_terms = np.zeros(W)  # E[pmin] = sum_p p * P(first success at p)
surv = np.ones(W)
for p in primes:
    q = 2 * ns - p
    ok = np.ones(W, bool)
    for l in zp:
        ok &= (q % l) != 0
    ok &= q % p != 0 if p > 13 else ok
    P = ok * boost / np.log(q.astype(float)) / 2 * 2 / 2  # odd-number density boost/ln
    P = ok * (boost / 2) * 2 / np.log(q.astype(float))
    mean_terms += p * surv * P
    surv = surv * (1 - P)
    for i, x in enumerate(xs):
        if p <= x < (p + 2):
            pass
    cum_at[int(p)] = float(surv.mean())
calib = []
for p in [3, 5, 7, 11, 13, 17, 19, 23, 101, 499]:
    q = 2 * ns - p
    ok = np.ones(W, bool)
    for l in zp: ok &= (q % l) != 0
    if p > 13: ok &= (q % p) != 0
    P = ok * (boost / 2) * 2 / np.log(q.astype(float))
    calib.append({"p": p, "model": float(P.mean()), "actual": float(isp[q].mean())})
print(calib, flush=True)
pred = []
for x in xs:
    ps = [pp for pp in cum_at if pp <= x]
    pred.append(cum_at[max(ps)])
out["T4_model"] = {"window": [2*lo, 2*(lo+W)], "x": xs.tolist(), "actual_tail": act.tolist(),
                   "model_tail": pred, "actual_mean": float(pm[lo:lo+W].mean()),
                   "model_mean": float(mean_terms.mean()), "calibration": calib}
print(out["T4_model"], flush=True)

# T5 partition position entropy
@njit(cache=True)
def hist_positions(isp, m, nb):
    h = np.zeros(nb)
    half = m // 2
    for p in range(3, half + 1, 2):
        if isp[p] and isp[m - p]:
            b = int((p / m) * 2 * nb)
            if b >= nb: b = nb - 1
            h[b] += 1
    return h
nb = 100
t5 = []
rng = np.random.default_rng(5)
for k in [5, 6, 7, 8]:
    for two_n in (rng.integers(10**k // 2, min(10**(k+1) // 4, N // 2 - 1), 20) * 2):
        two_n = int(two_n)
        h = hist_positions(isp, two_n, nb)
        G = h.sum()
        pr = h / G
        Hd = -np.sum(pr[pr > 0] * np.log(pr[pr > 0]))
        u = (np.arange(nb) + 0.5) / (2 * nb)
        dens = 1 / (np.log(np.maximum(u * two_n, 3)) * np.log((1 - u) * two_n))
        dens /= dens.sum()
        Hm = -np.sum(dens * np.log(dens))
        t5.append({"two_n": two_n, "G": float(G), "H_data": float(Hd), "H_model": float(Hm),
                   "deficit": float(Hm - Hd), "noise_pred": float((nb - 1) / (2 * G))})
out["T5"] = t5
json.dump(out, open("gb_out3.json", "w"), indent=1)
print("done", time.time()-t0, flush=True)
