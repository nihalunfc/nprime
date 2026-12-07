import json, numpy as np
from nprime.sieve import is_prime_table, simple_sieve
N = 400_000_000
isp = is_prime_table(N + 1)
pm = np.load("pmin_4e8.npy")
lo = 50_000_000; W = 200_000
ns = np.arange(lo, lo + W, dtype=np.int64)
xs = [3, 5, 11, 23, 47, 97, 199, 401, 797]
primes = simple_sieve(20000)[1:]
res = {"window": [2 * lo, 2 * (lo + W)], "x": xs,
       "actual_tail": [float((pm[lo:lo+W] > x).mean()) for x in xs],
       "actual_mean": float(pm[lo:lo+W].mean())}
for zmax in (13, 97, 997):
    zp = [int(l) for l in simple_sieve(zmax)[1:]]
    boost = 2.0
    for l in zp: boost *= l / (l - 1)
    # residues of 2n mod l for each l (q = 2n - p divisible by l iff 2n = p mod l)
    surv = np.ones(W); mean = np.zeros(W); tail = {}
    calib = []
    for p in primes:
        q = 2 * ns - p
        P = boost / np.log(q.astype(float))
        for l in zp:
            P = np.where(q % l == 0, 0.0, P)
        if p > zmax:  # p not among the sieving primes: condition on p not dividing q
            P = np.where(q % p == 0, 0.0, P * p / (p - 1))
        mean += p * surv * P
        surv *= (1 - P)
        tail[int(p)] = float(surv.mean())
        if p in (3, 17, 101, 499):
            calib.append({"p": int(p), "model": float(P.mean()), "actual": float(isp[q].mean())})
    res[f"z{zmax}"] = {"tail": [tail[max(k for k in tail if k <= x)] for x in xs],
                       "mean": float(mean.mean()), "calibration": calib}
    print(zmax, res[f"z{zmax}"], flush=True)
print(res["actual_tail"], res["actual_mean"])
json.dump(res, open("gb_t4.json", "w"), indent=1)
