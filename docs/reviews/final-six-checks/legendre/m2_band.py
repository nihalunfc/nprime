"""Independent M2 (square-aware sieve model) prediction of the largest w = delta+/log^2(n^2) over a range of n.
M2: n^2 + j is composite if it has a prime factor p <= 100; each survivor is prime with probability
q(n) = prod_{p<=100}(1-1/p)^{-1} / log(n^2).  P(delta+(n) > K) = (1-q)^{S(n,K)}, S = survivors in 1..K.
P(max w <= t) = prod_n [1 - (1-q_n)^{S(n, floor(t log^2 n^2))}], using each n's own log n^2
(the study uses one mid-range log for a whole decade).  Exact over all n for small ranges,
an evenly spaced subsample (weights = range/sample) otherwise.  Does not import nprime."""
import math, sys, json
import numpy as np

LOGF = []
SMALL = [p for p in range(2, 101) if all(p % d for d in range(2, int(p ** 0.5) + 1))]
dens = np.prod([1 - 1 / p for p in SMALL])

def band(lo, hi, maxsample=20000, rng=np.random.default_rng(1)):
    cnt = hi - lo
    if cnt <= maxsample:
        ns = np.arange(lo, hi, dtype=np.int64); wt = 1.0
    else:
        ns = np.unique(rng.integers(lo, hi, size=maxsample)).astype(np.int64); wt = cnt / len(ns)
    L = 2 * np.log(ns.astype(np.float64)); q = np.minimum(1 / (dens * L), 1)
    J = int(1.6 * (2 * math.log(hi)) ** 2) + 2
    out = []
    for c0 in range(0, len(ns), 2000):
        nb = ns[c0:c0 + 2000]
        comp = np.zeros((len(nb), J), bool)
        j = np.arange(1, J + 1)
        for p in SMALL:
            r = np.array([(int(n) * int(n)) % p for n in nb])
            comp |= ((r[:, None] + j[None, :]) % p) == 0
        # n^2 + j equal to p itself cannot happen for n >= 10 (n^2 > 100)
        out.append(np.cumsum(~comp, axis=1))
    S = np.vstack(out)
    ts = np.arange(0.10, 1.20, 0.0005)
    logF = np.zeros(len(ts))
    for i, t in enumerate(ts):
        K = np.clip(np.floor(t * L * L).astype(int), 1, J)
        tail = np.exp(S[np.arange(len(ns)), K - 1] * np.log1p(-q))
        logF[i] = wt * np.sum(np.log1p(-np.minimum(tail, 1 - 1e-300)))
    F = np.exp(logF); LOGF.append(logF)
    qt = lambda pr: float(ts[min(np.searchsorted(F, pr), len(ts) - 1)])
    return qt(0.025), qt(0.5), qt(0.975)

A = json.load(open("/home/claude/nprime/docs/paper/legendre/analysis.json"))["T4"]
ranges = [(10**(e-1), 10**e) for e in range(3, 9)] + [(10**k, 10**k + 10**6) for k in range(9, 17)]
print("range            observed w   study band (median)        own band, per-n log (median)   inside(own)")
inside = 0
for (lo, hi), t in zip(ranges, A):
    a, m, b = band(lo, hi)
    ins = a <= t["obs_w"] <= b; inside += ins
    print(f"[{lo:.0e},{hi:.4g})  {t['obs_w']:.3f}   [{t['q025']:.3f},{t['q975']:.3f}] ({t['median']:.3f})   [{a:.3f},{b:.3f}] ({m:.3f})   {ins}", flush=True)
print("inside own band:", inside, "of", len(A))
# pre-registered T4 as written: one band for the largest w over all n in [10^2, 10^8)
ts = np.arange(0.10, 1.20, 0.0005); F = np.exp(np.sum(LOGF[:6], axis=0))
qt = lambda pr: float(ts[min(np.searchsorted(F, pr), len(ts) - 1)])
print(f"all n in [1e2,1e8): observed max w 0.580; M2 band [{qt(0.025):.3f},{qt(0.975):.3f}] (median {qt(0.5):.3f}); P(max w >= 0.5799) = {1 - F[np.searchsorted(ts, 0.5795)]:.3f}")
