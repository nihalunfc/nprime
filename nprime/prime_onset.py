"""Emergence onset on prime data (Ramanujan page, open part "same onset test on prime data").

The partition-shape test measured how many parts a random partition needs before its limit
shape is within 5% (distance ~ n^-1/4). The same question for two limit laws of the primes:

1. Sato-Tate. For the non-CM curve 37a, y^2 + y = x^3 - x, a_p = 2 sqrt(p) cos(theta_p) and
   theta_p follows (2/pi) sin^2(theta) (Barnet-Lamb, Geraghty, Harris, Taylor 2011). Distance:
   Kolmogorov-Smirnov between the first N angles and the law.
2. Prime gaps. Gaps divided by the local mean log p, for N consecutive primes starting at
   10^9, against the exponential law corrected by the Hardy-Littlewood singular series
   (only the exponential limit is used: its approach is the question).

For each, the distance against N, the onset N* where it first stays below 0.05, and the same
for independent random draws from the limit law (the null: KS ~ 0.87/sqrt(N)).

    python -m nprime.prime_onset -> docs/results/RA_prime_onset.json
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

from .sieve import primes_between


@njit(cache=True)
def _ap_37a(P):
    """a_p for y^2 + y = x^3 - x by counting points mod p (p odd, p != 37)."""
    out = np.empty(len(P), np.int64)
    for t in range(len(P)):
        p = P[t]
        # y^2 + y = f(x)  <=>  (2y+1)^2 = 4 f(x) + 1 ; count = sum_x (1 + leg(4f+1))
        sq = np.zeros(p, np.int8)
        for y in range(p):
            sq[(y * y) % p] = 1
        s = 0
        for x in range(p):
            v = (4 * ((x * x % p) * x - x) + 1) % p
            if v == 0:
                pass
            elif sq[v]:
                s += 1
            else:
                s -= 1
        out[t] = -s
    return out


def st_cdf(th):
    return (th - np.sin(th) * np.cos(th)) / np.pi


def ks_curve(sample_sorted_by_N, cdf, Ns):
    out = []
    for N in Ns:
        x = np.sort(sample_sorted_by_N[:N])
        F = cdf(x)
        i = np.arange(1, N + 1)
        out.append(float(max((i / N - F).max(), (F - (i - 1) / N).max())))
    return out


def onset(Ns, d, level=0.05):
    for k in range(len(Ns)):
        if all(v < level for v in d[k:]):
            return int(Ns[k])
    return None


def run(pmax=300_000, gap_start=10 ** 9, gap_n=2_000_000, seed=0):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    P = primes_between(3, pmax)
    P = P[P != 37]
    ap = _ap_37a(P.astype(np.int64))
    assert np.all(np.abs(ap) <= 2 * np.sqrt(P))
    th = np.arccos(np.clip(ap / (2 * np.sqrt(P)), -1, 1))
    Ns = np.unique(np.geomspace(10, len(th), 40).astype(int))
    st = ks_curve(th, st_cdf, Ns)
    # null: random angles from the Sato-Tate law (inverse cdf by bisection on a grid)
    grid = np.linspace(0, np.pi, 200001)
    rnd = np.interp(rng.random(len(th)), st_cdf(grid), grid)
    st_null = ks_curve(rnd, st_cdf, Ns)
    # gaps
    Q = primes_between(gap_start, gap_start + 60 * gap_n)[: gap_n + 1]
    g = np.diff(Q) / np.log(Q[:-1])
    Ng = np.unique(np.geomspace(10, len(g), 40).astype(int))
    expcdf = lambda t: 1 - np.exp(-t)
    gp = ks_curve(g, expcdf, Ng)
    gn = ks_curve(rng.exponential(size=len(g)), expcdf, Ng)
    fit = lambda N, d: float(np.polyfit(np.log(N[len(N) // 3:]), np.log(np.array(d)[len(N) // 3:]), 1)[0])
    return dict(
        sato_tate=dict(curve="37a", nprimes=int(len(th)), N=Ns.tolist(), ks=st, ks_null=st_null,
                       slope=fit(Ns, st), slope_null=fit(Ns, st_null),
                       onset=onset(Ns, st), onset_null=onset(Ns, st_null),
                       ks_full=st[-1], ks_full_null=st_null[-1]),
        gaps=dict(start=gap_start, n=int(len(g)), N=Ng.tolist(), ks=gp, ks_null=gn,
                  slope=fit(Ng, gp), slope_null=fit(Ng, gn), onset=onset(Ng, gp), onset_null=onset(Ng, gn),
                  ks_full=gp[-1], ks_full_null=gn[-1]),
        seconds=time.time() - t0)


if __name__ == "__main__":
    r = run()
    out = Path(__file__).resolve().parents[1] / "docs" / "results" / "RA_prime_onset.json"
    out.write_text(json.dumps(r, indent=1))
    for k in ("sato_tate", "gaps"):
        print(k, {x: r[k][x] for x in ("slope", "slope_null", "onset", "onset_null", "ks_full", "ks_full_null")})
    print(r["seconds"])


def gap_plateau(heights=(10 ** 5, 10 ** 7, 10 ** 9, 10 ** 11, 10 ** 13), n=200_000):
    """KS distance of n normalised gaps from the exponential at each height: the plateau."""
    out = []
    for X in heights:
        Q = primes_between(X, X + int(1.3 * n * math.log(X)) + 1000)[: n + 1]
        g = np.diff(Q) / np.log(Q[:-1])
        x = np.sort(g); F = 1 - np.exp(-x); i = np.arange(1, len(x) + 1)
        out.append(dict(height=X, n=int(len(g)), ks=float(max((i / len(x) - F).max(), (F - (i - 1) / len(x)).max())),
                        one_over_log=1 / math.log(X)))
    return out


def st_null_band(nprimes, Ns, reps=200, seed=1):
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, np.pi, 200001)
    ons, full = [], []
    for _ in range(reps):
        rnd = np.interp(rng.random(nprimes), st_cdf(grid), grid)
        d = ks_curve(rnd, st_cdf, Ns)
        ons.append(onset(Ns, d)); full.append(d[-1])
    return dict(onset_median=float(np.median(ons)), onset_q05=float(np.quantile(ons, 0.05)),
                ks_full_median=float(np.median(full)), ks_full_q05=float(np.quantile(full, 0.05)))
