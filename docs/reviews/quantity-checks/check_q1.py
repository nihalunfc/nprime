"""Independent checks for the paper 'How much time is there?' (study Q1).

Written without importing nprime.quantity: every number is recomputed by a different method.
Run: python docs/reviews/quantity-checks/check_q1.py  (about 5 minutes). Writes check_q1.json.
"""
import json
import math
import os

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, xlogy
from scipy.stats import norm

OUT = {}


def gauss_counter_NT(u, A, G=3000, K=6000):
    """Continuum (Gaussian) counter: K_t ~ N(u t, t), t uniform on [0, A]. I by quadrature on a grid."""
    t = (np.arange(G) + 0.5) / G * A
    s = math.sqrt(A)
    k = np.linspace(-8 * s - 10, u * A + 8 * s + 10, K)
    dk = k[1] - k[0]
    P = np.exp(-(k[None, :] - u * t[:, None]) ** 2 / (2 * t[:, None])) / np.sqrt(2 * math.pi * t[:, None]) * dk
    P /= P.sum(1, keepdims=True)
    hc = -(xlogy(P, P)).sum(1).mean()
    m = P.mean(0)
    return math.exp(-(xlogy(m, m)).sum() - hc)


# 1. counters: Gaussian-continuum method vs the paper's exact lattice values; size of the O(1) offset
rows = []
paper = {(0.05, 1e5): 6.692, (0.2, 1e5): 25.595, (0.5, 1e5): 63.427, (0.9, 1e5): 113.825,
         (0.05, 1e4): 2.440, (0.2, 1e4): 8.357, (0.5, 1e4): 20.313, (0.9, 1e4): 36.266}
for (u, A), v in paper.items():
    g = gauss_counter_NT(u, A)
    asym = u * math.sqrt(A / (2 * math.pi))
    sig = u * A * math.log((1 + u) / (1 - u))
    rows.append(dict(u=u, A=A, paper_exact=v, gaussian=g, asym=asym, rel_err_asym=v / asym - 1, offset=v - asym,
                     tur=math.sqrt(sig / (4 * math.pi)), exceeds_tur=v > math.sqrt(sig / (4 * math.pi))))
OUT["counters"] = rows

# 2. equilibrium constant: continuum integral (closed form for the conditional entropy)
f = lambda x: quad(lambda t: math.exp(-x * x / (2 * t)) / math.sqrt(2 * math.pi * t), 0, 1, limit=200)[0]
hx = -2 * quad(lambda x: (lambda v: v * math.log(v) if v > 0 else 0)(f(x)), 0, 14, limit=300)[0]
hc = 0.5 * (math.log(2 * math.pi * math.e) - 1)
OUT["eq_constant"] = math.exp(hx - hc)

# 3. classical records by Monte Carlo of the posterior entropy (paper: exact sums)
rng = np.random.default_rng(5)
rec = []
for N, p in [(1000, 0.1), (1000, 0.5), (10000, 0.01)]:
    q = 1 - p
    Hs = []
    for _ in range(4000):
        t = rng.integers(0, N + 1)
        writes = np.nonzero(rng.random(t) < p)[0]
        L = int(writes[-1]) + 1 if len(writes) else 0
        tt = np.arange(L, N + 1)
        w = q ** (tt - L)
        w /= w.sum()
        Hs.append(float(-(xlogy(w, w)).sum()))
    I = math.log(N + 1) - np.mean(Hs)
    hb = -p * math.log(p) - q * math.log(q)
    rec.append(dict(N=N, p=p, NT_mc=math.exp(I), limit=(N + 1) * math.exp(-hb / p)))
OUT["records_mc"] = rec

# 4. arrow vs instant on matched information: Sigma at which I(direction; K) and I(t; K) each reach 0.5 bit
def dir_info(Sig):
    z = math.sqrt(Sig / 2)               # Gaussian: K ~ N(+-mu, var), mu/sd = z
    xs = np.linspace(-z - 10, z + 10, 20001)
    p1 = norm.pdf(xs, z, 1); p2 = norm.pdf(xs, -z, 1)
    m = 0.5 * (p1 + p2)
    dx = xs[1] - xs[0]
    return float(0.5 * (xlogy(p1, p1 / m) + xlogy(p2, p2 / m)).sum() * dx)

def time_info(Sig, u=0.05):
    A = Sig / (u * math.log((1 + u) / (1 - u)))
    return math.log(gauss_counter_NT(u, A, G=1500, K=3000))

def solve(fn, target):
    lo, hi = 0.01, 1e4
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if fn(mid) < target else (lo, mid)
    return hi
half_bit = 0.5 * math.log(2)
OUT["matched_half_bit"] = dict(direction=solve(dir_info, half_bit), time=solve(time_info, half_bit))
OUT["matched_one_bit_time"] = solve(time_info, math.log(2))
OUT["dir_info_at_3.285"] = dir_info(3.285)

# 5. Curie-Weiss: KL between twins with an independent log-space recursion, one point per eps
def cw_logw(N, K):
    M = np.arange(-N, N + 1, 2)
    return gammaln(N + 1) - gammaln((N + M) / 2 + 1) - gammaln((N - M) / 2 + 1) + K * M.astype(float) ** 2 / (2 * N)
def cw_kl(N, e):
    a, b = cw_logw(N, 1 + e), cw_logw(N, 1 - e)
    a -= np.logaddexp.reduce(a); b -= np.logaddexp.reduce(b)
    return float((np.exp(a) * (a - b)).sum())
cw = []
for e in [0.002, 0.005, 0.01]:
    lo, hi = 10, 10**8
    for _ in range(60):
        mid = int(math.sqrt(lo * hi))
        lo, hi = (mid, hi) if cw_kl(mid, e) < 1 else (lo, mid)
        if hi - lo < 2:
            break
    cw.append(dict(eps=e, Nkl=hi, Nkl_eps2=hi * e * e))
OUT["curie_weiss_kl"] = cw

# 6. primes: independent sieve, prime clock identity and residue rates with joint mod-15 additivity
def sieve(n):
    s = np.ones(n + 1, bool); s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]
N = 10**7
pr = sieve(N)
cells = np.diff(np.concatenate([pr, [N + 1]])).astype(float)
L = float(N - 1)
OUT["prime_clock_1e7"] = dict(NT_over_pi=math.exp(math.log(L) - (cells * np.log(cells)).sum() / L) / len(pr))

def kl_rate(res, ref):  # ref[j] = reference prob of step j mod Q
    Q = len(ref)
    T = np.zeros((Q, Q)); np.add.at(T, (res[:-1], res[1:]), 1)
    Pa = T.sum(1) / T.sum(); C = T / np.maximum(T.sum(1, keepdims=True), 1)
    tot = 0.0
    for i in range(Q):
        for j in range(Q):
            if T[i, j]:
                tot += Pa[i] * C[i, j] * math.log(C[i, j] / ref[(j - i) % Q])
    return tot
big = pr[pr > 10**6]
g = np.diff(big); mu = g.mean(); r = 1 - 2 / mu
gg = np.arange(2, int(60 * mu), 2); refl = (1 - r) * r ** (gg // 2 - 1)
rates = {}
for Q in (3, 5, 15):
    ref = np.array([refl[(gg % Q) == j].sum() for j in range(Q)])
    rates[Q] = kl_rate(big % Q, ref)
OUT["residue_additivity_1e6_1e7"] = dict(r3=rates[3], r5=rates[5], r15=rates[15], sum=rates[3] + rates[5])

json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_q1.json"), "w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
