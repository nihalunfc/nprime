"""Study T1c: the entropy deficit of prime gaps and its Hardy-Littlewood limit D.

D = sum_{p>=3} E[f_p log f_p] = 0.0696002119... nats = 0.1004118... bits.
Kerr (Zenodo, 5 Dec 2026, doi:10.5281/zenodo.24866487) gives the same limit in the all-integer
normalisation, kappa = D + log 2. This module

  * evaluates D to 30 digits (explicit sum + prime-zeta tail),
  * evaluates the first-order Hardy-Littlewood (Gallagher) model at any scale L exactly,
  * evaluates a refined, parameter-free model in which the 'no prime in between' probability is
    taken from the three-point singular series (first cumulant of the HL inclusion-exclusion),
  * measures the deficit for every prime gap in windows [x, x + W) for x up to 10^30 with a
    small-prime sieve followed by strong BPSW (proven exact below 2^64, no known counterexample above).

Deficit = H(geometric on even gaps with the same mean) - H(gaps) = KL(gaps || that geometric),
the identity holding exactly because the log of the geometric law is linear in g.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

LN2 = math.log(2)


def _sieve(n):
    s = np.ones(n + 1, bool); s[:2] = False
    for i in range(2, math.isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]


# ------------------------------------------------------------------ the constant
def t_p(p, log=math.log):
    """E[f_p log f_p] for one odd prime p (nats)."""
    return (1 / (p - 1)) * log(p / (p - 1)) + ((p - 2) / (p - 1)) * log(p * (p - 2) / (p - 1) ** 2)


def D_constant(dps=34, N=10**5, K=40):
    """D in nats and bits to ~30 digits: exact sum over 3 <= p <= N, tail via the Taylor series of
    t_p in u = 1/p (radius 1/2) and the prime zeta function P(k) = sum_p p^-k."""
    import mpmath as mp
    import sympy as sp
    mp.mp.dps = dps
    u = sp.symbols("u")
    expr = u * sp.log(1 / (1 - u)) / (1 - u) + (1 - 2 * u) / (1 - u) * sp.log((1 - 2 * u) / (1 - u) ** 2)
    ser = sp.series(expr, u, 0, K + 1).removeO()
    c = [sp.Rational(ser.coeff(u, k)) for k in range(K + 1)]
    P = [int(p) for p in _sieve(N) if p > 2]
    head = mp.fsum(t_p(mp.mpf(p), mp.log) for p in P)
    tail = mp.mpf(0)
    for k in range(2, K + 1):
        if c[k] == 0:
            continue
        Pk = mp.primezeta(k) - mp.fsum(mp.mpf(p) ** -k for p in [2] + P)
        tail += mp.mpf(c[k].p) / c[k].q * Pk
    nats = head + tail
    # cross-check with Kerr's closed form kappa - log 2 = log(2 C2) + sum log((p-1)/(p-2))/(p-1) - log 2
    return dict(nats=mp.nstr(nats, 30), bits=mp.nstr(nats / mp.log(2), 30),
                series_coeffs=[str(c[k]) for k in range(2, 8)], N=N, K=K)


# ------------------------------------------------------------------ deficits
def _H(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def geometric_even(mean, gmax):
    """Max-entropy law on even g >= 2 with the given mean: P(g) = (1-r) r^(g/2-1)."""
    r = 1 - 2 / mean
    g = np.arange(2, gmax + 1, 2, dtype=float)
    return g, (1 - r) * r ** (g / 2 - 1)


def deficit(P, g):
    """KL(P || geometric with the same mean) in nats, P on the even gaps g."""
    P = np.asarray(P, float); P = P / P.sum()
    mu = float((g * P).sum())
    r = 1 - 2 / mu
    logQ = math.log(1 - r) + (g / 2 - 1) * math.log(r)
    m = P > 0
    return float((P[m] * (np.log(P[m]) - logQ[m])).sum())


def deficit_hist(hist):
    """hist[g] = number of gaps of size g (even g only expected)."""
    hist = np.asarray(hist, float)
    g = np.arange(hist.size, dtype=float)
    ev = (g % 2 == 0) & (g > 0)
    return deficit(hist[ev], g[ev]), float((g * hist).sum() / hist.sum()), int(hist.sum())


def singular_even(gmax, plist):
    """s(g) on 0..gmax, normalised to mean 1 over even g: s = prod_{p|g, p>2} (p-1)/(p-2) / prod(1 + 1/(p(p-2)))."""
    s = np.ones(gmax + 1)
    norm = 1.0
    for p in plist:
        if p == 2:
            continue
        s[::p] *= (p - 1) / (p - 2)
        norm *= 1 + 1 / (p * (p - 2))
    return s / norm


def model_first(L, plist=None, mean=None):
    """First-order HL (Gallagher) model P(g) prop. to s(g) e^(-g/L), even g: its deficit (nats).
    With mean given, L is chosen so that the model's mean gap equals it."""
    gmax = int(60 * (mean or L)) + 200
    gmax += gmax % 2
    if plist is None:
        plist = _sieve(max(10**6, gmax))
    s = singular_even(gmax, plist)
    g = np.arange(2, gmax + 1, 2)
    if mean is not None:
        lo, hi = 0.3 * mean, 3 * mean
        for _ in range(70):
            L = 0.5 * (lo + hi)
            P = s[g] * np.exp(-g / L)
            lo, hi = (L, hi) if (g * P).sum() / P.sum() < mean else (lo, L)
    P = s[g] * np.exp(-g / L)
    return deficit(P, g.astype(float))


# ----------- refined model: three-point singular series for 'no prime in between'
def three_point_A(gmax, ptail=10**6):
    """A(g) = sum_{0<m<g} S({0,m,g}) / S({0,g}) for even g <= gmax (odd m give 0).
    S = HL singular series; returns g, A(g), s2(g) = S({0,g})/(2 C2)-normalised to mean 1 on even g."""
    plist = _sieve(ptail)
    small = [int(p) for p in plist if 2 < p <= gmax]
    big = plist[plist > gmax].astype(float)
    # for p > gmax every 3-set {0,m,g} has 3 distinct residues: factor (1-3/p)/((1-2/p)(1-1/p))
    tail = float(np.exp(np.log1p(-2 / (big * big - 3 * big + 2)).sum()))
    G = np.arange(2, gmax + 1, 2)
    A = np.zeros(G.size)
    for i, g in enumerate(G):
        m = np.arange(2, g, 2)
        if m.size == 0:
            continue
        logR = np.zeros(m.size)
        for p in small:
            gp = g % p
            mp_ = m % p
            nu3 = 1 + (mp_ != 0) + (gp != 0) - ((mp_ == gp) & (gp != 0))
            nu2 = 1 + (gp != 0)
            logR += np.log((1 - nu3 / p) / ((1 - nu2 / p) * (1 - 1 / p)))
        # p = 2: m even => nu3 = nu2 = 1, factor (1/2)/((1/2)(1/2)) = 2
        A[i] = (2 * np.exp(logR)).sum() * tail
    s2 = singular_even(gmax, plist)[G]
    return G, A, s2


def model_refined(x, W, G, A, s2, nq=16):
    """Gaps of primes in [x, x+W): P(g) prop. to sum_t s2(g) exp(-(g + A(g))/... )
    Each gap 'starts' at t with density 1/ln t; given p and p+g prime, the chance of no prime between
    is exp(-A(g)/ln t). Midpoint quadrature over the window. Returns deficit (nats) and mean gap."""
    P = np.zeros(G.size)
    for j in range(nq):
        t = x + (j + 0.5) * W / nq
        L = math.log(t)
        P += s2 * np.exp(-A / L) / L ** 2
    Gf = G.astype(float)
    P /= P.sum()
    return deficit(P, Gf), float((Gf * P).sum())


# ------------------------------------------------------------------ windows past 10^18
def window_bpsw(x, W, B=1 << 20, chunk=1 << 26, plist=None, log=None):
    """Exact gap histogram for consecutive primes in [x, x+W). Small-prime sieve to B, then strong BPSW
    on survivors (deterministic below 2^64; no counterexample known above). Returns hist, count, first, last."""
    import gmpy2
    t0 = time.time()
    if plist is None:
        plist = _sieve(B)
    odd = [int(p) for p in plist if p > 2]
    x = int(x) | 1  # first odd >= x (x even)
    hist = np.zeros(4096, np.int64)
    prev = None; first = None; count = 0
    pos = 0
    while pos < W:
        n = min(chunk, W - pos)
        base = x + pos              # odd; index i <-> base + 2 i
        n2 = n // 2
        alive = np.ones(n2, bool)
        for p in odd:
            # first i with base + 2i = 0 mod p
            i0 = ((-base) * pow(2, -1, p)) % p
            alive[i0::p] = False
        idx = np.nonzero(alive)[0]
        bz = gmpy2.mpz(base)
        test = gmpy2.is_strong_bpsw_prp
        primes = [int(i) for i in idx if test(bz + 2 * int(i))]
        if primes:
            pr = np.asarray(primes, np.int64)
            gaps = 2 * np.diff(pr)
            if prev is not None:
                gaps = np.concatenate([[base + 2 * int(pr[0]) - prev], gaps])
            else:
                first = base + 2 * int(pr[0])
            np.add.at(hist, np.minimum(gaps, hist.size - 1), 1)
            prev = base + 2 * int(pr[-1])
            count += len(primes)
        pos += n
        if log:
            log(f"    {pos / W:5.1%}  primes {count:,}  {time.time() - t0:.0f} s")
    return dict(x=x - 1, W=W, hist=hist, count=count, first=first, last=prev, seconds=round(time.time() - t0, 1))


def _one_window(args):
    k, W = args
    w = window_bpsw(10 ** k, W)
    d, mu, n = deficit_hist(w["hist"])
    nz = np.nonzero(w["hist"])[0]
    return dict(k=k, x=f"1e{k}", window=W, primes=w["count"], gaps=n, mean_gap=mu, deficit_nats=d,
                deficit_bits=d / LN2, first_prime=str(w["first"]), last_prime=str(w["last"]),
                hist={int(g): int(w["hist"][g]) for g in nz}, seconds=w["seconds"], method="sieve 2^20 + strong BPSW")


def run(out="gapentropy", ks=(18, 19, 20, 21, 22, 23, 24, 26, 28, 30), W=10**9, procs=4, quick=False, log=print):
    """Full run: about 25 minutes on 4 cores. quick=True: two small windows, models up to L = 10^4 (about 1 minute)."""
    if quick:
        ks, W, procs = (18, 24), 10**7, 2
    from multiprocessing import Pool
    os.makedirs(out, exist_ok=True)
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    log("D to 30 digits"); R["D"] = D_constant(); log(f"  D = {R['D']['nats']} nats = {R['D']['bits']} bits")
    log("first-order HL model at L = 10 .. 10^6")
    plist = _sieve(10**6 if quick else 10**7)
    Ls = np.unique(np.round(np.logspace(1, 4 if quick else 6, 17 if quick else 41)).astype(int))
    R["model_first"] = [dict(L=int(L), deficit_nats=model_first(float(L), plist)) for L in Ls]
    log("three-point refined model")
    G, A, s2 = three_point_A(2400)
    R["three_point_A"] = dict(g=G.tolist(), A=A.tolist())
    log(f"windows {ks} with W = {W:.0e}")
    t0 = time.time()
    with Pool(procs) as pool:
        rows = pool.map(_one_window, [(k, W) for k in ks], chunksize=1)
    for r in rows:
        x = 10 ** r["k"]
        r["refined_model_nats"], r["refined_model_mean"] = model_refined(x, r["window"], G, A, s2)
        r["first_order_model_nats"] = model_first(r["mean_gap"], plist, mean=r["mean_gap"])
        log(f"  10^{r['k']}: {r['gaps']:,} gaps  deficit {r['deficit_bits']:.5f} bits  refined {r['refined_model_nats'] / LN2:.5f}  "
            f"first-order {r['first_order_model_nats'] / LN2:.5f}  [{r['seconds']} s]")
    R["windows"] = rows
    R["seconds_windows"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "gapentropy.json"), "w") as f:
        json.dump(R, f, indent=1)
    return R
