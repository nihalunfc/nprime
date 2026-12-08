"""Study L1: Legendre's, Oppermann's and Andrica's conjectures by three routes.

Route 1 (exact data):   first prime after / last prime before every square n^2,
                        exact counts of primes n^2 + k, interval counts, Andrica records.
Route 2 (models):       Cramér (M0), random-start sieve (M1), square-aware sieve (M2);
                        exact conditional tails give the predicted worst case.
Route 3 (theorems):     what proven / RH-conditional results guarantee, made explicit.

Pre-registration: docs/research/LEGENDRE_PREREG.md (commit adae3a7).
Primality: gmpy2.is_prime / next_prime / prev_prime = BPSW (+ MR). BPSW has no
pseudoprime below 2^64 (Feitsma-Galway), so every decision below 2^64 is exact.
"""
from __future__ import annotations

import json
import math
import os
import time
from multiprocessing import Pool

import gmpy2
import numpy as np
from numba import njit

from .sieve import simple_sieve, pi_checkpoints, primes_between

TWO64 = 2 ** 64
SMALL_P = [int(p) for p in simple_sieve(100) if p > 2] if False else None  # set below


def _small_primes(z=100):
    return [int(p) for p in simple_sieve(z)]


# --------------------------------------------------------------------------- route 1, D1/D2
UBINS = np.linspace(0.0, 30.0, 601)          # u = delta / log(n^2), step 0.05
RES_P = (3, 4, 5, 7, 8, 12)


def _offsets_chunk(args):
    """delta+(n), delta-(n) for n in [lo, hi). Returns a summary dict (arrays small)."""
    lo, hi = args
    npc = gmpy2.next_prime
    ppc = gmpy2.prev_prime
    m = hi - lo
    dp = np.empty(m, np.int64)
    dm = np.empty(m, np.int64)
    for i in range(m):
        n = lo + i
        s = gmpy2.mpz(n) * n
        dp[i] = int(npc(s) - s)
        dm[i] = int(s - ppc(s)) if n >= 2 else 0
    n = np.arange(lo, hi, dtype=np.float64)
    L = 2.0 * np.log(n)
    nn = np.arange(lo, hi, dtype=np.int64)
    out = {"lo": lo, "hi": hi}
    # verification (Legendre, Oppermann both sides)
    out["fail_L"] = int(np.sum(dp >= 2 * nn + 1))
    out["fail_O_right"] = int(np.sum(dp >= nn))
    out["fail_O_left"] = int(np.sum((dm >= nn) & (nn >= 2)))
    out["max_ratio_L"] = float(np.max(dp / (2 * n + 1)))
    # statistics
    u = dp / L
    out["sum_u"] = float(u.sum()); out["sum_u2"] = float((u * u).sum())
    v = dm / L
    out["sum_v"] = float(v.sum()); out["sum_v2"] = float((v * v).sum())
    out["hist_u"] = np.histogram(u, UBINS)[0].tolist()
    out["hist_v"] = np.histogram(v, UBINS)[0].tolist()
    # small exact offsets
    out["dp_small"] = np.bincount(np.minimum(dp, 400), minlength=401).tolist()
    out["dm_small"] = np.bincount(np.minimum(dm, 400), minlength=401).tolist()
    # residue structure: delta+ mod q split by n mod q
    res = {}
    for q in RES_P:
        tab = np.zeros((q, q), np.int64)
        np.add.at(tab, ((nn % q), (dp % q)), 1)
        res[str(q)] = tab.tolist()
    out["res_dp"] = res
    # exact exclusions: delta+ = -n^2 mod p with p odd, p not dividing n (should never happen when n^2 > p)
    excl = {}
    for p in (3, 5, 7, 11, 13, 17, 19, 23):
        bad = ((nn % p) != 0) & (((nn * nn + dp) % p) == 0) & (nn * nn + dp != p)
        excl[str(p)] = int(bad.sum())
    out["excl_violations"] = excl
    # left side: n^2 - prev prime never a nonzero perfect square for n >= 3 (lemma)
    r = np.floor(np.sqrt(dm.astype(np.float64)) + 0.5).astype(np.int64)
    sq = (r * r == dm) & (nn >= 3)
    out["left_square"] = int(sq.sum())
    # record values (within chunk), normalised worst cases
    w = dp / (L * L)
    i = int(np.argmax(dp)); out["max_dp"] = [int(nn[i]), int(dp[i])]
    i = int(np.argmax(w)); out["max_w"] = [int(nn[i]), int(dp[i]), float(w[i])]
    i = int(np.argmax(dm)); out["max_dm"] = [int(nn[i]), int(dm[i])]
    wv = dm / (L * L)
    i = int(np.argmax(wv)); out["max_wv"] = [int(nn[i]), int(dm[i]), float(wv[i])]
    # running records of delta+ (only those that are records inside this chunk)
    cm = np.maximum.accumulate(dp)
    rec = np.flatnonzero(np.r_[True, cm[1:] > cm[:-1]])
    out["rec_dp"] = [[int(nn[j]), int(dp[j])] for j in rec]
    cmw = np.maximum.accumulate(w)
    rec = np.flatnonzero(np.r_[True, cmw[1:] > cmw[:-1]])
    out["rec_w"] = [[int(nn[j]), int(dp[j])] for j in rec]
    # Andrica-style quantity across the square: sqrt(next) - sqrt(prev)
    out["max_span_sqrt"] = float(np.max(np.sqrt(n * n + dp) - np.sqrt(n * n - dm)))
    return out


def _merge(parts):
    parts = sorted(parts, key=lambda d: d["lo"])
    R = {"lo": parts[0]["lo"], "hi": parts[-1]["hi"], "n": parts[-1]["hi"] - parts[0]["lo"]}
    for k in ("fail_L", "fail_O_right", "fail_O_left", "left_square"):
        R[k] = sum(p[k] for p in parts)
    R["excl_violations"] = {k: sum(p["excl_violations"][k] for p in parts) for k in parts[0]["excl_violations"]}
    for k in ("sum_u", "sum_u2", "sum_v", "sum_v2"):
        R[k] = sum(p[k] for p in parts)
    R["mean_u"] = R["sum_u"] / R["n"]; R["mean_v"] = R["sum_v"] / R["n"]
    R["sd_u"] = math.sqrt(R["sum_u2"] / R["n"] - R["mean_u"] ** 2)
    R["sd_v"] = math.sqrt(R["sum_v2"] / R["n"] - R["mean_v"] ** 2)
    for k in ("hist_u", "hist_v", "dp_small", "dm_small"):
        R[k] = np.sum([p[k] for p in parts], axis=0).tolist()
    R["res_dp"] = {q: np.sum([p["res_dp"][q] for p in parts], axis=0).tolist() for q in parts[0]["res_dp"]}
    R["max_ratio_L"] = max(p["max_ratio_L"] for p in parts)
    R["max_span_sqrt"] = max(p["max_span_sqrt"] for p in parts)
    R["max_dp"] = max((p["max_dp"] for p in parts), key=lambda t: t[1])
    R["max_dm"] = max((p["max_dm"] for p in parts), key=lambda t: t[1])
    R["max_w"] = max((p["max_w"] for p in parts), key=lambda t: t[2])
    R["max_wv"] = max((p["max_wv"] for p in parts), key=lambda t: t[2])
    rec, best = [], -1
    for p in parts:
        for n_, d in p["rec_dp"]:
            if d > best:
                rec.append([n_, d]); best = d
    R["rec_dp"] = rec
    rec, best = [], -1.0
    for p in parts:
        for n_, d in p["rec_w"]:
            w = d / (2 * math.log(n_)) ** 2
            if w > best:
                rec.append([n_, d, w]); best = w
    R["rec_w"] = rec
    return R


def offsets(lo, hi, procs=4, chunk=250_000, by_decade=False):
    cuts = sorted({lo, hi} | {10 ** e for e in range(1, 20) if lo < 10 ** e < hi})
    tasks = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        c = max(1000, min(chunk, (b - a) // (2 * procs) + 1))
        tasks += [(x, min(x + c, b)) for x in range(a, b, c)]
    with Pool(procs) as pool:
        parts = pool.map(_offsets_chunk, tasks, chunksize=1)
    R = _merge(parts)
    if by_decade:
        dec = {}
        for a, b in zip(cuts[:-1], cuts[1:]):
            d = _merge([p for p in parts if a <= p["lo"] < b])
            for k in ("rec_dp", "rec_w", "res_dp"):
                d.pop(k, None)
            dec[str(len(str(b - 1)))] = d
        R["decades"] = dec
    return R


# --------------------------------------------------------------------------- route 1, D3
@njit(cache=True)
def _powmod(b, e, m):
    r = 1
    b %= m
    while e > 0:
        if e & 1:
            r = (r * b) % m
        b = (b * b) % m
        e >>= 1
    return r


@njit(cache=True)
def _sqrt_mod(a, p):
    """Tonelli-Shanks; a is a nonzero QR mod odd prime p (p < 2^31)."""
    if p % 4 == 3:
        return _powmod(a, (p + 1) // 4, p)
    q = p - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while _powmod(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m = s
    c = _powmod(z, q, p)
    t = _powmod(a, q, p)
    r = _powmod(a, (q + 1) // 2, p)
    while t != 1:
        i = 0
        tt = t
        while tt != 1:
            tt = (tt * tt) % p
            i += 1
        b = c
        for _ in range(m - i - 1):
            b = (b * b) % p
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return r


@njit(cache=True)
def _count_n2k(N, k, primes):
    """#{1 <= n <= N : n^2 + k prime}, exact (primes = all primes <= sqrt(N^2+k))."""
    comp = np.zeros(N + 1, np.uint8)
    comp[0] = 1
    for p in primes:
        if p == 2:
            # n^2 + k even iff n = k mod 2
            start = 2 if k % 2 == 0 else 1
            for n in range(start, N + 1, 2):
                if n * n + k != 2:
                    comp[n] = 1
            continue
        a = (-k) % p
        if a == 0:
            roots = (0, 0)
            nr = 1
        else:
            if _powmod(a, (p - 1) // 2, p) != 1:
                continue
            r = _sqrt_mod(a, p)
            roots = (r, p - r)
            nr = 2
        for j in range(nr):
            r0 = roots[j]
            n = r0 if r0 > 0 else p
            while n <= N:
                if n * n + k != p:
                    comp[n] = 1
                n += p
    c = 0
    for n in range(1, N + 1):
        if comp[n] == 0:
            c += 1
    return c


def _count_task(args):
    N, k = args
    hi = math.isqrt(N * N + k) + 1
    primes = simple_sieve(hi).astype(np.int64)
    return k, int(_count_n2k(N, k, primes))


def _fund_disc(k):
    """Fundamental discriminant D with (-k|p) = chi_D(p) for odd p not dividing k."""
    m = k
    f = 2
    while f * f <= m:
        while m % (f * f) == 0:
            m //= f * f
        f += 1
    D = -m
    return D if D % 4 == 1 else 4 * D


def _class_number(D):
    """h(D) for D < 0 by counting reduced forms."""
    h = 0
    a = 1
    while 3 * a * a <= -D:
        for b in range(-a + 1, a + 1):
            if (b * b - D) % (4 * a):
                continue
            c = (b * b - D) // (4 * a)
            if c < a:
                continue
            if c == a and b < 0:
                continue
            if math.gcd(math.gcd(a, abs(b)), c) != 1:
                continue
            h += 1
        a += 1
    return h


def _kron(D, p):
    if p == 2:
        if D % 2 == 0:
            return 0
        return 1 if D % 8 in (1, 7) else -1
    r = pow(D % p, (p - 1) // 2, p)
    return 0 if r == 0 else (1 if r == 1 else -1)


def bh_constant(k, P=10 ** 6):
    """C(k) = prod_{p odd, p !| k} (1 - (-k|p)/(p-1)), via L(1, chi_D) (class number
    formula) times an absolutely convergent product; also the plain truncated product."""
    D = _fund_disc(k)
    h = _class_number(D)
    w = 6 if D == -3 else (4 if D == -4 else 2)
    L1 = 2 * math.pi * h / (w * math.sqrt(-D))
    ps = [int(p) for p in simple_sieve(P)]
    # prod over p !| 2k of (1 - chi/p) = 1 / (L1 * prod_{p | 2k} (1 - chi(p)/p))
    bad = [p for p in ps if p == 2 or k % p == 0]
    big = [q for q in _prime_factors(2 * k) if q > P]
    prod_bad = 1.0
    for p in bad + big:
        prod_bad *= 1 - _kron(D, p) / p
    main = 1.0 / (L1 * prod_bad)
    corr = 1.0
    trunc = 1.0
    for p in ps:
        if p == 2 or k % p == 0:
            continue
        c = _kron(D, p)
        corr *= (1 - c / (p - 1)) / (1 - c / p)
        trunc *= 1 - c / (p - 1)
    return main * corr, trunc, D, h


def _prime_factors(m):
    out, f = [], 2
    while f * f <= m:
        if m % f == 0:
            out.append(f)
            while m % f == 0:
                m //= f
        f += 1
    if m > 1:
        out.append(m)
    return out


def _sum_inv_log(N, k, exact_to=10 ** 6):
    n = np.arange(1, min(N, exact_to) + 1, dtype=np.float64)
    s = float(np.sum(1.0 / np.log(n * n + k)))
    return s


def offset_densities(N, kmax=100, procs=4):
    tasks = [(N, k) for k in range(1, kmax + 1)]
    with Pool(procs) as pool:
        counts = dict(pool.map(_count_task, tasks, chunksize=1))
    # shared tail sum_{n > 1e6} 1/log(n^2) (k/n^2 < 1e-10 there)
    E = min(N, 10 ** 6)
    tail = 0.0
    a = E + 1
    while a <= N:
        b = min(a + 10 ** 7, N + 1)
        n = np.arange(a, b, dtype=np.float64)
        tail += float(np.sum(0.5 / np.log(n)))
        a = b
    rows = []
    for k in range(1, kmax + 1):
        C, Ct, D, h = bh_constant(k)
        S = _sum_inv_log(N, k) + tail
        pred = C * S
        obs = counts[k]
        rows.append({"k": k, "C": C, "C_trunc": Ct, "D": D, "h": h, "obs": obs, "pred": pred,
                     "ratio": obs / pred if pred else None,
                     "z": (obs - pred) / math.sqrt(pred) if pred else None,
                     "cramer_pred": S})
    return rows


# --------------------------------------------------------------------------- route 1, D4 and Andrica
def interval_counts(nmax):
    xs = [n * n for n in range(1, nmax + 2)]
    pc = pi_checkpoints(xs)
    c = np.array([pc[(n + 1) ** 2] - pc[n * n] for n in range(1, nmax + 1)], np.int64)
    n = np.arange(1, nmax + 1, dtype=np.float64)
    # expected count: integral of 1/log t over (n^2, (n+1)^2) ~ (2n+1)/log(n^2+n)
    exp_ = (2 * n + 1) / np.log(n * n + n + 0.5)
    r = c / exp_
    i = int(np.argmin(r[9:])) + 9
    recs = []
    best = 1e9
    for j in range(nmax):
        if r[j] < best:
            best = r[j]; recs.append([j + 1, int(c[j]), float(r[j])])
    return {"nmax": nmax, "min_count": int(c.min()), "argmin_count": int(np.argmin(c)) + 1,
            "min_ratio_n>=10": [i + 1, int(c[i]), float(r[i])], "ratio_records": recs,
            "mean_ratio_last_1e4": float(r[-10000:].mean()), "sd_ratio_last_1e4": float(r[-10000:].std()),
            "counts_sample": c[:200].tolist()}


def andrica(X, seg=10 ** 9):
    """Records of sqrt(p_{k+1}) - sqrt(p_k) for p_{k+1} <= X (exact primes, float64)."""
    recs = []
    best = -1.0
    last = None
    dec = {}
    a = 0
    while a < X:
        b = min(a + seg, X + 1)
        P = primes_between(a, b)
        if last is not None:
            P = np.concatenate([[last], P])
        s = np.sqrt(P.astype(np.float64))
        d = np.diff(s)
        g = np.diff(P)
        for j in np.flatnonzero(d > best) if best < 0 else []:
            pass
        # records in order
        cm = np.maximum.accumulate(np.r_[best, d])[1:]
        idx = np.flatnonzero(d >= cm) if len(d) else []
        for j in idx:
            if d[j] > best:
                best = float(d[j]); recs.append([int(P[j]), int(P[j + 1]), best])
        # largest Andrica value per decade (by p)
        for e in range(1, 20):
            lo_, hi_ = 10 ** (e - 1), 10 ** e
            m = (P[:-1] >= lo_) & (P[:-1] < hi_)
            if m.any():
                v = float(d[m].max())
                dec[e] = max(dec.get(e, 0.0), v)
        last = int(P[-1])
        a = b
    return {"X": X, "records": recs, "max_by_decade": {f"1e{e - 1}..1e{e}": v for e, v in sorted(dec.items())}}


# --------------------------------------------------------------------------- route 2, models
def _sieve_mask(start, J, small):
    """mask[i, j] = start[i] + j + 1 has a prime factor p <= z (and != p itself)."""
    m = np.zeros((len(start), J), bool)
    j = np.arange(1, J + 1, dtype=np.int64)
    for p in small:
        r = np.asarray([int(s % p) for s in start], np.int64)
        first = (-r) % p                       # offset j with start + j = 0 mod p (j >= 0)
        first = np.where(first == 0, p, first)
        hit = ((j[None, :] - first[:, None]) % p) == 0
        m |= hit
    return m


def models(nsample, rng, J, z=100):
    """Monte Carlo of the first-prime offset for M0, M1, M2 at the given n values.
    Returns per-model arrays of delta and the exact conditional tails for M2."""
    small = _small_primes(z)
    boost = 1.0
    for p in small:
        boost /= 1 - 1 / p
    n = np.asarray(nsample, dtype=object)
    L = np.array([2 * math.log(int(v)) for v in n])
    q = np.minimum(boost / L, 1.0)
    # M2: true values n^2 + j
    sq = [int(v) * int(v) for v in n]
    mask2 = _sieve_mask(sq, J, small)
    # M1: a random start in [n^2, (n+1)^2)
    st = [s + int(rng.integers(0, 2 * int(v) + 1)) for s, v in zip(sq, n)]
    mask1 = _sieve_mask(st, J, small)
    U = rng.random((len(n), J))
    out = {}
    for name, mask in (("M2", mask2), ("M1", mask1)):
        succ = (~mask) & (U < q[:, None])
        d = np.where(succ.any(1), succ.argmax(1) + 1, J + 1)
        out[name] = d
    U0 = rng.random((len(n), J))
    succ0 = U0 < (1.0 / L)[:, None]
    out["M0"] = np.where(succ0.any(1), succ0.argmax(1) + 1, J + 1)
    out["L"] = L
    # exact conditional survivor counts for M2 tails: S(n, K) = # survivors j <= K
    out["surv2"] = np.cumsum(~mask2, axis=1)
    out["q"] = q
    return out


def m2_tail_max(n_lo, n_hi, rng, nsamp=4000, J=4000, z=100):
    """Predicted distribution of max_{n_lo<=n<n_hi} delta+(n) / log^2(n^2) under M2.
    P(delta > K | n) = (1-q)^{S(n,K)}; sum over n approximated by the sample mean x count.
    Each sampled n uses its own log n^2 (K = floor(w log^2 n^2)); v1.1 used one mid-range log for
    the whole range and a w grid starting at 0.2, which biased decade bands upward and clipped
    the lower edge of the top blocks (review of 8 Dec 2026)."""
    ns = np.unique(rng.integers(n_lo, n_hi, size=nsamp))
    small = _small_primes(z)
    boost = 1.0
    for p in small:
        boost /= 1 - 1 / p
    sq = [int(v) * int(v) for v in ns]
    mask = _sieve_mask(sq, J, small)
    S = np.cumsum(~mask, axis=1)                  # survivors up to K = 1..J
    L = 2 * np.log(ns.astype(np.float64))
    q = np.minimum(boost / L, 1.0)
    lq = np.log1p(-q)
    # expected number of n in [n_lo, n_hi) with delta > w log^2 n^2, as a function of w
    count = (n_hi - n_lo)
    Lmid = 2 * math.log(math.sqrt(n_lo * n_hi))
    ws = np.arange(0.05, 3.0, 0.001)
    rows = np.arange(len(ns))
    Ecount = np.empty(len(ws))
    for i, w in enumerate(ws):
        K = np.clip(np.floor(w * L * L).astype(int), 1, J)
        Ecount[i] = count * np.mean(np.exp(S[rows, K - 1] * lq))
    Pmax_le = np.exp(-Ecount)                     # P(max w <= ws)
    def q_(pr):
        i = int(np.searchsorted(Pmax_le, pr))
        return float(ws[min(i, len(ws) - 1)])
    return {"n_lo": int(n_lo), "n_hi": int(n_hi), "q025": q_(0.025), "median": q_(0.5), "q975": q_(0.975),
            "Lmid": Lmid, "w0": float(ws[0]), "dw": 0.001, "Ecount": [float(f"{v:.5g}") for v in Ecount]}


def failure_expectation(n0, z=100):
    """log10 of the M2 expected number of Legendre failures for n >= n0 (dominated by n0):
    P(delta+ > 2n+1) = (1-q)^{S(n, 2n+1)} with S ~ (2n+1) prod_{p<=z}(1 - rho_p/p) where the
    density of sieve survivors among n^2 + j averages prod (1-1/p) over j; use that mean."""
    small = _small_primes(z)
    dens = 1.0
    for p in small:
        dens *= 1 - 1 / p
    L = 2 * math.log(n0)
    q = min(1.0, (1 / dens) / L)
    S = (2 * n0 + 1) * dens
    log10_p = S * math.log10(1 - q)
    # sum over n >= n0 of a geometric-like tail: within a factor 1/(1 - ratio)
    return {"n0": n0, "log10_P_fail_at_n0": log10_p, "cramer_log10": (2 * n0 + 1) * math.log10(1 - 1 / L)}


# --------------------------------------------------------------------------- route 3, theorems
def theorem_table(ns=(10 ** 4, 10 ** 9, 7.05e13, 10 ** 20)):
    rows = []
    for n in ns:
        n = float(n)
        x = n * n
        L = math.log(x)
        rows.append({
            "n": n,
            "legendre_needs": 2 * n + 1,
            "oppermann_needs": n,
            # Carneiro-Milinovich-Soundararajan (RH, Thm 5): prime in [y, y + (22/25) sqrt(y) log y], y >= 4;
            # with y = n^2 + 1: delta+(n) <= 1 + (22/25) sqrt(n^2 + 1) log(n^2 + 1)
            "RH_CMS": 1 + 22 / 25 * math.sqrt(x + 1) * math.log(x + 1),
            # Baker-Harman-Pintz: [x, x + x^0.525] for x > x0 (x0 not explicit)
            "BHP_0525": x ** 0.525,
            # Dusart (2018, Ramanujan J.): prime in (x, x(1 + 1/log^3 x)] for x >= 89693
            "Dusart_2018": x / L ** 3,
            # Cramer conjecture scale
            "cramer_log2": L * L,
            "granville_2e^-g_log2": 2 * math.exp(-0.5772156649) * L * L,
        })
    return rows


def run(out, quick=False, procs=4):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {"prereg_commit": "adae3a7", "quick": quick}
    N1 = 2 * 10 ** 5 if quick else 10 ** 8
    N3 = 10 ** 5 if quick else 10 ** 8
    kmax = 20 if quick else 100
    blocks = [9, 12] if quick else list(range(9, 17))
    bsize = 20_000 if quick else 10 ** 6
    R["N1"] = N1; R["N3"] = N3; R["kmax"] = kmax; R["block_size"] = bsize
    # D1
    R["D1"] = offsets(2, N1 + 1, procs=procs, chunk=50_000 if quick else 250_000, by_decade=True)
    R["D1_decades"] = R["D1"].pop("decades")
    print(f"D1 done n<={N1}: fails L/O {R['D1']['fail_L']}/{R['D1']['fail_O_right']}/{R['D1']['fail_O_left']}  {time.time()-t0:.0f}s", flush=True)
    # D2
    R["D2"] = {}
    for k in blocks:
        lo = 10 ** k
        R["D2"][str(k)] = offsets(lo, lo + bsize, procs=procs, chunk=max(5000, bsize // (4 * procs)))
        print(f"D2 1e{k} done {time.time()-t0:.0f}s", flush=True)
    # D3
    R["D3"] = offset_densities(N3, kmax, procs=procs)
    print(f"D3 done {time.time()-t0:.0f}s", flush=True)
    # D4 and Andrica
    R["D4"] = interval_counts(2000 if quick else 10 ** 5)
    R["andrica"] = andrica(10 ** 7 if quick else 10 ** 10)
    print(f"D4/Andrica done {time.time()-t0:.0f}s", flush=True)
    # models
    rng = np.random.default_rng(20261207)
    R["models"] = {}
    for k in blocks:
        lo = 10 ** k
        ns = lo + rng.permutation(bsize)[: (5000 if quick else 100_000)]
        Lmax = 2 * math.log(lo + bsize)
        J = int(14 * Lmax)
        sim = models(ns, rng, J)
        R["models"][str(k)] = {m: np.histogram(sim[m] / sim["L"], UBINS)[0].tolist() for m in ("M0", "M1", "M2")}
        R["models"][str(k)]["mean"] = {m: float(np.mean(sim[m] / sim["L"])) for m in ("M0", "M1", "M2")}
        R["models"][str(k)]["dp_small"] = {m: np.bincount(np.minimum(sim[m], 400), minlength=401).tolist() for m in ("M0", "M1", "M2")}
        R["models"][str(k)]["nsim"] = len(ns)
    print(f"models done {time.time()-t0:.0f}s", flush=True)
    R["tail_pred"] = [m2_tail_max(max(10, 10 ** (e - 1)), 10 ** e, rng, nsamp=1000 if quick else 4000)
                      for e in range(3, int(math.log10(N1)) + 1)]
    R["tail_pred_blocks"] = [m2_tail_max(10 ** k, 10 ** k + bsize, rng, nsamp=1000 if quick else 4000) for k in blocks]
    R["failure"] = [failure_expectation(int(n0)) for n0 in (10 ** 4, 2 * 10 ** 9, 7.05e13)]
    R["theorems"] = theorem_table()
    R["seconds"] = time.time() - t0
    with open(os.path.join(out, "legendre.json"), "w") as f:
        json.dump(R, f)
    return R
