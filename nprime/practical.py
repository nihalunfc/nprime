"""Phase 7D: N6 in practical systems.

N6 (adopted 7 December 2026) is a primality detector with two halves: a
periodic sieve (no prime factor <= Q, the Bragg / Chinese-remainder half) and
a spectral half (the zeta-zero sum, a bank of log-time tones). This module
asks where each half does useful work in real engineering, and benchmarks it
against the standard designs with plain numbers.

  P1  Design-size oracle     N6 picks the prime sizes that standards use
                             (LTE/NR Zadoff-Chu lengths = largest prime below
                             M = 12 N_RB; PRACH 139/571/839/1151; diffuser,
                             MURA, Costas, LPS sizes); exact range vs number
                             of zeros K; cost per call vs Miller-Rabin
  P2  Cost of a wrong call   what each system loses when it is handed a
                             composite: ZC cross-correlation, QRD diffusion,
                             MURA side-lobes, Welch Costas, Reed-Solomon over
                             Z/N erasure decoding. Uses N6's own false primes
                             at small K
  P3  Radar pulse positions  pulse trains at prime positions (an N6 output
                             used directly) vs the Erdos-Turan Golomb ruler
                             (needs a prime p) vs random vs uniform
  P4  Multi-PRF range        the sieve half as a radar: range from residues
                             modulo several pulse-repetition counts (CRT);
                             prime vs coprime-composite vs non-coprime sets
  P5  Zeta-chirp sonar bank  the spectral half as a waveform: each zero term
                             cos(g ln t) is a hyperbolic-FM chirp. Doppler
                             tolerance vs linear FM, and a multi-user bank
                             with chirp rates = zeta zeros vs GUE, Poisson and
                             uniform spacing

``nprime practical --out DIR`` writes figures p01-p05 and ``practical.json``.
Needs 5,000 cached zeta zeros (data/zeta_zeros.npy); --quick uses 600.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time

import numpy as np

from .sieve import is_prime_table
from .nature import peak_score, n6_score
from .prime_uses import (zadoff_chu, diffuser_lobes, diffusion_coeff, mura, squares_mask, psf,
                         ambiguity, welch_costas, primitive_root)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def n6_is_prime(n, zeros, Q=31):
    """N6 decision (score > 1/2) for an array of integers n >= 2."""
    n = np.atleast_1d(np.asarray(n, np.int64))
    s, _ = n6_score(n, zeros, Q)
    return s > 0.5


def miller_rabin(n):
    """Deterministic Miller-Rabin for n < 3.3e24 (bases = first 13 primes)."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    for p in small:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def first_error(zeros, X, Q=31):
    n = np.arange(2, X + 1)
    call = n6_is_prime(n, zeros, Q)
    isp = is_prime_table(X + 1)[2:]
    bad = np.flatnonzero(call != isp)
    false_primes = n[call & ~isp].tolist()
    missed = n[~call & isp].tolist()
    return (int(n[bad[0]]) if bad.size else None), false_primes, missed


def largest_prime_below(M, test):
    m = M - 1
    while m >= 2 and not test(m):
        m -= 1
    return m


# --------------------------------------------------------------------------
# P1. Design-size oracle
# --------------------------------------------------------------------------

# Prime sizes fixed in standards and classic designs (all must be prime).
DESIGN_SIZES = {
    "LTE/NR PRACH short (139)": 139,
    "NR PRACH (571, 1151; unlicensed bands)": [571, 1151],
    "LTE/NR PRACH long (839)": 839,
    "Schroeder QRD / PRD diffusers (7-31)": [7, 11, 13, 17, 19, 23, 29, 31],
    "MURA coded apertures (5-61)": [5, 13, 17, 29, 37, 41, 53, 61],
    "Welch Costas radar arrays (p = n + 1)": [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61],
    "LPS Ramanujan graphs (p, q = 1 mod 4)": [5, 13, 17, 29, 37, 41, 53, 61, 73],
}


def p1_oracle(zeros, Ks=(250, 500, 1000, 2000, 5000), Q=31, nrb_max=275):
    K_all = zeros.size
    Ks = [k for k in Ks if k <= K_all]
    table = is_prime_table(4000)
    exact = {}
    for K in Ks:
        fe, fp, ms = first_error(zeros[:K], 3500, Q)
        exact[str(K)] = dict(first_error=fe, T=float(zeros[K - 1]), false_primes_below_3500=fp[:12],
                             missed_below_3500=ms[:12], n_false=len(fp), n_missed=len(ms))
    # fixed sizes
    fixed = {}
    for k, v in DESIGN_SIZES.items():
        v = v if isinstance(v, list) else [v]
        fixed[k] = {str(K): bool(np.all(n6_is_prime(v, zeros[:K], Q))) for K in Ks}
    # ZC length = largest prime below M = 12 * N_RB (LTE 36.211 5.5.1.1; NR 38.211 5.2.2.1)
    nrb = np.arange(3, nrb_max + 1)
    truth = np.array([largest_prime_below(12 * r, lambda m: bool(table[m])) for r in nrb])
    zc = {}
    for K in Ks:
        z = zeros[:K]
        # one vectorised pass over all candidates, then walk down
        call = np.zeros(12 * nrb_max + 1, bool)
        call[2:] = n6_is_prime(np.arange(2, 12 * nrb_max + 1), z, Q)
        got = np.array([largest_prime_below(12 * r, lambda m: bool(call[m])) for r in nrb])
        wrong = nrb[got != truth]
        safe = float(np.mean(table[got[got != truth]])) if wrong.size else 1.0
        zc[str(K)] = dict(correct_share=float(np.mean(got == truth)), wrong_pick_is_prime_share=safe,
                          first_wrong_nrb=(int(wrong[0]) if wrong.size else None),
                          wrong_examples=[dict(nrb=int(r), M=int(12 * r), n6=int(g), truth=int(t))
                                          for r, g, t in zip(nrb, got, truth) if g != t][:6],
                          max_correct_nrb_prefix=int(nrb[np.argmax(got != truth)] - 1) if wrong.size else int(nrb[-1]))
    # cost per decision
    z = zeros
    ns = np.arange(2, 3001)
    t = time.perf_counter()
    for _ in range(3):
        n6_is_prime(ns, z, Q)
    n6_vec = (time.perf_counter() - t) / (3 * ns.size)
    t = time.perf_counter()
    for m in ns[:400]:
        n6_is_prime([m], z, Q)
    n6_one = (time.perf_counter() - t) / 400
    t = time.perf_counter()
    for _ in range(20):
        for m in ns:
            miller_rabin(int(m))
    mr = (time.perf_counter() - t) / (20 * ns.size)
    t = time.perf_counter()
    for _ in range(20):
        for m in ns:
            all(m % d for d in range(2, int(m ** 0.5) + 1))
    td = (time.perf_counter() - t) / (20 * ns.size)
    cost = dict(n6_vectorised_s=n6_vec, n6_single_s=n6_one, miller_rabin_s=mr, trial_division_s=td,
                n6_flops_per_call=int(2 * z.size), mr_mults_per_call_approx=int(13 * 2 * 12))
    return dict(K=Ks, exact=exact, fixed=fixed, zc=zc, nrb=nrb.tolist(), cost=cost)


# --------------------------------------------------------------------------
# P2. Cost of a wrong call
# --------------------------------------------------------------------------


def zc_worst_cross(N, roots=None):
    roots = roots or [u for u in range(1, N) if math.gcd(u, N) == 1]
    F0 = np.fft.fft(zadoff_chu(roots[0], N))
    w = 0.0
    for b in roots[1:]:
        cc = np.abs(np.fft.ifft(F0 * np.conj(np.fft.fft(zadoff_chu(b, N))))) / N
        w = max(w, float(cc.max()))
    return w


def qrd_worst(N):
    qr = lambda n, M: (n * n) % M
    return float(min(diffusion_coeff(diffuser_lobes(N, qr, h)) for h in range(1, N)))


def mura_psl(N, prime):
    A, G = (mura(N) if prime else squares_mask(N))
    P = psf(A, G)
    peak = P.max()
    side = np.abs(P[P < peak - 1e-9])
    return float(side.max() / peak)


def costas_from(N):
    """Welch construction run on N: powers of the best generator mod N.
    For composite N the powers do not visit every residue, so the 'array' has
    repeated rows; we report the share of distinct rows and the worst
    time-frequency overlap (1 = perfect Costas)."""
    best = None
    for g in range(2, N):
        if math.gcd(g, N) != 1:
            continue
        seq = np.array([pow(g, i, N) for i in range(1, N)]) - 1
        cover = len(set(seq.tolist())) / (N - 1)
        if best is None or cover > best[0]:
            best = (cover, seq)
    cover, seq = best
    A = ambiguity(seq)
    n = seq.size
    A[n - 1, n - 1] = 0
    return float(cover), int(A.max())


def rs_erasure_failure(N, k=None, trials=400, seed=0):
    """Reed-Solomon style code over Z/N: codeword = values of a degree < k
    polynomial at n = N - 1 distinct nonzero points. Any n - k erasures are
    correctable iff every k x k Vandermonde minor is invertible mod N. Returns
    the share of random erasure patterns (exactly n - k erased) that cannot be
    decoded. Over a field (N prime) it is 0."""
    rng = np.random.default_rng(seed)
    pts = np.arange(1, N)
    n = pts.size
    k = k or max(2, n // 3)
    fail = 0
    for _ in range(trials):
        keep = np.sort(rng.choice(n, k, replace=False))
        xs = pts[keep]
        # det of Vandermonde = prod (xj - xi); invertible mod N iff gcd(det, N) = 1
        ok = all(math.gcd(int(xs[j] - xs[i]), N) == 1 for i in range(k) for j in range(i + 1, k))
        fail += not ok
    return fail / trials


def p2_wrong_call(zeros, Q=31):
    # N6's own false primes at small zero counts, within practical design sizes
    picks = {}
    for q in (3, 7, 31):
        for K in (200, 1000, 2000):
            if K <= zeros.size:
                _, fp, ms = first_error(zeros[:K], 3000, q)
                picks[f"Q={q}, K={K}"] = dict(false_primes=fp[:8], n_false=len(fp), n_missed=len(ms))
    # one representative per system: nearest composite N6 accepts vs the true prime
    rows = []
    # small design sizes: N6 with Q >= 7 is exact there by its sieve alone, so these
    # composites are hypothetical slips; large sizes: composites N6 really accepted above
    cases = [(29, 25, "hypothetical"), (31, 35, "hypothetical"), (59, 55, "hypothetical"), (61, 65, "hypothetical"),
             (613, 611, "N6 Q=7, K=200"), (647, 649, "N6 Q=7, K=200"), (1367, 1369, "N6 Q=31, K=500-1000"),
             (2207, 2209, "N6 Q=31, K=2000")]
    for p, c, src in cases:
        r = dict(prime=p, composite=c, factor=_factor(c), source=src)
        r["zc_prime"] = zc_worst_cross(p)
        r["zc_composite"] = zc_worst_cross(c)
        r["zc_ideal_prime"] = 1 / math.sqrt(p)
        r["zc_roots_prime"] = p - 1
        r["zc_roots_composite"] = sum(math.gcd(u, c) == 1 for u in range(1, c))
        if p <= 61:
            r["qrd_prime"] = qrd_worst(p)
            r["qrd_composite"] = qrd_worst(c)
            r["mura_prime"] = mura_psl(p, True)
            r["mura_composite"] = mura_psl(c, False)
            r["costas_prime"] = costas_from(p)
            r["costas_composite"] = costas_from(c)
        if p <= 700:
            r["rs_fail_prime"] = rs_erasure_failure(p, trials=200)
            r["rs_fail_composite"] = rs_erasure_failure(c, trials=200)
        rows.append(r)
        print(f"  P2 {p} vs {c} done")
    return dict(n6_false_primes=picks, rows=rows)


def _factor(n):
    f, m, d = [], n, 2
    while d * d <= m:
        while m % d == 0:
            f.append(d)
            m //= d
        d += 1
    if m > 1:
        f.append(m)
    return "x".join(map(str, f))


# --------------------------------------------------------------------------
# P3. Radar pulse positions
# --------------------------------------------------------------------------


def erdos_turan(p):
    """Erdos-Turan Golomb ruler: marks 2 p k + (k^2 mod p), k = 0..p-1 (p prime)."""
    k = np.arange(p)
    return 2 * p * k + (k * k) % p


def max_coincidence(marks):
    """Largest number of pulse pairs sharing one delay (aperiodic autocorrelation
    side-lobe of the 0/1 pulse train). 1 = Golomb ruler (ideal)."""
    marks = np.asarray(marks, np.int64)
    d = (marks[:, None] - marks[None, :])
    d = d[d > 0]
    return int(np.bincount(d).max())


def p3_pulses(zeros, sizes=(7, 11, 13, 17, 19, 23, 29, 31), seed=0, Q=31):
    rng = np.random.default_rng(seed)
    rows = []
    for p in sizes:
        et = erdos_turan(p)
        span = int(et.max()) + 1
        # prime positions, as N6 calls them, in a window of the same span starting at span
        win = np.arange(span, 3 * span)
        pm = win[is_prime_table(3 * span)[span:3 * span]][:p]
        rand = [max_coincidence(np.sort(rng.choice(span, p, replace=False))) for _ in range(200)]
        uni = np.round(np.linspace(0, span - 1, p)).astype(int)
        rows.append(dict(p=p, span=span, golomb_erdos_turan=max_coincidence(et), prime_positions=max_coincidence(pm),
                         random_mean=float(np.mean(rand)), random_best=int(np.min(rand)), uniform=max_coincidence(uni),
                         erdos_turan_is_golomb=max_coincidence(et) == 1))
    # pulse train at every prime in [X, X+L): how the worst side-lobe grows
    grow = []
    isp = is_prime_table(200_000)
    for L in (100, 300, 1000, 3000, 10000, 30000):
        X = 100_000
        m = np.flatnonzero(isp[X:X + L]) + X
        r = np.sort(rng.choice(L, m.size, replace=False))
        grow.append(dict(L=L, pulses=int(m.size), prime=max_coincidence(m), random=max_coincidence(r),
                         prime_lag=int(np.argmax(np.bincount((m[:, None] - m[None, :])[(m[:, None] - m[None, :]) > 0])))))
    return dict(rows=rows, growth=grow)


# --------------------------------------------------------------------------
# P4. Multi-PRF range resolution (Chinese remainder = N6's sieve half)
# --------------------------------------------------------------------------


def crt_solve(res, mods, rmax, tol=0):
    """All ranges r in [0, rmax) consistent with the measured residues within tol bins."""
    r = np.arange(rmax)
    ok = np.ones(rmax, bool)
    for a, m in zip(res, mods):
        d = np.abs((r - a + m // 2) % m - m // 2)
        ok &= d <= tol
    return np.flatnonzero(ok)


def p4_multiprf(trials=4000, seed=0):
    rng = np.random.default_rng(seed)
    sets = {"primes 7, 11, 13": (7, 11, 13), "coprime composites 8, 9, 11": (8, 9, 11),
            "non-coprime 8, 10, 12": (8, 10, 12), "primes 29, 31, 37": (29, 31, 37),
            "coprime 27, 32, 35": (27, 32, 35), "non-coprime 30, 32, 36": (30, 32, 36),
            "robust 4 x primes (7, 11, 13)": (28, 44, 52), "robust 6 x primes (3, 5, 7)": (18, 30, 42),
            "robust 8 x primes (3, 5, 7)": (24, 40, 56)}
    out = {}
    for name, mods in sets.items():
        lcm = math.lcm(*mods)
        row = dict(mods=list(mods), sum=int(sum(mods)), unambiguous=int(lcm))
        for tol, jitter in ((0, 0), (1, 1)):
            unique = 0
            right = 0
            for _ in range(trials):
                R = int(rng.integers(0, lcm))
                res = [(R + int(rng.integers(-jitter, jitter + 1))) % m for m in mods]
                sol = crt_solve(res, mods, lcm, tol)
                # cluster neighbouring solutions (they are the same target)
                if sol.size:
                    groups = np.split(sol, np.flatnonzero(np.diff(sol) > 2 * tol + 1) + 1)
                    unique += len(groups) == 1
                    right += len(groups) == 1 and abs(int(np.median(groups[0])) - R) <= tol
            row[f"unique_tol{tol}"] = unique / trials
            row[f"correct_tol{tol}"] = right / trials
        out[name] = row
    # best unambiguous range for a fixed budget of pulse-count sum S (three PRFs)
    best = []
    for S in (30, 45, 60, 90, 120):
        top = max(((a, b, S - a - b) for a in range(2, S) for b in range(a + 1, S) if S - a - b > b),
                  key=lambda t: math.lcm(*t))
        best.append(dict(S=S, mods=list(top), lcm=int(math.lcm(*top)),
                         all_prime=all(miller_rabin(x) for x in top), pairwise_coprime=all(math.gcd(x, y) == 1 for x, y in itertools.combinations(top, 2))))
    return dict(rows=out, best_for_budget=best)


# --------------------------------------------------------------------------
# P5. Zeta-chirp sonar bank (N6's spectral half as a waveform)
# --------------------------------------------------------------------------


def hfm(gamma, t):
    """Hyperbolic FM chirp: phase gamma ln t, instantaneous frequency gamma / (2 pi t)."""
    return np.exp(1j * gamma * np.log(t))


def lfm2(fa, fb, t, t0=1.0, t1=2.0):
    """Linear FM sweeping fa -> fb over [t0, t1] (same band and direction as the HFM)."""
    tt = t - t0
    return np.exp(2j * np.pi * (fa * tt + 0.5 * (fb - fa) / (t1 - t0) * tt ** 2))


def doppler_loss(sig_fn, t0, t1, etas, n=8000):
    """Peak of the normalised matched-filter output for an echo compressed in
    time by eta (target closing at speed v: eta = 1 + 2v/c). The pulse lives on
    [t0, t1]; the echo e(t) = s(eta t) on [t0/eta, t1/eta]. All delays searched."""
    t = np.linspace(0.8 * t0, 1.2 * t1, n)
    box = lambda x: (x >= t0) & (x <= t1)
    s = sig_fn(t) * box(t)
    out = []
    for eta in etas:
        e = sig_fn(t * eta) * box(t * eta)
        m = 1 << (2 * t.size - 1).bit_length()
        c = np.abs(np.fft.ifft(np.fft.fft(e, m) * np.conj(np.fft.fft(s, m))))
        out.append(float(c.max() / math.sqrt(np.sum(np.abs(s) ** 2) * np.sum(np.abs(e) ** 2))))
    return out


def bank_worst_cross(gammas, U=1.0):
    """Channels exp(i g u) on log-time u in [0, U]: |<a, b>| / U = |sinc((ga - gb) U / 2)|.
    Doppler = shift in u, which only multiplies each channel by a phase, so the
    numbers hold for any closing speed. Returns worst pair and mean."""
    g = np.sort(np.asarray(gammas, float))
    d = np.abs(g[:, None] - g[None, :])[np.triu_indices(g.size, 1)]
    x = d * U / 2
    c = np.abs(np.sinc(x / np.pi))
    return float(c.max()), float(np.sort(c)[-max(1, c.size // 100):].mean())


def p5_sonar(zeros, seed=0):
    rng = np.random.default_rng(seed)
    # (a) Doppler tolerance: one zeta-zero chirp (gamma_1000) vs LFM, same band and length
    g = float(zeros[min(999, zeros.size - 1)])
    f0, f1 = g / (2 * np.pi * 2.0), g / (2 * np.pi * 1.0)
    etas = np.round(1 + np.array([0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05]), 4)
    dop = dict(etas=etas.tolist(), hfm=doppler_loss(lambda tt: hfm(g, tt), 1.0, 2.0, etas),
               lfm=doppler_loss(lambda tt: lfm2(f1, f0, tt), 1.0, 2.0, etas), gamma=g, band=[f0, f1])
    # (b) multi-user bank: K channels, chirp rates from 4 sources with the same mean spacing
    def unit(gs):
        gs = np.sort(gs)
        return (gs - gs[0]) / np.mean(np.diff(gs))
    from .nature import gue_levels
    rows = []
    for K in (8, 16, 32, 64, 128):
        res = {"zeta zeros": [], "GUE": [], "Poisson": [], "uniform": []}
        starts = rng.integers(500, zeros.size - K - 1, 60)
        for s in starts:
            z = zeros[s:s + K + 1]
            # unfold: local mean spacing 2 pi / ln(g / 2 pi)
            u = (z / (2 * np.pi)) * np.log(z / (2 * np.pi * np.e))
            res["zeta zeros"].append(bank_worst_cross(unit(u)[:K] * 2 * np.pi * 1.0, 1.0)[0])
        for i in range(60):
            res["GUE"].append(bank_worst_cross(unit(gue_levels(K + 1, seed=1000 + i))[:K] * 2 * np.pi, 1.0)[0])
            res["Poisson"].append(bank_worst_cross(unit(np.cumsum(rng.exponential(1, K)))[:K] * 2 * np.pi, 1.0)[0])
        res["uniform"].append(bank_worst_cross(np.arange(K) * 2 * np.pi, 1.0)[0])
        rows.append(dict(K=K, **{k: dict(mean=float(np.mean(v)), p90=float(np.quantile(v, 0.9))) for k, v in res.items()}))
    # (c) smallest spacing (what sets the worst pair): zeros vs GUE vs Poisson, in mean spacings
    zz = zeros[500:]
    u = (zz / (2 * np.pi)) * np.log(zz / (2 * np.pi * np.e))
    sp_z = np.diff(u)
    sp_g = np.diff(unit(gue_levels(4000, seed=77)))
    sp_p = rng.exponential(1, sp_z.size)
    small = {k: dict(share_below_0_25=float(np.mean(v < 0.25)), share_below_0_5=float(np.mean(v < 0.5)), min=float(v.min()))
             for k, v in (("zeta zeros", sp_z), ("GUE", sp_g), ("Poisson", sp_p))}
    return dict(doppler=dop, bank=rows, spacings=small)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

C = dict(prime="#338ced", comp="#eb6263", alt="#e76624", ok="#00a888", grey="#8a8a8a", ink="#222222")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def _fig_oracle(path, p1):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    Ks = p1["K"]
    fe = [p1["exact"][str(k)]["first_error"] or 3500 for k in Ks]
    T = [p1["exact"][str(k)]["T"] for k in Ks]
    ax[0].plot(Ks, fe, "o-", color=C["prime"], label="N6 first wrong call")
    ax[0].plot(Ks, np.array(T) * 0.56, "--", color=C["grey"], label="0.56 T (blur limit)")
    for lab, v, c in (("PRACH 839", 839, C["alt"]), ("NR PRACH 1151", 1151, C["alt"]), ("LTE 110 RB: 1319", 1319, C["ok"]),
                      ("275 RB x 12: 3299", 3299, C["comp"])):
        ax[0].axhline(v, color=c, lw=0.9, alpha=0.7)
        ax[0].text(Ks[0], v * 1.04, lab, fontsize=8, color=c)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("zeta zeros used, K")
    ax[0].set_ylabel("exact up to n")
    ax[0].set_title("How far N6 is exact, against sizes used in 4G/5G")
    ax[0].legend(fontsize=8, loc="lower right")
    _style(ax[0])
    share = [p1["zc"][str(k)]["correct_share"] for k in Ks]
    pref = [p1["zc"][str(k)]["max_correct_nrb_prefix"] for k in Ks]
    ax[1].bar(range(len(Ks)), share, color=C["prime"])
    for i, (s, pr) in enumerate(zip(share, pref)):
        ax[1].text(i, s + 0.01, f"{s:.0%}\nok to {pr} RB", ha="center", fontsize=8)
    ax[1].set_xticks(range(len(Ks)), [f"K={k}" for k in Ks])
    ax[1].set_ylim(0, 1.15)
    ax[1].set_ylabel("share of N_RB = 3..275 with correct ZC length")
    ax[1].set_title("Zadoff-Chu length = largest prime below 12 N_RB, picked by N6")
    _style(ax[1])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fig_wrong(path, p2):
    import matplotlib.pyplot as plt
    rows = p2["rows"]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2))
    lab = [f"{r['prime']} vs {r['composite']}" for r in rows]
    x = np.arange(len(rows))
    ax[0].bar(x - 0.2, [r["zc_prime"] for r in rows], 0.4, color=C["prime"], label="prime")
    ax[0].bar(x + 0.2, [r["zc_composite"] for r in rows], 0.4, color=C["comp"], label="composite")
    ax[0].set_xticks(x, lab, rotation=30, fontsize=8)
    ax[0].set_title("Zadoff-Chu: worst cross-correlation\n(lower = less interference)", fontsize=10)
    ax[0].legend(fontsize=8)
    sub = [r for r in rows if "qrd_prime" in r]
    xs = np.arange(len(sub))
    ls = [f"{r['prime']} vs {r['composite']}" for r in sub]
    ax[1].bar(xs - 0.2, [r["qrd_prime"] for r in sub], 0.4, color=C["prime"])
    ax[1].bar(xs + 0.2, [r["qrd_composite"] for r in sub], 0.4, color=C["comp"])
    ax[1].set_xticks(xs, ls, rotation=30, fontsize=8)
    ax[1].set_title("QR diffuser: worst harmonic\ndiffusion (higher = better)", fontsize=10)
    ax[2].bar(xs - 0.2, [r["mura_prime"] for r in sub], 0.4, color=C["prime"])
    ax[2].bar(xs + 0.2, [r["mura_composite"] for r in sub], 0.4, color=C["comp"])
    ax[2].set_xticks(xs, ls, rotation=30, fontsize=8)
    ax[2].set_title("Coded aperture: side-lobe / peak\n(0 = perfect image)", fontsize=10)
    rs = [r for r in rows if "rs_fail_prime" in r]
    xr = np.arange(len(rs))
    ax[3].bar(xr - 0.2, [r["rs_fail_prime"] for r in rs], 0.4, color=C["prime"])
    ax[3].bar(xr + 0.2, [r["rs_fail_composite"] for r in rs], 0.4, color=C["comp"])
    ax[3].set_xticks(xr, [f"{r['prime']} vs {r['composite']}" for r in rs], rotation=30, fontsize=8)
    ax[3].set_title("Reed-Solomon over Z/N: share of\nerasure patterns lost", fontsize=10)
    for a in ax:
        _style(a)
    fig.suptitle("What a system loses when its 'prime' is a composite (the kind of slip N6 makes past its range)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fig_pulses(path, p3):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    rows = p3["rows"]
    p = [r["p"] for r in rows]
    ax[0].plot(p, [r["golomb_erdos_turan"] for r in rows], "o-", color=C["ok"], label="Erdos-Turan ruler (prime p)")
    ax[0].plot(p, [r["prime_positions"] for r in rows], "s-", color=C["prime"], label="pulses at prime positions (N6 output)")
    ax[0].plot(p, [r["random_mean"] for r in rows], "^-", color=C["grey"], label="random positions (mean)")
    ax[0].plot(p, [r["uniform"] for r in rows], "x-", color=C["comp"], label="uniform spacing")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("number of pulses")
    ax[0].set_ylabel("worst side-lobe (pulse pairs at one delay)")
    ax[0].set_title("Radar pulse train: range side-lobes (1 = ideal)")
    ax[0].legend(fontsize=8)
    _style(ax[0])
    g = p3["growth"]
    ax[1].plot([r["pulses"] for r in g], [r["prime"] for r in g], "s-", color=C["prime"], label="every prime in a window")
    ax[1].plot([r["pulses"] for r in g], [r["random"] for r in g], "^-", color=C["grey"], label="random, same density")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("pulses")
    ax[1].set_ylabel("worst side-lobe")
    ax[1].set_title("Prime pulse trains pile up at delays 30, 210, 2310 (primorials)")
    ax[1].legend(fontsize=8)
    _style(ax[1])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fig_prf(path, p4):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    rows = p4["rows"]
    names = list(rows)
    cols = [C["prime"] if n.startswith("primes") else C["ok"] if n.startswith("coprime") else C["alt"] if n.startswith("robust") else C["comp"] for n in names]
    ax[0].barh(names, [rows[n]["unambiguous"] for n in names], color=cols)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("unambiguous range (range bins) = lcm")
    ax[0].set_title("Multi-PRF radar: range from residues (CRT)")
    _style(ax[0])
    ax[1].barh(names, [rows[n]["correct_tol1"] for n in names], color=cols)
    ax[1].set_xlim(0, 1)
    ax[1].set_xlabel("share of targets placed correctly, +/-1 bin measurement error")
    ax[1].set_title("Robustness with noisy residues")
    _style(ax[1])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fig_sonar(path, p5):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    d = p5["doppler"]
    sp = (np.array(d["etas"]) - 1) / 2 * 1500
    ax[0].plot(sp, d["hfm"], "o-", color=C["prime"], label="zeta-zero chirp cos(g ln t) (hyperbolic FM)")
    ax[0].plot(sp, d["lfm"], "s-", color=C["comp"], label="linear FM, same band and length")
    ax[0].set_xlabel("closing speed in water (m/s), c = 1500 m/s")
    ax[0].set_ylabel("matched-filter peak (1 = no loss)")
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Doppler tolerance of one zero term")
    ax[0].legend(fontsize=8)
    _style(ax[0])
    b = p5["bank"]
    K = [r["K"] for r in b]
    for k, c, m in (("zeta zeros", C["prime"], "o"), ("GUE", C["alt"], "s"), ("Poisson", C["grey"], "^"), ("uniform", C["ok"], "x")):
        ax[1].plot(K, [r[k]["mean"] for r in b], m + "-", color=c, label=k)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("channels in the bank")
    ax[1].set_ylabel("worst cross-talk between two channels")
    ax[1].set_title("Multi-user bank: chirp rates from zeros vs other spectra")
    ax[1].legend(fontsize=8)
    _style(ax[1])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def run(out="practical", quick=False):
    from .formulas.counting import zeta_zeros
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    zeros = zeta_zeros(600 if quick else 5000)
    R = {}
    R["P1"] = p1_oracle(zeros, Ks=(100, 250, 600) if quick else (250, 500, 1000, 2000, 5000), nrb_max=110 if quick else 275)
    _fig_oracle(os.path.join(out, "p01_oracle.jpg"), R["P1"])
    print(f"P1 done {time.time() - t0:.0f}s")
    R["P2"] = p2_wrong_call(zeros)
    _fig_wrong(os.path.join(out, "p02_wrong_call.jpg"), R["P2"])
    print(f"P2 done {time.time() - t0:.0f}s")
    R["P3"] = p3_pulses(zeros)
    _fig_pulses(os.path.join(out, "p03_pulses.jpg"), R["P3"])
    print(f"P3 done {time.time() - t0:.0f}s")
    R["P4"] = p4_multiprf(trials=500 if quick else 4000)
    _fig_prf(os.path.join(out, "p04_multiprf.jpg"), R["P4"])
    print(f"P4 done {time.time() - t0:.0f}s")
    R["P5"] = p5_sonar(zeros)
    _fig_sonar(os.path.join(out, "p05_sonar.jpg"), R["P5"])
    print(f"P5 done {time.time() - t0:.0f}s")
    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "practical.json"), "w") as f:
        json.dump(R, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return R
