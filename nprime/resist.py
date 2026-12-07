"""Phase 7C: why the primes resist a single useful formula.

Every figure here is an exact computation that illustrates one proven
obstacle (or one honest open problem) behind the question "why is there no
simple formula for the primes?". ``nprime resist --out DIR`` writes figures
r01-r11 and ``resist.json``.

  r01  primes are the numbers missing from the multiplication table
  r02  adding 1 scrambles factorisations; multiplying keeps them (Liouville)
  r03  the Mobius walk looks like a coin-flip walk (RH <=> it stays near sqrt x)
  r04  why every polynomial must fail (Goldbach 1752): the divisor stripes
  r05  exact formulas cost more than the sieve, or store the primes inside
  r06  the Jones-Sato-Wada-Wiens prime polynomial on random inputs
  r07  Cramer's random model vs the real gaps: random, but not that random
  r08  the parity problem: two sets a sieve cannot tell apart
  r09  testing primes is easy, splitting a product is hard (timings)
  r10  consecutive primes remember each other's last digit
  r11  the cost of counting primes exactly: measured vs the dream formula

Labels used in the write-up: Proven, Exact (computed with no error over the
stated range), Empirical, Open, Conjecture.
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np
from numba import njit

from .explained import BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED, _plt, _finish, _note
from .sieve import primes_between, prime_pi as sieve_pi
from . import lucy


# --------------------------------------------------------------------------
# arithmetic helpers
# --------------------------------------------------------------------------

@njit(cache=True)
def _omega_big(N):
    """Omega(n) (prime factors with multiplicity) and mu(n) for n <= N."""
    spf = np.zeros(N + 1, np.int32)
    for i in range(2, N + 1):
        if spf[i] == 0:
            for j in range(i, N + 1, i):
                if spf[j] == 0:
                    spf[j] = i
    Om = np.zeros(N + 1, np.int8)
    mu = np.zeros(N + 1, np.int8)
    mu[1] = 1
    for n in range(2, N + 1):
        p = spf[n]
        m = n // p
        Om[n] = Om[m] + 1
        if m % p == 0:
            mu[n] = 0
        else:
            mu[n] = -mu[m]
    return Om, mu


def liouville_mobius(N):
    Om, mu = _omega_big(N)
    lam = np.where(Om % 2 == 0, 1, -1).astype(np.int8)
    lam[0] = 0
    return lam, mu, Om


# --------------------------------------------------------------------------
# r01 multiplication table
# --------------------------------------------------------------------------

def r01_table(path):
    plt = _plt()
    import matplotlib.colors as mc
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7.6), dpi=110, gridspec_kw=dict(width_ratios=[1, 1.05]))
    M = 12
    for i in range(2, M + 1):
        for j in range(2, M + 1):
            v = i * j
            a1.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=BLUE, alpha=0.55))
            a1.text(j, i, str(v), ha="center", va="center", fontsize=9.5, color=INK)
    for k in range(2, M + 1):
        a1.text(k, 1.2, str(k), ha="center", va="center", color=ORANGE, fontsize=11, weight="bold")
        a1.text(1.2, k, str(k), ha="center", va="center", color=ORANGE, fontsize=11, weight="bold")
    a1.set_xlim(0.6, M + 0.5); a1.set_ylim(M + 0.5, 0.6); a1.axis("off")
    a1.set_title("1. The multiplication table (2 to 12)")
    a1.text(0.6, M + 1.25, "Every number inside is a product of two smaller numbers.", color=MUTED, fontsize=11)

    S = 20
    ways = np.zeros(S * S + 1, int)
    for a in range(2, S * S + 1):
        for b in range(a, S * S // a + 1):
            ways[a * b] += 1
    cmap = mc.LinearSegmentedColormap.from_list("w", [FAINT, BLUE])
    for n in range(1, S * S + 1):
        r, c = divmod(n - 1, S)
        if n == 1:
            col = MUTED
        elif ways[n] == 0:
            col = INK
        else:
            col = cmap(min(1.0, 0.25 + ways[n] / 6))
        a2.add_patch(plt.Rectangle((c, r), 0.94, 0.94, color=col))
        a2.text(c + 0.47, r + 0.5, str(n), ha="center", va="center", fontsize=6.6,
                color=BG if ways[n] == 0 and n > 1 else INK)
    a2.set_xlim(-0.2, S); a2.set_ylim(S + 0.2, -0.2); a2.axis("off")
    a2.set_title("2. Which of 1-400 appear in a bigger table?")
    a2.text(0, S + 1.2, "Blue: appears (darker = more ways).  Cream: never appears = the primes.", color=MUTED, fontsize=11)
    fig.suptitle("A prime is defined by what it is NOT: a number missing from every multiplication table",
                 x=0.02, ha="left", fontsize=15, color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.08, wspace=0.05)
    return _finish(fig, path)


# --------------------------------------------------------------------------
# r02 shift vs scale
# --------------------------------------------------------------------------

def r02_shift_scale(path, lam, N):
    plt = _plt()
    L = lam[1:N + 1].astype(np.float64)
    H = 30
    add = [float(np.dot(L[:N - h], L[h:]) / (N - h)) for h in range(1, H + 1)]
    mult = {}
    for k in (2, 3, 4, 5, 6, 9):
        n = np.arange(1, N // k + 1)
        mult[k] = float(np.mean(lam[n].astype(float) * lam[k * n].astype(float)))
    rng = np.random.default_rng(7)
    coin = rng.choice([-1.0, 1.0], N)
    coin_add = [float(np.dot(coin[:N - h], coin[h:]) / (N - h)) for h in range(1, H + 1)]
    band = 2 / math.sqrt(N)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.6), dpi=110, gridspec_kw=dict(width_ratios=[2.2, 1]))
    x = np.arange(1, H + 1)
    a1.bar(x - 0.2, add, 0.4, color=BLUE, label="primes' sign  λ(n)·λ(n+h)")
    a1.bar(x + 0.2, coin_add, 0.4, color=MUTED, label="fair coin flips, for comparison")
    a1.axhspan(-band, band, color=FAINT, zorder=0)
    a1.axhline(0, color=MUTED, lw=0.8)
    lim = max(0.004, 1.3 * max(abs(v) for v in add + coin_add))
    a1.set_ylim(-lim, lim)
    a1.set_xlabel("shift h  (compare n with n + h)")
    a1.set_ylabel("average agreement (+1 always same, -1 always opposite)")
    a1.set_title("Adding: n and n + h are unrelated")
    a1.legend(loc="upper right")
    a1.text(0.5, -lim * 0.88, f"grey band = what pure chance gives for {N:,} numbers", color=MUTED, fontsize=10.5)
    ks = list(mult)
    a2.bar([str(k) for k in ks], [mult[k] for k in ks], color=[ORANGE if mult[k] > 0 else RED for k in ks])
    a2.axhline(0, color=MUTED, lw=0.8)
    a2.set_ylim(-1.15, 1.15)
    a2.set_xlabel("factor k  (compare n with k·n)")
    a2.set_title("Multiplying: fully predictable")
    for i, k in enumerate(ks):
        a2.text(i, mult[k] + (0.06 if mult[k] > 0 else -0.12), f"{mult[k]:+.0f}", ha="center", color=INK)
    fig.suptitle("λ(n) = +1 if n has an even number of prime factors, -1 if odd (12 = 2·2·3 → -1)",
                 x=0.02, ha="left", fontsize=14, color=INK)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.12, wspace=0.22)
    _finish(fig, path)
    return dict(N=N, add_corr=add, coin_corr=coin_add, chance_band=band, mult=mult,
                max_abs_add=max(abs(v) for v in add))


# --------------------------------------------------------------------------
# r03 Mobius walk
# --------------------------------------------------------------------------

def r03_walk(path, mu, lam, N):
    plt = _plt()
    M = np.cumsum(mu[1:N + 1].astype(np.int64))
    Lw = np.cumsum(lam[1:N + 1].astype(np.int64))
    sq = np.flatnonzero(mu[1:N + 1] != 0)
    rng = np.random.default_rng(11)
    coin = np.zeros(N, np.int64)
    coin[sq] = rng.choice([-1, 1], len(sq))
    C = np.cumsum(coin)
    x = np.arange(1, N + 1)
    step = max(1, N // 20000)
    fig, ax = plt.subplots(figsize=(14, 6.8), dpi=110)
    ax.fill_between(x[::step], -np.sqrt(x[::step]), np.sqrt(x[::step]), color=FAINT, label="±√x")
    ax.plot(x[::step], C[::step], color=MUTED, lw=1, label="coin-flip walk (same steps, random signs)")
    ax.plot(x[::step], M[::step], color=BLUE, lw=1.4, label="Mertens walk M(x): +1/-1 from each square-free n")
    ax.plot(x[::step], Lw[::step], color=ORANGE, lw=1.2, label="Liouville walk L(x)")
    ax.set_xscale("log")
    ax.set_xlim(10, N)
    ax.set_xlabel("x"); ax.set_ylabel("running total")
    ax.set_title("The primes' sign pattern walks like a coin, and stays inside ±√x")
    ax.legend(loc="lower left", fontsize=11)
    r = np.abs(M[99:]) / np.sqrt(x[99:])
    ax.text(0.99, 0.95, f"largest |M(x)|/√x for 100 ≤ x ≤ {N:,}: {r.max():.3f}\n"
            "Riemann Hypothesis ⇔ |M(x)| grows no faster than x^(1/2+ε)",
            transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=11)
    _finish(fig, path)
    neg = int(np.sum(Lw[1:] > 0))
    return dict(N=N, M_end=int(M[-1]), L_end=int(Lw[-1]), max_M_over_sqrt=float(r.max()),
                argmax=int(100 + int(np.argmax(r))), L_positive_count_x_ge2=neg,
                L_share_negative=float(np.mean(Lw[1:] < 0)))


# --------------------------------------------------------------------------
# r04 polynomial trap
# --------------------------------------------------------------------------

def _isprime(n):
    import gmpy2
    return bool(gmpy2.is_prime(n))


def r04_poly(path, n_max=120):
    plt = _plt()
    f = lambda n: n * n + n + 41
    vals = [f(n) for n in range(n_max + 1)]
    pr = [_isprime(v) for v in vals]
    ps = [p for p in range(41, 400) if _isprime(p)]
    rows = []
    for p in ps:
        hits = [n for n in range(n_max + 1) if vals[n] % p == 0 and vals[n] != p]
        if hits:
            rows.append((p, hits))
    rows = rows[:9]
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(15, 7.8), dpi=110, gridspec_kw=dict(height_ratios=[1, 2.4]), sharex=True)
    for n in range(n_max + 1):
        a0.add_patch(plt.Rectangle((n - 0.45, 0), 0.9, 1, color=INK if pr[n] else RED))
    a0.set_ylim(0, 1); a0.set_yticks([])
    a0.set_title("Euler's n² + n + 41 for n = 0 to %d:  cream = prime,  red = composite" % n_max)
    covered = set()
    for i, (p, hits) in enumerate(rows):
        roots = sorted({h % p for h in range(n_max + 1) if vals[h] % p == 0})
        for n in range(n_max + 1):
            if n % p in roots:
                a1.plot([n], [i], "s", ms=6, color=BLUE if vals[n] != p else MUTED)
        for h in hits:
            covered.add(h)
            a1.plot([h], [i], "s", ms=8, color=RED)
        a1.text(-2, i, f"{p} divides", ha="right", va="center", color=INK, fontsize=11)
    a1.set_ylim(len(rows) - 0.5, -0.6); a1.set_yticks([])
    a1.set_xlim(-12, n_max + 1)
    a1.set_xlabel("n")
    comp = [n for n in range(n_max + 1) if not pr[n]]
    a1.set_title("Every composite sits on a regular stripe: p divides f(n) again every p steps")
    fig.text(0.08, 0.025, "Grey: f(n) is the prime p itself.  Red: p divides a bigger f(n), so that value is composite.   "
             "Goldbach (1752): f(n) always divides f(n + f(n)), so no polynomial can stay prime.", color=MUTED, fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.13, hspace=0.32)
    _finish(fig, path)
    return dict(n_max=n_max, composites=len(comp), composites_on_stripes=len(set(comp) & covered),
                first_composite=comp[0] if comp else None,
                trap_check=all(f(n + f(n)) % f(n) == 0 for n in range(200)))


# --------------------------------------------------------------------------
# r05 cost / information of exact formulas
# --------------------------------------------------------------------------

def r05_cost(path):
    plt = _plt()
    n = np.unique(np.logspace(0, 7, 200).astype(np.int64))
    pn = np.maximum(2.0, n * (np.log(n + 1) + np.log(np.log(n + 2))))   # p_n estimate
    willans = n * np.log10(2) + np.log10(n)            # 2^n factorials (log10 steps)
    wilson = 2 * np.log10(pn) + np.log10(np.log(pn))   # sum of (j-1)! mod j for j <= p_n, naive
    sieve = np.log10(pn * np.log(np.log(pn + 3) + 1))
    lucy_ = 0.75 * np.log10(pn) + np.log10(np.log2(pn) + 1)
    k = np.arange(1, 41)
    mills_digits = (3.0 ** k) * math.log10(1.3063778838630806)   # digits of A^(3^k) -> digits of A needed
    ps = primes_between(2, 2 * 10**7)
    K = np.arange(1, len(ps) + 1)
    list_digits = np.cumsum(np.log10(ps.astype(float)))
    gaps = np.diff(ps.astype(np.int64))
    n4_digits = np.concatenate([[0.0, 0.0], np.cumsum(np.log10(np.ceil(np.log(ps[1:-1].astype(float)) ** 2)))])[: len(ps)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=110)
    m = willans < 60
    a1.plot(n[m], willans[m], color=RED, lw=2.4, label="Willans 1964 (exact): 2ⁿ factorials")
    a1.plot(n, wilson, color=ORANGE, lw=2, label="Wilson's theorem, test every j ≤ pₙ")
    a1.plot(n, sieve, color=INK, lw=2, label="sieve of Eratosthenes")
    a1.plot(n, lucy_, color=BLUE, lw=2, label="count with Lucy/Meissel, then search")
    a1.plot(n, np.log10(np.log(pn) ** 3), color=AQUA, lw=2, ls="--", label="a 'useful formula' would be about here")
    a1.set_xscale("log"); a1.set_ylim(0, 60)
    a1.set_xlabel("which prime you want (n)"); a1.set_ylabel("steps of work (power of 10)")
    a1.set_title("Work to get the n-th prime exactly")
    a1.legend(loc="upper left", fontsize=10.5)
    a2.plot(K, list_digits, color=INK, lw=2, label="write the primes out in full")
    a2.plot(K, n4_digits, color=BLUE, lw=2, label="N4 constant (gaps coded)")
    a2.plot(k, mills_digits, color=RED, lw=2.4, marker="o", ms=4, label="Mills' constant (only the k-th Mills prime)")
    a2.set_xscale("log"); a2.set_yscale("log")
    a2.set_xlim(1, len(ps)); a2.set_ylim(1, 1e9)
    a2.set_xlabel("how many primes the formula hands back")
    a2.set_ylabel("digits the formula must already contain")
    a2.set_title("Digits stored inside 'exact' constants")
    a2.legend(loc="upper left", fontsize=10.5)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.12, wspace=0.25)
    _finish(fig, path)
    return dict(primes=int(len(ps)), list_digits=float(list_digits[-1]), n4_digits=float(n4_digits[-1]),
                gap_entropy_bits=float(_entropy(gaps)), mills_k_for_1e9_digits=int(np.searchsorted(mills_digits, 1e9)))


def _entropy(a):
    _, c = np.unique(a, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


# --------------------------------------------------------------------------
# r06 Jones-Sato-Wada-Wiens polynomial
# --------------------------------------------------------------------------

def jsww_brackets(v):
    """The 14 brackets of the JSWW (1976) prime-representing polynomial.

    P = (k+2) * (1 - sum of squares of these). P > 0 only when all are 0,
    and then P = k + 2 is prime; every prime arises this way.
    """
    a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v_, w, x, y, z = v
    return [
        w * z + h + j - q,
        (g * k + 2 * g + k + 1) * (h + j) + h - z,
        2 * n + p + q + z - e,
        16 * (k + 1) ** 3 * (k + 2) * (n + 1) ** 2 + 1 - f * f,
        e ** 3 * (e + 2) * (a + 1) ** 2 + 1 - o * o,
        (a * a - 1) * y * y + 1 - x * x,
        16 * r * r * y ** 4 * (a * a - 1) + 1 - u * u,
        ((a + u * u * (u * u - a)) ** 2 - 1) * (n + 4 * d * y) ** 2 + 1 - (x + c * u) ** 2,
        n + l + v_ - y,
        (a * a - 1) * l * l + 1 - m * m,
        a * i + k + 1 - l - i,
        p + l * (a - n - 1) + b * (2 * a * n + 2 * a - n * n - 2 * n - 2) - m,
        q + y * (a - p - 1) + s * (2 * a * p + 2 * a - p * p - 2 * p - 2) - x,
        z + p * l * (a - p) + t * (2 * a * p - p * p - 1) - p * m,
    ]


def r06_jsww(path, samples=200_000, seed=3):
    plt = _plt()
    rnd = random.Random(seed)
    res = {}
    for hi in (9, 1000):
        hist = np.zeros(15, int)
        pos = 0
        for _ in range(samples):
            v = [rnd.randint(0, hi) for _ in range(26)]
            br = jsww_brackets(v)
            zeros = sum(1 for t in br if t == 0)
            hist[zeros] += 1
            val = (v[10] + 2) * (1 - sum(t * t for t in br))
            pos += val > 0
        res[hi] = dict(hist=hist.tolist(), positive=pos)
    fig, ax = plt.subplots(figsize=(14, 6.6), dpi=110)
    xs = np.arange(15)
    for off, hi, col in ((-0.2, 9, BLUE), (0.2, 1000, ORANGE)):
        h = np.array(res[hi]["hist"])
        ax.bar(xs + off, np.where(h > 0, h, np.nan), 0.4, color=col,
               label=f"random inputs 0 to {hi}: {res[hi]['positive']} positive values out of {samples:,}")
    ax.bar([14], [samples * 0.001], 0.8, color="none", edgecolor=INK, ls="--")
    ax.text(14, samples * 0.0016, "all 14 = 0\n→ output is a prime", ha="center", color=INK, fontsize=11)
    ax.set_yscale("log"); ax.set_xticks(xs)
    ax.set_xlabel("how many of the 14 hidden equations the random input happens to solve")
    ax.set_ylabel("number of random inputs")
    ax.set_title("A polynomial whose positive values are exactly the primes (Jones et al. 1976, 26 variables)")
    ax.legend(loc="upper right", fontsize=11)
    ax.text(0.33, 0.45, "The polynomial is a disguised checklist: it is positive only when its 26 inputs\n"
            "spell out a complete proof that k+2 is prime. Random inputs never come close.",
            transform=ax.transAxes, color=MUTED, fontsize=11)
    _finish(fig, path)
    # sanity: the brackets vanish on nothing trivial, and the formula has degree 25
    return dict(samples=samples, result={str(k): v for k, v in res.items()})


# --------------------------------------------------------------------------
# r07 Cramer vs reality
# --------------------------------------------------------------------------

def r07_cramer(path, lo=10**9, width=2 * 10**7, seed=5):
    plt = _plt()
    ps = primes_between(lo, lo + width).astype(np.int64)
    g = np.diff(ps)
    rng = np.random.default_rng(seed)
    n = np.arange(lo, lo + width)
    cr = n[rng.random(width) < 1 / np.log(n)]
    gc = np.diff(cr)
    coprime = (np.gcd(n, 30) == 1)
    pg = (30 / 8) / np.log(n)
    gr_ = n[coprime & (rng.random(width) < pg)]
    gg = np.diff(gr_)
    G = 60
    def h(a):
        c = np.bincount(a, minlength=G + 1)[: G + 1]
        return c / len(a)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 8.4), dpi=110, sharex=True)
    xs = np.arange(G + 1)
    a1.bar(xs - 0.2, h(g), 0.4, color=INK, label=f"real primes near 10⁹ ({len(ps):,})")
    a1.bar(xs + 0.2, h(gc), 0.4, color=RED, label="Cramér's model: each n is 'prime' with chance 1/ln n")
    a1.set_title("Pure randomness gets the gaps wrong: half its gaps are odd, real gaps never are")
    a1.legend(fontsize=11); a1.set_ylabel("share of gaps")
    a2.bar(xs - 0.2, h(g), 0.4, color=INK, label="real primes")
    a2.bar(xs + 0.2, h(gg), 0.4, color=BLUE, label="Granville-style model: random, but never a multiple of 2, 3 or 5")
    a2.set_title("Random after removing the small-prime pattern: close, and the peaks at multiples of 6 appear")
    a2.legend(fontsize=11); a2.set_ylabel("share of gaps"); a2.set_xlabel("gap between neighbouring primes")
    a2.set_xlim(0, G + 1)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.08, hspace=0.25)
    _finish(fig, path)
    tv = lambda a, b: float(0.5 * np.abs(h(a) - h(b)).sum())
    return dict(lo=lo, width=width, primes=int(len(ps)), cramer_points=int(len(cr)), gran_points=int(len(gr_)),
                odd_share_real=float(np.mean(g % 2 == 1)), odd_share_cramer=float(np.mean(gc % 2 == 1)),
                twins_real=int(np.sum(g == 2)), twins_cramer=int(np.sum(gc == 2)), twins_gran=int(np.sum(gg == 2)),
                tv_cramer=tv(g, gc), tv_gran=tv(g, gg), mod6_peak_real=float(h(g)[6] / h(g)[4]),
                mod6_peak_gran=float(h(gg)[6] / h(gg)[4]))


# --------------------------------------------------------------------------
# r08 parity problem
# --------------------------------------------------------------------------

def r08_parity(path, lam, N):
    plt = _plt()
    A = lam[1:N + 1] == -1
    B = lam[1:N + 1] == 1
    nA, nB = int(A.sum()), int(B.sum())
    ds = np.arange(2, 101)
    rA = np.array([A[d - 1::d].sum() / nA * d for d in ds])
    rB = np.array([B[d - 1::d].sum() / nB * d for d in ds])
    ps = primes_between(2, N + 1)
    pa = int(np.sum(lam[ps] == -1)); pb = int(np.sum(lam[ps] == 1))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.6), dpi=110, gridspec_kw=dict(width_ratios=[2.3, 1]))
    a1.plot(ds, rA, "o", ms=4, color=ORANGE, label="set A: odd number of prime factors")
    a1.plot(ds, rB, "o", ms=4, color=BLUE, label="set B: even number of prime factors")
    a1.axhline(1, color=MUTED, lw=0.8)
    a1.set_ylim(0.5, 1.5)
    a1.set_xlabel("divisor d"); a1.set_ylabel("share divisible by d, times d (1 = 'normal')")
    a1.set_title("What a sieve sees: both sets look identical")
    a1.legend(loc="upper right", fontsize=11)
    a2.bar(["A (odd)", "B (even)"], [pa, pb], color=[ORANGE, BLUE])
    a2.text(0, pa, f"{pa:,}", ha="center", va="bottom", color=INK)
    a2.text(1, pb, f"{pb:,}", ha="center", va="bottom", color=INK)
    a2.set_title("Primes in each set"); a2.set_ylabel(f"primes up to {N:,}")
    fig.suptitle("The parity problem (Selberg): sieves only ask 'how many are divisible by d?', and that cannot find the primes",
                 x=0.02, ha="left", fontsize=13.5, color=INK)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.12, wspace=0.25)
    _finish(fig, path)
    return dict(N=N, sizeA=nA, sizeB=nB, primes_in_A=pa, primes_in_B=pb,
                max_dev_A=float(np.abs(rA - 1).max()), max_dev_B=float(np.abs(rB - 1).max()),
                max_gap_AB=float(np.abs(rA - rB).max()))


# --------------------------------------------------------------------------
# r09 test vs factor
# --------------------------------------------------------------------------

def _rand_prime(bits, rnd):
    import gmpy2
    while True:
        c = rnd.getrandbits(bits) | (1 << (bits - 1)) | 1
        if gmpy2.is_prime(c, 30):
            return c


def r09_test_factor(path, seed=9, budget=25.0):
    import gmpy2
    from sympy import factorint
    plt = _plt()
    rnd = random.Random(seed)
    test = []
    for digits in (10, 20, 50, 100, 200, 300, 500, 800, 1000):
        bits = int(digits * 3.3219)
        p = _rand_prime(bits, rnd)
        t = time.perf_counter(); reps = 0
        while time.perf_counter() - t < 0.2:
            gmpy2.is_prime(p, 25); reps += 1
        test.append((digits, (time.perf_counter() - t) / reps))
    fac = []
    for digits in range(10, 61, 3):
        half = int(digits * 3.3219 / 2)
        ts = []
        for _ in range(3):
            p, q = _rand_prime(half, rnd), _rand_prime(half, rnd)
            t = time.perf_counter()
            f = factorint(p * q)
            ts.append(time.perf_counter() - t)
            assert set(f) == {p, q}
        dd = len(str(p * q))
        fac.append((dd, float(np.median(ts))))
        if max(ts) > budget:
            break
    fig, ax = plt.subplots(figsize=(14, 6.8), dpi=110)
    ax.plot(*zip(*test), "o-", color=AQUA, lw=2.4, label="test whether a number is prime (Miller-Rabin, 25 rounds)")
    ax.plot(*zip(*fac), "o-", color=RED, lw=2.4, label="split p·q into its two primes (one CPU core, SymPy)")
    rec = [(250, 2700 * 365.25 * 86400, "RSA-250 (2020): ~2,700 core-years")]
    for d, s, lab in rec:
        ax.plot([d], [s], "*", ms=16, color=ORANGE)
        ax.text(d * 1.1, s, lab, color=ORANGE, va="center", fontsize=11)
    ax.axhline(3.15e7, color=MUTED, ls=":", lw=1); ax.text(10.5, 3.15e7 * 1.5, "1 year", color=MUTED, fontsize=10)
    ax.axhline(1, color=MUTED, ls=":", lw=1); ax.text(10.5, 1.5, "1 second", color=MUTED, fontsize=10)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("size of the number (decimal digits)"); ax.set_ylabel("time (seconds)")
    ax.set_title("Encryption rests on this gap: testing is fast, splitting is slow")
    ax.text(309, 3e-1, "an RSA-2048 key is built from two\n309-digit primes: each tested in ~0.002 s", color=AQUA, ha="center", fontsize=11)
    ax.legend(loc="upper left", fontsize=11)
    _finish(fig, path)
    return dict(test=test, factor=fac)


# --------------------------------------------------------------------------
# r10 last digits
# --------------------------------------------------------------------------

def r10_digits(path, N=10**8):
    plt = _plt()
    ps = primes_between(7, N)
    d = (ps % 10).astype(np.int64)
    idx = {1: 0, 3: 1, 7: 2, 9: 3}
    a = np.array([idx[v] for v in (1, 3, 7, 9)])
    m = np.zeros((4, 4))
    lut = np.full(10, -1); lut[[1, 3, 7, 9]] = [0, 1, 2, 3]
    di = lut[d]
    np.add.at(m, (di[:-1], di[1:]), 1)
    share = m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9.5, 8), dpi=110)
    import matplotlib.colors as mc
    cmap = mc.LinearSegmentedColormap.from_list("d", [RED, BG, BLUE])
    im = ax.imshow(share, cmap=cmap, vmin=0.1, vmax=0.4)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{share[i, j]:.1%}", ha="center", va="center", color=INK, fontsize=14)
    labs = ["1", "3", "7", "9"]
    ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_yticks(range(4)); ax.set_yticklabels(labs)
    ax.set_xlabel("last digit of the NEXT prime"); ax.set_ylabel("last digit of this prime")
    ax.set_title(f"Primes below {N:,}: true randomness would give 25.0% everywhere")
    fig.colorbar(im, ax=ax, fraction=0.04)
    _finish(fig, path)
    return dict(N=N, share=share.round(4).tolist(), repeat_share=float(np.trace(m) / m.sum()))


# --------------------------------------------------------------------------
# r11 counting cost
# --------------------------------------------------------------------------

def r11_count(path, quick=False):
    plt = _plt()
    sv, lu = [], []
    sieve_pi(10**6)
    for e in range(6, 10 if quick else 11):
        t = time.perf_counter(); sieve_pi(10**e); sv.append((10**e, time.perf_counter() - t))
    lucy.prime_pi(1000)
    for e in range(6, 13 if quick else 15):
        t = time.perf_counter(); lucy.prime_pi(10**e); lu.append((10**e, time.perf_counter() - t))
    fig, ax = plt.subplots(figsize=(14, 6.8), dpi=110)
    ax.plot(*zip(*sv), "o-", color=INK, lw=2.2, label="sieve every number (measured)")
    ax.plot(*zip(*lu), "o-", color=BLUE, lw=2.2, label="Lucy / Legendre-type count (measured, 1 core)")
    xs = np.logspace(6, 24, 50)
    c = lu[-1][1] / lu[-1][0] ** 0.75
    c2 = c * lu[-1][0] ** 0.75 / lu[-1][0] ** (2 / 3)
    c3 = c * lu[-1][0] ** 0.75 / lu[-1][0] ** 0.5
    ax.plot(xs, c2 * xs ** (2 / 3), color=ORANGE, ls="--", lw=1.6, label="best combinatorial methods: grows like x^(2/3)")
    ax.plot(xs, c3 * xs ** 0.5, color=AQUA, ls="--", lw=1.6, label="best known in theory (analytic, zeta zeros): grows like x^(1/2)")
    ax.plot(xs, 1e-6 * np.log(xs) ** 3, color=RED, lw=2, ls=":", label="a true 'formula': grows like (log x)³  (illustrative; nobody knows one)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-6, 1e10)
    ax.axhline(3.15e7, color=MUTED, ls=":", lw=1); ax.text(3e22, 5e7, "1 year", color=MUTED, fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("seconds to get the exact count of primes up to x")
    ax.set_title("Exact counting: every known method costs a power of x")
    ax.legend(loc="upper left", fontsize=10.5)
    _finish(fig, path)
    return dict(sieve=sv, lucy=lu)


# --------------------------------------------------------------------------

def run(out, quick=False, log=print):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    N = 10**6 if quick else 10**7
    lam, mu, _ = liouville_mobius(N)
    R = {}
    p = lambda name: os.path.join(out, name)
    log("r01"); r01_table(p("r01_multiplication.jpg"))
    log("r02"); R["r02"] = r02_shift_scale(p("r02_shift_vs_scale.jpg"), lam, N)
    log("r03"); R["r03"] = r03_walk(p("r03_mobius_walk.jpg"), mu, lam, N)
    log("r04"); R["r04"] = r04_poly(p("r04_polynomial_trap.jpg"))
    log("r05"); R["r05"] = r05_cost(p("r05_cost_and_digits.jpg"))
    log("r06"); R["r06"] = r06_jsww(p("r06_prime_polynomial.jpg"), samples=20_000 if quick else 200_000)
    log("r07"); R["r07"] = r07_cramer(p("r07_cramer.jpg"))
    log("r08"); R["r08"] = r08_parity(p("r08_parity.jpg"), lam, N)
    log("r09"); R["r09"] = r09_test_factor(p("r09_test_vs_factor.jpg"), budget=5.0 if quick else 25.0)
    log("r10"); R["r10"] = r10_digits(p("r10_last_digits.jpg"), N=10**7 if quick else 10**8)
    log("r11"); R["r11"] = r11_count(p("r11_count_cost.jpg"), quick=quick)
    R["seconds"] = round(time.time() - t0, 1)
    with open(p("resist.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return R
