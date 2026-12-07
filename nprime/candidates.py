"""Phase 5: N Prime's own candidate equations, designed from the fault atlas.

Each candidate targets one fault that the classics show (``nprime score``):

  N1  Bateman-Horn-optimised quadratic   (fault: polynomials emit composites)
      f(n) = n^2 + n + A with A chosen to maximise the Hardy-Littlewood /
      Bateman-Horn constant C(A); plus N1s, the same quadratic run only on
      n that avoid the roots of f modulo every prime <= B.
  N2  Damped Riemann-R explicit formula   (fault: smooth counts miss the
      steps; sharp zero sums ring)
      pi_N(x) = R(x) - sum_{k<=K} w(g_k/T) 2 Re R(x^rho_k) - 1/ln x + arctan(pi/ln x)/pi
  N3  Nth-prime locator                    (fault: Willans is exact but costs 2^n)
      p_n ~ the prime nearest to pi_N^{-1}(n)
  N4  Gap-coded prime constant             (fault: Mills' constant misses almost
      every prime and needs 3^n digits)
      p_{n+1} = p_n + 2 floor(M_n x_n),  x_{n+1} = M_n x_n - floor(M_n x_n),
      x_2 = c_N, p_2 = 3, M_n = ceil(ln^2 p_n)   (conjectural bound, N4c)
      or M_n from Dusart's explicit prime-gap bound      (unconditional, N4u)

Every candidate is scored on the same harness as the classics and labelled
honestly: which parts are proven, which are empirical, and which earlier work
already contains the idea. ``nprime candidates --out DIR`` writes figures
e01-e06 and ``candidates.json``.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from numba import njit, prange

from .sieve import primes_between, is_prime_array, prime_pi
from .known import PI_POW10

# --------------------------------------------------------------------------
# N1. Bateman-Horn-optimised quadratics
# --------------------------------------------------------------------------


def _legendre_tables(ps):
    P = int(ps.max())
    chi = np.zeros((len(ps), P + 1), np.int8)
    for j, p in enumerate(ps):
        p = int(p)
        if p == 2:
            continue
        r = np.arange(p, dtype=np.int64)
        e = np.array([pow(int(v), (p - 1) // 2, p) for v in r])
        chi[j, :p] = np.where(e == 1, 1, np.where(e == 0, 0, -1))
    return chi


@njit(parallel=True, cache=True)
def _log_bh_quadratic(A0, A1, ps, chi):
    """log C(A) for f(n) = n^2 + n + A, A in [A0, A1), product over ps.

    C(f) = prod_p (1 - w(p)/p) / (1 - 1/p), w(p) = roots of f mod p.
    For p = 2, f(n) = n(n+1) + A = A mod 2. For odd p, w = 1 + (D/p),
    D = 1 - 4A. Even A gets -inf (every value even).
    """
    out = np.empty(A1 - A0)
    for i in prange(A1 - A0):
        A = A0 + i
        if A % 2 == 0:
            out[i] = -1e300
            continue
        s = math.log(2.0)
        for j in range(1, ps.shape[0]):
            p = ps[j]
            D = (1 - 4 * A) % p
            w = 1 + chi[j, D]
            s += math.log((1.0 - w / p) / (1.0 - 1.0 / p))
        out[i] = s
    return out


def bh_constant(A, P=1_000_000):
    """C(A) for n^2 + n + A, truncated at primes <= P (converges like 1/ln P)."""
    ps = primes_between(3, P + 1)
    D = (1 - 4 * int(A))
    s = math.log(2.0) if A % 2 else -math.inf
    Dm = np.mod(D, ps)
    # Legendre symbol by Euler's criterion, vectorised per prime
    leg = np.array([0 if d == 0 else (1 if pow(int(d), (int(p) - 1) // 2, int(p)) == 1 else -1)
                    for d, p in zip(Dm, ps)])
    w = 1 + leg
    s += float(np.sum(np.log((1 - w / ps) / (1 - 1 / ps))))
    return math.exp(s)


def n1_search(Amax=10**7, P=3000, top=12):
    ps = primes_between(2, P + 1).astype(np.int64)
    chi = _legendre_tables(ps)
    best = []
    step = 2_000_000
    for a0 in range(1, Amax + 1, step):
        a1 = min(Amax + 1, a0 + step)
        lc = _log_bh_quadratic(a0, a1, ps, chi)
        idx = np.argpartition(-lc, top)[:top]
        best += [(float(lc[i]), a0 + int(i)) for i in idx]
        if a0 == 1:
            sample = lc[0::2][:: max(1, (a1 - a0) // 40000)]
    best = sorted(best, reverse=True)[:top]
    return dict(top=[dict(A=a, C_trunc=math.exp(l)) for l, a in best], P=P, Amax=Amax,
                C_sample=np.round(np.exp(sample), 4).tolist())


@njit(parallel=True, cache=True)
def _admissible(n0, N, A, small):
    """True where f(n) = n^2+n+A has no prime factor in ``small`` (or equals it)."""
    out = np.ones(N, np.bool_)
    for i in prange(N):
        n = n0 + i
        v = n * n + n + A
        for p in small:
            if v % p == 0 and v != p:
                out[i] = False
                break
    return out


def n1_exact(A, N, B_list=(0, 100, 1000), blocks=40):
    """Prime values of n^2+n+A for 0 <= n < N, with purity by log-spaced block,
    for the plain quadratic and for the B-sieved variants N1s."""
    n = np.arange(N, dtype=np.int64)
    v = n * n + n + A
    ok = is_prime_array(v)
    edges = np.unique(np.logspace(1, math.log10(N), blocks).astype(np.int64))
    res = dict(A=A, N=N, primes=int(ok.sum()), first_failure=int(np.argmin(ok)) if not ok.all() else None,
               first_failure_value=int(v[np.argmin(ok)]), edges=edges.tolist(),
               purity_block=[float(ok[a:b].mean()) for a, b in zip(edges[:-1], edges[1:])],
               cum_primes=[int(ok[:e].sum()) for e in edges])
    # Bateman-Horn prediction: sum C / ln f(n) (n >= 2)
    C = bh_constant(A, 10**6) / 2.0  # per-value density constant (n^2+n has the factor 2 built in)
    vv = v[2:].astype(np.float64)
    pred = np.concatenate([[0.0, 0.0], np.cumsum(2 * C / np.log(vv))])
    res["C"] = C * 2
    res["bh_pred"] = [float(pred[min(e, N) - 1]) for e in edges]
    res["bh_pred_total"] = float(pred[-1])
    sieved = {}
    for B in B_list:
        if B == 0:
            continue
        small = primes_between(2, B + 1).astype(np.int64)
        adm = _admissible(0, N, A, small)
        k = ok & adm
        sieved[B] = dict(kept=int(adm.sum()), primes=int(k.sum()), purity=float(k.sum() / adm.sum()),
                         purity_block=[float(k[a:b].sum() / max(1, adm[a:b].sum()))
                                       for a, b in zip(edges[:-1], edges[1:])],
                         lost_primes=int(ok.sum() - k.sum()))
    res["sieved"] = sieved
    # what kills the composites: smallest prime factor histogram (first 2e5 values)
    m = min(N, 200_000)
    spf = []
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        spf.append((p, int(np.sum((~ok[:m]) & (v[:m] % p == 0)))))
    res["killed_by_small_p"] = spf
    res["composites_first_200k"] = int((~ok[:m]).sum())
    return res


# --------------------------------------------------------------------------
# N2. Damped explicit formula with Riemann's R
# --------------------------------------------------------------------------

def _mobius_list(M):
    mu = np.ones(M + 1, np.int64)
    mu[0] = 0
    for p in range(2, M + 1):
        if all(p % q for q in range(2, int(p ** 0.5) + 1)):
            mu[p::p] *= -1
            mu[p * p::p * p] = 0
    return mu


def riemann_R(x):
    import mpmath as mp
    return float(mp.riemannr(x))


def _base_and_T(xs, gammas):
    """Riemann's explicit formula split into a smooth part and one column per zero.

    pi(x) = sum_{m: x^(1/m) >= 2} mu(m)/m J(x^(1/m)),
    J(y)  = li(y) - sum_rho li(y^rho) - ln 2 + int_y^inf dt / (t (t^2 - 1) ln t).

    base[i]  = sum_m mu(m)/m (li(y) - ln 2 + tail(y)),  y = x_i^(1/m)
    T[i, k]  = sum_m mu(m)/m 2 Re li(y^rho_k),  li(y^rho) = Ei(rho ln y)
    """
    import mpmath as mp
    from scipy.special import exp1
    from scipy.integrate import quad
    xs = np.asarray(xs, float)
    rho = 0.5 + 1j * np.asarray(gammas)
    L = np.log(xs)
    M = int(math.floor(L.max() / math.log(2))) + 1
    mu = _mobius_list(M)
    base = np.zeros(len(xs))
    T = np.zeros((len(xs), len(rho)))
    for m in range(1, M + 1):
        if mu[m] == 0:
            continue
        live = L / m >= math.log(2)
        if not live.any():
            continue
        Lm = L[live] / m
        for i, lm in zip(np.nonzero(live)[0], Lm):
            y = math.exp(lm)
            tail = quad(lambda t: 1.0 / (t * (t * t - 1) * math.log(t)), y, np.inf)[0]
            base[i] += mu[m] / m * (float(mp.li(y)) - math.log(2) + tail)
        if len(rho):
            z = np.outer(Lm, rho)
            ei = -exp1(-z) + 1j * np.pi
            T[live] += (mu[m] / m) * 2.0 * np.real(ei)
    return base, T


def weights(gammas, K, kind):
    K = min(K, len(gammas))
    g = np.asarray(gammas[:K])
    T = gammas[K] if K < len(gammas) else g[-1] * 1.0005
    if kind == "sharp":
        return np.ones(K)
    if kind == "fejer":
        return np.clip(1 - g / T, 0, 1)
    if kind == "gauss":
        return np.exp(-0.5 * (g / (T / 2.0)) ** 2)
    raise ValueError(kind)


def n2_pi(xs, gammas, K, kind="sharp", parts=None):
    """The candidate counting function pi_N(x): explicit formula, K zeros, damping w."""
    base, T = parts if parts is not None else _base_and_T(xs, gammas[:K])
    if K == 0:
        return base.copy()
    K = min(K, T.shape[1])
    return base - T[:, :K] @ weights(gammas, K, kind)


# --------------------------------------------------------------------------
# N3. Nth-prime locator
# --------------------------------------------------------------------------

def _nearest_prime(x):
    from .sieve import is_prime_u63
    c = int(round(x))
    for d in range(0, 10**6):
        for y in (c - d, c + d):
            if y >= 2 and is_prime_u63(y):
                return y
    raise RuntimeError


def n3_locate(n, gammas, K, kind="sharp", iters=6):
    """x with pi_N(x) = n (Newton on pi_N, slope 1/ln x), then the nearest prime."""
    from scipy.special import lambertw
    x = float(n * (math.log(n) + math.log(math.log(n)) - 1)) if n > 5 else 2.0 * n + 1
    for _ in range(iters):
        f = n2_pi([x], gammas, K, kind)[0] - n
        x = max(2.5, x - f * math.log(x))
    return x, _nearest_prime(x)


def cipolla(n):
    L, LL = math.log(n), math.log(math.log(n))
    return n * (L + LL - 1 + (LL - 2) / L)


def n3_trial(ns, primes, gammas, Ks=(0, 100, 1000), kind="sharp"):
    """Rank error pi(p_hat) - n for each method on indices covered by ``primes``."""
    out = {"n": [int(v) for v in ns]}
    for K in Ks:
        errs = []
        for n in ns:
            _, q = n3_locate(int(n), gammas, K, kind)
            errs.append(int(np.searchsorted(primes, q, side="right")) - int(n))
        out[f"K{K}"] = errs
    errs = []
    for n in ns:
        q = _nearest_prime(cipolla(int(n)))
        errs.append(int(np.searchsorted(primes, q, side="right")) - int(n))
    out["cipolla"] = errs
    return out


# --------------------------------------------------------------------------
# N4. Gap-coded prime constant
# --------------------------------------------------------------------------

def radix_conj(p):
    return math.ceil(math.log(p) ** 2)


def radix_dusart(p):
    """Bound on half-gap + 1 from Dusart (2010): for x >= 396738 there is a
    prime in [x, x + x/(25 ln^2 x)]. Below that, Bertrand (gap < p)."""
    if p + 1 >= 396738:
        x = p + 1
        g = 1 + x / (25 * math.log(x) ** 2)
        return int(g // 2) + 1
    return p


def n4_encode(ps, radix):
    """Exact constant c = sum_n h_n / (M_2 ... M_n) as (numerator, denominator),
    for primes ps[0]=3, ps[1]=5, ... (h_n = half-gaps)."""
    h = [(int(b) - int(a)) // 2 for a, b in zip(ps[:-1], ps[1:])]
    Ms = [radix(int(p)) for p in ps[:-1]]
    num, den = 0, 1
    for hn, M in zip(reversed(h), reversed(Ms)):
        assert 0 <= hn < M
        num = hn * den + num
        den = den * M
    return num, den, Ms


def n4_decode(num, den, count, radix, p0=3):
    out, p = [p0], p0
    for _ in range(count):
        M = radix(p)
        t = num * M
        h = t // den
        num = t - h * den
        p = p + 2 * h
        out.append(p)
    return out


@njit(cache=True)
def _margin_scan(ps, best, at):
    """Per decade k: largest half-gap / ceil(ln^2 p) over consecutive primes in ps."""
    for i in range(ps.shape[0] - 1):
        p = ps[i]
        h = (ps[i + 1] - p) // 2
        M = math.ceil(math.log(p) ** 2)
        r = h / M
        k = int(math.floor(math.log10(p) + 1e-12))
        if r > best[k]:
            best[k] = r
            at[k] = p


def n4_margins(upto=10**10, seg=10**9):
    """Largest h/M (half-gap over N4c radix), by decade, over every prime <= upto."""
    best = np.zeros(20)
    at = np.zeros(20, np.int64)
    lo = 3
    while lo < upto:
        hi = min(upto, lo + seg)
        ps = primes_between(lo, hi + 5000)
        ps = ps[: np.searchsorted(ps, hi) + 1]   # keep one prime past hi for the last gap
        _margin_scan(ps.astype(np.int64), best, at)
        lo = hi
    K = int(math.log10(upto))
    rows = [dict(decade=k, max_ratio=float(best[k]), at=int(at[k])) for k in range(0, K)]
    w = int(np.argmax(best))
    return dict(upto=upto, worst=(float(best[w]), int(at[w])), by_decade=rows)


def n4_digits(n_primes=10**6):
    """Decimal digits of each constant needed to emit the first n primes."""
    ps = primes_between(2, 20_000_000)[: n_primes + 2]
    p = ps[1:-1].astype(float)  # from 3
    g = np.diff(ps[1:]).astype(np.int64)
    h = g // 2
    d_conj = np.cumsum(np.log10(np.ceil(np.log(p) ** 2)))
    d_dus = np.cumsum([math.log10(radix_dusart(int(v))) for v in p])
    d_fridman = np.cumsum(np.log10(p))      # primorial: as many digits as writing the primes
    # empirical entropy floor: Shannon entropy of half-gaps within log-spaced windows
    edges = np.unique(np.logspace(0, math.log10(len(h)), 60).astype(int))
    ent = np.zeros(len(h))
    for a, b in zip(edges[:-1], edges[1:]):
        w = h[a: b] if b - a > 2000 else h[max(0, a - 1000): b + 1000]
        _, cnt = np.unique(w, return_counts=True)
        q = cnt / cnt.sum()
        ent[a:b] = -(q * np.log10(q)).sum()
    ent[: edges[0]] = ent[edges[0]]
    d_ent = np.cumsum(ent)
    idx = np.unique(np.logspace(0, math.log10(len(p)), 80).astype(int)) - 1
    from .formulas.generators import mills_primes, mills_digits_needed
    mills = mills_digits_needed(mills_primes(7))
    return dict(n=(idx + 1).tolist(), conj=d_conj[idx].tolist(), dusart=d_dus[idx].tolist(),
                fridman=d_fridman[idx].tolist(), entropy=d_ent[idx].tolist(),
                mills_n=list(range(1, 8)), mills=mills,
                per_prime_at_end=dict(conj=float(np.log10(np.ceil(np.log(p[-1]) ** 2))),
                                      dusart=math.log10(radix_dusart(int(p[-1]))),
                                      fridman=float(np.log10(p[-1])), entropy=float(ent[-1])),
                last_prime=int(p[-1]))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _fig_quadratics(path, base, best, sieved_B):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7.5), dpi=100)
    for r, col, lab in ((base, INK, f"Euler  n²+n+41   (C = {base['C'] / 2:.2f})"),
                        (best, BLUE, f"N1  n²+n+{best['A']}   (C = {best['C'] / 2:.2f})")):
        e = np.array(r["edges"])
        mid = np.sqrt(e[:-1] * e[1:])
        ax.semilogx(mid, r["purity_block"], color=col, lw=2.4, label=lab)
        pr = np.diff(r["bh_pred"]) / np.diff(e)
        ax.semilogx(mid, pr, color=col, lw=1.2, ls="--", alpha=0.8)
    for B, col in zip(sieved_B, (ORANGE, AQUA)):
        s = best["sieved"][str(B)] if str(B) in best["sieved"] else best["sieved"][B]
        e = np.array(best["edges"])
        mid = np.sqrt(e[:-1] * e[1:])
        ax.semilogx(mid, s["purity_block"], color=col, lw=2.2,
                    label=f"N1s: same, skipping n where a prime ≤ {B} divides f(n)")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("n (block of inputs, log scale)")
    ax.set_ylabel("share of outputs that are prime (purity)")
    ax.set_title("N1: a better quadratic gives more primes, but every curve still sinks", pad=10)
    ax.legend(loc="upper right", fontsize=11.5)
    ax.text(0.01, 0.03, "dashed = Bateman–Horn prediction C / ln f(n).  Every curve falls like 1/ln n:\n"
            "no polynomial can stay prime (Goldbach 1752: f(n) divides f(n + k·f(n)))",
            transform=ax.transAxes, fontsize=11, color=MUTED, va="bottom")
    import sympy
    fac = lambda v: " × ".join(f"{p:,}" + ({2: "²", 3: "³"}.get(e, f"^{e}") if e > 1 else "") for p, e in sympy.factorint(v).items())
    ax.text(12, 0.30, f"first composite: Euler at n = {base['first_failure']}: {base['first_failure_value']:,} = {fac(base['first_failure_value'])}\n"
            f"N1 at n = {best['first_failure']}: {best['first_failure_value']:,} = {fac(best['first_failure_value'])}",
            color=RED, fontsize=11.5)
    return _finish(fig, path)


def _fig_search(path, search, base_C):
    from .explained import _plt, _finish, BLUE, INK, MUTED, RED
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=100)
    s = np.array(search["C_sample"])
    s = s[np.isfinite(s) & (s > 0)]
    ax.hist(s / 2, bins=120, color=BLUE, alpha=0.85)
    ax.axvline(base_C / 2, color=INK, lw=2)
    ax.text(base_C / 2, ax.get_ylim()[1] * 0.45, "Euler, A = 41  ", color=INK, fontsize=12, ha="right")
    for t in search["top"][:3]:
        ax.axvline(t["C_trunc"] / 2, color=RED, lw=1.6, ls="--")
    t0 = search["top"][0]
    ax.text(t0["C_trunc"] / 2, ax.get_ylim()[1] * 0.7, f"best A ≤ 10⁷:\n{t0['A']:,}  ", color=RED,
            fontsize=12, ha="right")
    ax.set_xlabel("Hardy–Littlewood constant of n² + n + A  (higher = more primes expected)")
    ax.set_ylabel("how many A")
    ax.set_title(f"N1 search: {search['Amax']:,} quadratics ranked in seconds, before any primality test", pad=10)
    ax.text(0.45, 0.80, "histogram: a sample of odd A ≤ 2·10⁶. The ranking uses primes ≤ 3,000;\n"
            "the leaders are then re-scored with primes ≤ 10⁶ and counted exactly",
            transform=ax.transAxes, ha="left", va="top", color=MUTED, fontsize=11)
    return _finish(fig, path)


def _fig_counting_small(path, xs, truth, curves):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, INK, MUTED
    plt = _plt()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(13, 9), dpi=100, sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.1, 1]))
    sel = xs <= 60
    ax.step(xs[sel], truth[sel], where="post", color=INK, lw=2.4, label="π(x), the true count")
    for (lab, ys), col in zip(curves, (ORANGE, BLUE, AQUA)):
        ax.plot(xs[sel], ys[sel], color=col, lw=1.5, label=lab)
        bx.plot(xs[sel], (ys - truth)[sel], color=col, lw=1.4)
    bx.axhspan(-0.5, 0.5, color=MUTED, alpha=0.12, lw=0)
    bx.axhline(0, color=INK, lw=1)
    bx.set_ylim(-0.9, 0.9)
    ax.set_ylabel("primes up to x")
    bx.set_ylabel("estimate − true count")
    bx.set_xlabel("x")
    ax.set_title("N2: the explicit formula with 100 zeta zeros, sharp and damped", pad=10)
    ax.legend(loc="upper left")
    bx.text(0.99, 0.04, "grey band: rounding gives the exact count.  Sharp cut-off overshoots at each step (Gibbs);\n"
            "damping softens the overshoot but blurs every step, so it misses more often",
            transform=bx.transAxes, ha="right", va="bottom", color=MUTED, fontsize=11)
    return _finish(fig, path)


def _fig_counting_large(path, rows, Ks):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, INK, MUTED, RED
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7.5), dpi=100)
    x = np.array([r["x"] for r in rows], float)
    ax.loglog(x, [max(abs(r["li"]), 0.1) for r in rows], color=MUTED, lw=2, marker="o", label="li(x)  (Gauss)")
    ax.loglog(x, [max(abs(r["R"]), 0.1) for r in rows], color=INK, lw=2, marker="o", label="R(x)  (Riemann)")
    cols = (ORANGE, BLUE, AQUA)
    for K, c in zip(Ks, cols):
        ax.loglog(x, [max(abs(r[f"sharp_{K}"]), 0.1) for r in rows], color=c, lw=2.2, marker="o",
                  label=f"N2 with {K:,} zeros (sharp)")
        ax.loglog(x, [max(abs(r[f"fejer_{K}"]), 0.1) for r in rows], color=c, lw=1.4, ls="--", marker="s", ms=4,
                  label=f"N2 with {K:,} zeros (Fejér-damped)")
    ax.loglog(x, np.sqrt(x) / np.log(x), color=RED, lw=1.2, ls=":", label="√x / ln x  (size RH allows)")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.text(x[0], 0.55, "below 0.5: rounding gives the exact count", color=MUTED, fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylabel("|estimate − π(x)|")
    ax.set_title("N2 at x = 10³ … 10¹²: each zero buys accuracy, until x outgrows the zeros", pad=10)
    ax.legend(fontsize=10.5, loc="upper left", ncol=2)
    return _finish(fig, path)


def _fig_locator(path, tr, Ks):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, INK, MUTED
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7), dpi=100)
    n = np.array(tr["n"])
    ax.semilogx(n, np.abs(tr["cipolla"]) + 0.5, ".", color=MUTED, ms=4, label="Cipolla's asymptotic formula")
    for K, c in zip(Ks, (INK, ORANGE, BLUE)):
        e = np.abs(np.array(tr[f"K{K}"]))
        ax.semilogx(n, e + 0.5, ".", color=c, ms=4,
                    label=f"N3, {K:,} zeros: exact {np.mean(e == 0):.0%} of the time")
    ax.set_yscale("log")
    ax.set_xlabel("n  (which prime we ask for)")
    ax.set_ylabel("how many primes away the answer lands  (+0.5)")
    ax.set_title("N3: locating the n-th prime without listing the primes before it", pad=10)
    lg = ax.legend(loc="upper left", fontsize=11.5,
                   title="bottom row (0.5) = the exact n-th prime; one row up = the next prime over")
    lg.get_title().set_color(MUTED)
    return _finish(fig, path)


def _fig_constant(path, dg, mg):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, INK, MUTED, RED
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 7), dpi=100, gridspec_kw=dict(width_ratios=[1.35, 1]))
    n = np.array(dg["n"])
    ax.loglog(n, dg["fridman"], color=INK, lw=2.2, label="Fridman et al. 2019 (all primes)")
    ax.loglog(n, dg["dusart"], color=ORANGE, lw=2.2, label="N4u: gap-coded, proven bound")
    ax.loglog(n, dg["conj"], color=BLUE, lw=2.4, label="N4c: gap-coded, ln² p bound")
    k = n >= 100
    ax.loglog(n[k], np.array(dg["entropy"])[k], color=AQUA, lw=1.6, ls="--",
              label="information in the gaps (entropy)")
    ax.loglog(dg["mills_n"], dg["mills"], color=RED, lw=2.2, marker="o", label="Mills (7 primes; misses all others)")
    ax.set_xlabel("primes produced, in order")
    ax.set_ylabel("digits of the constant needed")
    ax.set_title("N4: digits a constant needs to emit the primes", pad=10)
    ax.legend(fontsize=11, loc="upper left")
    d = np.array([r["decade"] for r in mg["by_decade"]])
    r = np.array([r["max_ratio"] for r in mg["by_decade"]])
    bx.bar(d, r, color=BLUE, width=0.7)
    bx.axhline(1.0, color=RED, lw=2)
    bx.text(d[-1] + 0.4, 1.02, "N4c breaks if a bar reaches 1", color=RED, fontsize=11.5, ha="right")
    bx.text(d[0], r[0] + 0.01, "p = 3, 7", color=MUTED, fontsize=10, ha="center", va="bottom")
    bx.axhline(0.4603, color=MUTED, lw=1.2, ls="--")
    bx.text(d[-1] + 0.4, 0.475, "largest known below 2⁶⁴ (p ≥ 11): 0.46", color=MUTED, fontsize=11, ha="right")
    bx.set_ylim(0, 1.12)
    bx.set_xticks(d)
    bx.set_xticklabels([f"10^{k}" for k in d], fontsize=10)
    bx.set_xlabel("primes in decade")
    bx.set_ylabel("largest  half-gap ÷ ⌈ln² p⌉")
    bx.set_title("Where N4c could fail", pad=10)
    return _finish(fig, path)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run(out="candidates", quick=False):
    from .formulas.counting import zeta_zeros, li
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    R = {}

    # N1
    Amax = 10**6 if quick else 10**7
    N = 10**6 if quick else 10**7
    search = n1_search(Amax)
    for t in search["top"]:
        t["C"] = bh_constant(t["A"], 10**6)
    search["top"].sort(key=lambda t: -t["C"])
    lead = [t["A"] for t in search["top"][:4]]
    exact = {41: n1_exact(41, N)}
    for A in lead:
        exact[A] = n1_exact(A, N)
    best_A = max(lead, key=lambda A: exact[A]["primes"])
    R["N1"] = dict(search=search,
                   exact={str(k): {kk: vv for kk, vv in v.items() if kk not in ("edges",)} | {"edges": v["edges"]}
                          for k, v in exact.items()},
                   best_A=best_A, gain_vs_euler=exact[best_A]["primes"] / exact[41]["primes"] - 1)
    _fig_quadratics(os.path.join(out, "e01_quadratics.jpg"), exact[41], exact[best_A], (100, 1000))
    _fig_search(os.path.join(out, "e02_search.jpg"), search, exact[41]["C"])
    print(f"N1 done {time.time() - t0:.0f}s: best A = {best_A}, +{R['N1']['gain_vs_euler']:.1%} primes vs Euler")

    # N2
    Kmax = 300 if quick else 1000
    g = zeta_zeros(Kmax + 1)
    xs = np.arange(2.5, 120.0, 0.05)
    ps = primes_between(2, 10**7)
    truth = np.searchsorted(ps, xs, side="right")
    P1 = _base_and_T(xs, g[:100])
    curves = [(f"N2, {100} zeros, {k}", n2_pi(xs, g, 100, k, P1)) for k in ("sharp", "fejer", "gauss")]
    _fig_counting_small(os.path.join(out, "e03_counting_small.jpg"), xs, truth,
                        [(f"sharp cut-off", curves[0][1]), ("Fejér damping", curves[1][1]),
                         ("Gaussian damping", curves[2][1])])
    # RMS error on a log grid to 10^6 (half-integers)
    grid = np.unique(np.round(np.logspace(1, 6, 1500))) + 0.5
    tg = np.searchsorted(ps, grid, side="right")
    Pg = _base_and_T(grid, g[:Kmax])
    Rg = np.array([riemann_R(x) for x in grid])
    rms = {}
    Ks = [k for k in (10, 30, 100, 300, 1000) if k <= Kmax]
    for kind in ("sharp", "fejer", "gauss"):
        rms[kind] = {K: float(np.sqrt(np.mean((n2_pi(grid, g, K, kind, Pg) - tg) ** 2))) for K in Ks}
    rms["R_only"] = float(np.sqrt(np.mean((Rg - tg) ** 2)))
    rms["explicit_no_zeros"] = float(np.sqrt(np.mean((Pg[0] - tg) ** 2)))
    rms["li"] = float(np.sqrt(np.mean((np.array([li(x) for x in grid]) - tg) ** 2)))
    exact_share = {kind: {K: float(np.mean(np.abs(n2_pi(grid, g, K, kind, Pg) - tg) < 0.5)) for K in Ks}
                   for kind in ("sharp", "fejer", "gauss")}
    big = []
    xb = [10.0 ** k for k in range(3, 13)]
    Pb = _base_and_T(xb, g[:Kmax])
    Rb = np.array([riemann_R(x) for x in xb])
    for i, x in enumerate(xb):
        k = i + 3
        row = dict(x=int(x), pi=PI_POW10[k], li=li(x) - PI_POW10[k], R=Rb[i] - PI_POW10[k])
        for K in Ks:
            for kind in ("sharp", "fejer"):
                row[f"{kind}_{K}"] = float(n2_pi([x], g, K, kind, (Pb[0][i:i + 1], Pb[1][i:i + 1]))[0] - PI_POW10[k])
        big.append(row)
    showK = [K for K in (10, 100, 1000) if K <= Kmax]
    _fig_counting_large(os.path.join(out, "e04_counting_large.jpg"), big, showK)
    R["N2"] = dict(rms_to_1e6=rms, exact_share_to_1e6=exact_share, powers_of_ten=big, zeros=Kmax)
    print(f"N2 done {time.time() - t0:.0f}s")

    # N3
    ns = np.unique(np.round(np.logspace(1, math.log10(len(ps) - 10), 300 if not quick else 80)).astype(int))
    K3 = [0, 100, Kmax]
    tr = n3_trial(ns, ps, g, Ks=K3)
    _fig_locator(os.path.join(out, "e05_locator.jpg"), tr, K3)
    big3 = []
    known = {10**6: 15485863, 10**7: 179424673, 10**8: 2038074743, 10**9: 22801763489}
    for n, p in known.items():
        if quick and n > 10**7:
            continue
        x, q = n3_locate(n, g, Kmax)
        big3.append(dict(n=n, p_n=p, estimate=x, nearest_prime=q, off_by_value=q - p,
                         off_by_rank=(prime_pi(q) - n) if q != p else 0))
    R["N3"] = dict(trial=tr, exact_share={k: float(np.mean(np.array(v) == 0)) for k, v in tr.items() if k != "n"},
                   median_abs_rank_error={k: float(np.median(np.abs(v))) for k, v in tr.items() if k != "n"},
                   known=big3)
    print(f"N3 done {time.time() - t0:.0f}s")

    # N4
    ps4 = primes_between(3, 200_000)
    cnt = 2000 if quick else 10_000
    num, den, Ms = n4_encode(ps4[: cnt + 1], radix_conj)
    dec = n4_decode(num, den, cnt, radix_conj)
    ok_c = dec == [int(v) for v in ps4[: cnt + 1]]
    num_u, den_u, _ = n4_encode(ps4[: cnt + 1], radix_dusart)
    ok_u = n4_decode(num_u, den_u, cnt, radix_dusart) == [int(v) for v in ps4[: cnt + 1]]
    import mpmath as mp
    mp.mp.dps = 60
    c_digits = mp.nstr(mp.mpf(num) / mp.mpf(den), 50)
    mg = n4_margins(10**9 if quick else 10**10)
    dg = n4_digits(10**5 if quick else 10**6)
    _fig_constant(os.path.join(out, "e06_constant.jpg"), dg, mg)
    R["N4"] = dict(c_N_first_digits=c_digits, decoded_ok=dict(conj=ok_c, dusart=ok_u, primes=cnt + 1),
                   margins=mg, digits=dg)
    print(f"N4 done {time.time() - t0:.0f}s")

    R["seconds"] = round(time.time() - t0)
    R["quick"] = quick
    with open(os.path.join(out, "candidates.json"), "w") as f:
        json.dump(R, f, separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return R
