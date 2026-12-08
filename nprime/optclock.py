"""Study Q1 optimal clock: are the primes the optimal clock?

The flagship paper (study Q1, law L3) found that the primes, read as a clock (t uniform on
[2, N], the reading is which primes are <= t), carry N_T = exp I(t; reading) distinguishable
instants with

    ln N_T = ln(N - 2) - (1/(N-2)) sum_cells g ln g,     N_T / pi(N) -> e^(gamma - 1)  (cond. HL).

Writing S = g / mean gap, the ratio is exactly r = N_T / #cells = exp(-E_size[ln S]) =
exp(-E[S ln S]), so r depends only on the gap law. This module asks whether any sequence of the
same density does better or worse, and why e^(gamma-1) appears at all.

  C1  comparison sequences at the same height: primes, Cramer (with and without parity),
      Granville's sieved Cramer model, Hawkins' random sieve, lucky and ludic numbers, smooth
      Beurling generalised primes p_k = li^-1(k) (real and rounded) and a greedy admissible set.
  C2  the exact frontier r*(mean, H): the largest time count any gap law on the same lattice
      with the same mean and the same gap entropy can have. Theorem: it is attained by the Gibbs
      law P(g) ~ exp(-a g - b g ln g), b >= 0 (linear objective, concave constraint).
  C3  the continuum frontier and its square-root law near the maximum-entropy point, and the
      value of Kerr's residue deficit D = 0.06960 nats if it were spent optimally.
  C4  primes in exact windows 10^18 .. 10^30 (histograms of study T1c): the share of the
      frontier gain that the primes' residue order actually buys ("time return").

Run:  nprime optclock --out DIR   (about 4 minutes on 4 cores; --quick about 20 s)
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from numba import njit

GAMMA = 0.57721566490153286061
D_KERR = 0.0696002119219715444  # nats, limit of the prime-gap entropy deficit (Kerr 2026; T1c)


# ----------------------------------------------------------------------------- the statistic
def clock_ratio(seq, N=None, start=2.0):
    """r = N_T / #cells for t uniform on [start, N]; cells [p_k, p_{k+1}) and the tail [p_last, N].
    Matches nprime.quantity.prime_clock (r there = N_T / pi(N), the same cells)."""
    seq = np.asarray(seq, float)
    seq = seq[(seq >= start)]
    if N is None:
        N = float(seq[-1])
    seq = seq[seq <= N]
    cells = np.diff(np.concatenate([seq, [N + 1.0]]))
    cells = cells[cells > 0]
    L = float(cells.sum())
    I = math.log(L) - float((cells * np.log(cells)).sum()) / L
    return math.exp(I), math.exp(I) / len(seq), len(seq)


def gap_stats(gaps):
    """Mean, Shannon entropy (nats) of the gap histogram, E[S ln S], r_hist = exp(-E[S ln S])."""
    g = np.asarray(gaps)
    vals, cnt = np.unique(g, return_counts=True)
    P = cnt / cnt.sum()
    mu = float((vals * P).sum())
    S = vals / mu
    e = float((P * S * np.log(S)).sum())
    H = float(-(P * np.log(P)).sum())
    return dict(mean=mu, H=H, ESlnS=e, r_hist=math.exp(-e), var_over_mean2=float((P * S * S).sum() - 1))


# ----------------------------------------------------------------------------- C2 discrete frontier
def _gibbs(g, a, b):
    lw = -a * g - b * g * np.log(g)
    lw -= lw.max()
    w = np.exp(lw)
    return w / w.sum()


def _solve_a(g, b, mu):
    """a with mean(Gibbs(a, b)) = mu (mean is decreasing in a); bracket grown until it holds."""
    mean = lambda a: (g * _gibbs(g, a, b)).sum()
    lo, hi = -1.0, 1.0
    while mean(lo) < mu:
        lo *= 2
    while mean(hi) > mu:
        hi *= 2
    for _ in range(64):
        a = 0.5 * (lo + hi)
        lo, hi = (lo, a) if mean(a) < mu else (a, hi)
    return 0.5 * (lo + hi)


def _H(P):
    P = P[P > 0]
    return float(-(P * np.log(P)).sum())


def frontier(mu, H, step=2, gmin=None, gmax=None):
    """Largest r = exp(-E[S ln S]) over gap laws on {gmin, gmin+step, ...} with mean mu and entropy H.
    Returns dict(r_star, b, H_max, r_geo) where H_max / r_geo belong to the maximum-entropy
    (geometric, b = 0) law with the same mean."""
    gmin = gmin or step
    gmax = gmax or int(80 * mu) + 400
    g = np.arange(gmin, gmax + 1, step).astype(float)
    def at(b):
        a = _solve_a(g, b, mu)
        P = _gibbs(g, a, b)
        m = (g * P).sum()
        S = g / m
        return P, _H(P), float(np.exp(-(P * S * np.log(S)).sum()))
    P0, H0, r0 = at(0.0)
    if H >= H0 - 1e-12:
        return dict(r_star=r0, b=0.0, H_max=H0, r_geo=r0)
    lo, hi = 0.0, 1.0
    while at(hi)[1] > H:
        hi *= 2
        if hi > 1e4:
            break
    for _ in range(48):
        b = 0.5 * (lo + hi)
        lo, hi = (b, hi) if at(b)[1] > H else (lo, b)
    b = 0.5 * (lo + hi)
    return dict(r_star=at(b)[2], b=b, H_max=H0, r_geo=r0)


# ----------------------------------------------------------------------------- C3 continuum frontier
def continuum_frontier(bs=None, U=120.0, n=400001):
    """Gap laws f(u) ~ exp(-a u - b u ln u) on u > 0 with mean 1: entropy deficit dh below the
    exponential law and ln r - (gamma - 1). Also the square-root law constant
    c = sqrt(2 Var psi), psi = u ln u minus its projection on span{1, u} under e^-u.
    Quadrature on a logarithmic grid u = e^v (exact to ~1e-9 for these smooth integrands)."""
    v = np.linspace(-40.0, math.log(U), n)
    u = np.exp(v)
    dv = (v[1] - v[0]) * u  # du = u dv
    dv[0] *= 0.5
    dv[-1] *= 0.5
    ulnu = u * v
    def law(b):
        def mean_for(a):
            lw = -a * u - b * ulnu
            lw -= lw.max()
            f = np.exp(lw)
            f /= (f * dv).sum()
            return f, (u * f * dv).sum()
        lo, hi = -40.0, 40.0
        for _ in range(120):
            a = 0.5 * (lo + hi)
            m = mean_for(a)[1]
            lo, hi = (lo, a) if m < 1 else (a, hi)
        f, m = mean_for(0.5 * (lo + hi))
        h = float(-(f * np.log(np.maximum(f, 1e-300)) * dv).sum())
        e = float((f * (u / m) * np.log(u / m) * dv).sum())
        return h, e
    h0, e0 = law(0.0)
    if bs is None:
        bs = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0]
    rows = []
    for b in bs:
        h, e = law(b)
        rows.append(dict(b=b, dh=h0 - h, ln_gain=e0 - e, r=math.exp(-e)))
    # square-root constant under Exp(1): psi = u ln u - (c0 + c1 u), least squares under e^-u
    w = np.exp(-u) * dv
    A = np.vstack([np.ones_like(u), u]).T
    coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], ulnu * np.sqrt(w), rcond=None)[0]
    psi = ulnu - A @ coef
    var_psi = float((w * psi * psi).sum())
    # value of D if spent optimally: bisect b for dh = D
    lo, hi = 0.0, 2.0
    for _ in range(60):
        b = 0.5 * (lo + hi)
        lo, hi = (b, hi) if h0 - law(b)[0] < D_KERR else (lo, b)
    hD, eD = law(0.5 * (lo + hi))
    return dict(h_exp=h0, ESlnS_exp=e0, exact_1_minus_gamma=1 - GAMMA, rows=rows, var_psi=var_psi,
                sqrt_law_c=math.sqrt(2 * var_psi), D=D_KERR, b_at_D=0.5 * (lo + hi),
                r_at_D=math.exp(-eD), r_exp=math.exp(-e0), gain_at_D=math.exp(e0 - eD) - 1,
                sqrt_law_gain_at_D=math.sqrt(2 * var_psi * D_KERR))


# ----------------------------------------------------------------------------- C1 sequences
def li(x):
    from scipy.special import expi
    return expi(np.log(x)) - expi(math.log(2.0)) + 1.045163780117492784  # li(x), li(2) = 1.04516...


def li_inverse(k):
    """x with li(x) = k (vectorised Newton)."""
    from scipy.special import expi
    k = np.asarray(k, float)
    x = np.maximum(k * np.log(np.maximum(k, 3.0)), 2.0)
    for _ in range(60):
        f = expi(np.log(x)) - k
        x = np.maximum(x - f * np.log(x), 1.0001)
    return x


def cramer(N, seed, parity=False, chunk=1 << 24):
    rng = np.random.default_rng(seed)
    out = [np.array([2], np.int64)] if parity else []
    for lo in range(3, N + 1, chunk):
        n = np.arange(lo, min(N + 1, lo + chunk), dtype=np.int64)
        if parity:
            n = n[n % 2 == 1]
            p = np.minimum(2.0 / np.log(n), 1.0)
        else:
            p = np.minimum(1.0 / np.log(n), 1.0)
        out.append(n[rng.random(len(n)) < p])
    return np.concatenate(out)


def granville(N, seed, z=13, chunk=1 << 24):
    """Granville's model: n coprime to prod_{p<=z} p kept with probability (P/phi(P))/ln n."""
    ps = [p for p in (2, 3, 5, 7, 11, 13, 17, 19, 23) if p <= z]
    P = math.prod(ps)
    phi = math.prod(p - 1 for p in ps)
    rng = np.random.default_rng(seed)
    out = [np.array(ps, np.int64)]
    for lo in range(z + 1, N + 1, chunk):
        n = np.arange(lo, min(N + 1, lo + chunk), dtype=np.int64)
        ok = np.ones(len(n), bool)
        for p in ps:
            ok &= n % p != 0
        n = n[ok]
        out.append(n[rng.random(len(n)) < np.minimum(P / phi / np.log(n), 1.0)])
    return np.concatenate(out)


@njit(cache=True)
def _hawkins(N, seed):
    np.random.seed(seed)
    alive = np.ones(N + 1, np.uint8)
    alive[0] = 0
    alive[1] = 0
    s = 2
    while s <= N:
        if alive[s]:
            q = math.log(1.0 - 1.0 / s)
            pos = s
            while True:
                u = np.random.random()
                pos += int(math.log(1.0 - u) / q) + 1
                if pos > N:
                    break
                alive[pos] = 0
        s += 1
    return np.nonzero(alive)[0]


def hawkins(N, seed):
    """Hawkins' random sieve: survivors P1 = 2 < P2 < ...; each later survivor removed w.p. 1/P_k."""
    return _hawkins(N, seed).astype(np.int64)


@njit(cache=True)
def _fen_build(m):
    t = np.zeros(m + 1, np.int64)
    for i in range(1, m + 1):
        t[i] += 1
        j = i + (i & (-i))
        if j <= m:
            t[j] += t[i]
    return t


@njit(cache=True)
def _fen_add(t, i, d):
    m = len(t) - 1
    while i <= m:
        t[i] += d
        i += i & (-i)


@njit(cache=True)
def _fen_kth(t, k):
    """Smallest index i with prefix(i) >= k."""
    m = len(t) - 1
    pos = 0
    step = 1
    while step * 2 <= m:
        step *= 2
    while step > 0:
        if pos + step <= m and t[pos + step] < k:
            pos += step
            k -= t[pos]
        step //= 2
    return pos + 1


@njit(cache=True)
def _lucky(N):
    vals = np.arange(1, N + 1, 2).astype(np.int64)  # after the first pass: the odd numbers
    m = len(vals)
    t = _fen_build(m)
    alive = np.ones(m + 1, np.uint8)
    size = m
    k = 2
    while k <= size:
        L = vals[_fen_kth(t, k) - 1]
        if L > size:
            break
        r = (size // L) * L
        while r >= L:
            i = _fen_kth(t, r)
            _fen_add(t, i, -1)
            alive[i] = 0
            r -= L
        size = size - size // L
        k += 1
    out = np.empty(size, np.int64)
    c = 0
    for i in range(1, m + 1):
        if alive[i]:
            out[c] = vals[i - 1]
            c += 1
    return out


def lucky(N):
    return _lucky(N)


@njit(cache=True)
def _ludic(N):
    vals = np.arange(2, N + 1).astype(np.int64)
    m = len(vals)
    t = _fen_build(m)
    size = m
    out = np.empty(m, np.int64)
    c = 0
    while size > 0:
        i0 = _fen_kth(t, 1)
        L = vals[i0 - 1]
        out[c] = L
        c += 1
        # remove ranks 1, 1+L, 1+2L, ... (top down so ranks stay valid)
        r = 1 + ((size - 1) // L) * L
        while r >= 1:
            i = _fen_kth(t, r)
            _fen_add(t, i, -1)
            r -= L
        size -= 1 + (size - 1) // L
    return out[:c]


def ludic(N):
    return _ludic(N)


def admissible_greedy(N, z=13):
    """Same counting function as li, but each point moved to the next integer coprime to
    prod_{p<=z} p: an admissible-looking, nearly regular set (no randomness)."""
    ps = [p for p in (2, 3, 5, 7, 11, 13) if p <= z]
    K = int(li(float(N)))
    x = li_inverse(np.arange(1, K + 1))
    n = np.ceil(x).astype(np.int64)
    out = []
    last = 0
    good = np.ones(N + 200, bool)
    for p in ps:
        good[::p] = False
    for p in ps:
        good[p] = True
    nxt = np.empty(len(good), np.int64)
    j = len(good) - 1
    nxt[-1] = j
    for i in range(len(good) - 1, -1, -1):
        if good[i]:
            j = i
        nxt[i] = j
    for v in n:
        v = max(int(v), last + 1)
        if v >= len(nxt):
            break
        v = int(nxt[v])
        if v > N:
            break
        out.append(v)
        last = v
    return np.array(out, np.int64)


def sequences(N, seeds=(1, 2, 3)):
    from .sieve import primes_between
    yield "primes", [primes_between(2, N + 1).astype(np.int64)], "prime"
    yield "Cramer", [cramer(N, s) for s in seeds], "random"
    yield "Cramer with parity", [cramer(N, s, parity=True) for s in seeds], "random"
    yield "Granville (z = 13)", [granville(N, s) for s in seeds], "random"
    yield "Hawkins random sieve", [hawkins(N, s) for s in seeds], "random"
    if N <= 10**7:  # Fenwick sieves hold 2 int64 arrays of length N
        yield "lucky numbers", [lucky(N)], "sieve"
        yield "ludic numbers", [ludic(N)], "sieve"
    K = int(li(float(N)))
    xb = li_inverse(np.arange(1, K + 1))
    yield "Beurling li^-1(k) (real)", [xb[xb <= N]], "beurling"
    yield "Beurling li^-1(k) (rounded)", [np.unique(np.round(xb[xb <= N]).astype(np.int64))], "beurling"
    yield "greedy admissible (z = 13)", [admissible_greedy(N)], "deterministic"


def exp_sequences(Ns, seeds=(1, 2, 3), log=print):
    rows = []
    for N in Ns:
        for name, runs, kind in sequences(N, seeds):
            vals = []
            for seq in runs:
                NT, r, cnt = clock_ratio(seq, N)
                gaps = np.diff(seq)
                st = gap_stats(np.round(gaps, 9) if gaps.dtype.kind == "f" else gaps)
                fr = {}
                if gaps.dtype.kind != "f":
                    gg = gaps[gaps > 0]
                    step = 2 if np.all(gg[5:] % 2 == 0) else 1
                    gl = gg[5:] if step == 2 else gg  # drop the small odd gaps at the start of odd-only sets
                    s2 = gap_stats(gl)
                    f = frontier(s2["mean"], s2["H"], step=step)
                    fr = dict(step=step, H=s2["H"], H_max=f["H_max"], deficit=f["H_max"] - s2["H"], r_hist=s2["r_hist"],
                              r_star=f["r_star"], r_geo=f["r_geo"],
                              time_return=(math.log(s2["r_hist"]) - math.log(f["r_geo"])) / max(1e-12, math.log(f["r_star"]) - math.log(f["r_geo"])) if f["r_star"] > f["r_geo"] * (1 + 1e-9) else None)
                vals.append(dict(count=cnt, NT=NT, r=r, **{k: st[k] for k in ("mean", "var_over_mean2")}, frontier=fr))
            rs = np.array([v["r"] for v in vals])
            row = dict(N=N, name=name, kind=kind, runs=vals, r_mean=float(rs.mean()), r_sd=float(rs.std(ddof=1)) if len(rs) > 1 else 0.0,
                       count=int(np.mean([v["count"] for v in vals])))
            rows.append(row)
            fr = vals[0]["frontier"]
            extra = f"  deficit {fr['deficit']:.4f} frontier {fr['r_star']:.4f} return {fr['time_return'] if fr['time_return'] is None else round(fr['time_return'], 3)}" if fr else ""
            log(f"  N={N:.0e} {name:30s} count {row['count']:>9d}  r = {row['r_mean']:.4f} +- {row['r_sd']:.4f}{extra}")
    return rows


# ----------------------------------------------------------------------------- C4 prime windows
def exp_windows(hist_json, log=print):
    from .quantity import eslns_models
    out = []
    if not os.path.exists(hist_json):
        return out
    d = json.load(open(hist_json))
    for w in d.get("windows", []):
        h = w["hist"]
        g = np.array([int(k) for k in h], np.int64)
        c = np.array([int(v) for v in h.values()], np.int64)
        ok = (g > 0) & (g % 2 == 0)
        g, c = g[ok], c[ok]
        P = c / c.sum()
        mu = float((g * P).sum())
        H = _H(P)
        S = g / mu
        r = math.exp(-float((P * S * np.log(S)).sum()))
        f = frontier(mu, H, step=2)
        m = eslns_models(mu)
        tr = (math.log(r) - math.log(f["r_geo"])) / (math.log(f["r_star"]) - math.log(f["r_geo"]))
        row = dict(x=w["x"], mean=mu, H=H, deficit=f["H_max"] - H, r=r, r_geo=f["r_geo"], r_star=f["r_star"],
                   r_gallagher=math.exp(-m["gallagher"]), time_return=tr)
        out.append(row)
        log(f"  window {w['x']}: deficit {row['deficit']:.4f}  r {r:.4f}  geo {f['r_geo']:.4f}  frontier {f['r_star']:.4f}  return {tr:.3f}")
    return out


def exp_gallagher_limit(Ls=(20, 50, 100, 300, 1000, 3000, 10000)):
    """The first-order Hardy-Littlewood law s(g) e^(-g/L): entropy deficit -> D, r -> e^(gamma-1),
    time return -> 0. Proves numerically the 'order buys no time' statement at large L."""
    from .gapentropy import _sieve, singular_even
    rows = []
    for L in Ls:
        gmax = int(30 * L) + 400
        gmax += gmax % 2
        s = singular_even(gmax, _sieve(max(10**5, gmax)))
        g = np.arange(2, gmax + 1, 2).astype(float)
        P = s[g.astype(int)] * np.exp(-g / L)
        P /= P.sum()
        mu = float((g * P).sum())
        H = _H(P)
        S = g / mu
        r = math.exp(-float((P * S * np.log(S)).sum()))
        f = frontier(mu, H, step=2, gmax=gmax)
        rows.append(dict(L=L, mean=mu, deficit=f["H_max"] - H, r=r, r_geo=f["r_geo"], r_star=f["r_star"],
                         time_return=(math.log(r) - math.log(f["r_geo"])) / (math.log(f["r_star"]) - math.log(f["r_geo"]))))
    return rows


def run(out="optclock", quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = dict(study="Q1 optimal clock", quick=quick, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    log("C3 continuum frontier")
    res["continuum"] = continuum_frontier(n=40001 if quick else 400001)
    c = res["continuum"]
    log(f"  E[S ln S] exp = {c['ESlnS_exp']:.6f} (1 - gamma = {1 - GAMMA:.6f}); c = {c['sqrt_law_c']:.4f}; D spent optimally: r = {c['r_at_D']:.4f} (+{100 * c['gain_at_D']:.1f} %)")
    log("C4 Gallagher law limit")
    res["gallagher_limit"] = exp_gallagher_limit((20, 50, 100) if quick else (20, 50, 100, 300, 1000, 3000, 10000, 30000))
    for r in res["gallagher_limit"]:
        log(f"  L={r['L']}: deficit {r['deficit']:.4f} r {r['r']:.4f} geo {r['r_geo']:.4f} frontier {r['r_star']:.4f} return {r['time_return']:.3f}")
    log("C4 prime windows 1e18..1e30")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res["windows"] = exp_windows(os.path.join(here, "docs", "results", "T1c_gap_entropy.json"), log)
    log("C1 comparison sequences")
    res["sequences"] = exp_sequences((10**5,) if quick else (10**6, 10**7, 10**8), seeds=(1, 2) if quick else (1, 2, 3, 4, 5), log=log)
    res["seconds"] = time.time() - t0
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"done in {res['seconds']:.0f} s")
    return res
