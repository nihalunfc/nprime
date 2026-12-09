"""Study Q1b: how fast the prime clock reaches its limit, and what can be proved about it.

The prime clock of the Q1 paper: t uniform on [2, N], the primes up to t place t in one cell
[p_k, p_{k+1}) (the last cell is [p_last, N+1)). Exactly

    ln N_T = ln(N-1) - (1/(N-1)) sum_cells c ln c,
    ln(#cells) - ln N_T = KL(cell-length law || uniform over cells) >= 0.

This module
  * runs one parallel sieve pass to N collecting the gap histogram at checkpoints (whole history);
  * measures E[S ln S], S = g / mean gap, in exact windows [x, x+W);
  * evaluates the first-order Hardy-Littlewood rate
        E[S ln S] = 1 - gamma - (ln(2 pi L) - 1) / (2L) + O(ln^2 L / L^2),
    whose constant comes from the Friedlander-Goldston mean of the singular series;
  * evaluates the Hardy-Littlewood gap laws of orders 1-3 (study M1 tables) as the second-order prediction;
  * computes the unconditional sieve bound for limsup N_T / pi(N).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from numba import njit, prange

from .sieve import simple_sieve, _mark_segment

GAMMA = 0.57721566490153286061
SEG = 2_000_000
GH = 4096  # histogram length (largest gap below 1e13 is 1132; 2^64 -> 1550)


# ----------------------------------------------------------------------------- whole history
@njit(parallel=True, cache=True)
def _hist_segments(s0, nseg, seg, base, hist, firsts, lasts, counts):
    """Gap histogram inside each segment (rows of hist are per segment), plus first/last prime."""
    for k in prange(nseg):
        s = s0 + k
        buf = np.empty(seg // 2, dtype=np.uint8)
        lo = s * seg
        _mark_segment(buf, lo, lo + seg, base)
        last = 0
        cnt = 0
        for i in range(seg // 2):
            if buf[i]:
                p = lo + 2 * i + 1
                if cnt == 0:
                    firsts[k] = p
                else:
                    hist[k, p - last] += 1
                last = p
                cnt += 1
        lasts[k] = last
        counts[k] = cnt


def whole_history(N: int, checkpoints=None, seg: int = SEG, chunk: int = 512, log=print, on_row=None, start=None) -> dict:
    """Exact gap histogram of all primes up to each checkpoint (multiples of seg).
    on_row(row) is called at each checkpoint (lets long runs save partial results).
    start = a saved row (hist, pi, last, N a multiple of seg) resumes the pass from that height."""
    N = int(N)
    nseg = N // seg
    if checkpoints is None:
        checkpoints = [c * 10 ** k for k in range(7, 20) for c in (1, 2, 4) if c * 10 ** k <= N]
    cps = sorted(set(int(c) for c in checkpoints if c % seg == 0 and c <= nseg * seg))
    base = simple_sieve(math.isqrt(N) + 1)
    hist = np.zeros(GH, np.int64)
    # the prime 2 and the gap 2 -> 3 (segments hold odd primes only)
    hist[1] += 1
    prev_last = 2
    npr = 1
    out = []
    t0 = time.time()
    ci = 0
    s = 0
    if start is not None:
        assert int(start["N"]) % seg == 0
        hist[:] = 0
        for k, v in start["hist"].items():
            hist[int(k)] = int(v)
        prev_last, npr, s = int(start["last"]), int(start["pi"]), int(start["N"]) // seg
        cps = [c for c in cps if c > int(start["N"])]
    while s < nseg:
        m = min(chunk, nseg - s)
        # stop chunks at checkpoints
        if ci < len(cps):
            m = min(m, cps[ci] // seg - s)
        H = np.zeros((m, GH), np.int32)
        fi = np.zeros(m, np.int64); la = np.zeros(m, np.int64); co = np.zeros(m, np.int64)
        _hist_segments(s, m, seg, base, H, fi, la, co)
        hist += H.sum(axis=0, dtype=np.int64)
        for k in range(m):
            if co[k]:
                if s + k == 0:
                    # segment 0 starts at 3: gap 2->3 already counted
                    pass
                else:
                    hist[fi[k] - prev_last] += 1
                prev_last = la[k]
                npr += int(co[k])
        s += m
        if ci < len(cps) and s * seg == cps[ci]:
            x = cps[ci]
            out.append(summarise(hist.copy(), x, npr, prev_last))
            r = out[-1]
            log(f"  N={x:.0e}: pi={npr:,} N_T/pi={r['NT_over_pi']:.6f} E[SlnS]={r['ESlnS']:.6f} ({time.time() - t0:.0f} s)")
            if on_row is not None:
                on_row(r)
            ci += 1
    return dict(N=N, rows=out, seconds=time.time() - t0)


def summarise(hist, N, npr, last):
    """Clock statistics from the gap histogram of primes <= N (plus the tail cell)."""
    g = np.nonzero(hist)[0]
    h = hist[g].astype(float)
    gf = g.astype(float)
    tail = N + 1 - last
    Lc = float(N - 1)
    sum_clnc = float((h * gf * np.log(gf)).sum()) + tail * math.log(tail)
    lnNT = math.log(Lc) - sum_clnc / Lc
    ngaps = h.sum()
    mu = (h * gf).sum() / ngaps
    S = gf / mu
    ESlnS = float((h * S * np.log(S)).sum() / ngaps)
    sum_c2 = float((h * gf ** 2).sum()) + tail ** 2
    return dict(N=int(N), pi=int(npr), last=int(last), lnNT=lnNT, NT=math.exp(lnNT), NT_over_pi=math.exp(lnNT) / npr,
                ln_ratio=lnNT - math.log(npr), ESlnS=ESlnS, mean_gap=float(mu),
                KL_cells=math.log(npr) - lnNT,  # = KL(cell law || uniform over the npr cells)
                renyi2_bound=(Lc ** 2 / sum_c2) / npr,  # N_T >= (N-1)^2 / sum c^2
                sum_g2_over_xlogx=sum_c2 / (N * math.log(N)), maxgap=int(g.max()),
                hist={int(a): int(b) for a, b in zip(g, hist[g])})


# ----------------------------------------------------------------------------- windows
def window_stats(x, W):
    if x + W < 10 ** 18:
        from .sieve import primes_between  # exact segmented sieve
        pr = primes_between(int(x), int(x + W)).astype(np.int64)
    else:
        from .quantity import window_primes  # sieve + strong BPSW
        pr = window_primes(int(x), int(W)).astype(np.int64)
    g = np.diff(pr)
    vals, cnt = np.unique(g, return_counts=True)
    return window_from_hist(dict(zip(vals.tolist(), cnt.tolist())), x, W)


def window_from_hist(hd, x, W=None):
    g = np.array([float(k) for k in hd], float)
    h = np.array([float(v) for v in hd.values()], float)
    ok = (h > 0) & (g > 0)
    g, h = g[ok], h[ok]
    n = h.sum()
    mu = (h * g).sum() / n
    S = g / mu
    z = S * np.log(S)
    E = float((h * z).sum() / n)
    se = float(math.sqrt(max((h * (z - E) ** 2).sum() / n, 0) / n))
    return dict(x=str(x) if not isinstance(x, str) else x, L=math.log(float(x) + (W or 0) / 2), W=W, gaps=int(n), mean_gap=float(mu),
                ESlnS=E, se=se, hist={int(a): int(b) for a, b in zip(g, h)})


# ----------------------------------------------------------------------------- theory
def empty_interval_identity(hd):
    """Exact discrete identity: ln(mean gap) + E[S ln S] = E_sb[ln g] = sum_{k>=1} Q(k) w(k), where
    Q(k) = P(no prime in (t, t+k]) for t uniform over the cells and w(k) = second difference of k ln k."""
    g = np.array(sorted(int(k) for k in hd))
    n = np.array([hd[k] if k in hd else hd[str(k)] for k in g], float)
    Lam = float((g * n).sum())
    K = np.arange(1, g.max() + 1)
    # Q(k) = sum_cells (c - k)_+ / Lam
    cnt = np.zeros(g.max() + 2); cnt[g] = n
    # tail sums: A(k) = #cells with c > k, B(k) = sum of c over cells with c > k
    A = np.cumsum(cnt[::-1])[::-1]; B = np.cumsum((np.arange(cnt.size) * cnt)[::-1])[::-1]
    Q = (B[K + 1] - K * A[K + 1]) / Lam
    f = lambda k: np.where(k > 0, k * np.log(np.maximum(k, 1)), 0.0)
    w = f(K + 1.0) - 2 * f(K * 1.0) + f(K - 1.0)
    lhs = float((n * g * np.log(g)).sum() / Lam)
    return dict(direct=lhs, via_empty_intervals=float((Q * w).sum()))


def first_order(L):
    """E[S ln S] to first order under Hardy-Littlewood: 1 - gamma - (ln(2 pi L) - 1)/(2L)."""
    L = np.asarray(L, float)
    return 1 - GAMMA - (np.log(2 * np.pi * L) - 1) / (2 * L)


def kappa2_sq_term(L):
    """Exact second-order piece from the square of the pair cumulant: +((ln 2 pi L)^2 + pi^2/6 - 1)/(8 L^2)."""
    L = np.asarray(L, float)
    return (np.log(2 * np.pi * L) ** 2 + np.pi ** 2 / 6 - 1) / (8 * L ** 2)


def singular_series(H):
    """S(h) for 0 <= h <= H (HL normalisation: S(h) = 2 C2 prod_{p|h, p>2} (p-1)/(p-2) for even h, 0 for odd)."""
    from .gapentropy import _sieve
    pr = _sieve(H + 1)
    s = np.zeros(H + 1)
    s[::2] = 1.0
    C2 = 0.66016181584686957392781211  # twin-prime constant
    for p in pr:
        if p > 2:
            s[::p] *= (p - 1) / (p - 2)
    s *= 2 * C2
    s[0] = 0.0
    return s


def friedlander_goldston(Hs=(10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6)):
    """Check sum_{h<=H} (H-h) S(h) = H^2/2 - (H/2) ln H + (1 - gamma - ln 2pi) H/2 + small."""
    s = singular_series(max(Hs))
    out = []
    for H in Hs:
        h = np.arange(H + 1, dtype=float)
        lhs = float(((H - h) * s[: H + 1]).sum())
        main = H * H / 2 - H * math.log(H) / 2
        out.append(dict(H=H, constant=(lhs - main) / (H / 2), predicted=1 - GAMMA - math.log(2 * math.pi)))
    return out


def model_curves(Ls, gmax=1600, log=print):
    """E[S ln S] for the Hardy-Littlewood gap laws of orders 1, 2 (exact) and 3 (k3 extrapolated, study M1)."""
    from .maxgaps import model_tables, gap_law, hl3_tables, gap_law3
    t0 = time.time()
    tab = model_tables(gmax)
    log(f"  HL tables to g={gmax}: {time.time() - t0:.0f} s")
    k3fit = [0.28153382764375795, 2.544679133097106, -5.3569363973489805]  # study M1 (docs/results/M1_maxgaps.json)
    tab3 = hl3_tables(tab, k3fit)
    g = tab["g"].astype(float)
    res = {}
    for name in ("G0", "HL1", "HL2", "HL3"):
        P = gap_law3(Ls, tab3) if name == "HL3" else gap_law(Ls, tab, name)
        mu = (P * g).sum(axis=1, keepdims=True)
        S = g[None, :] / mu
        res[name] = (P * S * np.log(S)).sum(axis=1).tolist()
        res[name + "_mean"] = mu[:, 0].tolist()
    res["L"] = list(map(float, Ls))
    return res


def sieve_bound(B=4.0):
    """min E[S ln S] over laws with E[S] = 1 and density <= B: uniform on [1 - 1/(2B), 1 + 1/(2B)]."""
    w = 1 / (2 * B)
    F = lambda z: z * z * math.log(z) / 2 - z * z / 4
    m = B * (F(1 + w) - F(1 - w))
    return dict(B=B, min_ESlnS=m, limsup_NT_over_pi=math.exp(-m))


def whole_prediction(N, pi_N, curve=None):
    """Whole-history prediction of ln(N_T/pi) from the local law E[S ln S](L) at L = ln t:
    ln N_T = ln(N-1) - (1/(N-1)) int_2^N [ln ln t + E[SlnS](ln t)] dt  (ln t = local mean gap)."""
    from scipy.integrate import quad
    f = curve or (lambda L: float(first_order(L)))
    lnN = math.log(N)
    # substitute t = e^u; integrand e^u (ln u + f(u)); scale by e^{-lnN} to avoid overflow
    I = quad(lambda u: math.exp(u - lnN) * (math.log(u) + f(u)), math.log(3.0), lnN, limit=400)[0]
    lnNT = math.log(N - 1) - I * N / (N - 1)
    return lnNT - math.log(pi_N)


def li(x):
    from scipy.special import expi
    return float(expi(math.log(x)))


def one_percent_height():
    """Smallest L = ln x at which the first-order law puts the local ratio N_T/pi within 1% of e^(gamma-1)
    (and the local E[S ln S] within 1% of 1 - gamma)."""
    out = {}
    for name, tol in (("ratio", math.log(1.01)), ("ESlnS", 0.01 * (1 - GAMMA))):
        lo, hi = 10.0, 1e5
        for _ in range(200):
            L = (lo + hi) / 2
            lo, hi = (L, hi) if (1 - GAMMA - float(first_order(L))) > tol else (lo, L)
        out[name] = dict(L=L, log10_x=L / math.log(10))
    return out


# ----------------------------------------------------------------------------- driver
def run(out="primeclock", quick=False, N=None, whole_json=None, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = dict(study="Q1b prime clock rate", quick=quick, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    res["friedlander_goldston"] = friedlander_goldston((10 ** 3, 10 ** 4) if quick else (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6))
    res["sieve_bound"] = [sieve_bound(B) for B in (4.0, 3.3996)]
    Nw = N or (10 ** 8 if quick else 10 ** 12)
    if whole_json:
        wh = json.load(open(whole_json))
        log(f"whole history loaded from {whole_json} (to {wh['N']:.0e})")
    else:
        log(f"whole history to {Nw:.0e}")
        wh = whole_history(Nw, log=log)
    for r in wh["rows"]:
        r["pred_first"] = whole_prediction(r["N"], r["pi"])
        r["pred_zeroth"] = whole_prediction(r["N"], r["pi"], lambda L: 1 - GAMMA)
    res["whole"] = wh
    xs = [10 ** k for k in ((6, 7) if quick else range(6, 18))]
    W = 10 ** 6 if quick else 10 ** 9
    res["windows"] = []
    for x in xs:
        t1 = time.time()
        res["windows"].append(window_stats(x, W if x >= 10 ** 9 else min(W, x)))
        log(f"  window 1e{int(round(math.log10(x)))}: E[SlnS]={res['windows'][-1]['ESlnS']:.5f} ({time.time() - t1:.0f} s)")
    res["identity_check"] = empty_interval_identity(res["windows"][-1]["hist"])
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results")
    t1c = os.path.join(root, "T1c_gap_entropy.json")
    if os.path.exists(t1c) and not quick:
        for w in json.load(open(t1c)).get("windows", []):
            if isinstance(w.get("hist"), dict):
                res["windows"].append(window_from_hist(w["hist"], float(w["x"]), 10 ** 9))
                res["windows"][-1]["x"] = w["x"]
    Ls = np.array([w["L"] for w in res["windows"]])
    res["models"] = model_curves(Ls, gmax=200 if quick else 1600, log=log)
    grid = np.linspace(3, 140, 138)
    res["model_grid"] = model_curves(grid, gmax=200 if quick else 1600, log=log)
    res["model_grid"]["first"] = first_order(grid).tolist()
    # second-order term: (HL3 - first order) * L^2 fitted to a ln^2 L + b ln L + c on 15 <= L <= 140
    m = grid >= 15
    d2 = (np.array(res["model_grid"]["HL3"]) - first_order(grid)) * grid ** 2
    lg = np.log(grid[m])
    coef, *_ = np.linalg.lstsq(np.vstack([lg ** 2, lg, np.ones_like(lg)]).T, d2[m], rcond=None)
    res["second_order_fit"] = dict(a=coef[0], b=coef[1], c=coef[2], form="(a ln^2 L + b ln L + c)/L^2, fitted to HL3 - first order on 15<=L<=140",
                                   max_abs_resid=float(np.abs(np.vstack([lg ** 2, lg, np.ones_like(lg)]).T @ coef - d2[m]).max() / 15 ** 2))
    hl3 = lambda L: float(np.interp(L, grid, res["model_grid"]["HL3"]))
    for r in wh["rows"]:
        r["pred_hl3"] = whole_prediction(r["N"], r["pi"], hl3)
    res["whole_extrapolation"] = [dict(N=10.0 ** k, pred_first_ratio=math.exp(whole_prediction(10.0 ** k, li(10.0 ** k))),
                                      pred_hl3_ratio=math.exp(whole_prediction(10.0 ** k, li(10.0 ** k), hl3) if k <= 60 else float("nan")))
                                 for k in (12, 15, 18, 20, 24, 30, 40, 50, 60)]
    res["one_percent"] = one_percent_height()
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res
