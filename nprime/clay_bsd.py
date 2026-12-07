"""Clay problems, part BSD: the Birch and Swinnerton-Dyer conjecture tested on Cremona's tables.

``run(out, quick=False, data=None)`` downloads (or reads from ``data``) John Cremona's ``allbsd``
tables for conductors N < 200,000 (1,282,361 curves; nothing is stored in the repo), counts points
on every curve it needs with its own numba point counter, and writes figures b01-b08 plus
``clay_bsd.json``.

  b01  rank census: share of rank 0/1/2/3 by conductor (the "too many rank 2" puzzle)
  b02  our own L-values vs the table: L(E,1) for rank 0, L'(E,1) for rank 1
  b03  the BSD quotient: Sha_an from the table, a perfect square every time
  b04  Sha statistics: how often p | #Sha, by conductor, vs the Delaunay heuristic
  b05  the original Birch-Swinnerton-Dyer picture: prod_{p<=x} N_p/p grows like (log x)^r
  b06  the sqrt(2) test: partial Euler products at s=1 vs Goldfeld/Conrad's constant
  b07  how many primes you need to read the rank (onset of the rank signal)
  b08  murmurations: average a_p against p/N, split by rank

Labels used in the write-up: Proven, Exact, Empirical, Reproduction, Conjecture, Open,
New observation.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request

import numpy as np
from numba import njit, prange

from .explained import BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED, _plt, _finish, _note

URL = "https://raw.githubusercontent.com/JohnCremona/ecdata/master/allbsd/allbsd.{}"
BLOCKS = [f"{10000*k:05d}-{10000*k+9999:05d}" for k in range(20)]
GAMMA = 0.5772156649015329
SEED = 20261207
RANKCOL = {0: BLUE, 1: ORANGE, 2: AQUA, 3: RED}
LIMBS = 12          # base 2^30 limbs: |a_i| < 2^360 (Cremona's largest a6 is far below this)


# --------------------------------------------------------------------------- data

def fetch(data, log=print, blocks=BLOCKS):
    os.makedirs(data, exist_ok=True)
    paths = []
    for b in blocks:
        p = os.path.join(data, "allbsd." + b)
        if not os.path.exists(p):
            log("download allbsd." + b)
            urllib.request.urlretrieve(URL.format(b), p)
        paths.append(p)
    return paths


def _limbs(a):
    s = -1 if a < 0 else 1
    a = abs(a)
    out = np.zeros(LIMBS + 1, np.int64)
    out[0] = s
    for i in range(1, LIMBS + 1):
        out[i] = a & ((1 << 30) - 1)
        a >>= 30
    if a:
        raise ValueError("coefficient too large")
    return out


def load(paths, maxN=200000):
    N, cls, num, rank, tors, cp, om, lval, reg, sha, ai = [], [], [], [], [], [], [], [], [], [], []
    for path in paths:
        with open(path) as fh:
            for line in fh:
                f = line.split()
                n = int(f[0])
                if n >= maxN:
                    continue
                N.append(n); cls.append(f[1]); num.append(int(f[2]))
                ai.append(f[3]); rank.append(int(f[4])); tors.append(int(f[5])); cp.append(int(f[6]))
                om.append(float(f[7])); lval.append(float(f[8])); reg.append(float(f[9])); sha.append(float(f[10]))
    return dict(N=np.array(N), cls=np.array(cls), num=np.array(num), ai=ai, rank=np.array(rank),
                tors=np.array(tors), cp=np.array(cp, float), om=np.array(om), lval=np.array(lval),
                reg=np.array(reg), sha=np.array(sha))


def coeff_array(strs):
    A = np.zeros((len(strs), 5, LIMBS + 1), np.int64)
    for k, s in enumerate(strs):
        for j, v in enumerate(s.strip("[]").split(",")):
            A[k, j] = _limbs(int(v))
    return A


# --------------------------------------------------------------------------- point counting

def primes_upto(n):
    s = np.ones(n + 1, bool); s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0].astype(np.int64)


@njit(cache=True)
def _mod(L, p):
    r = 0
    b = (1 << 30) % p
    for i in range(LIMBS, 0, -1):
        r = (r * b + L[i] % p) % p
    if L[0] < 0:
        r = (p - r) % p
    return r


@njit(cache=True)
def _ap(A, p, sq):
    a1 = _mod(A[0], p); a2 = _mod(A[1], p); a3 = _mod(A[2], p); a4 = _mod(A[3], p); a6 = _mod(A[4], p)
    if p == 2:
        cnt = 0
        for x in range(2):
            for y in range(2):
                if (y * y + a1 * x * y + a3 * y - x * x * x - a2 * x * x - a4 * x - a6) % 2 == 0:
                    cnt += 1
        return 2 - cnt
    b2 = (a1 * a1 + 4 * a2) % p
    b4 = (2 * a4 + a1 * a3) % p
    b6 = (a3 * a3 + 4 * a6) % p
    s = 0
    for x in range(p):
        g = ((((4 * x + b2) % p) * x + 2 * b4) % p * x + b6) % p
        s += sq[g]
    return -s


@njit(cache=True, parallel=True)
def ap_table(A, primes):
    """a_p for every curve (rows of A) and every prime; a_p = p - #affine points (also at bad p)."""
    nc = A.shape[0]; npr = primes.shape[0]
    out = np.zeros((nc, npr), np.int64)
    pmax = primes[-1]
    for j in range(npr):
        p = primes[j]
        sq = np.full(p, -1, np.int64)
        sq[0] = 0
        for y in range(1, p):
            sq[(y * y) % p] = 1
        for i in prange(nc):
            out[i, j] = _ap(A[i], p, sq)
    return out


@njit(cache=True)
def _an(ap, primes, N, nmax):
    """a_n for n <= nmax from a_p (multiplicative; Hecke recursion at good p, a_p^k at bad p)."""
    a = np.zeros(nmax + 1); a[1] = 1.0
    spf = np.zeros(nmax + 1, np.int64)
    for j in range(primes.shape[0]):
        p = primes[j]
        if p > nmax:
            break
        for m in range(p, nmax + 1, p):
            if spf[m] == 0:
                spf[m] = p
    idx = np.zeros(nmax + 1, np.int64)
    for j in range(primes.shape[0]):
        if primes[j] > nmax:
            break
        idx[primes[j]] = j
    for n in range(2, nmax + 1):
        p = spf[n]
        m = n; k = 0
        while m % p == 0:
            m //= p; k += 1
        apv = float(ap[idx[p]])
        bad = N % p == 0
        # a_{p^k}
        x0 = 1.0; x1 = apv
        for _ in range(k - 1):
            x2 = apv * x1 - (0.0 if bad else p * x0)
            x0 = x1; x1 = x2
        a[n] = x1 * a[m]
    return a


def lvalue(ap, primes, N, r):
    from scipy.special import exp1
    nmax = int(9 * math.sqrt(N)) + 10
    a = _an(ap, primes, int(N), nmax)
    n = np.arange(1, nmax + 1)
    x = 2 * math.pi * n / math.sqrt(N)
    if r == 0:
        return float(2 * np.sum(a[1:] / n * np.exp(-x)))
    if r == 1:
        return float(2 * np.sum(a[1:] / n * exp1(x)))
    raise ValueError


# --------------------------------------------------------------------------- analyses

def delaunay(p, r, terms=60):
    """Delaunay's heuristic probability that p divides #Sha (i.e. p^2 | #Sha) for rank r."""
    pr = 1.0
    for i in range(r + 1, r + terms):
        pr *= 1 - p ** (1.0 - 2 * i)
    return 1 - pr


def run(out, quick=False, data=None, log=print):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    data = data or os.path.join(os.path.expanduser("~"), ".cache", "nprime", "ecdata")
    blocks = BLOCKS[:3] if quick else BLOCKS
    D = load(fetch(data, log, blocks), maxN=30000 if quick else 200000)
    rng = np.random.default_rng(SEED)
    R = dict(curves=int(len(D["N"])), maxN=int(D["N"].max()) + 1, source="J. E. Cremona, ecdata/allbsd (GitHub)")
    rep = D["num"] == 1
    R["classes"] = int(rep.sum())
    log(f"{R['curves']} curves, {R['classes']} isogeny classes")

    # ---- b01 rank census
    N, rank = D["N"], D["rank"]
    edges = np.linspace(0, R["maxN"], 21)
    mids = 0.5 * (edges[1:] + edges[:-1])
    share = {r: [] for r in range(4)}
    avg = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = rep & (N >= lo) & (N < hi)
        for r in range(4):
            share[r].append(float(np.mean(rank[m] == r)))
        avg.append(float(np.mean(rank[m])))
    R["rank_counts_classes"] = {int(r): int(np.sum(rank[rep] == r)) for r in range(5)}
    R["avg_rank_classes"] = float(np.mean(rank[rep]))
    R["avg_rank_last_bin"] = avg[-1]
    R["rank2plus_share_last_bin"] = 1 - share[0][-1] - share[1][-1]
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), dpi=110)
    for r in range(4):
        ax[0].plot(mids / 1e3, np.array(share[r]) * 100, "o-", color=RANKCOL[r], label=f"rank {r}")
    ax[0].set_xlabel("conductor N (thousands)"); ax[0].set_ylabel("share of isogeny classes (%)")
    ax[0].set_title("Rank census of every elliptic curve with N < %dk" % (R["maxN"] // 1000))
    ax[0].legend(frameon=False)
    ax[1].plot(mids / 1e3, avg, "o-", color=INK, label="average rank (data)")
    ax[1].axhline(0.5, color=RED, ls="--", label="limit predicted by random-matrix heuristics: 1/2")
    ax[1].set_xlabel("conductor N (thousands)"); ax[1].set_ylabel("average rank")
    ax[1].set_title("Average rank is still far above 1/2")
    ax[1].legend(frameon=False, loc="lower right")
    ax[1].set_ylim(0, 1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.005, "Reproduction (Bektemirov-Mazur-Stein-Watkins 2007): rank 2 keeps growing in this range, "
             "although the conjectured limit share of rank >= 2 is 0.", ha="center", color=MUTED, fontsize=10)
    _finish(fig, os.path.join(out, "b01_rank_census.png"))

    # ---- b03 BSD quotient from the table
    tors = D["tors"].astype(float)
    shaq = D["lval"] * tors ** 2 / (D["om"] * D["cp"] * D["reg"])
    rt = np.sqrt(np.maximum(shaq, 0))
    dev_int = np.abs(shaq - np.round(shaq))
    dev_sq = np.abs(rt - np.round(rt))
    R["bsd_table"] = dict(max_dev_from_integer=float(dev_int.max()), max_dev_sqrt=float(dev_sq.max()),
                          matches_sha_column=int(np.sum(np.abs(np.round(shaq) - D["sha"]) < 0.5)),
                          all_perfect_squares=bool(np.all(np.round(rt) ** 2 == np.round(D["sha"]))),
                          sha_values=sorted({int(round(s)) for s in D["sha"]}))
    shaI = np.round(D["sha"]).astype(np.int64)
    vals, cnts = np.unique(shaI, return_counts=True)
    R["sha_hist"] = {int(v): int(c) for v, c in zip(vals, cnts)}
    R["sha_max"] = int(vals.max())
    imax = int(np.argmax(shaI))
    R["sha_max_curve"] = f"{D['N'][imax]}{D['cls'][imax]}{D['num'][imax]}"
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), dpi=110)
    ax[0].hist(np.log10(np.maximum(dev_int, 1e-16)), bins=60, color=BLUE)
    ax[0].set_xlabel("log10 | BSD quotient - nearest integer |"); ax[0].set_ylabel("curves")
    ax[0].set_title("BSD quotient L*T^2/(Omega*c*Reg) is an integer to ~%d digits" % int(-np.log10(dev_int.max() + 1e-16)))
    v = vals[vals > 1]; c = cnts[vals > 1]
    ax[1].bar(np.sqrt(v), c, width=0.8, color=ORANGE)
    ax[1].set_yscale("log"); ax[1].set_xlabel("sqrt(#Sha)  (always a whole number)"); ax[1].set_ylabel("curves")
    ax[1].set_title("Non-trivial Sha: %d curves, all perfect squares" % int(c.sum()))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.005, "Exact over the table: every analytic Sha is a perfect square, as Cassels' pairing demands. "
             "This is evidence for BSD, not a proof (Sha is only known finite in ranks 0 and 1).",
             ha="center", color=MUTED, fontsize=10)
    _finish(fig, os.path.join(out, "b03_bsd_quotient.png"))

    # ---- b04 Sha statistics vs Delaunay
    edgesS = np.linspace(0, R["maxN"], 11)
    midsS = 0.5 * (edgesS[1:] + edgesS[:-1])
    R["sha_div"] = {}
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), dpi=110)
    for k, (r, a_) in enumerate([(0, ax[0]), (1, ax[1])]):
        for p, col in zip([2, 3, 5, 7], [BLUE, ORANGE, AQUA, INK]):
            fr = []
            for lo, hi in zip(edgesS[:-1], edgesS[1:]):
                m = (rank == r) & (N >= lo) & (N < hi)
                fr.append(float(np.mean(shaI[m] % (p * p) == 0)))
            fa = np.array(fr) * 100
            a_.plot(midsS / 1e3, np.where(fa > 0, fa, np.nan), "o-", color=col, label=f"p = {p}")
            a_.axhline(delaunay(p, r) * 100, color=col, ls=":", lw=1.2)
            R["sha_div"][f"r{r}_p{p}"] = dict(data_last_bin=fr[-1], data_all=float(np.mean(shaI[rank == r] % (p * p) == 0)),
                                             delaunay=delaunay(p, r))
        a_.set_yscale("log"); a_.set_xlabel("conductor N (thousands)"); a_.set_ylabel("% of curves with p^2 | #Sha")
        a_.set_title(f"rank {r}: data (dots) vs Delaunay limit (dotted)", fontsize=13)
        a_.legend(frameon=False, ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.005, "Empirical: the shares are still climbing towards the heuristic limits at N = 200k "
             "(Sha grows with conductor). Rank 1 Sha is rarer, as predicted.", ha="center", color=MUTED, fontsize=10)
    _finish(fig, os.path.join(out, "b04_sha_stats.png"))

    # ---- sample of class representatives for point counting
    P_EP = 3000 if quick else 20000
    primes = primes_upto(P_EP)
    per = 40 if quick else 300
    pick = []
    for r in range(4):
        idx = np.nonzero(rep & (rank == r) & (N > (1000 if r < 3 else 0)))[0]
        if len(idx) == 0:
            continue
        pick.append(rng.choice(idx, size=min(per, len(idx)), replace=False))
    pick = np.concatenate(pick)
    A = coeff_array([D["ai"][i] for i in pick])
    log(f"point counting {len(pick)} curves to p <= {P_EP}")
    tt = time.time()
    AP = ap_table(A, primes)
    R["point_count_seconds"] = round(time.time() - tt, 1)
    sN = N[pick]; sr = rank[pick]
    # Hasse bound sanity
    R["hasse_ok"] = bool(np.all(AP ** 2 <= 4 * primes[None, :]))

    # ---- b02 our L-values vs table
    rows = []
    for k, i in enumerate(pick):
        r = int(sr[k])
        if r > 1:
            continue
        mine = lvalue(AP[k], primes, int(sN[k]), r)
        rows.append((r, int(sN[k]), mine, float(D["lval"][i])))
    rows = np.array(rows)
    rel = np.abs(rows[:, 2] - rows[:, 3]) / np.abs(rows[:, 3])
    R["lvalue_check"] = dict(curves=int(len(rows)), max_rel_err=float(rel.max()), median_rel_err=float(np.median(rel)),
                            r0=int(np.sum(rows[:, 0] == 0)), r1=int(np.sum(rows[:, 0] == 1)))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), dpi=110)
    for r, col in [(0, BLUE), (1, ORANGE)]:
        m = rows[:, 0] == r
        ax[0].scatter(rows[m, 3], rows[m, 2], s=10, color=col, label=["L(E,1), rank 0", "L'(E,1), rank 1"][r])
    lim = [0, rows[:, 2:].max() * 1.05]
    ax[0].plot(lim, lim, color=MUTED, lw=1)
    ax[0].set_xlabel("Cremona's table"); ax[0].set_ylabel("N Prime: own point counts + series")
    ax[0].set_title("Two independent computations of the L-value"); ax[0].legend(frameon=False)
    ax[1].hist(np.log10(np.maximum(rel, 1e-17)), bins=40, color=AQUA)
    ax[1].set_xlabel("log10 relative difference"); ax[1].set_ylabel("curves")
    ax[1].set_title("They agree to %.0e (worst of %d curves)" % (rel.max(), len(rows)))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.005, "Exact check: we count points mod p ourselves (a_p for p <= %d), build a_n and sum the "
             "rapidly convergent series; the BSD left-hand side is reproduced independently." % P_EP,
             ha="center", color=MUTED, fontsize=10)
    _finish(fig, os.path.join(out, "b02_lvalue_check.png"))

    # ---- b05/b06/b07 partial Euler products at s = 1
    good = (sN[:, None] % primes[None, :]) != 0
    logterm = np.where(good, np.log((primes[None, :] + 1 - AP) / primes[None, :]), 0.0)
    logP = np.cumsum(logterm, axis=1)                     # log prod_{p<=x} N_p/p
    lx = np.log(primes.astype(float))
    llx = np.log(lx)
    # predicted constant: prod ~ C (log x)^r with C = r! sqrt2 e^{r gamma} / L^{(r)}(1)   (Goldfeld; Conrad 2005)
    Lr = D["lval"][pick]
    fact = np.array([math.factorial(int(r)) for r in sr])
    # table gives L^{(r)}(1)/r!
    logC_pred = 0.5 * math.log(2) + sr * GAMMA - np.log(Lr)
    resid = logP - sr[:, None] * lx[None, :] * 0 - sr[:, None] * llx[None, :] - logC_pred[:, None]
    # resid = log(prod / (C_pred (log x)^r)); BSD-type prediction: -> 0
    xs_mask = primes >= 100
    # slope estimate of rank from log prod vs loglog x over [x/16, x]  -> rank readout
    checkpoints = [p for p in [100, 300, 1000, 3000, 10000, 20000] if p <= P_EP]
    acc = {}
    acc_ols = {}
    for X in checkpoints:
        j = np.searchsorted(primes, X, side="right") - 1
        # least-squares slope of logP against loglog x over primes in [30, X]
        sel = (primes >= 30) & (primes <= X)
        xx = llx[sel]; yy = logP[:, sel]
        xc = xx - xx.mean()
        slope = (yy - yy.mean(axis=1, keepdims=True)) @ xc / (xc @ xc)
        acc_ols[X] = float(np.mean(np.clip(np.round(slope), 0, 5) == sr))
        # residual-based: pick r minimising |logP - (logC(r)) - r loglogx| using only data (no table): use
        # the r that best fits a straight line with unit-step slopes
        acc[X] = acc_ols[X]
    R["rank_readout_accuracy"] = {str(k): v for k, v in acc.items()}
    # sqrt2 test: median residual at the end, by rank
    jend = len(primes) - 1
    win = (primes >= P_EP / 4)
    R["sqrt2_test"] = {}
    for r in range(4):
        m = sr == r
        if m.sum() == 0:
            continue
        rr = resid[m][:, win].mean(axis=1)
        R["sqrt2_test"][str(r)] = dict(curves=int(m.sum()), median_log_ratio=float(np.median(rr)),
                                       mean_log_ratio=float(np.mean(rr)), iqr=[float(np.percentile(rr, 25)), float(np.percentile(rr, 75))],
                                       median_ratio=float(np.exp(np.median(rr))))
    # extrapolate the median residual linearly in 1/log x over x in [1000, P_EP] (slow-convergence correction)
    selx = primes >= min(1000, P_EP // 3)
    for r in range(4):
        m = sr == r
        if m.sum() == 0:
            continue
        med = np.median(resid[m][:, selx], axis=0)
        u = 1 / lx[selx]
        b, a = np.polyfit(u, med, 1)
        R["sqrt2_test"][str(r)]["extrap_intercept_1_over_logx"] = float(a)
        R["sqrt2_test"][str(r)]["extrap_slope"] = float(b)
    # alternative constant without sqrt2 and without e^{r gamma}, for comparison
    R["sqrt2_test_alt"] = {}
    for r in range(4):
        m = sr == r
        if m.sum() == 0:
            continue
        rr = resid[m][:, win].mean(axis=1)
        R["sqrt2_test_alt"][str(r)] = dict(if_no_sqrt2=float(np.median(rr + 0.5 * math.log(2))),
                                           if_no_egamma=float(np.median(rr + r * GAMMA)))

    fig, ax = plt.subplots(figsize=(12, 6.4), dpi=110)
    for r in range(4):
        m = np.nonzero(sr == r)[0][:12]
        for k, i in enumerate(m):
            ax.plot(llx, logP[i], color=RANKCOL[r], lw=0.8, alpha=0.8, label=f"rank {r}" if k == 0 else None)
    ax.set_xlabel("log log x"); ax.set_ylabel("log  prod_{p <= x} N_p / p")
    ax.set_title("Birch and Swinnerton-Dyer's original picture: points mod p grow like (log x)^rank")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.01, "Each line is one curve (12 per rank). Slope ~ rank: more rational points means "
             "more points mod every prime. Reproduction of Birch & Swinnerton-Dyer (1965), with our own point counts to p = %d."
             % P_EP, ha="center", color=MUTED, fontsize=10)
    _finish(fig, os.path.join(out, "b05_euler_products.png"))

    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), dpi=110, gridspec_kw=dict(width_ratios=[1.35, 1]))
    for r in range(4):
        m = sr == r
        if m.sum() == 0:
            continue
        med = np.median(resid[m], axis=0)
        q1, q3 = np.percentile(resid[m], [25, 75], axis=0)
        sel = primes >= 30
        ax[0].plot(primes[sel], med[sel], color=RANKCOL[r], label=f"rank {r} (median of {m.sum()})")
        ax[0].fill_between(primes[sel], q1[sel], q3[sel], color=RANKCOL[r], alpha=0.12)
    ax[0].axhline(0, color=INK, lw=1)
    ax[0].axhline(-0.5 * math.log(2), color=MUTED, ls="--", lw=1)
    ax[0].text(primes[-1], -0.5 * math.log(2) - 0.05, "level if the sqrt 2 were absent", color=MUTED, ha="right", va="top", fontsize=10)
    ax[0].set_xscale("log"); ax[0].set_xlabel("x"); ax[0].set_ylabel("log( partial product / predicted )")
    ax[0].set_title("Euler product at s=1 vs Goldfeld's constant", fontsize=14)
    ax[0].legend(frameon=False, fontsize=9)
    xs = list(acc.keys())
    ax[1].plot(xs, [acc[x] * 100 for x in xs], "o-", color=AQUA)
    ax[1].set_xscale("log"); ax[1].set_ylim(0, 100)
    ax[1].set_xlabel("largest prime used, x"); ax[1].set_ylabel("% of curves whose rank is read correctly")
    ax[1].set_title("Primes needed to read the rank", fontsize=14)
    for x in xs:
        ax[1].text(x, acc[x] * 100 + 2, f"{acc[x]*100:.0f}%", ha="center", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.005, "Empirical. Left: 0 = Goldfeld (1982)/Conrad (2005) prediction prod ~ sqrt2 e^(r gamma) (log x)^r r!/L^(r)(1); "
             "bands = middle half of curves.\nRight: rank read as the rounded slope of the b05 lines.", ha="center", color=MUTED, fontsize=10)
    _finish(fig, os.path.join(out, "b06_sqrt2_test.png"))

    # ---- b07 rank readout per rank (confusion at the largest x)
    X = checkpoints[-1]
    sel = (primes >= 30) & (primes <= X)
    xx = llx[sel]; xc = xx - xx.mean()
    slope = (logP[:, sel] - logP[:, sel].mean(axis=1, keepdims=True)) @ xc / (xc @ xc)
    fig, ax = plt.subplots(figsize=(12, 6), dpi=110)
    for r in range(4):
        m = sr == r
        if m.sum():
            ax.hist(slope[m], bins=50, color=RANKCOL[r], alpha=0.7, label=f"true rank {r}")
    for r in range(5):
        ax.axvline(r, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel(f"slope of log prod N_p/p against log log x, primes 30..{X}")
    ax.set_ylabel("curves"); ax.legend(frameon=False)
    ax.set_title("Reading the rank from primes alone: the slopes cluster near the true rank, but blur")
    R["slope_by_rank"] = {str(r): dict(median=float(np.median(slope[sr == r])), sd=float(np.std(slope[sr == r])))
                          for r in range(4) if np.any(sr == r)}
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.005, "Empirical. The blur shrinks only like 1/log log x: primes reveal the rank very slowly, "
             "which is why BSD is checked through L-values, not raw counts.", ha="center", color=MUTED, fontsize=10)
    _finish(fig, os.path.join(out, "b07_rank_readout.png"))

    # ---- b08 murmurations
    lo, hi = (5000, 10000) if not quick else (2000, 3000)
    mm = np.nonzero(rep & (N >= lo) & (N < hi))[0]
    Am = coeff_array([D["ai"][i] for i in mm])
    Pm = primes_upto(int(1.5 * hi))
    log(f"murmurations: {len(mm)} classes, primes to {Pm[-1]}")
    tt = time.time()
    APm = ap_table(Am, Pm)
    R["murmur_seconds"] = round(time.time() - tt, 1)
    Nm = N[mm].astype(float); rm = rank[mm]
    xratio = Pm[None, :] / Nm[:, None]
    bins = np.linspace(0, 1.5, 76)
    bc = 0.5 * (bins[1:] + bins[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.8), dpi=110)
    R["murmur"] = dict(N_range=[lo, hi], classes=int(len(mm)), primes=int(len(Pm)))
    curves = {}
    for r, col in [(0, BLUE), (1, ORANGE), (2, AQUA)]:
        m = rm == r
        if m.sum() < 20:
            continue
        X = xratio[m].ravel(); Y = (APm[m] / np.sqrt(Pm[None, :])).ravel()
        s, _ = np.histogram(X, bins, weights=Y); c, _ = np.histogram(X, bins)
        cur = s / np.maximum(c, 1)
        curves[r] = cur
        ax[0].plot(bc, cur, color=col, label=f"rank {r} ({m.sum()} classes)")
        R["murmur"][f"r{r}"] = int(m.sum())
    ax[0].axhline(0, color=MUTED, lw=0.8)
    ax[0].set_xlabel("p / N"); ax[0].set_ylabel("average a_p / sqrt p")
    ax[0].set_title(f"Murmurations: N in [{lo}, {hi})")
    ax[0].legend(frameon=False)
    # parity split and sign change
    ev = (rm % 2 == 0); od = ~ev
    def curve(m):
        X = xratio[m].ravel(); Y = (APm[m] / np.sqrt(Pm[None, :])).ravel()
        s, _ = np.histogram(X, bins, weights=Y); c, _ = np.histogram(X, bins)
        return s / np.maximum(c, 1)
    ce, co = curve(ev), curve(od)
    zc = bc[1:][np.sign(ce[1:]) != np.sign(ce[:-1])]
    R["murmur"]["even_rank_first_sign_changes"] = [float(z) for z in zc[:4]]
    # onset: SNR of the murmuration (even - odd, x in (0, 0.5)) vs number of curves used
    sizes = [25, 50, 100, 200, 400, 800, 1600, 3200]
    sizes = [s for s in sizes if s <= len(mm) // 2]
    snr = []
    for s in sizes:
        vals_ = []
        for rep_ in range(20):
            sub = rng.choice(len(mm), size=s, replace=False)
            e = sub[ev[sub]]; o = sub[od[sub]]
            if len(e) < 3 or len(o) < 3:
                continue
            d = curve(np.isin(np.arange(len(mm)), e)) - curve(np.isin(np.arange(len(mm)), o))
            vals_.append(np.mean(d[(bc > 0.02) & (bc < 0.3)]))
        vals_ = np.array(vals_)
        snr.append(float(abs(np.mean(vals_)) / (np.std(vals_) + 1e-12)))
    R["murmur"]["onset_sizes"] = sizes
    R["murmur"]["onset_snr"] = snr
    ax[1].plot(sizes, snr, "o-", color=AQUA)
    ax[1].axhline(3, color=RED, ls="--", label="3 sigma")
    ax[1].set_xscale("log"); ax[1].set_xlabel("number of curves averaged"); ax[1].set_ylabel("signal / noise of the even-odd gap")
    ax[1].set_title("When does the murmuration emerge?")
    ax[1].set_ylim(bottom=0); ax[1].legend(frameon=False)
    onset = next((s for s, v in zip(sizes, snr) if v >= 3), None)
    R["murmur"]["onset_3sigma_curves"] = onset
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.005, "Reproduction (He-Lee-Oliver-Pozdnyakov 2022; Zubrilina 2023): averaged over many curves, a_p "
             "oscillates with p/N and the sign depends on rank parity. Right: Empirical onset.", ha="center", color=MUTED, fontsize=10)
    _finish(fig, os.path.join(out, "b08_murmurations.png"))

    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "clay_bsd.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return R


if __name__ == "__main__":
    import sys
    print(json.dumps(run(sys.argv[1], quick="--quick" in sys.argv, data="/tmp/dl/bsd"), indent=1)[:4000])
