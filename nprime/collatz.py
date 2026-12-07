"""Collatz as an emergent system (study C).

No proof is attempted.  Everything uses the shortcut map T(n) = n/2 (even), (3n+1)/2 (odd), and
its one-parameter family T_theta(n) = n/2 (even), ceil(theta*n) (odd), theta = p/Q exactly.
theta = 3/2 is 3x+1, 5/2 is 5x+1, 7/2 is 7x+1; theta_c = 2 is where the random-walk drift
mu = (1/2) log(theta/2) changes sign.  Tests are pre-registered in docs/research/COLLATZ_PREREG.md.

  C1/C2  total stopping time of 3x+1 for every n < N (N = 1e9 full, memo table)
  C3     block entropy of the parity sequence along whole orbits
  F1/F2/F4  T_theta for theta in (1, 2): cycles, their basins, stopping times
  F3     T_theta for theta > 2: probability that an orbit from n ever comes down (n^-r)
  G1/G2  the inverse tree as a network: how many orbits pass through each node
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange
from scipy.optimize import brentq

Q = 4096  # theta = p / Q, p odd -> exact integer arithmetic


# --------------------------------------------------------------------------- model

def drift(theta):
    return 0.5 * math.log(theta / 2.0)


def step_var(theta):
    return 0.25 * math.log(2.0 * theta) ** 2


def lundberg_r(theta):
    """Positive root r of (1/2) theta^-r + (1/2) 2^r = 1 (theta > 2)."""
    f = lambda r: 0.5 * theta ** (-r) + 0.5 * 2.0 ** r - 1.0
    return brentq(f, 1e-9, 5.0)


def trivial_two_cycles(p, q=Q):
    """Odd n with ceil(p n / q) = 2n, i.e. n < q/(2q-p).  Exact count."""
    if p >= 2 * q:
        return 0
    lim = q / (2 * q - p)  # n < lim
    m = math.ceil(lim) - 1 if lim == int(lim) else math.floor(lim)
    return (m + 1) // 2


# --------------------------------------------------------------------------- C1/C2 3x+1 table

@njit(cache=True)
def sigma_table(N):
    """s[n] = number of T-steps from n to 1 (s[1] = 0), every n < N.  Serial memo walk."""
    s = np.zeros(N, np.uint16)
    for n in range(2, N):
        x = n
        c = 0
        while x >= n:
            if x & 1:
                x = (3 * x + 1) >> 1
            else:
                x >>= 1
            c += 1
        s[n] = c + s[x]
    return s


@njit(cache=True)
def decade_stats(s, lo, hi):
    """mean of s, of ln n, var of s - a ln n via sums; returns sums for regression."""
    S0 = 0.0
    Sx = 0.0
    Sy = 0.0
    Sxx = 0.0
    Sxy = 0.0
    Syy = 0.0
    for n in range(lo, hi):
        x = math.log(n)
        y = float(s[n])
        S0 += 1
        Sx += x
        Sy += y
        Sxx += x * x
        Sxy += x * y
        Syy += y * y
    return S0, Sx, Sy, Sxx, Sxy, Syy


@njit(cache=True)
def hist_window(s, lo, hi, nb):
    h = np.zeros(nb, np.int64)
    for n in range(lo, hi):
        v = s[n]
        if v < nb:
            h[v] += 1
    return h


@njit(cache=True)
def lowbit_r2(s, lo, hi, k):
    M = 1 << k
    sm = np.zeros(M)
    cn = np.zeros(M)
    tot = 0.0
    tot2 = 0.0
    for n in range(lo, hi):
        v = float(s[n])
        r = n & (M - 1)
        sm[r] += v
        cn[r] += 1
        tot += v
        tot2 += v * v
    cnt = hi - lo
    mean = tot / cnt
    var = tot2 / cnt - mean * mean
    between = 0.0
    for r in range(M):
        if cn[r] > 0:
            g = sm[r] / cn[r]
            between += cn[r] * (g - mean) ** 2
    return between / cnt / var


# --------------------------------------------------------------------------- C3 parity entropy

@njit(cache=True)
def parity_blocks(n0, count, k, floor=1):
    """Counts of k-blocks of parities along the whole orbits of n0..n0+count-1 (to 1)."""
    cnt = np.zeros(1 << k, np.int64)
    ones = 0
    total = 0
    buf = np.empty(4096, np.uint8)
    for i in range(count):
        x = n0 + i
        L = 0
        while x != 1 and L < 4096 and x >= floor:
            b = x & 1
            buf[L] = b
            L += 1
            if b:
                x = (3 * x + 1) >> 1
            else:
                x >>= 1
        for j in range(L):
            ones += buf[j]
        total += L
        if L >= k:
            w = 0
            for j in range(k):
                w = (w << 1) | buf[j]
            cnt[w] += 1
            mask = (1 << k) - 1
            for j in range(k, L):
                w = ((w << 1) | buf[j]) & mask
                cnt[w] += 1
    return cnt, ones, total


def block_entropy(cnt):
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log2(p)).sum())


# --------------------------------------------------------------------------- F: T_theta

@njit(cache=True)
def _cycle_min_len(x, p, q):
    """x is on a cycle (or about to be): Brent's algorithm, then the cycle minimum and length."""
    power = 1
    lam = 1
    tort = x
    hare = (p * x + q - 1) // q if x & 1 else x >> 1
    while tort != hare:
        if power == lam:
            tort = hare
            power *= 2
            lam = 0
        hare = (p * hare + q - 1) // q if hare & 1 else hare >> 1
        lam += 1
    # now hare is on the cycle, length lam
    m = hare
    y = hare
    for _ in range(lam):
        y = (p * y + q - 1) // q if y & 1 else y >> 1
        if y < m:
            m = y
    return m, lam


@njit(cache=True)
def theta_fates(N, p, q, B, cap):
    """For every n in [1, N): label[n] = id of the cycle the orbit ends in (ids in order of
    discovery), -1 if it passes B.  first[n] = steps until the orbit first drops below n
    (0 for cycle minima, escapes, or orbits that fall into a cycle whose minimum is above n).
    dist[n] = first[n] + dist[that point] = steps to reach the cycle region.
    Cycle minima in mins, lengths in lens (cycles reached from [1, N), minimum may exceed N)."""
    label = np.full(N, -2, np.int64)
    dist = np.zeros(N, np.int64)
    first = np.zeros(N, np.int64)
    K = 200000
    mins = np.zeros(K, np.int64)
    lens = np.zeros(K, np.int64)
    nc = 0
    for n in range(1, N):
        if label[n] != -2:
            continue
        x = n
        c = 0
        esc = False
        stuck = False
        while True:
            if x & 1:
                x = (p * x + q - 1) // q
            else:
                x >>= 1
            c += 1
            if x <= n:
                break
            if x > B:
                esc = True
                break
            if c > cap:
                stuck = True
                break
        if esc:
            label[n] = -1
            continue
        if stuck or x == n:
            m, L = _cycle_min_len(x, p, q)
            j = -1
            for t in range(nc):
                if mins[t] == m:
                    j = t
                    break
            if j < 0 and nc < K:
                mins[nc] = m
                lens[nc] = L
                j = nc
                nc += 1
            if m < N:
                label[m] = j
            label[n] = j
            continue
        label[n] = label[x]
        first[n] = c
        dist[n] = c + dist[x] if label[x] >= 0 else 0
    return label, dist, first, mins[:nc], lens[:nc], nc


@njit(cache=True)
def theta_fall(N, p, q, B, small, cap):
    """theta > 2.  fate[n] = 1 if the orbit of n ever goes below `small`, 0 if it passes B
    first.  Memo: when the orbit drops below n, inherit fate.  (Below `small` -> 1.)"""
    fate = np.zeros(N, np.int8)
    for n in range(1, N):
        if n < small:
            fate[n] = 1
            continue
        x = n
        c = 0
        while True:
            if x & 1:
                x = (p * x + q - 1) // q
            else:
                x >>= 1
            if x < n:
                fate[n] = fate[x]
                break
            if x > B:
                fate[n] = 0
                break
            c += 1
            if c > cap:
                fate[n] = 2  # caught in a cycle above n (not an escape, not a fall)
                break
    return fate


@njit(parallel=True, cache=True)
def theta_fall_sample(starts, p, q, B, small, maxsteps):
    """Same fate, no memo: for arbitrary large starts (sampled)."""
    out = np.zeros(len(starts), np.int8)
    for i in prange(len(starts)):
        x = starts[i]
        for _ in range(maxsteps):
            if x < small:
                out[i] = 1
                break
            if x > B:
                break
            if x & 1:
                x = (p * x + q - 1) // q
            else:
                x >>= 1
    return out


# --------------------------------------------------------------------------- G: inverse tree

@njit(cache=True)
def tree_visits(N, M):
    """S[m] for m < M: number of n in [1, N) whose 3x+1 orbit (T map) passes through m.
    Two stages: each n is walked down to its first point < M (entry), then each entry point
    pushes its weight along its own orbit to 1."""
    w = np.zeros(M, np.int64)
    for n in range(1, N):
        x = n
        while x >= M:
            if x & 1:
                x = (3 * x + 1) >> 1
            else:
                x >>= 1
        w[x] += 1
    S = np.zeros(M, np.int64)
    for m in range(1, M):
        if w[m] == 0:
            continue
        x = m
        while True:
            if x < M:
                S[x] += w[m]
            if x == 1:
                break
            if x & 1:
                x = (3 * x + 1) >> 1
            else:
                x >>= 1
    return S


@njit(cache=True)
def affine_cycles(N, a, b, B, cap):
    """Cycles of n -> n/2 (even), (a n + b)/2 (odd) reached from [1, N).  Returns minima, lengths,
    number of escapes (orbit passes B), number of starts per cycle."""
    label = np.full(N, -2, np.int64)
    K = 10000
    mins = np.zeros(K, np.int64)
    lens = np.zeros(K, np.int64)
    nc = 0
    esc = 0
    for n in range(1, N):
        if label[n] != -2:
            continue
        x = n
        c = 0
        state = 0
        while True:
            x = (a * x + b) >> 1 if x & 1 else x >> 1
            c += 1
            if x <= n:
                break
            if x > B:
                state = 1
                break
            if c > cap:
                state = 2
                break
        if state == 1:
            label[n] = -1
            esc += 1
            continue
        if state == 2 or x == n:
            # Brent from x
            power = 1
            lam = 1
            t = x
            h = (a * x + b) >> 1 if x & 1 else x >> 1
            while t != h:
                if power == lam:
                    t = h
                    power *= 2
                    lam = 0
                h = (a * h + b) >> 1 if h & 1 else h >> 1
                lam += 1
            mn = h
            y = h
            for _ in range(lam):
                y = (a * y + b) >> 1 if y & 1 else y >> 1
                if y < mn:
                    mn = y
            j = -1
            for u in range(nc):
                if mins[u] == mn:
                    j = u
                    break
            if j < 0 and nc < K:
                mins[nc] = mn
                lens[nc] = lam
                j = nc
                nc += 1
            if mn < N:
                label[mn] = j
            label[n] = j
            continue
        label[n] = label[x]
    basin = np.zeros(nc, np.int64)
    for n in range(1, N):
        if label[n] >= 0:
            basin[label[n]] += 1
    return mins[:nc], lens[:nc], esc, basin


# --------------------------------------------------------------------------- driver

def theta_grid(lo, hi, n):
    ps = sorted({int(round(t * Q)) | 1 for t in np.linspace(lo, hi, n)})
    return [p for p in ps if lo * Q <= p <= hi * Q]


def run(quick=False, log=print):
    t0 = time.time()
    R = {"Q": Q, "quick": quick}

    # ---- C1/C2
    N = 10**6 if quick else 10**9
    t = time.time()
    s = sigma_table(N)
    log(f"sigma table to {N:.0e}: {time.time()-t:.1f} s")
    rows = []
    k = 2
    while 10 ** (k + 1) <= N:
        S0, Sx, Sy, Sxx, Sxy, Syy = decade_stats(s, 10**k, 10 ** (k + 1))
        mx, my = Sx / S0, Sy / S0
        vy = Syy / S0 - my * my
        cov = Sxy / S0 - mx * my
        vx = Sxx / S0 - mx * mx
        beta = cov / vx
        resid = vy - beta * cov  # variance of s left after removing the ln n trend
        rows.append(dict(decade=k, mean_ln=mx, mean_s=my, ratio=my / mx, var=vy,
                         var_detrended=resid, var_per_ln=resid / mx, slope=beta))
        k += 1
    mu = drift(1.5)
    R["C1C2"] = dict(N=N, rows=rows, pred_ratio=1 / abs(mu), pred_var_per_ln=step_var(1.5) / abs(mu) ** 3,
                     max_sigma=int(s.max()), argmax=int(s.argmax()))
    lo = N // 10
    h = hist_window(s, lo, N, 2000)
    R["C1C2"]["hist_top_decade"] = h[: int(np.nonzero(h)[0].max()) + 1].tolist()
    R["C1C2"]["hist_lo"] = lo
    # small-n sample of s for figures
    R["C1C2"]["sample_n"] = np.unique(np.logspace(0.3, math.log10(N - 1), 4000).astype(np.int64)).tolist()
    R["C1C2"]["sample_s"] = [int(s[i]) for i in R["C1C2"]["sample_n"]]
    # C4: variance of sigma explained by n mod 2^k, on the top decade
    c4 = []
    for kb in range(1, 25 if not quick else 15):
        r2 = lowbit_r2(s, lo, N, kb)
        c4.append(dict(k=kb, R2=r2))
    lnmid = float(np.log(np.sqrt(lo * N)))
    R["C4"] = dict(lo=lo, hi=N, rows=c4, pred_slope=abs(mu) / lnmid)
    del s

    # ---- C3 entropy
    n0 = 10**9 + 7 if not quick else 10**6 + 7
    cnt_n = 20000 if quick else 400000
    ent = []
    for k in (1, 2, 4, 6, 8, 10, 12):
        cnt, ones, total = parity_blocks(n0, cnt_n, k)
        cb, ob, tb = parity_blocks(n0, cnt_n, k, n0 >> 10)
        ent.append(dict(k=k, H=block_entropy(cnt), rate=block_entropy(cnt) / k,
                        H_bulk=block_entropy(cb), rate_bulk=block_entropy(cb) / k))
    R["C3"] = dict(floor=n0 >> 10, start=n0, count=cnt_n, rows=ent, odd_share=ones / total, mean_len=total / cnt_n,
                   odd_share_bulk=ob / tb, mean_len_bulk=tb / cnt_n)
    log(f"entropy done {time.time()-t0:.0f} s")

    # ---- F below theta_c
    Nf = 10**5 if quick else 2 * 10**6
    grid = theta_grid(1.02, 1.995, 18 if quick else 140)
    for extra in (3 * Q // 2,):
        if extra not in grid:
            grid.append(extra)
    grid = sorted(grid)
    F = []
    for p in grid:
        th = p / Q
        label, dist, first, mins, lens, nc = theta_fates(Nf, p, Q, 10**15, 200000)
        ok = label[1:] >= 0
        esc = int((label[1:] == -1).sum())
        basin = np.bincount(label[1:][ok], minlength=nc) if nc else np.zeros(0, np.int64)
        two = int(((lens == 2)).sum())
        # cycle count against N (cumulative by minimum)
        Ns = [10**k for k in range(2, int(math.log10(Nf)) + 1)] + [Nf]
        cum = [int((mins < x).sum()) for x in Ns]
        hi = np.arange(Nf // 2, Nf)
        hi = hi[label[hi] >= 0]
        dbins = []
        e = 2.0
        while 10 ** (e + 0.5) <= Nf:
            idx = np.arange(int(10**e), int(10 ** (e + 0.5)))
            idx = idx[label[idx] >= 0]
            if len(idx):
                dbins.append((float(np.log(idx).mean()), float(dist[idx].mean())))
            e += 0.5
        dslope = float(np.polyfit([a for a, _ in dbins], [b for _, b in dbins], 1)[0]) if len(dbins) >= 3 else float("nan")
        F.append(dict(p=p, theta=th, mu=drift(th), cycles=int(nc), escapes=esc,
                      two_cycles_found=two, two_cycles_pred=trivial_two_cycles(p),
                      nontrivial=int(nc) - two, cum_N=Ns, cum_cycles=cum,
                      top_basins=sorted(basin.tolist(), reverse=True)[:5],
                      cycle_mins=mins[:50].tolist(), cycle_lens=lens[:50].tolist(),
                      mean_first=float(first[hi].mean()), mean_dist=float(dist[hi].mean()),
                      mean_ln=float(np.log(hi).mean()), dist_bins=dbins, dist_slope=dslope))
    R["F_below"] = dict(N=Nf, rows=F)
    log(f"theta < 2 done ({len(grid)} values) {time.time()-t0:.0f} s")

    # ---- F3 above theta_c
    Na = 10**5 if quick else 10**7
    small = 64
    B = 10**14
    up = theta_grid(2.03, 3.6, 10 if quick else 40)
    for named in (5 * Q // 2, 7 * Q // 2):
        if named not in up:
            up.append(named)
    up = sorted(p for p in up if p * B < 9 * 10**18)
    G = []
    rng = np.random.default_rng(7)
    for p in up:
        th = p / Q
        fate = theta_fall(Na, p, Q, B, small, 100000)
        bins = []
        e = 2.0
        while 10 ** (e + 0.25) <= Na:
            a, b = int(10**e), int(10 ** (e + 0.25))
            f = (fate[a:b] == 1).mean()
            bins.append((math.sqrt(a * b), float(f), b - a))
            e += 0.25
        # sampled large starts to 1e12
        big = []
        if not quick:
            for e2 in (8, 9, 10, 11, 12):
                st = rng.integers(10**e2, 2 * 10**e2, 200000).astype(np.int64)
                o = theta_fall_sample(st, p, Q, B, small, 20000)
                big.append((1.5 * 10**e2, float(o.mean()), 200000))
        pts = [(x, f, m) for (x, f, m) in bins + big if f > 0 and f * m >= 30]
        if len(pts) >= 3:
            X = np.log([x for x, _, _ in pts])
            Y = np.log([f for _, f, _ in pts])
            sl, ic = np.polyfit(X, Y, 1)
        else:
            sl, ic = float("nan"), float("nan")
        G.append(dict(p=p, theta=th, mu=drift(th), r_pred=lundberg_r(th), r_fit=-float(sl),
                      intercept=float(ic), bins=bins, big=big))
    R["F_above"] = dict(N=Na, small=small, B=B, rows=G)
    log(f"theta > 2 done {time.time()-t0:.0f} s")

    # ---- G tree
    Nt = 10**6 if quick else 10**8
    Mt = 10**4 if quick else 10**6
    S = tree_visits(Nt, Mt)
    m = np.arange(1, Mt)
    Wm = S[1:] * m / Nt
    sel = (m >= 100) & (m <= Mt // 10)
    X = np.log(m[sel]); Y = np.log(np.maximum(S[1:][sel], 1))
    nz = S[1:][sel] > 0
    sl = float(np.polyfit(X[nz], Y[nz], 1)[0])
    zero_share = float((S[1:][sel] == 0).mean())
    byres = {}
    for r in range(3):
        ww = Wm[sel & (m % 3 == r)]
        byres[str(r)] = dict(mean=float(ww.mean()), median=float(np.median(ww)),
                             q10=float(np.quantile(ww, 0.1)), q90=float(np.quantile(ww, 0.9)),
                             zero=float((ww == 0).mean()),
                             hist=np.histogram(np.log10(ww[ww > 0]), bins=60, range=(-3, 3))[0].tolist())
    # bin-averaged slope (G1') and tail of W (G3), m in [1e3, M/10], m not divisible by 3
    edges = np.unique(np.logspace(2, math.log10(Mt // 10), 25).astype(np.int64))
    bm = []
    for a, b in zip(edges[:-1], edges[1:]):
        bm.append((float(np.sqrt(a * b)), float(S[a:b].mean())))
    bslope = float(np.polyfit(np.log([x for x, _ in bm]), np.log([y for _, y in bm]), 1)[0])
    tsel = (m >= min(1000, Mt // 100)) & (m <= Mt // 10) & (m % 3 != 0)
    wt = np.sort(Wm[tsel])[::-1]
    ranks = np.arange(1, len(wt) + 1) / len(wt)
    # tail fit on the top 1% .. 0.01%
    tl = (ranks <= 1e-2) & (ranks >= 1e-4) & (wt > 0)
    kappa = -float(np.polyfit(np.log(wt[tl]), np.log(ranks[tl]), 1)[0]) if tl.sum() > 10 else float("nan")
    # Hill estimator on the top 0.5%
    kk = max(10, int(0.005 * len(wt)))
    hill = float(1.0 / np.mean(np.log(wt[:kk] / wt[kk])))
    ccdf_x = wt[np.unique(np.logspace(0, math.log10(len(wt) - 1), 300).astype(np.int64))].tolist()
    ccdf_y = (np.unique(np.logspace(0, math.log10(len(wt) - 1), 300).astype(np.int64)) / len(wt)).tolist()
    top = np.argsort(S[1:])[::-1][:12] + 1
    R["G"] = dict(N=Nt, M=Mt, slope=sl, bin_slope=bslope, bins=bm, kappa_fit=kappa, kappa_hill=hill,
                  kappa_pred=2.0, ccdf_x=ccdf_x, ccdf_y=ccdf_y,
                  highways=[(int(t), int(S[t]), float(S[t] / Nt)) for t in top], zero_share=zero_share, by_mod3=byres,
                  sample_m=m[::max(1, Mt // 20000)].tolist(), sample_S=S[1:][::max(1, Mt // 20000)].tolist())
    log(f"tree done {time.time()-t0:.0f} s")

    # ---- A1 3x+b
    Nb = 10**4 if quick else 10**6
    A = []
    for b in range(1, 200 if quick else 1000, 2):
        if b % 3 == 0:
            continue
        mins, lens, esc, basin = affine_cycles(Nb, 3, b, 10**15, 10**6)
        # cycles whose elements are multiples of b are the scaled 3x+1 cycles (b * {1,2})
        A.append(dict(b=b, cycles=int(len(mins)), escapes=int(esc), mins=mins[:40].tolist(),
                      lens=lens[:40].tolist(), basins=basin[:40].tolist()))
    R["A1"] = dict(N=Nb, rows=A)
    log(f"3x+b done {time.time()-t0:.0f} s")
    R["seconds"] = round(time.time() - t0, 1)
    return R


# --------------------------------------------------------------------------- extras (P1, A1b)

@njit(cache=True)
def _class_means(s, isp, lo, hi, K):
    """Mean of sigma(n) - 6.952 ln n for primes and odd composites in [lo, hi), split by n mod 2^K (odd classes)."""
    M = 1 << K
    sp = np.zeros(M); cp = np.zeros(M); sc = np.zeros(M); cc = np.zeros(M)
    for n in range(lo | 1, hi, 2):
        r = n & (M - 1)
        v = s[n] - 6.952118993564414 * math.log(n)  # remove the size trend
        if isp[n - lo]:
            sp[r] += v; cp[r] += 1
        else:
            sc[r] += v; cc[r] += 1
    return sp, cp, sc, cc


def run_extras(quick=False, log=print):
    from math import gcd
    from .sieve import primes_between
    t0 = time.time()
    X = {}
    # P1: do primes take a different number of steps than odd composites of the same size?
    N = 10**6 if quick else 10**9
    s = sigma_table(N)
    lo = N // 10
    pr = primes_between(lo, N)
    isp = np.zeros(N - lo, np.bool_)
    isp[pr - lo] = True
    rows = []
    for K in (1, 4, 8, 12):
        sp, cp, sc, cc = _class_means(s, isp, lo, N, K)
        ok = (cp > 0) & (cc > 0)
        raw = float(sp.sum() / cp.sum() - sc.sum() / cc.sum())
        # composites reweighted to the primes' residue mix
        adj = float(sp[ok].sum() / cp[ok].sum() - (sc[ok] / cc[ok] * cp[ok]).sum() / cp[ok].sum())
        rows.append(dict(K=K, raw_diff=raw, matched_diff=adj, primes=int(cp.sum()), composites=int(cc.sum())))
    # standard error of a mean difference ~ sd * sqrt(1/np + 1/nc)
    sd = float(np.std(s[lo:N:997].astype(np.float64)))
    X["P1"] = dict(lo=lo, hi=N, rows=rows, sd=sd,
                   se=sd * math.sqrt(1 / max(1, rows[0]["primes"]) + 1 / max(1, rows[0]["composites"])))
    del s, isp
    log(f"P1 primes vs composites {time.time()-t0:.0f} s")
    # A1b: 3x+b, all cycles, primitive (not inherited from a divisor of b)
    Nb = 10**4 if quick else 10**6
    A = []
    for b in range(1, 200 if quick else 1000, 2):
        if b % 3 == 0:
            continue
        mins, lens, esc, basin = affine_cycles(Nb, 3, b, 10**15, 10**6)
        prim = [i for i in range(len(mins)) if gcd(int(mins[i]), b) == 1]
        A.append(dict(b=b, cycles=int(len(mins)), primitive=len(prim), escapes=int(esc),
                      prim_mins=[int(mins[i]) for i in prim][:60], prim_lens=[int(lens[i]) for i in prim][:60],
                      prim_basins=[int(basin[i]) for i in prim][:60]))
    X["A1"] = dict(N=Nb, rows=A)
    log(f"3x+b (primitive) {time.time()-t0:.0f} s")
    return X


# --------------------------------------------------------------------------- verdicts

def summary(R):
    """Pre-registered tests (docs/research/COLLATZ_PREREG.md) -> numbers and pass/fail."""
    out = {}
    c = R["C1C2"]; top = c["rows"][-1]
    e1 = top["ratio"] / c["pred_ratio"] - 1
    e1s = top["slope"] / c["pred_ratio"] - 1
    out["C1"] = dict(measured_ratio=top["ratio"], measured_slope=top["slope"], pred=c["pred_ratio"],
                     rel_err=e1, rel_err_slope=e1s, passed=abs(e1) < 0.02, label="Model (known: Lagarias-Weiss, Borovkov-Pfeifer)")
    e2 = top["var_per_ln"] / c["pred_var_per_ln"] - 1
    out["C2"] = dict(measured=top["var_per_ln"], pred=c["pred_var_per_ln"], rel_err=e2, passed=abs(e2) < 0.15,
                     by_decade=[(r["decade"], r["var_per_ln"]) for r in c["rows"]], label="Model (known)")
    e = R["C3"]["rows"]
    out["C3"] = dict(min_rate_whole=min(r["rate"] for r in e), min_rate_bulk=min(r["rate_bulk"] for r in e),
                     passed=min(r["rate"] for r in e) >= 0.99, passed_bulk=min(r["rate_bulk"] for r in e) >= 0.995)
    rows = [r for r in R["F_below"]["rows"] if r["theta"] <= 1.9 and r["dist_slope"] == r["dist_slope"]]
    errs = [r["dist_slope"] * abs(r["mu"]) - 1 for r in rows]
    out["F1"] = dict(n=len(rows), max_abs_rel_err=max(abs(x) for x in errs), median_rel_err=float(np.median(errs)),
                     share_within_5pct=float(np.mean([abs(x) < 0.05 for x in errs])),
                     passed=float(np.mean([abs(x) < 0.05 for x in errs])) >= 0.9)
    F = R["F_below"]["rows"]
    out["F2"] = dict(values=len(F), exact=all(r["two_cycles_found"] == r["two_cycles_pred"] for r in F),
                     passed=all(r["two_cycles_found"] == r["two_cycles_pred"] for r in F), label="Proven (elementary)")
    out["F4"] = dict(nontrivial=[(round(r["theta"], 5), r["nontrivial"]) for r in F],
                     max_nontrivial=max(r["nontrivial"] for r in F),
                     share_with_nontrivial=float(np.mean([r["nontrivial"] > 0 for r in F])))
    G = R["F_above"]["rows"]
    errs3 = [(r["theta"], r["r_fit"], r["r_pred"], r["r_fit"] / r["r_pred"] - 1) for r in G]
    out["F3"] = dict(rows=errs3, share_within_15pct=float(np.mean([abs(x[3]) < 0.15 for x in errs3])),
                     five_x=[x for x in errs3 if abs(x[0] - 2.5) < 1e-9], seven_x=[x for x in errs3 if abs(x[0] - 3.5) < 1e-9],
                     passed=float(np.mean([abs(x[3]) < 0.15 for x in errs3])) >= 0.8,
                     label="Model; at theta = 5/2 equals 1 - eta_5 of Kontorovich-Lagarias")
    T = R["G"]
    out["G1"] = dict(single_node_slope=T["slope"], passed=abs(T["slope"] + 1) < 0.03)
    out["G1b"] = dict(bin_slope=T["bin_slope"], passed=abs(T["bin_slope"] + 1) < 0.05)
    out["G3"] = dict(kappa_fit=T["kappa_fit"], kappa_hill=T["kappa_hill"], pred=2.0,
                     passed=abs(T["kappa_fit"] / 2 - 1) < 0.15, highways=T["highways"])
    c4 = R["C4"]
    kk = np.array([r["k"] for r in c4["rows"]]); r2 = np.array([r["R2"] for r in c4["rows"]])
    sl = float(np.polyfit(kk, r2, 1)[0])
    out["C4"] = dict(slope=sl, pred=c4["pred_slope"], rel_err=sl / c4["pred_slope"] - 1,
                     passed=abs(sl / c4["pred_slope"] - 1) < 0.2)
    if "P1" in R:
        p = R["P1"]
        out["P1"] = dict(diff_steps=p["rows"][-1]["matched_diff"], se=p["se"],
                         z=p["rows"][-1]["matched_diff"] / p["se"], label="null expected")
    if "A1" in R and "primitive" in R["A1"]["rows"][0]:
        A = R["A1"]["rows"]
        from .sieve import simple_sieve
        pr = set(int(x) for x in simple_sieve(1000))
        ps = [r["primitive"] for r in A if r["b"] in pr]
        cs = [r["primitive"] for r in A if r["b"] not in pr and r["b"] > 1]
        out["A1"] = dict(mean_primitive_prime_b=float(np.mean(ps)), mean_primitive_composite_b=float(np.mean(cs)),
                         mean_all_prime_b=float(np.mean([r["cycles"] for r in A if r["b"] in pr])),
                         mean_all_composite_b=float(np.mean([r["cycles"] for r in A if r["b"] not in pr and r["b"] > 1])),
                         max_cycles=max((r["cycles"], r["b"]) for r in A),
                         escapes=sum(r["escapes"] for r in A))
    if "RES" in R:
        X = R["RES"]
        fam = R.get("R0_family", (0, 0))
        out["R0"] = dict(checked=X["bound_checked"] + fam[0], violations=X["bound_violations"] + fam[1],
                         passed=X["bound_violations"] + fam[1] == 0, label="Proven (elementary); check of the code")
        ok = [abs(f["slope"] + 1) < 0.2 for f in X["fits"]]
        out["R1"] = dict(fits=X["fits"], pairs_within_20pct=int(sum(ok)), passed=sum(ok) >= 4)
        out["R2"] = dict(cycles_above=int(sum(f["above"] for f in X["fits"])),
                         passed=sum(f["above"] for f in X["fits"]) == 0)
    if "G_followup" in R:
        out["G_followup"] = R["G_followup"]
    if "RESC" in R:
        X = R["RESC"]
        fb = [f for f in X["fits"] if not f["above_c"] and f["points"] >= 3]
        fa = [f for f in X["fits"] if f["above_c"] and f["points"] >= 3]
        okb = [abs(f["slope"] + 1) < 0.15 for f in fb]
        oka = [abs(f["slope"] + 1) < 0.15 for f in fa]
        out["R3"] = dict(pairs=len(fb), within_15pct=int(sum(okb)), passed=sum(okb) >= 0.8 * len(fb),
                         slopes=[(f["a"], f["L"], f["slope"]) for f in fb])
        out["R4"] = dict(pairs=len(fa), within_15pct=int(sum(oka)), passed=sum(oka) >= 3,
                         slopes=[(f["a"], f["L"], f["slope"]) for f in fa])
        out["R5"] = dict(cycles_above=int(sum(f["above"] for f in X["fits"])), checked=X["checked"],
                         violations=X["violations"], passed=sum(f["above"] for f in X["fits"]) == 0 and X["violations"] == 0)
        out["R6"] = dict(C=[(f["a"], f["L"], f["C"]) for f in X["fits"]])
    return out


# --------------------------------------------------------------------------- resonances (R0-R2)

def cycle_type(m, p, q):
    """(a, L) = (odd steps, halvings) of the cycle through m, and its smallest odd member."""
    x = m
    a = L = 0
    odd_min = None
    while True:
        if x & 1:
            a += 1
            odd_min = x if odd_min is None else min(odd_min, x)
            x = (p * x + q - 1) // q
        else:
            L += 1
            x >>= 1
        if x == m:
            return a, L, odd_min


def bound_ok(a, L, m_odd, theta):
    return theta ** a < 2.0 ** L and m_odd < 1.0 / (2.0 ** (L / a) - theta)


def run_resonance(quick=False, log=print):
    t0 = time.time()
    q = 1 << 20
    N = 10**5 if quick else 10**6
    pairs = [(2, 1), (3, 1), (4, 1), (3, 2), (5, 2)]
    deltas = [0.0005, 0.001, 0.002, 0.004, 0.008, 0.016]
    rows = []
    viol = 0
    checked = 0
    for a0, L0 in pairs:
        star = 2.0 ** (L0 / a0)
        for sgn in (-1, 1):
            for d in deltas:
                th = star + sgn * d
                p = int(round(th * q)) | 1
                th = p / q
                label, dist, first, mins, lens, nc = theta_fates(N, p, q, 10**12, 200000)
                cnt = 0
                types = {}
                for m in mins.tolist():
                    a, L, mo = cycle_type(int(m), p, q)
                    types[(a, L)] = types.get((a, L), 0) + 1
                    checked += 1
                    if not bound_ok(a, L, mo, th):
                        viol += 1
                    if a * L0 == L * a0:  # same ratio, includes repeats like (4, 2)
                        cnt += 1
                rows.append(dict(a=a0, L=L0, star=star, side=sgn, delta=d, theta=th, p=p, cycles=int(nc),
                                 resonant=cnt, escapes=int((label[1:] == -1).sum()),
                                 types=sorted([[k[0], k[1], v] for k, v in types.items()], key=lambda t: -t[2])[:8]))
    fits = []
    for a0, L0 in pairs:
        rr = [r for r in rows if r["a"] == a0 and r["L"] == L0 and r["side"] == -1 and r["resonant"] > 0]
        if len(rr) >= 3:
            sl = float(np.polyfit(np.log([r["delta"] for r in rr]), np.log([r["resonant"] for r in rr]), 1)[0])
        else:
            sl = float("nan")
        above = sum(r["resonant"] for r in rows if r["a"] == a0 and r["L"] == L0 and r["side"] == 1)
        fits.append(dict(a=a0, L=L0, slope=sl, above=above,
                         C=float(np.median([r["resonant"] * r["delta"] for r in rr])) if rr else float("nan")))
    log(f"resonance {time.time()-t0:.0f} s")
    return dict(N=N, q=q, rows=rows, fits=fits, bound_checked=checked, bound_violations=viol)


def bound_check_family(R):
    """R0 on the main theta < 2 run (the stored cycle minima)."""
    n = v = 0
    for r in R["F_below"]["rows"]:
        for m in r["cycle_mins"]:
            a, L, mo = cycle_type(int(m), r["p"], R["Q"])
            n += 1
            v += not bound_ok(a, L, mo, r["theta"])
    return n, v


def run_resonance_c(quick=False, log=print):
    """Addendum C: 21 resonances fixed in advance, delta 1e-5 .. 1e-2, complete counts (n < 1e6)."""
    from math import gcd
    t0 = time.time()
    q = 1 << 20
    N = 10**5 if quick else 10**6
    below = [(a, L) for a in range(2, 8) for L in range(1, a) if gcd(a, L) == 1]
    above = [(3, 4), (2, 3), (3, 5), (1, 2)]
    deltas = [1e-3, 3e-3, 1e-2] if quick else [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    rows = []
    viol = checked = 0
    for a0, L0 in below + above:
        star = 2.0 ** (L0 / a0)
        for sgn in (-1, 1):
            for d in deltas:
                p = int(round((star + sgn * d) * q)) | 1
                th = p / q
                label, dist, first, mins, lens, nc = theta_fates(N, p, q, 10**12, 200000)
                cnt = 0
                for m in mins.tolist():
                    a, L, mo = cycle_type(int(m), p, q)
                    checked += 1
                    if not bound_ok(a, L, mo, th):
                        viol += 1
                    if a * L0 == L * a0:
                        cnt += 1
                rows.append(dict(a=a0, L=L0, star=star, above_c=star > 2, side=sgn, delta=star - th if sgn < 0 else th - star,
                                 theta=th, cycles=int(nc), resonant=cnt, complete=bool(1.0 / abs(star - th) < N)))
    fits = []
    for a0, L0 in below + above:
        rr = [r for r in rows if r["a"] == a0 and r["L"] == L0 and r["side"] == -1 and r["resonant"] >= 5]
        sl = float(np.polyfit(np.log([r["delta"] for r in rr]), np.log([r["resonant"] for r in rr]), 1)[0]) if len(rr) >= 3 else float("nan")
        C = [r["resonant"] * r["delta"] for r in rr]
        fits.append(dict(a=a0, L=L0, star=2.0 ** (L0 / a0), above_c=2.0 ** (L0 / a0) > 2, points=len(rr), slope=sl,
                         C=float(np.median(C)) if C else float("nan"),
                         above=int(sum(r["resonant"] for r in rows if r["a"] == a0 and r["L"] == L0 and r["side"] == 1))))
    log(f"resonance C {time.time()-t0:.0f} s")
    return dict(N=N, q=q, rows=rows, fits=fits, checked=checked, violations=viol)
