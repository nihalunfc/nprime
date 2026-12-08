"""Study Q1: the quantity of time.

How much time is there? We count it as the number of instants a system can tell apart,
N_T = exp I(t; X_t), with t uniform over the history (the classical analogue of the
Page-Wootters clock entanglement, for which N_T = exp E). The study computes N_T exactly for
four kinds of memory and tests the laws that follow:

  L0  no memory / equilibrium        N_T = O(1) for ever          (state clock, unbiased counter)
  L1  a counter of a driven current  N_T ~ u sqrt(A / 2 pi) <= sqrt(Sigma / 4 pi)   (TUR) <= sqrt(A / 2 pi) (KUR)
  L2  records                        N_T = 1 + N p (quantum, Szego), N exp(-h(p)/p) (classical);
                                     the cavity of entropic time (p = 1): N_T = 1 + S / (k ln x)
  L3  a deterministic record clock   the primes: N_T = N exp(-(1/N) sum g ln g) -> e^(gamma-1) pi(N)

It then treats emergence as the first distinguishable alternative (one nat of relative entropy):
the arrow of time (Sigma* = 3.29 nats at 90 %), the onset rule N* ~ eps^-(2 beta + gamma)
(Curie-Weiss exactly, percolation and Kuramoto from study S2's raw data), and the arithmetic of the
primes against a random gap sequence (marginal D of Kerr vs residue memory ln(q/(q-1))).

Every number in the paper comes from `run()`; `--quick` runs a small version for CI.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from scipy.special import gammaln, xlogy
from scipy.stats import norm

GAMMA = 0.5772156649015329


# ----------------------------------------------------------------------------- helpers
def _mi_rows(P):
    """I(t; X) for t uniform over the rows of P (each row a pmf of X)."""
    P = P / P.sum(1, keepdims=True)
    hc = -(xlogy(P, P)).sum(1).mean()
    m = P.mean(0)
    return float(-(xlogy(m, m)).sum() - hc)


def skellam_fft(a, b, t, kmin, kmax):
    """Exact law of the net count K = N+ - N- (rates a, b, time t) on kmin..kmax, by FFT of the
    characteristic function (no Bessel underflow)."""
    L = kmax - kmin + 1
    n = 1 << int(math.ceil(math.log2(2 * L + 8)))
    th = 2 * np.pi * np.arange(n) / n
    phi = np.exp(a * t * (np.exp(1j * th) - 1) + b * t * (np.exp(-1j * th) - 1))
    p = np.fft.fft(phi).real / n
    k = np.arange(kmin, kmax + 1)
    return np.clip(p[k % n], 0, None)


def skellam_direct(k, a, b, t):
    """Same law by direct convolution of two Poisson laws (independent second method)."""
    m1, m2 = a * t, b * t
    hi = int(m2 + 12 * math.sqrt(m2 + 1) + 20)
    j = np.arange(hi + 1)
    lp2 = -m2 + j * math.log(m2) - gammaln(j + 1) if m2 > 0 else np.where(j == 0, 0.0, -np.inf)
    out = np.zeros(len(k))
    for i, kk in enumerate(k):
        n1 = kk + j
        ok = n1 >= 0
        lp1 = np.full(len(j), -np.inf)
        lp1[ok] = -m1 + n1[ok] * math.log(m1) - gammaln(n1[ok] + 1)
        out[i] = np.exp(lp1 + lp2).sum()
    return out


# ----------------------------------------------------------------------------- L1 counters
def counter_NT(a, b, T, G=2000):
    """N_T for a clock that keeps only the net count of a jump process (rates a forward, b back),
    read at a uniformly random time in [0, T]."""
    t = (np.arange(G) + 0.5) / G * T
    A = (a + b) * T
    s = math.sqrt(A)
    kmin, kmax = int(-(9 * s) - 15), int((a - b) * T + 9 * s + 15)
    P = np.array([skellam_fft(a, b, tt, kmin, kmax) for tt in t])
    return math.exp(_mi_rows(P))


def counter_NT_mc(a, b, T, samples=4000, G=400, seed=1):
    """Monte Carlo check: I = E[ln p(K|t) - ln p(K)], K simulated, p by direct convolution on a
    t-grid of G points (independent code path)."""
    rng = np.random.default_rng(seed)
    tg = (np.arange(G) + 0.5) / G * T
    ts = rng.uniform(0, T, samples)
    K = rng.poisson(a * ts) - rng.poisson(b * ts)
    ks = np.unique(K)
    pk_t = np.array([skellam_direct(ks, a, b, tt) for tt in tg])     # G x len(ks)
    pk = pk_t.mean(0)
    idx = np.searchsorted(ks, K)
    own = skellam_direct_vec(K, a, b, ts)
    vals = np.log(own) - np.log(pk[idx])
    return math.exp(vals.mean()), float(vals.std() / math.sqrt(samples))


def skellam_direct_vec(K, a, b, ts):
    return np.array([skellam_direct(np.array([k]), a, b, t)[0] for k, t in zip(K, ts)])


def exp_counters(quick=False):
    us = [0.05, 0.2, 0.5, 0.9]
    As = [1e2, 1e3, 1e4] if quick else [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]
    rows = []
    for u in us:
        a, b = (1 + u) / 2, (1 - u) / 2
        for A in As:
            Sig = (a - b) * A * math.log(a / b)
            NT = counter_NT(a, b, A, G=800 if quick else 2000)
            rows.append(dict(u=u, A=A, Sigma=Sig, NT=NT, asym=u * math.sqrt(A / (2 * math.pi)),
                             TUR=math.sqrt(Sig / (4 * math.pi)), KUR=math.sqrt(A / (2 * math.pi))))
    eq = [dict(A=A, NT=counter_NT(0.5, 0.5, A, G=800 if quick else 2000)) for A in As]
    mc = []
    for (u, A) in ([(0.2, 1e3)] if quick else [(0.2, 1e3), (0.5, 1e4), (0.05, 1e4)]):
        a, b = (1 + u) / 2, (1 - u) / 2
        v, se = counter_NT_mc(a, b, A, samples=600 if quick else 3000, G=200 if quick else 400)
        mc.append(dict(u=u, A=A, NT_mc=v, se_lnNT=se, NT_exact=counter_NT(a, b, A, G=2000)))
    return dict(rows=rows, equilibrium=eq, monte_carlo=mc,
                eq_limit=eq[-1]["NT"])


# ----------------------------------------------------------------------------- L2 records
def record_NT_classical(N, p):
    """Exact N_T for t uniform on 0..N, slot k <= t written with probability p, later slots blank."""
    q = 1 - p
    t = np.arange(N + 1)
    Hc = 0.0
    for l in range(N + 1):
        w = q ** (t[l:] - l) if l > 0 else q ** t
        pl = (p if l > 0 else 1.0) * w.sum() / (N + 1)
        w = w / w.sum()
        Hc += pl * float(-(xlogy(w, w)).sum())
    return math.exp(math.log(N + 1) - Hc)


def record_NT_quantum(N, p):
    """exp E for the Page-Wootters history with Gram matrix r^|k-l|, r = sqrt(1 - p)."""
    r = math.sqrt(1 - p)
    k = np.arange(N + 1)
    G = r ** np.abs(k[:, None] - k[None, :]) / (N + 1)
    ev = np.linalg.eigvalsh(G)
    ev = ev[ev > 1e-15]
    return math.exp(float(-(ev * np.log(ev)).sum()))


def hb(p):
    return 0.0 if p in (0, 1) else -p * math.log(p) - (1 - p) * math.log(1 - p)


def cavity_state_NT(x, n):
    """State-only clock in the entropic-time cavity (x + 1 places, a jump to one of the other x
    each tick): N_T from the position alone, t uniform on 0..n."""
    ks = np.arange(n + 1)
    p0 = 1 / (x + 1) + x / (x + 1) * (-1.0 / x) ** ks
    P = np.stack([p0, (1 - p0)], 1)  # the other x places are symmetric given 'not home'
    return math.exp(_mi_rows(P))


def exp_records(quick=False):
    Ns = [100, 1000] if quick else [100, 1000, 10000]
    ps = [0.01, 0.1, 0.5, 1.0]
    rows = []
    for N in Ns:
        for p in ps:
            c = record_NT_classical(N, p)
            row = dict(N=N, p=p, NT_classical=c, classical_asym=(N + 1) * math.exp(-hb(p) / p) if p < 1 else N + 1)
            if N <= 1000 and p < 1:
                row["NT_quantum"] = record_NT_quantum(N, p)
                row["quantum_law"] = 1 + N * p
            rows.append(row)
    x = 26
    cav = [dict(n=n, S_over_k=n * math.log(x), NT_records=n + 1, NT_state=cavity_state_NT(x, n))
           for n in [1, 2, 5, 10, 100, 1000, 10000]]
    return dict(rows=rows, cavity=dict(x=x, rows=cav))


# ----------------------------------------------------------------------------- arrow vs instant
def arrow_vs_instant(quick=False):
    """For a weakly driven counter (u -> 0): entropy production at which the direction is known
    with 90 % (sign of K; Phi(sqrt(Sigma/2)) in the Gaussian limit) and at which N_T = 2."""
    out = []
    for u in ([0.05] if quick else [0.02, 0.05, 0.1]):
        a, b = (1 + u) / 2, (1 - u) / 2
        rate = (a - b) * math.log(a / b)  # Sigma per unit activity
        # 90 % direction: P(K > 0) + P(K = 0)/2 = 0.9
        def pdir(A):
            s = math.sqrt(A)
            k = np.arange(int(-10 * s - 20), int(u * A + 10 * s + 20))
            pk = skellam_fft(a, b, A, k[0], k[-1])
            return pk[k > 0].sum() + 0.5 * pk[k == 0].sum()
        lo, hi = 1.0, 1e7
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if pdir(mid) < 0.9 else (lo, mid)
        A90 = hi
        lo, hi = 10.0, 1e7
        for _ in range(28 if quick else 40):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if counter_NT(a, b, mid, G=600 if quick else 1500) < 2 else (lo, mid)
        A2 = hi
        out.append(dict(u=u, Sigma_arrow90=A90 * rate, Sigma_NT2=A2 * rate, A_arrow90=A90, A_NT2=A2))
    return dict(rows=out, gaussian_arrow90=2 * norm.ppf(0.9) ** 2)


# ----------------------------------------------------------------------------- emergence
def curie_weiss(N, K):
    M = np.arange(-N, N + 1, 2)
    lw = gammaln(N + 1) - gammaln((N + M) // 2 + 1) - gammaln((N - M) // 2 + 1) + K * M.astype(float) ** 2 / (2 * N)
    w = np.exp(lw - lw.max())
    return M / N, w / w.sum()


def exp_curie_weiss(quick=False):
    eps = np.logspace(-2.0, -0.7, 6) if quick else np.logspace(-3.0, -0.7, 16)
    Ns = np.unique(np.round(np.logspace(1, 5 if quick else 7, 30 if quick else 90)).astype(int))
    rows = []
    for e in eps:
        ratio, kl = [], []
        for N in Ns:
            m, pp = curie_weiss(N, 1 + e)
            _, pm = curie_weiss(N, 1 - e)
            ratio.append((np.abs(m) * pp).sum() / (np.abs(m) * pm).sum())
            ok = pp > 0
            kl.append(float((pp[ok] * (np.log(pp[ok]) - np.log(np.maximum(pm[ok], 1e-300)))).sum()))
        rows.append(dict(eps=float(e), ratio=ratio, kl=kl,
                         N4=_cross(Ns, ratio, 4.0), N2=_cross(Ns, ratio, 2.0), Nkl=_cross(Ns, kl, 1.0)))
    fits = {k: _fit(eps, [r[k] for r in rows], emax=0.15) for k in ("N4", "N2", "Nkl")}
    fits_small = {k: _fit(eps, [r[k] for r in rows], emax=0.012) for k in ("N4", "N2", "Nkl")}
    local = {k: [(math.log(rows[i + 1][k]) - math.log(rows[i][k])) / (math.log(eps[i]) - math.log(eps[i + 1]))
                 if rows[i][k] and rows[i + 1][k] else None for i in range(len(rows) - 1)] for k in ("N4", "Nkl")}
    ratio = [r["Nkl"] / r["N4"] if r["Nkl"] and r["N4"] else None for r in rows]
    return dict(N=Ns.tolist(), rows=rows, fits=fits, fits_small_eps=fits_small, local_slopes=local, kl_over_twin=ratio)


def _cross(Ns, vals, level):
    vals = np.asarray(vals, float)
    for i in range(1, len(Ns)):
        if vals[i - 1] < level <= vals[i]:
            f = (math.log(level) - math.log(vals[i - 1])) / (math.log(vals[i]) - math.log(vals[i - 1]))
            return float(math.exp(math.log(Ns[i - 1]) + f * (math.log(Ns[i]) - math.log(Ns[i - 1]))))
    return None


def _fit(eps, ns, emax=0.15):
    x = [math.log(e) for e, n in zip(eps, ns) if n and e <= emax]
    y = [math.log(n) for e, n in zip(eps, ns) if n and e <= emax]
    if len(x) < 3:
        return None
    A = np.vstack([x, np.ones(len(x))]).T
    c, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = np.array(y) - A @ c
    se = math.sqrt((r ** 2).sum() / max(1, len(x) - 2) / ((np.array(x) - np.mean(x)) ** 2).sum())
    return dict(exponent=float(-c[0]), se=se, C=float(math.exp(c[1])), points=len(x))


def exp_snr(raw_path):
    """Second method on study S2's raw data: N* where the twin signal-to-noise
    (mu+ - mu-)^2 / (sd+^2 + sd-^2) reaches 1, versus the published twin-ratio N*."""
    if not os.path.exists(raw_path):
        return None
    d = json.load(open(raw_path))
    out = {}
    for name, key, sdk, ckey, cc in (("percolation", "S", "S_sd", "c", 1.0), ("kuramoto", "r", "r_sd", "K", None)):
        p = d[name]
        Ns = np.array(p["N"], float)
        xs = np.array(p[ckey], float)
        xc = cc if cc is not None else p["Kc"]
        eps = np.array(p["eps"], float)
        nst = []
        for e in eps:
            ip = int(np.argmin(np.abs(xs - xc * (1 + e)) if cc is None else np.abs(xs - (xc + e))))
            im = int(np.argmin(np.abs(xs - xc * (1 - e)) if cc is None else np.abs(xs - (xc - e))))
            rows_mu = p[key]["random"] if isinstance(p[key], dict) else p[key]
            rows_sd = p[sdk]["random"] if isinstance(p[sdk], dict) else p[sdk]
            mu_p = np.array([row[ip] for row in rows_mu]); mu_m = np.array([row[im] for row in rows_mu])
            sd_p = np.array([row[ip] for row in rows_sd]); sd_m = np.array([row[im] for row in rows_sd])
            snr = (mu_p - mu_m) ** 2 / (sd_p ** 2 + sd_m ** 2 + 1e-300)
            nst.append(_cross(Ns, snr, 1.0))
        out[name] = dict(eps=eps.tolist(), Nsnr=nst, fit=_fit(eps, nst, emax=0.2), pred=3.0 if name == "percolation" else 2.0)
    return out


def exp_arrow(quick=False):
    """Biased ring, forward probability 1/2 + eps per tick. Exact optimal (likelihood-ratio) test of
    forward vs reversed film: n* for 90 % correct; sigma = 2 eps ln((1+2e)/(1-2e)) per tick."""
    from scipy.stats import binom
    rows = []
    for e in ([0.02, 0.05, 0.1, 0.2] if quick else [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]):
        p = 0.5 + e
        sig = (2 * p - 1) * math.log(p / (1 - p))
        def pc(n):
            k = np.arange(n + 1)
            pk = binom.pmf(k, n, p)
            return pk[2 * k > n].sum() + 0.5 * pk[2 * k == n].sum()
        lo, hi = 1, 2
        while pc(hi) < 0.9:
            lo, hi = hi, hi * 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if pc(mid) < 0.9 else (lo, mid)
        rows.append(dict(eps=e, sigma=sig, n90=hi, Sigma90=hi * sig))
    return dict(rows=rows, gaussian=2 * norm.ppf(0.9) ** 2)


def prior_confirmations(root):
    """Onset exponents already measured in this project (read from their results files)."""
    out = []
    try:
        r = json.load(open(os.path.join(root, "emergence", "results.json")))
        out.append(dict(system="ER percolation (S2)", measured=r["percolation"]["R4"]["fit"]["nu_bar"], se=r["percolation"]["R4"]["fit"]["se"], predicted=3.0))
        out.append(dict(system="Kuramoto, random frequencies (S2)", measured=r["kuramoto"]["random"]["R4"]["fit"]["nu_bar"], se=r["kuramoto"]["random"]["R4"]["fit"]["se"], predicted=2.0))
    except Exception:
        pass
    out.append(dict(system="Turing patterns, ring 256 (T2)", measured=1.55, se=None, predicted=1.55, note="spectral prediction, no fit"))
    out.append(dict(system="SU(2) deconfinement, Nt=2/4 (Y1)", measured=1.83, se=0.07, predicted=1.890, note="1.78(8) and 1.88(6)"))
    return out


# ----------------------------------------------------------------------------- primes
def prime_clock(Ns=(10**6, 10**7, 10**8, 10**9)):
    """The primes as a clock: t uniform on [2, N]; knowing which primes are <= t (equivalently the
    count pi(t), since the primes are deterministic) places t in one gap. Exactly
    I = ln(N - 2) - (1/(N-2)) sum_cells g ln g, N_T = e^I. Compared with e^(gamma-1) pi(N)."""
    from .sieve import primes_between
    rows = []
    for N in Ns:
        pr = primes_between(2, N + 1).astype(np.int64)
        cells = np.diff(np.concatenate([pr, [N + 1]])).astype(float)  # [p_k, p_{k+1}) and the tail
        L = float(N + 1 - 2)
        I = math.log(L) - float((cells * np.log(cells)).sum()) / L
        g = np.diff(pr).astype(float)
        mu = g.mean()
        s = g / mu
        rows.append(dict(N=N, pi=int(len(pr)), NT=math.exp(I), NT_over_pi=math.exp(I) / len(pr),
                         ESlnS=float((s * np.log(s)).mean()), pred=math.exp(GAMMA - 1), models=eslns_models(mu),
                         random_counter=math.sqrt(len(pr) / (2 * math.pi))))
    return rows


def prime_clock_windows(hist_json):
    """Same statistic, size-biased E[S ln S] in the exact windows of study T1c (10^18 .. 10^30)."""
    if not os.path.exists(hist_json):
        return []
    d = json.load(open(hist_json))
    out = []
    for w in d.get("windows", []):
        h = w.get("hist")
        if not h:
            continue
        if isinstance(h, dict):
            g = np.array([float(k) for k in h], float)
            h = np.array([float(v) for v in h.values()], float)
        else:
            h = np.asarray(h, float)
            g = np.arange(len(h), dtype=float)
        ok = (h > 0) & (g > 0)
        n = h[ok].sum()
        mu = (h[ok] * g[ok]).sum() / n
        s = g[ok] / mu
        out.append(dict(x=w.get("x"), mean_gap=float(mu), models=eslns_models(mu), ESlnS=float((h[ok] * s * np.log(s)).sum() / n),
                        size_biased_ln_g=float((h[ok] * g[ok] * np.log(g[ok])).sum() / (h[ok] * g[ok]).sum())))
    return out


def eslns_models(mean):
    """E[S ln S] for gap laws with the given mean: (i) geometric on even g (Cramer with parity),
    (ii) first-order Hardy-Littlewood/Gallagher law s(g) e^(-g/L). Limit of both: 1 - gamma."""
    from .gapentropy import _sieve, singular_even
    gmax = int(60 * mean) + 200
    gmax += gmax % 2
    g = np.arange(2, gmax + 1, 2).astype(float)
    r = 1 - 2 / mean
    Pg = (1 - r) * r ** (g / 2 - 1)
    s = singular_even(gmax, _sieve(max(10**5, gmax)))
    lo, hi = 0.3 * mean, 3 * mean
    for _ in range(70):
        L = 0.5 * (lo + hi)
        P = s[g.astype(int)] * np.exp(-g / L)
        lo, hi = (L, hi) if (g * P).sum() / P.sum() < mean else (lo, L)
    P = s[g.astype(int)] * np.exp(-g / L)
    out = {}
    for name, Q in (("geometric", Pg), ("gallagher", P)):
        Q = Q / Q.sum()
        mu = (g * Q).sum()
        S = g / mu
        out[name] = float((Q * S * np.log(S)).sum())
    return out


def window_primes(x, W, B=1 << 20, chunk=1 << 24):
    """All primes in [x, x + W) (sieve to B, strong BPSW on survivors; exact below 2^64)."""
    import gmpy2
    from .gapentropy import _sieve
    plist = [int(p) for p in _sieve(B) if p > 2]
    x = int(x) | 1
    out = []
    pos = 0
    while pos < W:
        n = min(chunk, W - pos)
        base = x + pos
        alive = np.ones(n // 2, bool)
        for p in plist:
            if p * p > base + n:
                break
            i0 = ((-base) * pow(2, -1, p)) % p
            alive[i0::p] = False
        idx = np.nonzero(alive)[0]
        if base > B * B or True:
            bz = gmpy2.mpz(base)
            t = gmpy2.is_strong_bpsw_prp
            out.extend(base + 2 * int(i) for i in idx if t(bz + 2 * int(i)))
        pos += n
    return np.array(out, dtype=np.uint64)


def residue_budget(pr, qs=(3, 5, 7, 11, 13)):
    """Arithmetic order per gap, in nats, against the max-entropy reference (i.i.d. geometric even
    gaps with the same mean). For each q: the KL rate of the residue chain p_n mod q (first-order
    Markov estimate) and its marginal part (gap residue law alone)."""
    g = np.diff(pr.astype(np.int64)).astype(np.int64)
    mu = g.mean()
    r = 1 - 2 / mu
    out = dict(gaps=int(len(g)), mean_gap=float(mu))
    gg = np.arange(2, int(60 * mu) + 2, 2)
    ref = (1 - r) * r ** (gg // 2 - 1)
    # marginal deficit (Kerr's D at finite x): KL(empirical gap law || ref)
    cnt = np.bincount(g, minlength=gg[-1] + 1)[gg]
    P = cnt / cnt.sum()
    ok = P > 0
    out["D_marginal"] = float((P[ok] * np.log(P[ok] / ref[ok])).sum())
    for q in qs:
        refq = np.array([ref[(gg % q) == j].sum() for j in range(q)])       # ref law of g mod q
        res = (pr % np.uint64(q)).astype(np.int64)
        a, b = res[:-1], res[1:]
        T = np.zeros((q, q))
        np.add.at(T, (a, b), 1)
        Pa = T.sum(1) / T.sum()
        cond = T / np.maximum(T.sum(1, keepdims=True), 1)
        kl_rate = 0.0
        for i in range(q):
            for j in range(q):
                if T[i, j] > 0:
                    kl_rate += Pa[i] * cond[i, j] * math.log(cond[i, j] / refq[(j - i) % q])
        gm = np.bincount((g % q), minlength=q) / len(g)
        okm = gm > 0
        kl_marg = float((gm[okm] * np.log(gm[okm] / refq[okm])).sum())
        # second-order Markov check
        T2 = np.zeros((q, q, q))
        np.add.at(T2, (res[:-2], res[1:-1], res[2:]), 1)
        h1 = -sum(Pa[i] * xlogy(cond[i], cond[i]).sum() for i in range(q))
        P2 = T2.sum(2) / T2.sum()
        c2 = T2 / np.maximum(T2.sum(2, keepdims=True), 1)
        h2 = float(-(P2[..., None] * xlogy(c2, c2)).sum())
        out[f"q{q}"] = dict(kl_rate=kl_rate, kl_marginal=kl_marg, limit=math.log(q / (q - 1)),
                            h1=float(h1), h2=h2, ln_q_minus_1=math.log(q - 1))
    return out


def llr_detection(pr, n_list=(2, 4, 8, 16, 32, 64, 128), qs=(3, 5, 7), seed=3):
    """How many consecutive gaps does it take to tell the primes from an i.i.d. geometric gap
    sequence with the same mean? Optimal-ish test: log-likelihood ratio of a model (marginal gap
    law + residue Markov chains mod q) against the reference; we use the first half of the window to
    fit, the second half to test, and simulate reference blocks for the other hypothesis."""
    rng = np.random.default_rng(seed)
    g = np.diff(pr.astype(np.int64)).astype(np.int64)
    half = len(g) // 2
    gtr, gte = g[:half], g[half:]
    mu = gtr.mean()
    r = 1 - 2 / mu
    gmax = int(60 * mu)
    cnt = np.bincount(gtr, minlength=gmax + 2)[: gmax + 2].astype(float) + 0.5 * (np.arange(gmax + 2) % 2 == 0) * (np.arange(gmax + 2) > 0)
    cnt[0] = 0
    Pm = cnt / cnt.sum()

    def lref(gs):
        return np.log(1 - r) + (gs // 2 - 1) * np.log(r)

    def lmarg(gs):
        return np.log(Pm[np.minimum(gs, gmax + 1)] + 1e-300)

    # residue chain model mod Q = prod qs applied as product of independent chains (fitted on train)
    def fit_chain(q, prs):
        res = (prs % np.uint64(q)).astype(np.int64)
        T = np.ones((q, q)) * 0.5
        np.add.at(T, (res[:-1], res[1:]), 1)
        return np.log(T / T.sum(1, keepdims=True))

    chains = {q: fit_chain(q, pr[: half + 1]) for q in qs}
    refq = {}
    gg = np.arange(2, gmax + 2, 2)
    refl = (1 - r) * r ** (gg // 2 - 1)
    for q in qs:
        refq[q] = np.log(np.array([refl[(gg % q) == j].sum() for j in range(q)]))

    lgm = {q: np.log(np.bincount(gtr % q, minlength=q) / len(gtr) + 1e-300) for q in qs}

    def score(start_p, gs, full):
        s = lmarg(gs) - lref(gs)
        tot = s.sum()
        if full:
            ps = start_p + np.concatenate([[0], np.cumsum(gs)])
            for q in qs:
                rr = ps % q
                # replace the gap-residue part of the marginal by the chain: add chain - ref(q) - marginal-residue
                tot += (chains[q][rr[:-1], rr[1:]] - refq[q][(rr[1:] - rr[:-1]) % q]).sum()
                tot -= (lgm[q][gs % q] - refq[q][gs % q]).sum()
        return tot

    out = []
    pte = pr[half:].astype(np.int64)
    for n in n_list:
        for full in (False, True):
            m = min(2000, (len(gte) - 1) // n)
            sp = [score(int(pte[i * n]), gte[i * n:(i + 1) * n], full) for i in range(m)]
            sr = []
            for i in range(m):
                gs = 2 * (1 + rng.geometric(1 - r, n) - 1)
                st = int(pte[i * n]) if True else 0
                sr.append(score(st, gs, full))
            sp, sr = np.array(sp), np.array(sr)
            acc = 0.5 * ((sp > 0).mean() + (sr < 0).mean())
            out.append(dict(n=n, model="marginal+residues" if full else "marginal", accuracy=float(acc),
                            mean_llr_primes=float(sp.mean())))
    return out


def exp_primes(quick=False, log=print):
    res = dict(clock=prime_clock((10**5, 10**6) if quick else (10**6, 10**7, 10**8, 10**9, 4 * 10**9)))
    xs = [10**9] if quick else [10**9, 10**12, 10**15, 10**18]
    W = 2 * 10**6 if quick else 3 * 10**8
    res["budget"] = []
    res["llr"] = []
    for x in xs:
        t0 = time.time()
        if x <= 10**12:
            from .sieve import primes_between
            pr = primes_between(x, x + W).astype(np.uint64)
        else:
            pr = window_primes(x, W)
        b = residue_budget(pr)
        b["x"] = f"1e{int(round(math.log10(x)))}"
        b["W"] = W
        res["budget"].append(b)
        if x in (10**9, 10**18) or quick:
            res["llr"].append(dict(x=b["x"], rows=llr_detection(pr, n_list=(2, 4, 8, 16) if quick else (1, 2, 4, 8, 16, 32, 64, 128))))
        log(f"  primes window {b['x']}: {len(pr):,} primes, {time.time() - t0:.0f} s")
    qs = (3, 5, 7, 11, 13)
    res["limits"] = {q: math.log(q / (q - 1)) for q in qs}
    res["sum_limit_3_13"] = sum(res["limits"].values())
    return res


# ----------------------------------------------------------------------------- cosmology
def exp_cosmology():
    """de Sitter numbers (Lambda L_P^2 from study C1). Illustrative only."""
    lam = 2.981e-122
    S = 3 * math.pi / lam
    tL = math.sqrt(3 / lam)                    # Hubble time of the de Sitter horizon in Planck times
    age = 13.80e9 * 3.15576e7 / 5.391247e-44  # Planck 2018 age in Planck times
    return dict(Lambda_LP2=lam, S_dS=S, log10_S_dS=math.log10(S), tLambda_over_tP=tL, sqrt_S_over_pi=math.sqrt(S / math.pi),
                age_over_tP=age, records_bound_bits=S / math.log(2))


# ----------------------------------------------------------------------------- run
def run(out="quantity", quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results")
    R = dict(study="Q1 quantity of time", quick=quick, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    steps = [("counters", lambda: exp_counters(quick)), ("records", lambda: exp_records(quick)),
             ("arrow_vs_instant", lambda: arrow_vs_instant(quick)), ("arrow", lambda: exp_arrow(quick)),
             ("curie_weiss", lambda: exp_curie_weiss(quick)),
             ("snr", lambda: exp_snr(os.path.join(root, "emergence", "raw.json"))),
             ("confirmations", lambda: prior_confirmations(root)),
             ("primes", lambda: exp_primes(quick, log)),
             ("prime_windows", lambda: prime_clock_windows(os.path.join(root, "T1c_gap_entropy.json"))),
             ("cosmology", exp_cosmology)]
    for name, f in steps:
        t0 = time.time()
        R[name] = f()
        log(f"{name}: {time.time() - t0:.0f} s")
        json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
    R["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
    return R
