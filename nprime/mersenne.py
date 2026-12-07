"""Study U1: Mersenne and Fermat prime heuristics, tested against data.

No proof is attempted. Pre-registration: docs/research/MERSENNE_FERMAT_PREREG.md (committed before
any test ran). Write-up: docs/research/MERSENNE_FERMAT.md.

Tests
  M1  Poisson rate of log2 p for the known Mersenne exponents vs e^gamma (Lenstra-Pomerance-Wagstaff)
  M2  spacings of log2 p: exponential? (Lilliefors-type KS by Monte Carlo, octave dispersion)
  M3  Wagstaff's p mod 4 refinement
  M4  a sharper per-exponent heuristic S_K: P(M_p prime) ~ prod_{k<=K, q=2kp+1 prime, q=+-1 mod 8} (1-1/k)
  M5  replication of the tau(p-1) enrichment (Dominguez 2026) and whether S_K explains it
  M6  the 1/k factor law for Mersenne numbers, complete trial division q = 2kp+1 < 2^32
  F1  the 1/k factor law for Fermat numbers, complete census of k*2^n+1, k odd < 8192, n <= 600
  F2  expected number of Fermat primes beyond F4 (sieve heuristic vs Boklan-Conway)
"""
from __future__ import annotations

import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

EG = math.exp(0.57721566490153286061)
LN2 = math.log(2)

# The 52 known Mersenne prime exponents (GIMPS, mersenne.org, read 2026-12-07).
MERSENNE = [2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127, 521, 607, 1279, 2203, 2281, 3217, 4253,
            4423, 9689, 9941, 11213, 19937, 21701, 23209, 44497, 86243, 110503, 132049, 216091,
            756839, 859433, 1257787, 1398269, 2976221, 3021377, 6972593, 13466917, 20996011,
            24036583, 25964951, 30402457, 32582657, 37156667, 42643801, 43112609, 57885161,
            74207281, 77232917, 82589933, 136279841]
VERIFIED = 84_267_107      # all exponents below tested and verified (mersenne.org, 2026-12-07)
TESTED_ONCE = 143_161_703  # all exponents below tested at least once
assert len(MERSENNE) == 52

# Fermat numbers: F0..F4 prime, F5..F32 composite (Keller; Wikipedia Dec 2025).
# m >= 33 with a known prime factor (Keller's tables): these are composite.
FERMAT_KNOWN_FACTOR_GE33 = {36, 37, 38, 39, 42, 43}
KELLER_FLOOR_K = 1.1e12    # every odd k < 1.1e12 tested for k*2^n+1, n <= 44 (Keller, 2001); later searches went further


# ---------------------------------------------------------------- helpers
def lucas_lehmer(p):
    import gmpy2
    if p == 2:
        return True
    m = gmpy2.mpz(2) ** p - 1
    s = gmpy2.mpz(4)
    for _ in range(p - 2):
        s = (s * s - 2) % m
    return s == 0


def _primes_upto(n):
    from .sieve import primes_between
    return primes_between(2, n + 1).astype(np.int64)


def w0(p):
    return EG * math.log2(2 * p) / p


def w4(p):
    a = 2 if p % 4 == 3 else 6
    return EG * math.log2(a * p) / p


# ---------------------------------------------------------------- M1-M3
def poisson_ci(n, alpha=0.05):
    from scipy.stats import chi2
    lo = 0.0 if n == 0 else chi2.ppf(alpha / 2, 2 * n) / 2
    hi = chi2.ppf(1 - alpha / 2, 2 * n + 2) / 2
    return lo, hi


def expected_counts(primes, lo, hi):
    """Exact sums of the W0 and W4 probabilities over primes in [lo, hi)."""
    P = primes[(primes >= lo) & (primes < hi)].astype(np.float64)
    pi = primes[(primes >= lo) & (primes < hi)]
    a = np.where(pi % 4 == 3, 2.0, 6.0)
    e0 = float(np.sum(EG * np.log2(2 * P) / P))
    e4 = float(np.sum(EG * np.log2(a * P) / P))
    e4_1 = float(np.sum((EG * np.log2(a * P) / P)[pi % 4 == 1]))
    return e0, e4, e4_1


def m1_m3(primes, sims=20000, seed=1):
    from scipy.stats import poisson
    rng = np.random.default_rng(seed)
    out = {}
    windows = {
        "complete_from_2": (2, VERIFIED),          # 51 exponents, list complete
        "complete_from_521": (500, VERIFIED),      # 39 exponents, large-p regime
        "tested_once_from_521": (500, TESTED_ONCE)  # 40 exponents
    }
    for name, (lo, hi) in windows.items():
        ex = [p for p in MERSENNE if lo <= p < hi]
        n = len(ex)
        dx = math.log2(hi) - math.log2(lo)
        e0, e4, e4_1 = expected_counts(primes, lo, hi)
        lo_ci, hi_ci = poisson_ci(n)
        # two-sided Poisson p-value of n given mean e4
        pval = float(min(1, 2 * min(poisson.cdf(n, e4), poisson.sf(n - 1, e4))))
        rec = dict(lo=lo, hi=hi, n=n, log2_span=dx, rate_mle=n / dx, rate_ci=[lo_ci / dx, hi_ci / dx],
                   e_gamma=EG, expected_W0=e0, expected_W4=e4, p_value_W4=pval)
        # M2 spacings (only meaningful in the large-p window)
        x = np.log2(np.array(ex, float))
        xs = np.concatenate([[math.log2(lo)], x])
        d = np.diff(xs)
        rec["spacings"] = d.tolist()

        def ks(dd):
            lam = len(dd) / dd.sum()
            s = np.sort(dd)
            F = 1 - np.exp(-lam * s)
            i = np.arange(1, len(s) + 1)
            return float(max(np.max(i / len(s) - F), np.max(F - (i - 1) / len(s))))
        k_obs = ks(d)
        k_sim = np.array([ks(rng.exponential(1.0, len(d))) for _ in range(sims // 4)])
        rec["ks"] = k_obs
        rec["ks_p"] = float(np.mean(k_sim >= k_obs))
        # octave dispersion (unit bins of log2 p)
        edges = np.arange(math.ceil(math.log2(lo)), math.floor(math.log2(hi)) + 1)
        cnt = np.histogram(x, bins=edges)[0]
        disp = float(cnt.var(ddof=1) / cnt.mean()) if cnt.mean() > 0 else float("nan")
        lam_bin = cnt.mean()
        sim = rng.poisson(lam_bin, size=(sims, len(cnt)))
        dsim = sim.var(axis=1, ddof=1) / np.maximum(sim.mean(axis=1), 1e-12)
        rec["octave_counts"] = cnt.tolist()
        rec["dispersion"] = disp
        rec["dispersion_p_two_sided"] = float(2 * min(np.mean(dsim >= disp), np.mean(dsim <= disp)))
        # M3 mod 4
        odd = [p for p in ex if p > 2]
        n1 = sum(1 for p in odd if p % 4 == 1)
        f = np.array([math.log(6 * p) / (math.log(6 * p) + math.log(2 * p)) for p in odd])
        # Poisson-binomial by simulation
        sim1 = (rng.random((sims, len(f))) < f).sum(axis=1)
        rec["mod4"] = dict(n_odd=len(odd), n_1mod4=n1, expected_1mod4_W4=float(f.sum()),
                           expected_1mod4_naive=len(odd) / 2,
                           p_two_sided=float(min(1, 2 * min(np.mean(sim1 >= n1), np.mean(sim1 <= n1)))))
        out[name] = rec
    return out


# ---------------------------------------------------------------- M4-M5: sharper heuristic
def _g_profile(args):
    """log G_K(p) for one p, plus G without k=1; returns (logG, logG_no1, n_terms)."""
    import gmpy2
    p, K = args
    lg = 0.0
    lg1 = 0.0
    for k in range(1, K + 1):
        q = 2 * k * p + 1
        if q % 8 not in (1, 7):
            continue
        if gmpy2.is_prime(q):
            if k == 1:
                lg = -math.inf
            else:
                lg += math.log1p(-1.0 / k)
                lg1 += math.log1p(-1.0 / k)
    return lg, lg1


def _tau(n):
    from sympy import factorint
    t = 1
    for e in factorint(n).values():
        t *= e + 1
    return t


def m4_m5(primes, K=1000, pool=400, sims=20000, seed=2, workers=4):
    from scipy.optimize import minimize_scalar
    rng = np.random.default_rng(seed)
    pos = [p for p in MERSENNE if p >= 521]
    pools = []
    for p in pos:
        if p < 2_000_000:
            cand = primes[(primes >= 0.8 * p) & (primes <= 1.2 * p)]
            cand = cand[cand != p]
        else:
            # beyond the sieved range: random odd numbers in the window, keep primes
            import gmpy2
            got = set()
            while len(got) < pool:
                x = int(rng.integers(int(0.8 * p), int(1.2 * p))) | 1
                if x != p and gmpy2.is_prime(x):
                    got.add(x)
            cand = np.array(sorted(got), np.int64)
        if len(cand) > pool:
            cand = rng.choice(cand, pool, replace=False)
        pools.append(np.array(cand, np.int64))
    allp = pos + [int(x) for c in pools for x in c]
    with Pool(workers) as P_:
        prof = P_.map(_g_profile, [(int(p), K) for p in allp], chunksize=64)
    G = {p: prof[i] for i, p in enumerate(allp)}
    rows = []
    stats = {"S": [], "W4": [], "S_no1": []}
    perc = []
    null_draw = {"W4": [], "S": []}
    sdata = []
    for p, cand in zip(pos, pools):
        lw4 = np.array([math.log(w4(int(c))) for c in cand])
        lg = np.array([G[int(c)][0] for c in cand])
        lg1 = np.array([G[int(c)][1] for c in cand])
        w4p = math.log(w4(p)); gp, gp1 = G[p]
        # log-ratio of model probability to its pool mean (mean-preserving normalisation)
        def lr(v, arr):
            m = np.mean(np.exp(arr - np.max(arr[np.isfinite(arr)])))
            return v - (np.max(arr[np.isfinite(arr)]) + math.log(m))
        rW4 = lr(w4p, lw4); rS = lr(gp, lg); rS1 = lr(gp1, lg1)
        stats["W4"].append(rW4); stats["S"].append(rS); stats["S_no1"].append(rS1)
        Sp = math.log(_tau(p - 1)) / math.log(math.log(p))
        Sc = np.array([math.log(_tau(int(c) - 1)) / math.log(math.log(int(c))) for c in cand])
        pr = (np.sum(Sc < Sp) + 0.5 * np.sum(Sc == Sp)) / len(Sc)
        perc.append(pr)
        # per-pool arrays for Monte Carlo nulls
        wW4 = np.exp(lw4 - lw4.max()); wW4 /= wW4.sum()
        gg = np.exp(np.where(np.isfinite(lg), lg, -np.inf)); wS = gg / gg.sum()
        e1 = np.isfinite(lg).astype(float); wE1 = e1 / e1.sum()   # exact Euler only, otherwise W0
        rWarr = np.array([lr(v, lw4) for v in lw4])
        rSarr = np.array([lr(v, lg) if np.isfinite(v) else -np.inf for v in lg])
        rS1arr = np.array([lr(v, lg1) for v in lg1])
        prc = np.array([(np.sum(Sc < s) + 0.5 * np.sum(Sc == s)) / len(Sc) for s in Sc])
        sdata.append(dict(p=p, wW4=wW4, wS=wS, wE1=wE1, rW=rWarr, rS=rSarr, rS1=rS1arr, prc=prc,
                          Sp=Sp, Sc=Sc, lw4=lw4, lg=lg, w4p=w4p, gp=gp))
        rows.append(dict(p=p, pool=len(cand), logG=gp, logG_no1=gp1, r_S=rS, r_W4=rW4, S_tau=Sp,
                         S_percentile=float(pr), p_mod_12=p % 12))
    obs = dict(S_minus_W4=float(np.sum(stats["S"]) - np.sum(stats["W4"])),
               S=float(np.sum(stats["S"])), W4=float(np.sum(stats["W4"])),
               S_no1_minus_W4mod=float(np.sum(stats["S_no1"])),
               mean_percentile=float(np.mean(perc)))

    def mc(weight_key):
        d_SW = np.zeros(sims); d_S1 = np.zeros(sims); mp = np.zeros(sims); sS = np.zeros(sims); sW = np.zeros(sims)
        for s in sdata:
            idx = rng.choice(len(s["wW4"]), size=sims, p=s[weight_key])
            rs = s["rS"][idx]
            d_SW += rs - s["rW"][idx]
            sS += rs; sW += s["rW"][idx]
            d_S1 += s["rS1"][idx]
            mp += s["prc"][idx]
        return d_SW, d_S1, mp / len(sdata), sS, sW
    def summ(x):
        f = x[np.isfinite(x)]
        return dict(mean=float(f.mean()), sd=float(f.std()), frac_minus_inf=float(1 - len(f) / len(x)))
    n_SW, n_S1, n_mp, _, _ = mc("wW4")     # null: W4 is the truth
    e_SW, e_S1, e_mp, _, _ = mc("wE1")     # null: exact Euler (k = 1) only, no k >= 2 information
    a_SW, a_S1, a_mp, _, _ = mc("wS")      # alternative: S_K is the truth
    fin = np.isfinite(n_SW)
    res = dict(K=K, pool=pool, n_exponents=len(pos), observed=obs, rows=rows,
               null_W4=dict(S_minus_W4=summ(n_SW), p_value=float(np.mean(n_SW >= obs["S_minus_W4"])),
                            mean_percentile=float(n_mp.mean()), mean_percentile_sd=float(n_mp.std()),
                            p_percentile=float(np.mean(n_mp >= obs["mean_percentile"]))),
               null_E1=dict(S_k2plus=summ(e_S1), p_value=float(np.mean(e_S1 >= obs["S_no1_minus_W4mod"])),
                            mean_percentile=float(e_mp.mean()), mean_percentile_sd=float(e_mp.std()),
                            p_percentile=float(np.mean(e_mp >= obs["mean_percentile"]))),
               alt_S=dict(S_minus_W4=summ(a_SW), S_k2plus=summ(a_S1),
                          mean_percentile=float(a_mp.mean()), mean_percentile_sd=float(a_mp.std())),
               hist=dict(null_E1=np.histogram(e_S1, 60)[0].tolist(), null_E1_edges=np.histogram(e_S1, 60)[1].tolist(),
                         alt=np.histogram(a_S1, np.histogram(e_S1, 60)[1])[0].tolist(),
                         null_pct=np.histogram(e_mp, 50, range=(0.3, 0.8))[0].tolist(),
                         alt_pct=np.histogram(a_mp, 50, range=(0.3, 0.8))[0].tolist()))

    # conditional logit for beta on S(p) with offset W4 or S_K
    def nll(beta, off):
        tot = 0.0
        for s in sdata:
            offp = s["w4p"] if off == "W4" else s["gp"]
            offc = s["lw4"] if off == "W4" else s["lg"]
            a = np.concatenate([[offp + beta * s["Sp"]], offc + beta * s["Sc"]])
            a = a[np.isfinite(a)]
            mx = a.max()
            tot -= (offp + beta * s["Sp"]) - (mx + math.log(np.sum(np.exp(a - mx))))
        return tot
    for off in ("W4", "S"):
        r = minimize_scalar(lambda b: nll(b, off), bounds=(-5, 5), method="bounded")
        l0 = nll(0.0, off)
        from scipy.stats import chi2
        lr_ = 2 * (l0 - r.fun)
        # curvature for s.e.
        h = 1e-3
        curv = (nll(r.x + h, off) - 2 * r.fun + nll(r.x - h, off)) / h ** 2
        res[f"clogit_offset_{off}"] = dict(beta=float(r.x), se=float(1 / math.sqrt(max(curv, 1e-12))),
                                           LR=float(lr_), p=float(chi2.sf(lr_, 1)))
    res["M5b"] = m5b_decompose(pos, pools, G)
    # direct association between logG and S(p) among random primes
    allS = np.concatenate([s["Sc"] for s in sdata]); allG = np.concatenate([s["lg"] for s in sdata])
    ok = np.isfinite(allG)
    from scipy.stats import spearmanr
    rho = spearmanr(allS[ok], allG[ok])
    res["spearman_S_vs_logG"] = dict(rho=float(rho.correlation), p=float(rho.pvalue), n=int(ok.sum()))
    # residue classes mod 12: Euler kills p = 11 mod 12 with 2p+1 prime more often
    return res


def _v2(n):
    return (n & -n).bit_length() - 1


def _covariates(p):
    from sympy import factorint
    f = factorint(p - 1)
    tau = 1
    for e in f.values():
        tau *= e + 1
    odd_no3 = 1
    for q, e in f.items():
        if q not in (2, 3):
            odd_no3 *= e + 1
    return dict(S=math.log(tau) / math.log(math.log(p)), log_tau=math.log(tau), v2=float(_v2(p - 1)),
                three=float(p % 3 == 1), log_tau_rest=math.log(odd_no3), mod4_1=float(p % 4 == 1))


def m5b_decompose(pos, pools, G):
    """Exploratory (added after the pre-registration): which part of p-1 carries the tau(p-1) signal?
    Matched conditional logit, offset = W0 with Euler's exclusion (k = 1) applied exactly."""
    from scipy.optimize import minimize
    from scipy.stats import chi2
    data = []
    for p, cand in zip(pos, pools):
        members = [p] + [int(c) for c in cand]
        ok = [np.isfinite(G[m][0]) for m in members]
        cov = [_covariates(m) for m in members]
        off = [math.log(w0(m)) if o else -np.inf for m, o in zip(members, ok)]
        data.append((cov, np.array(off)))

    def fit(names):
        X = [np.array([[c[n] for n in names] for c in cov]) for cov, _ in data]

        def nll(b):
            t = 0.0
            for (cov, off), x in zip(data, X):
                a = off + x @ b
                f = np.isfinite(a)
                mx = a[f].max()
                t -= a[0] - (mx + math.log(np.sum(np.exp(a[f] - mx))))
            return t
        b0 = np.zeros(len(names))
        r = minimize(nll, b0, method="BFGS")
        l0 = nll(b0)
        se = np.sqrt(np.clip(np.diag(r.hess_inv), 0, None)) if hasattr(r, "hess_inv") else np.zeros(len(names))
        lr = 2 * (l0 - r.fun)
        return dict(vars=names, beta=r.x.tolist(), se=se.tolist(), LR=float(lr), p=float(chi2.sf(lr, len(names))),
                    loglik=float(-r.fun))
    out = {}
    for names in (["S"], ["log_tau"], ["v2"], ["mod4_1"], ["three"], ["log_tau_rest"],
                  ["v2", "three", "log_tau_rest"], ["S", "v2"], ["v2", "log_tau_rest"]):
        out["+".join(names)] = fit(names)
    # observed vs expected residue counts (Euler-exact W0 model)
    tab = {}
    for mod in (3, 4, 8, 12, 24):
        obs = {}
        exp_ = {}
        for (cov, off), p, cand in zip(data, pos, pools):
            members = [p] + [int(c) for c in cand]
            w = np.exp(off[1:] - np.nanmax(off[1:][np.isfinite(off[1:])]))
            w[~np.isfinite(off[1:])] = 0
            w = w / w.sum()
            for m, wi in zip(members[1:], w):
                exp_[m % mod] = exp_.get(m % mod, 0.0) + wi
            obs[p % mod] = obs.get(p % mod, 0) + 1
        keys = sorted(set(exp_) | set(obs))
        c2 = sum((obs.get(k, 0) - exp_.get(k, 0)) ** 2 / exp_[k] for k in keys if exp_.get(k, 0) > 0)
        tab[str(mod)] = dict(residues=keys, observed=[obs.get(k, 0) for k in keys],
                             expected=[exp_.get(k, 0.0) for k in keys], chi2=float(c2),
                             dof=len(keys) - 1, p=float(chi2.sf(c2, len(keys) - 1)))
    out["residues"] = tab
    return out


# ---------------------------------------------------------------- W1: Wagstaff primes (2^p+1)/3
def _wag(p):
    import gmpy2
    n = (gmpy2.mpz(2) ** p + 1) // 3
    return p, bool(gmpy2.is_prime(n, 2))


def w1_wagstaff(limit=12500, workers=4):
    """Own PRP scan of (2^p+1)/3 for odd primes p < limit; rate per doubling vs e^gamma."""
    from scipy.stats import poisson
    ps = [int(p) for p in _primes_upto(limit) if p > 2]
    with Pool(workers) as P_:
        r = P_.map(_wag, ps[::-1], chunksize=4)
    ex = sorted(p for p, ok in r if ok)
    lo = 100
    big = [p for p in ex if p >= lo]
    dx = math.log2(limit) - math.log2(lo)
    pr = np.array([p for p in ps if p >= lo], float)
    e = float(np.sum(EG * np.log2(2 * pr) / pr))
    lo_ci, hi_ci = poisson_ci(len(big))
    return dict(limit=limit, exponents=ex, n_from_100=len(big), log2_span=dx, rate=len(big) / dx,
                rate_ci=[lo_ci / dx, hi_ci / dx], expected_W0=e,
                p_two_sided=float(min(1, 2 * min(poisson.cdf(len(big), e), poisson.sf(len(big) - 1, e)))))


# ---------------------------------------------------------------- M6: Mersenne factor law
def m6_mersenne_factors(p_lo, p_hi, K, qmax=(1 << 32) - 1):
    import numba as nb

    @nb.njit(cache=False)
    def inv(a, m):
        g0, g1, x0, x1 = m, a % m, 0, 1
        while g1:
            qq = g0 // g1
            g0, g1 = g1, g0 - qq * g1
            x0, x1 = x1, x0 - qq * x1
        return x0 % m

    @nb.njit(parallel=True, cache=False)
    def scan(ps, K, small, qmax, nb_):
        n = len(ps)
        obs = np.zeros((n, nb_), np.int64)
        exp_ = np.zeros((n, nb_), np.float64)
        nq = np.zeros((n, nb_), np.int64)
        bad = np.zeros(n, np.int64)
        for i in nb.prange(n):
            p = ps[i]
            Kp = min(K, (qmax - 1) // (2 * p))
            comp = np.zeros(Kp + 1, np.bool_)
            for r in small:
                if r == p:
                    continue
                if r * r > 2 * Kp * p + 1:
                    break
                k0 = (r - inv((2 * p) % r, r)) % r
                if k0 == 0:
                    k0 = r
                k = k0
                if 2 * k * p + 1 == r:
                    k += r
                while k <= Kp:
                    comp[k] = True
                    k += r
            for k in range(1, Kp + 1):
                if comp[k]:
                    continue
                q = 2 * k * p + 1
                b = 0
                kk = k
                while kk >= 10:
                    kk //= 10
                    b += 1
                m8 = q % 8
                # 2^p mod q
                res = 1
                base = 2 % q
                e = p
                while e:
                    if e & 1:
                        res = (res * base) % q
                    base = (base * base) % q
                    e >>= 1
                if m8 == 1 or m8 == 7:
                    exp_[i, b] += 1.0 / k
                    nq[i, b] += 1
                    if res == 1:
                        obs[i, b] += 1
                elif res == 1:
                    bad[i] += 1
        return obs, exp_, nq, bad

    from .sieve import primes_between
    ps = primes_between(p_lo, p_hi).astype(np.int64)
    small = primes_between(3, 70000).astype(np.int64)
    nbins = int(math.log10(K)) + 1
    obs, ex, nq, bad = scan(ps, K, small, np.int64(qmax), nbins)
    O = obs.sum(0); E = ex.sum(0)
    return dict(p_range=[p_lo, p_hi], n_p=int(len(ps)), K=K, qmax=int(qmax),
                bins=[f"{10**b}-{10**(b+1)-1}" for b in range(nbins)],
                observed=O.tolist(), expected=E.tolist(), candidates=nq.sum(0).tolist(),
                total_observed=int(O.sum()), total_expected=float(E.sum()),
                ratio=float(O.sum() / E.sum()), z=float((O.sum() - E.sum()) / math.sqrt(E.sum())),
                bin_z=[float((o - e) / math.sqrt(e)) if e > 0 else 0.0 for o, e in zip(O, E)],
                wrong_residue_divisors=int(bad.sum()),
                frac_p_with_factor=float(np.mean(obs.sum(1) > 0)))


# ---------------------------------------------------------------- F1: Fermat factor law
KBINS = [(1, 10), (10, 100), (100, 1000), (1000, 10**9)]


def _fermat_n(args):
    import gmpy2
    n, K, small = args
    two_n = 1 << n
    ks = np.arange(1, K, 2, dtype=np.int64)
    ok = np.ones(len(ks), bool)
    for r in small:
        # k*2^n + 1 = 0 mod r  <=>  k = -(2^n)^-1 mod r
        k0 = (-pow(two_n % r, -1, r)) % r
        # odd k congruent to k0 mod r: index i with ks[i] = 2i+1
        # 2i+1 = k0 mod r  <=> i = (k0-1)*inv2 mod r
        i0 = ((k0 - 1) * ((r + 1) // 2)) % r
        keep = -1
        if two_n < r and (r - 1) % two_n == 0 and ((r - 1) // two_n) % 2 == 1:
            keep = ((r - 1) // two_n - 1) // 2          # do not strike r itself
        was = ok[keep] if keep >= 0 and keep < len(ok) else None
        ok[i0::r] = False
        if was is not None:
            ok[keep] = was
    found = []   # (k, n, m)
    s_exp = 0.0
    s_bin = [0.0] * len(KBINS)
    n_primes = 0
    for k in ks[ok]:
        k = int(k)
        p = gmpy2.mpz(k) * two_n + 1
        if not gmpy2.is_prime(p, 30):
            continue
        n_primes += 1
        s_exp += 1.0 / k
        for bi, (lo, hi) in enumerate(KBINS):
            if lo <= k < hi:
                s_bin[bi] += 1.0 / k
        z = gmpy2.mpz(2)
        for j in range(n):
            if z == p - 1:
                found.append((k, n, j))
                break
            z = z * z % p
    return n, n_primes, s_exp, found, s_bin


def f1_fermat(K=8192, N=600, workers=4):
    from .sieve import primes_between
    small = [int(r) for r in primes_between(3, 3000)]
    with Pool(workers) as P_:
        res = P_.map(_fermat_n, [(n, K, small) for n in range(3, N + 1)], chunksize=4)
    found = [f for r in res for f in r[3]]
    E = sum(r[2] for r in res)
    npr = sum(r[1] for r in res)
    d = np.array([n - m - 2 for (k, n, m) in found])
    maxd = 8
    obs_d = [int(np.sum(d == i)) for i in range(maxd)] + [int(np.sum(d >= maxd))]
    tot = len(found)
    exp_d = [tot * 0.5 ** (i + 1) for i in range(maxd)] + [tot * 0.5 ** maxd]
    from scipy.stats import chi2, poisson
    # pool tail bins with expected < 5
    O, Ex = [], []
    acc_o = acc_e = 0
    for o, e in zip(obs_d, exp_d):
        acc_o += o; acc_e += e
        if acc_e >= 5:
            O.append(acc_o); Ex.append(acc_e); acc_o = acc_e = 0
    if acc_e > 0:
        O[-1] += acc_o; Ex[-1] += acc_e
    c2 = float(sum((o - e) ** 2 / e for o, e in zip(O, Ex)))
    by_k = {}
    for bi, (lo, hi) in enumerate(KBINS):
        o = sum(1 for (k, n, m) in found if lo <= k < hi)
        e = sum(r[4][bi] for r in res)
        by_k[f"{lo}-{min(hi, K) - 1}"] = dict(observed=o, expected=e, z=(o - e) / math.sqrt(e) if e > 0 else 0.0)
    no_fp = [f for f in found if not (f[0] == 1)]
    return dict(K=K, N=N, n_primes=npr, expected=E, observed=tot,
                p_two_sided=float(min(1, 2 * min(poisson.cdf(tot, E), poisson.sf(tot - 1, E)))),
                z=float((tot - E) / math.sqrt(E)),
                found=[dict(k=k, n=n, m=m, p=f"{k}*2^{n}+1") for (k, n, m) in sorted(found, key=lambda t: (t[2], t[0]))],
                excess=dict(observed=obs_d, expected=exp_d, chi2=c2, dof=len(O) - 1,
                            p=float(chi2.sf(c2, max(len(O) - 1, 1)))),
                by_k=by_k, observed_excluding_k1=len(no_fp),
                n_k1_primes=sum(1 for f in found if f[0] == 1))


def f1_expected_by_k(K, N, workers=4):
    return None


# ---------------------------------------------------------------- F2
def f2_fermat_primes():
    rows = []
    tot_sieve = 0.0
    tot_bc = 0.0
    for m in range(33, 200):
        if m in FERMAT_KNOWN_FACTOR_GE33:
            continue
        lb = math.log2(KELLER_FLOOR_K) + m + 2 if m <= 42 else m + 2   # no search assumed past F42
        ps = EG * lb / 2.0 ** m
        pbc = 4 / 2.0 ** m
        tot_sieve += ps; tot_bc += pbc
        if m <= 45:
            rows.append(dict(m=m, log2_B=lb, P_sieve=ps, P_boklan_conway=pbc))
    prior5_32 = sum(EG * (m + 2) / 2.0 ** m for m in range(5, 33))
    return dict(rows=rows, expected_new_sieve=tot_sieve, expected_new_boklan_conway_bound=tot_bc,
                ratio=tot_sieve / tot_bc,
                prior_expected_F5_F32=prior5_32, prob_all_F5_F32_composite=math.exp(-prior5_32),
                prior_P_by_m={m: min(1.0, EG * (m + 2) / 2.0 ** m) for m in range(0, 8)},
                note="sieve heuristic: P(F_m prime | no factor below B) = e^gamma log2(B) / 2^m; "
                     "B floor from Keller's 2001 limits for m <= 42, Lucas bound 2^(m+2) beyond (an over-estimate).")


# ---------------------------------------------------------------- driver
def run(out, quick=False, workers=4):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = dict(study="U1 Mersenne and Fermat prime heuristics", started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             quick=quick, mersenne_exponents=MERSENNE, verified_below=VERIFIED, tested_once_below=TESTED_ONCE)
    # Lucas-Lehmer check of the low end of the list
    ll_lim = 1300 if quick else 5000
    pr = _primes_upto(ll_lim)
    found = [int(p) for p in pr if lucas_lehmer(int(p))]
    R["lucas_lehmer"] = dict(upto=ll_lim, found=found, agrees=found == [p for p in MERSENNE if p <= ll_lim])
    print("LL", R["lucas_lehmer"]["agrees"], round(time.time() - t0, 1)); t0 = time.time()
    primes = _primes_upto(2_000_000 if quick else TESTED_ONCE)
    if quick:
        R["M1_M3"] = {"skipped": "quick"}
    else:
        R["M1_M3"] = m1_m3(primes)
    print("M1-M3", round(time.time() - t0, 1)); t0 = time.time()
    if not quick:
        R["M4_M5"] = m4_m5(primes, K=1000, pool=400, workers=workers)
    else:
        R["M4_M5"] = {"skipped": "quick"}
    print("M4-M5", round(time.time() - t0, 1)); t0 = time.time()
    R["M6"] = m6_mersenne_factors(1000, 3000 if quick else 100_000, 1 << 16 if quick else 1 << 20)
    print("M6", round(time.time() - t0, 1)); t0 = time.time()
    R["F1"] = f1_fermat(K=512 if quick else 8192, N=120 if quick else 600, workers=workers)
    print("F1", round(time.time() - t0, 1)); t0 = time.time()
    R["F2"] = f2_fermat_primes()
    R["W1"] = w1_wagstaff(3000 if quick else 12500, workers=workers)
    print("W1", round(time.time() - t0, 1)); t0 = time.time()
    # predictions under W0 (rate e^gamma per doubling of p) beyond the tested-once limit
    R["predictions"] = {f"{lo:.3g}-{hi:.3g}": dict(lo=lo, hi=hi, expected=EG * math.log2(hi / lo),
                                                   p_at_least_one=1 - math.exp(-EG * math.log2(hi / lo)))
                        for lo, hi in [(TESTED_ONCE, 2e8), (TESTED_ONCE, 1e9), (1e9, 1e10), (TESTED_ONCE, 3.32e9)]}
    R["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(out, "mersenne_fermat.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    return R
