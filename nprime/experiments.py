"""Phase 1 tests of the proposal's hypotheses H2-H6 (H1 is the harness).

Each function returns a plain dict of results (saved to results/*.json) and,
where useful, arrays for the figure code in ``nprime.figures``.
Methods: number theory (Bateman-Horn), physics (structure factor, random
matrix theory), statistics (KS, chi-square, likelihood ratio) and ML.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange
from scipy import stats

from .sieve import primes_between, is_prime_array, simple_sieve


# ---------------------------------------------------------------- H2 ------
@njit(cache=True)
def _powmod_small(b, e, m):
    r = 1
    b %= m
    while e:
        if e & 1:
            r = r * b % m
        b = b * b % m
        e >>= 1
    return r


@njit(cache=True)
def bh_constant(a, b, c, ps):
    """Bateman-Horn constant C(f) for f(n) = a n^2 + b n + c, product over ps."""
    disc = b * b - 4 * a * c
    C = 1.0
    for p in ps:
        if p == 2:
            w = 0
            for n in range(2):
                if (a * n * n + b * n + c) % 2 == 0:
                    w += 1
        elif a % p == 0:
            w = 1 if b % p != 0 else (p if c % p == 0 else 0)
        else:
            d = disc % p
            if d == 0:
                w = 1
            else:
                w = 2 if _powmod_small(d, (p - 1) // 2, p) == 1 else 0
        C *= (1.0 - w / p) / (1.0 - 1.0 / p)
    return C


@njit(parallel=True, cache=True)
def _diag_counts(A, B, Cc, K):
    out = np.zeros(A.shape[0], np.int64)
    for i in prange(A.shape[0]):
        c = 0
        for n in range(1, K + 1):
            v = A[i] * n * n + B[i] * n + Cc[i]
            if v > 1:
                from_ = v
                # inline primality via trial wheel is too slow; use MR
                c += 1 if _mr(from_) else 0
        out[i] = c
    return out


from .sieve import is_prime_u63 as _mr  # noqa: E402


def h2_ulam_diagonals(n_diag=1000, K=50_000, seed=1, pmax=200_000):
    """Observed prime counts on quadratic Ulam diagonals 4n^2+bn+c (n<=K,
    values up to ~1e10) vs the Bateman-Horn prediction."""
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n_diag:
        b = int(rng.integers(-400, 401))
        c = int(rng.integers(1, 200_000))
        disc = b * b - 16 * c
        if disc >= 0 and math.isqrt(disc) ** 2 == disc:
            continue
        if math.gcd(math.gcd(4, b), c) > 1:
            continue
        if (4 + b + c) % 2 == 0 and (16 + 2 * b + c) % 2 == 0:
            continue  # always even
        rows.append((4, b, c))
    famous = [(1, 1, 41), (4, 2, 41), (4, 170, 1847), (2, 0, 29), (4, 0, 1)]
    rows = famous + rows
    A = np.array([r[0] for r in rows], np.int64)
    B = np.array([r[1] for r in rows], np.int64)
    Cc = np.array([r[2] for r in rows], np.int64)
    t = time.perf_counter()
    obs = _diag_counts(A, B, Cc, K)
    ps = simple_sieve(pmax)
    ns = np.arange(1, K + 1, dtype=np.float64)
    pred = np.empty(len(rows))
    consts = np.empty(len(rows))
    for i, (a, b, c) in enumerate(rows):
        Cf = bh_constant(a, b, c, ps)
        v = a * ns * ns + b * ns + c
        integ = np.sum(1.0 / np.log(np.maximum(v, 3.0)))
        consts[i] = Cf
        pred[i] = Cf * integ
    dt = time.perf_counter() - t
    r = float(np.corrcoef(obs, pred)[0, 1])
    rel = (obs - pred) / pred
    return dict(n_diagonals=len(rows), K=K, max_value=int((A * K * K + B * K + Cc).max()),
                pearson_r=r, median_abs_rel_err=float(np.median(np.abs(rel))),
                passes=r > 0.95, seconds=dt,
                famous=[dict(f=f"{a}n^2+{b}n+{c}", observed=int(o), predicted=float(p), C=float(cf))
                        for (a, b, c), o, p, cf in zip(famous, obs[:5], pred[:5], consts[:5])]), \
        dict(obs=obs, pred=pred, C=consts)


# ---------------------------------------------------------------- H3 ------
def h3_polar_arms(X=300_000, bins=7100, B=71):
    """Is the angular distribution of primes in the (p, p) polar plot fully
    explained by residue classes? Null model: integers coprime to every prime
    <= B, weighted by 1/ln n (Cramér's model with small-prime divisibility).
    Tests: chi-square of prime angles vs the null; and the same test for the
    plain 1/ln n model without residues (should fail strongly)."""
    p = primes_between(B + 1, X)
    ang_p = np.mod(p.astype(np.float64), 2 * np.pi)
    hp, edges = np.histogram(ang_p, bins=bins, range=(0, 2 * np.pi))
    n = np.arange(B + 1, X, dtype=np.int64)
    keep = np.ones(n.size, bool)
    for q in simple_sieve(B):
        keep &= (n % q) != 0
    nn = n[keep]
    w = 1.0 / np.log(nn.astype(np.float64))
    hn, _ = np.histogram(np.mod(nn.astype(np.float64), 2 * np.pi), bins=bins, range=(0, 2 * np.pi), weights=w)
    exp_res = hn / hn.sum() * hp.sum()
    wa = 1.0 / np.log(n.astype(np.float64))
    ha, _ = np.histogram(np.mod(n.astype(np.float64), 2 * np.pi), bins=bins, range=(0, 2 * np.pi), weights=wa)
    exp_all = ha / ha.sum() * hp.sum()
    m = exp_res > 0
    chi_res = float(((hp[m] - exp_res[m]) ** 2 / exp_res[m]).sum())
    primes_in_empty_bins = int(hp[~m].sum())  # must be 0 if H3 holds
    m2 = exp_all > 0
    chi_all = float(((hp[m2] - exp_all[m2]) ** 2 / exp_all[m2]).sum())
    dof = int(m.sum()) - 1
    return dict(X=X, primes=int(p.size), bins=bins, residue_bound=B,
                chi2_residue_null=chi_res, p_residue_null=float(stats.chi2.sf(chi_res, dof)),
                chi2_uniform_null=chi_all, p_uniform_null=float(stats.chi2.sf(chi_all, dof)),
                dof=dof, empty_bins=int((~m).sum()), primes_in_empty_bins=primes_in_empty_bins,
                passes=bool(stats.chi2.sf(chi_res, dof) > 0.01 and primes_in_empty_bins == 0)), \
        dict(hp=hp, exp_res=exp_res, exp_all=exp_all, edges=edges)


# ---------------------------------------------------------------- H4 ------
def h4_gaps(window=2_000_000, ks=(5, 6, 7, 8, 9, 10)):
    """KS distance between normalised gaps g/ln p and Exp(1), in a window just
    above 10^k; plus last-digit transition matrix (Lemke Oliver-Sound)."""
    ks_rows = []
    for k in ks:
        lo = 10**k
        p = primes_between(lo, lo + window * (k if k > 7 else 1))
        g = np.diff(p) / np.log(p[:-1].astype(np.float64))
        d, pv = stats.kstest(g, "expon")
        # Cramér with small-prime structure: gaps are even; compare against
        # the discrete model 2*Geom on even gaps for a fairer distance too
        ks_rows.append(dict(k=k, n_gaps=int(g.size), mean=float(g.mean()), ks_D=float(d)))
    # Lemke Oliver-Soundararajan: consecutive last digits up to 10^9
    M = np.zeros((4, 4), np.int64)
    idx = {1: 0, 3: 1, 7: 2, 9: 3}
    lo = 7
    step = 10**8
    prev_last = None
    while lo < 10**9:
        p = primes_between(lo, min(lo + step, 10**9))
        d = (p % 10).astype(np.int64)
        lut = np.full(10, -1)
        for a, i in idx.items():
            lut[a] = i
        e = lut[d]
        if prev_last is not None:
            M[prev_last, e[0]] += 1
        np.add.at(M, (e[:-1], e[1:]), 1)
        prev_last = e[-1]
        lo += step
    frac = M / M.sum()
    repeat_share = float(np.trace(M) / M.sum())
    Ds = [r["ks_D"] for r in ks_rows]
    return dict(ks=ks_rows, ks_decreasing=bool(all(np.diff(Ds) < 0.002)),
                last_digit_pairs=M.tolist(), pair_fraction=frac.tolist(),
                repeat_share=repeat_share, repeat_share_if_independent=0.25,
                note="LOS second-order comparison deferred to phase 2")


# ---------------------------------------------------------------- H5 ------
def unfold(gammas):
    T = np.asarray(gammas)
    N = T / (2 * np.pi) * np.log(T / (2 * np.pi * np.e)) + 7 / 8
    return N


def h5_zero_spacings(gammas):
    u = unfold(gammas)
    s = np.diff(u)
    s = s / s.mean()
    s = s[s > 0]
    ll = {
        "GUE": float(np.sum(np.log(32 / np.pi**2 * s**2) - 4 * s**2 / np.pi)),
        "GOE": float(np.sum(np.log(np.pi / 2 * s) - np.pi * s**2 / 4)),
        "Poisson": float(np.sum(-s)),
    }
    best = max(ll, key=ll.get)
    # pair correlation (Montgomery): histogram of all differences < 3
    diffs = []
    for k in range(1, 12):
        d = u[k:] - u[:-k]
        diffs.append(d[d < 3])
    diffs = np.concatenate(diffs)
    return dict(n_zeros=int(len(gammas)), loglik=ll, best=best,
                lr_GUE_vs_GOE=ll["GUE"] - ll["GOE"], lr_GUE_vs_Poisson=ll["GUE"] - ll["Poisson"],
                passes=best == "GUE", note="first 1.2e4 zeros here; 1e5 planned"), \
        dict(s=s, diffs=diffs, n=len(u))


# ------------------------------------------------- physics: S(k) ----------
def structure_factor(lo=10**8, L=1 << 22, kmax_q=12):
    """Scattering intensity of the prime indicator on [lo, lo+L) (Torquato et
    al. 2018): S(k) = |sum_p exp(2 pi i k p)|^2 / N. Bragg-like peaks sit at
    k = a/q for small q; we report the heights of the q <= kmax_q peaks."""
    p = primes_between(lo, lo + L)
    ind = np.zeros(L, np.float64)
    ind[p - lo] = 1.0
    F = np.fft.rfft(ind - ind.mean())
    S = (np.abs(F) ** 2) / p.size
    k = np.fft.rfftfreq(L)
    peaks = []
    for q in range(2, kmax_q + 1):
        for a in range(1, q):
            if math.gcd(a, q) == 1 and a / q <= 0.5:
                i = int(round(a / q * L))
                peaks.append(dict(k=f"{a}/{q}", S=float(S[i])))
    peaks.sort(key=lambda d: -d["S"])
    return dict(lo=lo, L=L, n_primes=int(p.size), median_S=float(np.median(S)),
                top_peaks=peaks[:12]), dict(k=k, S=S)


# ---------------------------------------------------------------- H6 ------
def h6_ml(train=(10**6, 3 * 10**6), test=(10**9, 10**9 + 2 * 10**6), bits=34, seed=0, coprime_to=210):
    """Can models trained on raw binary digits beat a residue-only baseline on
    a higher, held-out range? Restrict to n coprime to 210 so the trivial
    divisibility signal is removed and only 'deep' structure is left."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import roc_auc_score

    def make(a, b):
        n = np.arange(a, b, dtype=np.int64)
        n = n[np.gcd(n, coprime_to) == 1]
        y = is_prime_array(n).astype(np.int8)
        Xb = ((n[:, None] >> np.arange(bits)) & 1).astype(np.float32)
        smallp = [11, 13, 17, 19, 23, 29, 31, 37]
        Xr = np.concatenate([np.eye(q, dtype=np.float32)[n % q] for q in smallp], axis=1)
        return n, y, Xb, Xr

    _, ytr, Xbtr, Xrtr = make(*train)
    _, yte, Xbte, Xrte = make(*test)
    res = {"train_range": list(train), "test_range": list(test), "coprime_to": coprime_to,
           "n_train": int(ytr.size), "n_test": int(yte.size),
           "base_rate_train": float(ytr.mean()), "base_rate_test": float(yte.mean())}
    rng = np.random.default_rng(seed)
    models = {
        "residues_logreg": (LogisticRegression(max_iter=500, solver="liblinear"), Xrtr, Xrte),
        "bits_logreg": (LogisticRegression(max_iter=500, solver="liblinear"), Xbtr, Xbte),
        "bits_gbm": (HistGradientBoostingClassifier(max_iter=200), Xbtr, Xbte),
        "bits_mlp": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=25, early_stopping=True, random_state=seed), Xbtr, Xbte),
    }
    for name, (m, Xtr, Xte) in models.items():
        t = time.perf_counter()
        sub = rng.choice(Xtr.shape[0], size=min(Xtr.shape[0], 120_000), replace=False)
        m.fit(Xtr[sub], ytr[sub])
        pr = m.predict_proba(Xte)[:, 1]
        res[name] = {"auc_test": float(roc_auc_score(yte, pr)),
                     "auc_train": float(roc_auc_score(ytr[sub], m.predict_proba(Xtr[sub])[:, 1])),
                     "seconds": time.perf_counter() - t}
    best_bits = max(res[k]["auc_test"] for k in ("bits_logreg", "bits_gbm", "bits_mlp"))
    res["passes"] = bool(best_bits <= res["residues_logreg"]["auc_test"] + 0.01)
    return res


# ============================================================ phase 2a ====
def goldbach_comet(N=2_000_000):
    """r(2n) = number of ways to write 2n = p + q with primes p <= q, for all
    even 2n <= N (FFT convolution), against the Hardy-Littlewood prediction
    r(2n) ~ C2 * prod_{p | n, p > 2} (p-1)/(p-2) * int_2^{2n-2} dt / (ln t ln(2n - t))."""
    p = primes_between(0, N + 1)
    ind = np.zeros(N + 1)
    ind[p] = 1.0
    L = 1 << int(np.ceil(np.log2(2 * N + 2)))
    F = np.fft.rfft(ind, L)
    conv = np.rint(np.fft.irfft(F * F, L)[: N + 1]).astype(np.int64)
    sq = np.zeros(N + 1, np.int64)
    sq[2 * p[2 * p <= N]] = 1
    r = (conv + sq) // 2  # unordered pairs p <= q
    evens = np.arange(4, N + 1, 2)
    rv = r[evens]
    C2 = 0.6601618158468696
    # singular series factor via smallest-prime-factor sieve
    spf = np.zeros(N // 2 + 1, np.int64)
    for q in simple_sieve(int(np.sqrt(N // 2)) + 1):
        m = spf[q * q:: q]
        m[m == 0] = q
        spf[q * q:: q] = m
    sample = evens[:: max(1, evens.size // 4000)]
    pred = np.empty(sample.size)
    for i, e in enumerate(sample):
        n = e // 2
        fac = 1.0
        m = n
        while m % 2 == 0:
            m //= 2
        while m > 1:
            q = spf[m] if spf[m] else m
            fac *= (q - 1) / (q - 2)
            while m % q == 0:
                m //= q
        t = np.linspace(2, e - 2, 400)
        integ = np.trapezoid(1.0 / (np.log(t) * np.log(e - t)), t)
        pred[i] = C2 * fac * integ
    obs = r[sample]
    ratio = obs[sample > 1000] / pred[sample > 1000]
    zero = evens[rv == 0]
    return dict(N=N, min_r_above_4=int(rv[evens > 4].min()), counterexamples=int(zero.size),
                ratio_mean=float(ratio.mean()), ratio_sd=float(ratio.std()),
                n_sampled=int(sample.size)), dict(evens=evens, r=rv, sample=sample, pred=pred, obs=obs)


def h3_permutation(X=300_000, bins=7100, B=71, draws=500, seed=3):
    """Monte Carlo calibration of the H3 chi-square. Null model: every integer
    n in (B, X) coprime to all primes <= B is 'prime' independently with
    probability c / ln n (c set so the expected total equals the true count).
    This keeps the residue structure and Bernoulli (not Poisson) variance, so
    it is the fair reference for the primes' chi-square."""
    res, d = h3_polar_arms(X, bins, B)
    rng = np.random.default_rng(seed)
    n = np.arange(B + 1, X, dtype=np.int64)
    keep = np.ones(n.size, bool)
    for q in simple_sieve(B):
        keep &= (n % q) != 0
    nn = n[keep]
    w = 1.0 / np.log(nn.astype(np.float64))
    prob = w * (d["hp"].sum() / w.sum())
    binidx = np.minimum((np.mod(nn.astype(np.float64), 2 * np.pi) / (2 * np.pi) * bins).astype(np.int64), bins - 1)
    e = d["exp_res"]
    m = e > 0
    sims = np.empty(draws)
    for i in range(draws):
        pick = rng.random(nn.size) < prob
        h = np.bincount(binidx[pick], minlength=bins).astype(float)
        sims[i] = (((h[m] - e[m]) ** 2) / e[m]).sum()
    obs = res["chi2_residue_null"]
    pl, pu = float((sims <= obs).mean()), float((sims >= obs).mean())
    return dict(observed_chi2=obs, sim_mean=float(sims.mean()), sim_sd=float(sims.std()),
                mean_eligible_prob=float(prob.mean()), p_lower=pl, p_upper=pu, draws=draws,
                verdict="consistent with the residue model (two-sided p = %.3f)" % (2 * min(pl, pu))
                if min(pl, pu) > 0.005 else "primes deviate from the residue model"), sims


def h4_cramer_granville(lo=10**9, W=20_000_000, y=13, seed=5):
    """Compare the normalised gaps of the real primes near lo with (a) Exp(1),
    (b) Cramér's model (each n prime with prob 1/ln n) and (c) Granville's
    refinement (only n coprime to y# eligible, prob (y#/phi(y#)) / ln n)."""
    rng = np.random.default_rng(seed)
    p = primes_between(lo, lo + W)
    n = np.arange(lo, lo + W, dtype=np.int64)
    ln = np.log(n.astype(np.float64))
    cram = n[rng.random(n.size) < 1.0 / ln]
    P = 1
    phi = 1
    for q in simple_sieve(y):
        P *= int(q)
        phi *= int(q) - 1
    cop = np.gcd(n, P) == 1
    gran = n[cop & (rng.random(n.size) < (P / phi) / ln)]

    def norm_gaps(a):
        return np.diff(a) / np.log(a[:-1].astype(np.float64))
    gp, gc, gg = norm_gaps(p), norm_gaps(cram), norm_gaps(gran)
    out = dict(window=[lo, lo + W], y=y, n_primes=int(p.size))
    out["ks_primes_vs_exp"] = float(stats.kstest(gp, "expon").statistic)
    out["ks_primes_vs_cramer"] = float(stats.ks_2samp(gp, gc).statistic)
    out["ks_primes_vs_granville"] = float(stats.ks_2samp(gp, gg).statistic)
    out["ks_cramer_vs_exp"] = float(stats.kstest(gc, "expon").statistic)
    # share of gaps that are multiples of 6 (a Granville-type effect Cramér lacks)
    for name, a in (("primes", p), ("cramer", cram), ("granville", gran)):
        g = np.diff(a)
        out[f"share_gap_mult6_{name}"] = float((g % 6 == 0).mean())
        out[f"share_gap_2_{name}"] = float((g == 2).mean())
    return out, dict(gp=gp, gc=gc, gg=gg)


def gaussian_primes(R=600):
    """Gaussian integers a+bi with |a|,|b| <= R that are Gaussian primes."""
    a = np.arange(-R, R + 1)
    A, B = np.meshgrid(a, a)
    N = A * A + B * B
    isp = np.zeros(2 * R * R + 1, bool)
    isp[primes_between(0, 2 * R * R + 1)] = True
    axis = ((A == 0) | (B == 0))
    other = np.abs(A + B)  # on an axis, |a| or |b|
    g = np.where(axis, isp[other] & (other % 4 == 3), isp[N])
    return g
