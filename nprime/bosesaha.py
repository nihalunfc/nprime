"""Study B1: Bose and Saha counting in the integers.

Euler's product  zeta(s) = prod_p (1 - p^-s)^-1  is the grand partition function of an ideal Bose gas
whose single-particle levels are the primes with energies log p (the primon gas of Julia, Spector,
Bakas-Bowick). This module tests what that reading predicts on real integers:

  B1  canonical occupancy: in n <= x the mean exponent of p tends to 1/(p-1), the Bose-Einstein law
      at beta = 1 (the Hagedorn point of the gas).
  B2  condensation: among n <= x with Omega(n) = k, once k > 2 log log x every extra prime factor goes
      into the ground level p = 2. Writing n = 2^a m (m odd), the map n -> m is a bijection
          {n <= x : Omega(n) = k}  <->  {m odd : m / 2^Omega(m) <= x / 2^k,  Omega(m) <= k},
      so the odd part is a Bose gas with energies log(p/2): the chemical potential is pinned at the
      ground-state energy log 2. Mean exponent of an odd prime p -> 2/(p-2) (the BE law with fugacity 2),
      and the whole conditional law depends on x and k only through Y = x / 2^k (data collapse).
  B3  Fermi side: squarefree n <= x with omega(n) = k fill the smallest primes like a Fermi sea;
      P(p | n) is fitted with a Fermi-Dirac law 1 / ((p / e^mu)^beta + 1).
  S1  Saha ladder of the integers: N_{k+1}(x) / N_k(x) runs from the Poisson ratio ~ L/k (L = log log x)
      to the Boltzmann factor 1/2 of the ground level; the cross-over is where L/k = 1/2, i.e. k = 2L.
  S2  NIST ionisation energies (5,847 values, all elements and ions; via the mendeleev package, which
      takes them from NIST ASD): permutation tests for any prime-Z or prime-stage signal.

Everything is computed from an exact segmented factorisation; nothing is stored in the repository.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from numba import njit, prange

KMAX = 64          # Omega(n) <= log2(1e12) < 40
NP = 25            # track the first 25 primes (2..97) individually
EMAX = 48


def _sieve(n):
    s = np.ones(n + 1, bool); s[:2] = False
    for i in range(2, math.isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0].astype(np.int64)


@njit(cache=True)
def _segment(lo, hi, primes, KMAX, NP, EMAX):
    """Factor every n in [lo, hi) with the primes <= sqrt(hi). Returns accumulators."""
    L = hi - lo
    rem = np.empty(L, np.int64)
    om = np.zeros(L, np.int16)
    w = np.zeros(L, np.int16)
    sq = np.ones(L, np.bool_)
    nu = np.zeros((NP, L), np.int16)
    for i in range(L):
        rem[i] = lo + i
    for t in range(primes.shape[0]):
        p = primes[t]
        if p * p >= hi:
            break
        start = ((lo + p - 1) // p) * p
        for n in range(start, hi, p):
            i = n - lo
            r = rem[i]
            e = 0
            while r % p == 0:
                r //= p
                e += 1
            rem[i] = r
            om[i] += e
            w[i] += 1
            if e > 1:
                sq[i] = False
            if t < NP:
                nu[t, i] = e
    cntO = np.zeros(KMAX, np.int64)            # N_k : Omega = k
    sumnu = np.zeros((KMAX, NP), np.int64)      # sum of nu_p over Omega = k
    sumnu2 = np.zeros((KMAX, NP), np.int64)
    h2 = np.zeros((KMAX, EMAX), np.int64)       # law of nu_2 given Omega = k
    hj = np.zeros((KMAX, KMAX), np.int64)       # law of Omega(odd part) given Omega = k
    cntS = np.zeros(KMAX, np.int64)             # squarefree with omega = k
    occS = np.zeros((KMAX, NP), np.int64)       # p | n among squarefree, omega = k
    cntW = np.zeros(KMAX, np.int64)             # omega = k (all n)
    for i in range(L):
        n = lo + i
        if n < 2:
            continue
        o = om[i]
        ww = w[i]
        if rem[i] > 1:
            o += 1
            ww += 1
        cntO[o] += 1
        cntW[ww] += 1
        a = nu[0, i]
        h2[o, min(a, EMAX - 1)] += 1
        hj[o, o - a] += 1
        for t in range(NP):
            v = nu[t, i]
            sumnu[o, t] += v
            sumnu2[o, t] += v * v
        if sq[i]:
            cntS[ww] += 1
            for t in range(NP):
                if nu[t, i] > 0:
                    occS[ww, t] += 1
    return cntO, sumnu, sumnu2, h2, hj, cntS, occS, cntW


@njit(parallel=True, cache=True)
def _run(x, seg, primes, KMAX, NP, EMAX):
    nseg = (x + seg - 1) // seg
    cntO = np.zeros((nseg, KMAX), np.int64)
    sumnu = np.zeros((nseg, KMAX, NP), np.int64)
    sumnu2 = np.zeros((nseg, KMAX, NP), np.int64)
    h2 = np.zeros((nseg, KMAX, EMAX), np.int64)
    hj = np.zeros((nseg, KMAX, KMAX), np.int64)
    cntS = np.zeros((nseg, KMAX), np.int64)
    occS = np.zeros((nseg, KMAX, NP), np.int64)
    cntW = np.zeros((nseg, KMAX), np.int64)
    for s in prange(nseg):
        lo = 1 + s * seg
        hi = min(x + 1, lo + seg)
        a, b, c, d, e, f, g, h = _segment(lo, hi, primes, KMAX, NP, EMAX)
        cntO[s] = a; sumnu[s] = b; sumnu2[s] = c; h2[s] = d; hj[s] = e; cntS[s] = f; occS[s] = g; cntW[s] = h
    return (cntO.sum(0), sumnu.sum(0), sumnu2.sum(0), h2.sum(0), hj.sum(0), cntS.sum(0), occS.sum(0),
            cntW.sum(0))


def factor_stats(x, seg=None):
    """Exact Omega / omega / exponent statistics for 2 <= n <= x."""
    x = int(x)
    seg = seg or min(10**7, max(10**4, x // 8))
    primes = _sieve(math.isqrt(x) + 2)
    if primes.shape[0] < NP:
        primes = _sieve(200)
    keys = ["N", "sumnu", "sumnu2", "h2", "hj", "Nsq", "occsq", "Nw"]
    return dict(zip(keys, _run(x, seg, primes, KMAX, NP, EMAX)))


PR = [int(p) for p in _sieve(100)][:NP]


# ------------------------------------------------------------------ theory
def be_mean(p, z=1.0, beta=1.0):
    """Bose-Einstein occupation of level log p at fugacity z: 1 / (p^beta / z - 1)."""
    return 1.0 / (p ** beta / z - 1.0)


C2 = 0.6601618158468695739   # twin-prime constant


def A_shape(Y, c=0.0):
    """A(Y) = #{odd m : m / 2^Omega(m) <= Y} ~ (Y / (4 C2)) (log Y + 2 log 2 log log Y + c).
    The leading constant 1/(4 C2) comes from the double pole of prod_{p>2} (1 - (2/p)^s)^-1 at s = 1;
    the log log term from the s-dependence of the pole order (2^s); c is the next constant."""
    if Y <= math.e:
        return 0.0
    return Y / (4 * C2) * max(math.log(Y) + 2 * math.log(2) * math.log(math.log(Y)) + c, 0.0)


def fit_c(N, x, kmin):
    """Constant c from the counts N_k(x) deep in the condensed phase (median over k >= kmin)."""
    cs = []
    for k in range(kmin, len(N)):
        Y = x / 2 ** k
        if N[k] >= 300 and Y > 20:
            cs.append(N[k] * 4 * C2 / Y - math.log(Y) - 2 * math.log(2) * math.log(math.log(Y)))
    return float(np.median(cs)) if cs else 0.0


def condensed_mean(p, Y, c=0.0):
    """Mean exponent of odd p in the condensed phase: exactly sum_e A(Y (2/p)^e) / A(Y)
    (multiplying m by p raises m / 2^Omega(m) by p/2), evaluated with the asymptotic A.
    Tends to the Bose-Einstein value 2/(p-2) as Y -> infinity."""
    a = A_shape(Y, c)
    if a <= 0:
        return float("nan")
    s, e = 0.0, 1
    while True:
        t = A_shape(Y * (2.0 / p) ** e, c)
        if t <= 0:
            break
        s += t / a
        e += 1
    return s


def fd_fit(ps, f):
    """Fit f(p) = 1/((p/P)^beta + 1); returns (P = e^mu, beta)."""
    ps = np.asarray(ps, float); f = np.asarray(f, float)
    ok = (f > 1e-4) & (f < 1 - 1e-4)
    if ok.sum() < 3:
        return None
    yv = np.log(1.0 / f[ok] - 1.0)          # = beta (log p - mu)
    A = np.vstack([np.log(ps[ok]), np.ones(ok.sum())]).T
    (beta, c), *_ = np.linalg.lstsq(A, yv, rcond=None)
    mu = -c / beta
    pred = 1.0 / ((ps / math.exp(mu)) ** beta + 1.0)
    return dict(mu=float(mu), P=float(math.exp(mu)), beta=float(beta),
                max_abs_err=float(np.max(np.abs(pred[ok] - f[ok]))))


# ------------------------------------------------------------------ Saha side: NIST data
def nist_ionisation():
    """All ionisation energies (eV) by element Z and stage i (1 = neutral -> +1). Source: NIST ASD
    (Kramida et al.), as packaged by mendeleev. Returns array E[Z, i] with NaN where absent."""
    from mendeleev.fetch import fetch_ionization_energies
    df = fetch_ionization_energies(degree=list(range(1, 120)))
    E = np.full((120, 121), np.nan)
    for Z, row in df.iterrows():
        for col, v in row.items():
            i = int(str(col)[2:])
            if v == v:
                E[int(Z), i] = float(v)
    return E


def _isprime(n):
    return n >= 2 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def _perm_within(lab, groups, rng):
    """Permute labels only inside each group (parity-matched null)."""
    out = lab.copy()
    for g in np.unique(groups):
        m = np.nonzero(groups == g)[0]
        out[m] = lab[m][rng.permutation(len(m))]
    return out


def _ptest(lab, v, groups, rng, nperm):
    """Difference of means (label True minus False) inside each parity group, averaged with weights.
    Primes > 2 are all odd, and ionisation energies stagger with electron pairing (odd/even), so the
    only fair comparison is prime vs non-prime of the same parity; p = 2 is dropped."""
    def stat(l):
        d, w = 0.0, 0
        for g in np.unique(groups):
            m = groups == g
            if l[m].any() and (~l[m]).any():
                d += (v[m & l].mean() - v[m & ~l].mean()) * m.sum(); w += m.sum()
        return d / max(w, 1)
    o = stat(lab)
    null = np.array([stat(_perm_within(lab, groups, rng)) for _ in range(nperm)])
    naive = v[lab].mean() - v[~lab].mean()
    return dict(diff=float(o), p_two_sided=float((np.abs(null) >= abs(o)).mean()), naive_diff=float(naive))


def saha_tests(E, rng=None, nperm=20000):
    rng = rng or np.random.default_rng(1)
    out = {}
    Zs = np.array([Z for Z in range(1, 119) if E[Z, 1] == E[Z, 1]])
    ie1 = np.array([E[Z, 1] for Z in Zs])
    # T1: first ionisation energy vs prime Z. Local detrend (value minus mean of neighbours) removes
    # the shell trend; compare prime Z with non-prime Z of the same parity (Z = 2 excluded).
    resid = np.array([ie1[i] - 0.5 * (ie1[max(i - 1, 0)] + ie1[min(i + 1, len(ie1) - 1)]) for i in range(len(ie1))])
    keep = Zs != 2
    lab = np.array([_isprime(int(Z)) for Z in Zs])[keep]
    par = (Zs[keep] % 2)
    r = _ptest(lab, resid[keep], par, rng, nperm)
    out["T1_IE1_primeZ"] = dict(n=int(keep.sum()), n_prime=int(lab.sum()), **r,
                                note="naive (unmatched) difference mixes in odd/even pairing staggering")

    # T2: all 5,847 energies. Residual = log E minus the mean of log E at the two neighbouring
    # electron counts of the same element (local detrend along the isonuclear ladder) for the
    # electron-count label, and along the isoelectronic sequence (neighbouring Z) for the Z label.
    def get(Z, ne):
        i = Z - ne + 1
        if 1 <= Z <= 118 and 1 <= i <= Z:
            v = E[Z, i]
            return math.log(v) if v == v and v > 0 else None
        return None
    rows_ne, rows_Z = [], []
    for Z in range(1, 119):
        for ne in range(1, Z + 1):
            c = get(Z, ne)
            if c is None:
                continue
            a, b = get(Z, ne - 1), get(Z, ne + 1)
            if a is not None and b is not None:
                rows_ne.append((Z, ne, c - 0.5 * (a + b)))
            a, b = get(Z - 1, ne), get(Z + 1, ne)
            if a is not None and b is not None:
                rows_Z.append((Z, ne, c - 0.5 * (a + b)))
    A = np.array(rows_ne); B = np.array(rows_Z)
    # Energies that share an electron count (or a Z) are not independent, so the unit of the test is
    # the electron count (or Z): average the residuals per value, then permute labels across values.
    for name, R, col in [("electron_count_prime", A, 1), ("Z_prime", B, 0)]:
        keys = np.unique(R[:, col]).astype(int)
        keys = keys[keys != 2]
        v = np.array([R[R[:, col] == q, 2].mean() for q in keys])
        lab = np.array([_isprime(int(q)) for q in keys])
        out["T2_" + name] = dict(n_values=int(len(keys)), n_energies=int(len(R)),
                                 **_ptest(lab, v, keys % 2, rng, nperm))
    # T2b: the shell confound. The electron counts one past a closed shell (alkali-like, weakly bound
    # outer electron) are 3, 11, 19, 29, 37, 47, 55, 69, 79, 87, and 7 of these 10 are prime.
    alk = {3, 11, 19, 29, 37, 47, 55, 69, 79, 87}
    keys = np.unique(A[:, 1]).astype(int)
    keys = np.array([q for q in keys if q != 2 and q not in alk])
    v = np.array([A[A[:, 1] == q, 2].mean() for q in keys])
    lab = np.array([_isprime(int(q)) for q in keys])
    out["T2b_electron_count_prime_no_alkali"] = dict(n_values=int(len(keys)), **_ptest(lab, v, keys % 2, rng, nperm),
                                                     alkali_like=sorted(alk),
                                                     alkali_prime=sorted(q for q in alk if _isprime(q)))

    # T3: successive-ratio ladder E[Z,i+1]/E[Z,i]: where do the big jumps (ratio > 2.5) sit?
    jumps = []
    for Z in range(2, 119):
        for i in range(1, Z):
            a, b = E[Z, i], E[Z, i + 1]
            if a == a and b == b and a > 0:
                jumps.append((Z, i, Z - i, b / a))
    J = np.array(jumps)
    big = J[:, 3] > 2.5
    core = J[big, 2].astype(int)
    uniq, cnt = np.unique(core, return_counts=True)
    out["T3_shell_jumps"] = dict(n_ratios=int(len(J)), n_big=int(big.sum()),
                                 core_sizes={int(u): int(c) for u, c in zip(uniq, cnt)},
                                 note="jumps sit at closed-shell cores 2, 10, 18, 36, 54, 86; only 2 is prime")

    # T4: Benford first-digit law (not a prime test)
    vals = np.array([v for v in E[1:].ravel() if v == v and v > 0])
    d1 = np.floor(vals / 10 ** np.floor(np.log10(vals))).astype(int)
    obsd = np.array([(d1 == d).mean() for d in range(1, 10)])
    ben = np.log10(1 + 1 / np.arange(1, 10))
    chi2 = float(len(vals) * ((obsd - ben) ** 2 / ben).sum())
    from scipy.stats import chi2 as C2
    out["T4_benford"] = dict(n=int(len(vals)), observed=obsd.round(4).tolist(), benford=ben.round(4).tolist(),
                             chi2=chi2, dof=8, p=float(C2.sf(chi2, 8)), max_abs_dev=float(np.abs(obsd - ben).max()))
    return out, dict(Zs=Zs, ie1=ie1, resid=resid, J=J, vals=vals, obsd=obsd, ben=ben, A=A, B=B)


# ------------------------------------------------------------------ B4: Bose's own counting = partitions
def partition_occupancy(n=2000, jmax=200):
    """Exact mean multiplicity of the part j in a uniform random partition of n:
    E[m_j] = sum_{r>=1} p(n - r j) / p(n). The Bose-Einstein prediction (Auluck-Kothari 1946; Fristedt 1993)
    is 1 / (exp(beta j) - 1) with beta = pi / sqrt(6 n)."""
    p = [0] * (n + 1); p[0] = 1
    for k in range(1, n + 1):
        for m in range(k, n + 1):
            p[m] += p[m - k]
    out = []
    beta = math.pi / math.sqrt(6 * n)
    for j in range(1, jmax + 1):
        s = 0
        r = 1
        while r * j <= n:
            s += p[n - r * j]
            r += 1
        out.append(dict(j=j, exact=s / p[n], BE=1 / math.expm1(beta * j)))
    return dict(n=n, beta=beta, p_n_digits=len(str(p[n])), rows=out)


# ------------------------------------------------------------------ direct count of the condensate shell
@njit(cache=True)
def _enum_shell(logq, LY, nb):
    """Enumerate every odd m with E(m) = sum nu_p log(p/2) <= LY (depth-first over nondecreasing primes).
    Returns histograms of E in nb bins: counts (for A) and sum of e^-E (for the log-weighted B)."""
    H = np.zeros(nb, np.int64); HB = np.zeros(nb)
    H[0] += 1; HB[0] += 1.0
    n = logq.shape[0]
    idx = np.zeros(256, np.int64); en = np.zeros(257)
    d = 0
    while True:
        i = idx[d]
        E2 = en[d] + logq[i] if i < n else LY + 1.0
        if E2 <= LY:
            b = min(int(E2 / LY * nb), nb - 1)
            H[b] += 1; HB[b] += math.exp(-E2)
            en[d + 1] = E2; idx[d + 1] = i; d += 1
        else:
            if d == 0:
                break
            d -= 1; idx[d] += 1
    return H, HB


def shell_counts(Ymax=2e7, nb=4000):
    """A(Y) = #{m odd : m 2^-Omega(m) <= Y} and B(Y) = sum of 2^Omega(m)/m over the same set, on a log grid.
    Ymax = 2e7 enumerates 1.66e8 states in about 2 s."""
    P = _sieve(int(2 * Ymax) + 2); P = P[P > 2]
    LY = math.log(Ymax)
    H, HB = _enum_shell(np.log(P / 2.0), LY, nb)
    lnY = np.linspace(0, LY, nb + 1)[1:]
    return lnY, np.cumsum(H), np.cumsum(HB)


def loglog_fit(lnY, A, Ymin=1e3):
    """Fit A 4C2/Y - log Y = beta log log Y + c (+ d loglog/log + e/log). Predicted beta = 2 log 2."""
    m = lnY > math.log(Ymin)
    L = lnY[m]; R = A[m] * 4 * C2 / np.exp(L) - L; ll = np.log(L)
    out = {}
    for name, cols in [("two_term", [ll, np.ones_like(L)]), ("with_next_order", [ll, np.ones_like(L), ll / L, 1 / L])]:
        X = np.vstack(cols).T
        co, *_ = np.linalg.lstsq(X, R, rcond=None)
        out[name] = dict(beta=float(co[0]), coef=[float(c) for c in co], rms=float(np.sqrt(np.mean((X @ co - R) ** 2))))
    out["predicted_beta"] = 2 * math.log(2)
    return out


# ------------------------------------------------------------------ driver
def summarise(S, x):
    N = S["N"].astype(float)
    L = math.log(math.log(x))
    ks = [k for k in range(1, KMAX) if N[k] > 0]
    res = dict(x=int(x), L=L, two_L=2 * L, k=ks, N_k=[int(N[k]) for k in ks])
    c = fit_c(N, x, int(2 * L) + 7)
    res["c_fit"] = c
    res["A_check"] = [dict(k=k, Y=x / 2 ** k, N=int(N[k]), A_theory=A_shape(x / 2 ** k, c)) for k in ks if k >= 2 * L + 1 and N[k] >= 100]
    # B1: unconditional mean exponents vs 1/(p-1)
    tot = S["sumnu"].sum(0) / (x - 1)
    res["B1"] = [dict(p=p, mean=float(tot[t]), BE=1 / (p - 1), finite_x=float(sum(x // p ** e for e in range(1, 64) if p ** e <= x) / (x - 1)))
                 for t, p in enumerate(PR[:10])]
    # B2: conditional means
    rows = []
    for k in ks:
        if N[k] < 200:
            continue
        Y = x / 2 ** k
        r = dict(k=k, N=int(N[k]), Y=Y, mean_nu2=float(S["sumnu"][k, 0] / N[k]),
                 mean_odd_count=float((S["hj"][k] * np.arange(KMAX)).sum() / N[k]))
        for t, p in enumerate(PR[1:8], start=1):
            r[f"nu{p}"] = float(S["sumnu"][k, t] / N[k])
            if k >= 2 * L:
                r[f"nu{p}_theory"] = condensed_mean(p, Y, c)
        rows.append(r)
    res["B2"] = rows
    # S1: Saha ladder
    res["S1"] = [dict(k=k, ratio=float(N[k + 1] / N[k]), poisson=L / k) for k in ks[:-1] if N[k + 1] > 50]
    # B3: Fermi fits
    fits = []
    for k in range(1, KMAX):
        if S["Nsq"][k] < 500:
            continue
        f = S["occsq"][k] / S["Nsq"][k]
        fit = fd_fit(PR, f)
        if fit:
            fit.update(k=k, N=int(S["Nsq"][k]))
            fits.append(fit)
    res["B3"] = fits
    return res


def run(out="bosesaha", xs=(125 * 10**6 * 2**j for j in range(7)), quick=False, cache=None, figs=True):
    """Exact statistics for each x (cached as small .npz histograms), the Saha/NIST tests, figures."""
    os.makedirs(out, exist_ok=True)
    xs = (10**6, 2 * 10**6, 4 * 10**6, 10**7) if quick else tuple(xs)
    cache = cache or out
    os.makedirs(cache, exist_ok=True)
    R = dict(runs={}, timing={})
    raw = {}
    for x in xs:
        fn = os.path.join(cache, f"stats_{x}.npz")
        t0 = time.time()
        if os.path.exists(fn):
            S = dict(np.load(fn))
        else:
            S = factor_stats(x)
            np.savez_compressed(fn, **S)
        R["timing"][str(x)] = round(time.time() - t0, 1)
        R["runs"][str(x)] = summarise(S, x)
        raw[x] = S
    lnY, A, B = shell_counts(1e5 if quick else 2e7)
    R["shell"] = dict(Ymax=float(math.exp(lnY[-1])), states=int(A[-1]), loglog_fit=loglog_fit(lnY, A),
                      A_at=[dict(Y=10.0 ** j, A=int(A[np.searchsorted(lnY, j * math.log(10)) - 1]),
                                 B_ratio=float(B[np.searchsorted(lnY, j * math.log(10)) - 1] * 8 * C2 / (j * math.log(10)) ** 2))
                            for j in range(2, 8) if j * math.log(10) <= lnY[-1]])
    R["B4"] = partition_occupancy(400 if quick else 2000, 60 if quick else 200)
    try:
        E = nist_ionisation()
        sres, sdat = saha_tests(E, nperm=2000 if quick else 20000)
        R["saha"] = sres
    except ImportError as ex:  # mendeleev is optional (pip install nprime[saha])
        R["saha"] = dict(skipped=str(ex)); E = None; sdat = None
    if figs:
        from .bosesaha_figs import make
        R["figures"] = [os.path.basename(f) for f in make(raw, R, E, sdat, out)]
    with open(os.path.join(out, "bosesaha.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    return R
