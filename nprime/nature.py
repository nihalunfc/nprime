"""Phase 7: primes from natural occurrences, reverse-engineered.

Each experiment takes a system from nature or the lab that is said to
"produce" or "know" the primes, builds a faithful numerical model of it,
reads off the function the system is really computing, and tests that
function against the true primes, recording where and why it fails.

  X1  Cicada ecology          periodic broods vs predators with cycles
                              (Goles, Schulz & Markus 2001; Campos et al. 2004)
  X2  Living clocks            oscillators born at silence: a sieve that runs
                              on biological time, with clock jitter sigma
  X3  Wave interference        truncated Gauss sums as used in NMR / cold-atom
                              factoring (Mehring et al. 2007, Gilowski et al. 2008)
  X4  Crystal diffraction      primes as an effectively limit-periodic point
                              pattern (Torquato, Zhang & de Courcy-Ireland 2018);
                              rebuild the primes from Bragg peaks up to q <= Q
  X5  Quantum-chaos spectrum   rebuild the primes from a resonance spectrum:
                              the true zeta zeros vs GUE, Poisson and jittered
                              surrogates (Berry-Keating; Montgomery-Odlyzko)
  X6  Resonance bandwidth law  how many resonances a spectral detector needs to
                              resolve the primes up to x (measured, then fitted)
  N6  Bragg-spectral detector  candidate: the periodic half (X4) and the
                              spectral half (X5) used together, each at the
                              scale where it works

``nprime nature --out DIR`` writes figures n01-n08 and ``nature.json``.
Nothing here is claimed as new mathematics unless the write-up says so;
docs/research/NATURE.md gives the prior work for each experiment.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .sieve import primes_between, is_prime_table

# --------------------------------------------------------------------------
# small arithmetic helpers
# --------------------------------------------------------------------------


def mobius_upto(N):
    mu = np.ones(N + 1, np.int64)
    mu[0] = 0
    isp = np.ones(N + 1, bool)
    isp[:2] = False
    for p in range(2, N + 1):
        if isp[p]:
            isp[2 * p::p] = False
            mu[p::p] *= -1
            mu[p * p::p * p] = 0
    return mu


def phi_upto(N):
    ph = np.arange(N + 1, dtype=np.int64)
    for p in range(2, N + 1):
        if ph[p] == p:
            ph[p::p] -= ph[p::p] // p
    return ph


def von_mangoldt_upto(N):
    lam = np.zeros(N + 1)
    for p in primes_between(2, N + 1):
        p = int(p)
        q = p
        while q <= N:
            lam[q] = math.log(p)
            q *= p
    return lam


def auc(score, label):
    """Area under the ROC curve (probability a random prime outranks a random
    composite). Ties count half."""
    from scipy.stats import rankdata
    score = np.asarray(score, float)
    label = np.asarray(label, bool)
    r = rankdata(score)
    n1 = label.sum()
    n0 = label.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def topk_precision(score, label):
    """Pick as many numbers as there are primes, by score; share that are prime."""
    label = np.asarray(label, bool)
    k = int(label.sum())
    if k == 0:
        return float("nan")
    idx = np.argsort(-np.asarray(score, float), kind="stable")[:k]
    return float(label[idx].mean())


# --------------------------------------------------------------------------
# X1. Cicada ecology
# --------------------------------------------------------------------------


def meeting_rate(c, predators):
    """Average number of predator peaks met per emergence for a brood of
    period c, when predators peak every k years for each k in predators:
    a meeting every lcm(c, k) years -> c / lcm(c, k) = gcd(c, k) / k per emergence."""
    k = np.asarray(predators, np.int64)
    return float(np.sum(np.gcd(int(c), k) / k))


def x1_cicadas(Cmax=400, windows=((12, 18), (10, 20), (20, 40), (40, 80), (100, 200), (200, 400))):
    isp = is_prime_table(Cmax + 1)
    out = {}
    # (a) the classical Goles-style result: predators with every period 2..K
    Ks = [3, 5, 8, 12, 20]
    sel = {}
    for K in Ks:
        rows = []
        for a, b in windows:
            if b > Cmax:
                continue
            cs = np.arange(a, b + 1)
            r = np.array([meeting_rate(c, range(2, K + 1)) for c in cs])
            best = cs[np.flatnonzero(r == r.min())]
            rows.append(dict(window=[a, b], winners=best.tolist(),
                             winners_prime=[bool(isp[c]) for c in best],
                             primes_in_window=int(isp[a:b + 1].sum())))
        sel[K] = rows
    out["selection"] = {str(k): v for k, v in sel.items()}
    # (b) the reverse-engineered function: predators of EVERY period below c.
    # sum_{k=2}^{c-1} (gcd(c,k)-1) = P(c) - (2c - 1), with P Pillai's gcd-sum.
    cs = np.arange(2, Cmax + 1)
    excess = np.array([int(np.sum(np.gcd(c, np.arange(2, c)) - 1)) for c in cs])
    out["pillai_exact"] = bool(np.all((excess == 0) == isp[2:Cmax + 1]))
    # (c) the realistic case: predators only have short cycles 2..K.
    # Then the brood passes every c with no factor <= K: false primes.
    N = 10**6
    nn = np.arange(2, N + 1)
    ispN = is_prime_table(N + 1)[2:]
    fp = {}
    for K in (2, 3, 5, 7, 11, 13, 17, 19):
        ok = np.ones(nn.size, bool)
        for k in range(2, K + 1):
            ok &= (nn % k != 0) | (nn == k)
        edges = np.unique(np.round(np.logspace(1, 6, 26)).astype(int))
        prec = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (nn >= lo) & (nn < hi)
            pass_ = ok & m
            prec.append(float(ispN[pass_].sum() / max(1, pass_.sum())))
        first_fp = int(nn[ok & ~ispN][0]) if np.any(ok & ~ispN) else None
        fp[K] = dict(first_false_prime=first_fp, precision=prec, edges=edges.tolist())
    out["short_predators"] = {str(k): v for k, v in fp.items()}
    out["excess_sample"] = excess[:120].tolist()
    return out


# --------------------------------------------------------------------------
# X2. Living clocks: an oscillator is born whenever a time step passes in silence
# --------------------------------------------------------------------------


def x2_clocks(N=10**6, sigmas=(0.0, 3e-2, 1e-2, 3e-3, 1e-3), seed=7):
    """Each clock born at time p ticks with period p; each tick interval is
    p (1 + sigma e), e ~ N(0,1) (free-running biological oscillator, so phase
    errors accumulate as a random walk). A tick 'covers' time n if it falls
    within half a step of n. Silence at n -> a new clock with period n is born
    there and n is declared prime."""
    truth = is_prime_table(N + 1)
    res = {}
    for s in sigmas:
        rng = np.random.default_rng(seed)
        covered = np.zeros(N + 2, bool)
        born = np.zeros(N + 1, bool)
        for n in range(2, N + 1):
            if covered[n]:
                continue
            born[n] = True
            k = N // n
            if k < 2:
                continue
            steps = n * (1.0 + s * rng.standard_normal(k)) if s > 0 else np.full(k, float(n))
            t = n + np.cumsum(steps)
            t = np.rint(t[t < N + 0.5]).astype(np.int64)
            t = t[(t > n) & (t <= N)]
            covered[t] = True
        wrong = born[2:] != truth[2:N + 1]
        idx = np.flatnonzero(wrong)
        edges = np.unique(np.round(np.logspace(1, math.log10(N), 31)).astype(int))
        cum = np.cumsum(wrong)
        err_rate = [float((cum[min(hi, N) - 2] - cum[lo - 2]) / (hi - lo)) for lo, hi in zip(edges[:-1], edges[1:])]
        res[str(s)] = dict(sigma=s, first_error=int(idx[0] + 2) if idx.size else None,
                           errors=int(idx.size), false_primes=int(np.sum(born[2:] & ~truth[2:N + 1])),
                           missed_primes=int(np.sum(~born[2:] & truth[2:N + 1])),
                           err_rate=err_rate, edges=edges.tolist(),
                           )
    # fault law: a clock of period p is off by more than half a step after one
    # tick once p*sigma ~ 1/2, so the first wrong call comes at n* ~ c / sigma
    pts = [(r["sigma"], r["first_error"]) for r in res.values() if r["sigma"] > 0 and r["first_error"]]
    if len(pts) >= 2:
        s_, f_ = np.array(pts, float).T
        b, la = np.polyfit(np.log(s_), np.log(f_), 1)
        res["fit"] = dict(c=float(math.exp(la)), slope=float(b))
    return res


# --------------------------------------------------------------------------
# X3. Wave interference: truncated Gauss sums
# --------------------------------------------------------------------------


def gauss_amp(N, ells, M):
    """|A_N^(M)(l)| = |(1/(M+1)) sum_{m=0}^{M} exp(2 pi i m^2 N / l)| (Mehring et al.
    2007). Equals 1 when l divides N; small otherwise, if M is large enough."""
    r = (N % ells).astype(float) / ells
    m2 = (np.arange(M + 1, dtype=float) ** 2)[:, None]
    ph = np.exp(2j * np.pi * (m2 * r[None, :] % 1.0))
    return np.abs(ph.mean(axis=0))


def x3_gauss(decades=(3, 4, 5, 6, 7, 8), Ms=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96), per=4000, thr=1 / math.sqrt(2), seed=3):
    """Prime test (odd N): N is called prime if no odd trial l in 3..sqrt(N) gives
    |A| >= thr (even l are handled by parity; l = 0 mod 4 would reach exactly
    1/sqrt 2 by the Gauss-sum identity, a known artefact).
    True factors always give |A| = 1, so the only error is a 'ghost factor'
    (|A| >= thr although l does not divide N): a prime called composite."""
    rng = np.random.default_rng(seed)
    out = {}
    for d in decades:
        lo, hi = 10**(d - 1), 10**d
        ps = primes_between(lo, hi)
        Ns = rng.choice(ps, size=min(per if d <= 6 else per // 4, ps.size), replace=False)
        row = {}
        for M in Ms:
            ghost = 0
            for N in Ns:
                N = int(N)
                ells = np.arange(3, int(math.isqrt(N)) + 1, 2, dtype=np.int64)
                a = gauss_amp(N, ells, M)
                ghost += bool(np.any(a >= thr))
            row[M] = ghost / len(Ns)
        out[d] = row
        print(f"  X3 decade 1e{d}: " + ", ".join(f"M={M}:{v:.3f}" for M, v in row.items()))
    # smallest M with zero ghosts in the sample, per decade -> fitted law
    Mstar = {}
    for d, row in out.items():
        z = [M for M in Ms if row[M] == 0]
        Mstar[d] = z[0] if z else None
    pts = [(10.0 ** (d - 0.5), m) for d, m in Mstar.items() if m]
    fit = None
    if len(pts) >= 3:
        b, la = np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)
        fit = dict(a=float(math.exp(la)), b=float(b))
    return dict(ghost_rate={str(d): {str(M): v for M, v in r.items()} for d, r in out.items()},
                M_star={str(k): v for k, v in Mstar.items()}, fit=fit, threshold=thr)


def x3_example(N=1_000_003, M=3):
    ells = np.arange(3, 1200, 2, dtype=np.int64)
    return ells, gauss_amp(N, ells, M), gauss_amp(N, ells, 24)


# --------------------------------------------------------------------------
# X4. Crystal diffraction: rebuild the primes from Bragg peaks q <= Q
# --------------------------------------------------------------------------


def ramanujan_matrix(n, Q, mu):
    """c_q(n) = sum_{d | gcd(n,q)} d mu(q/d), for q = 1..Q, n = vector."""
    C = np.zeros((Q, n.size))
    for q in range(1, Q + 1):
        for d in range(1, q + 1):
            if q % d == 0 and mu[q // d] != 0:
                C[q - 1] += d * mu[q // d] * (n % d == 0)
    return C


def x4_bragg(N=20000, Qs=(2, 6, 10, 30, 60, 100, 300, 1000)):
    """Hardy (1921): phi(n)/n * Lambda(n) = sum_q mu(q)/phi(q) c_q(n). The q-th
    term is exactly the Bragg peaks at wavenumbers a/q that Torquato et al.
    measured in the primes' structure factor. Truncate at q <= Q and see what
    the 'crystal' remembers."""
    Qmax = max(Qs)
    mu = mobius_upto(Qmax)
    ph = phi_upto(Qmax)
    n = np.arange(2, N + 1, dtype=np.int64)
    isp = is_prime_table(N + 1)[2:]
    w = mu[1:] / ph[1:]
    acc = np.zeros(n.size)
    rows = {}
    curves = {}
    qdone = 0
    for Q in sorted(Qs):
        for q in range(qdone + 1, Q + 1):
            if mu[q] == 0:
                continue
            cq = np.zeros(n.size)
            for d in range(1, q + 1):
                if q % d == 0 and mu[q // d] != 0:
                    cq += d * mu[q // d] * (n % d == 0)
            acc += w[q - 1] * cq
        qdone = Q
        rows[Q] = dict(auc=auc(acc, isp), precision=topk_precision(acc, isp),
                       auc_hi=auc(acc[n > N // 2], isp[n > N // 2]))
        if Q in (30, 1000):
            curves[Q] = acc[900 - 2:1300 - 2].copy()
        rough = np.ones(n.size, bool)
        for p in primes_between(2, Q + 1):
            rough &= (n % int(p) != 0) | (n == int(p))
        fp = n[rough & ~isp & (n > 1)]
        rows[Q]["first_rough_composite"] = int(fp[0]) if fp.size else None
    lam = von_mangoldt_upto(1300)[900:1300]
    return dict(rows={str(k): v for k, v in rows.items()}, N=N), curves, lam


# --------------------------------------------------------------------------
# X5. Quantum-chaos spectrum -> primes
# --------------------------------------------------------------------------


def zeta_counting(T):
    """Smooth zero counting function N(T) = T/2pi log(T/2pi e) + 7/8."""
    T = np.asarray(T, float)
    return T / (2 * np.pi) * np.log(T / (2 * np.pi * np.e)) + 7 / 8


def unfold_to_zeta(levels_unit):
    """Map a spectrum with unit mean spacing onto the zeta zeros' mean density
    by inverting N(T) (Newton)."""
    target = np.asarray(levels_unit, float)
    T = np.maximum(15.0, 2 * np.pi * target / np.log(np.maximum(target, 3)))
    for _ in range(40):
        f = zeta_counting(T) - target
        d = np.log(T / (2 * np.pi)) / (2 * np.pi)
        T = T - f / d
    return T


def gue_levels(K, seed=11):
    """Unit-mean-spacing GUE levels via the Dumitriu-Edelman tridiagonal model,
    unfolded with the semicircle law, middle part kept."""
    from scipy.linalg import eigh_tridiagonal
    rng = np.random.default_rng(seed)
    n = int(K * 2.2)
    beta = 2
    d = rng.standard_normal(n) * math.sqrt(2)
    e = np.sqrt(rng.chisquare(beta * np.arange(n - 1, 0, -1)))
    lam = eigh_tridiagonal(d, e, eigvals_only=True) / math.sqrt(2 * beta * n) * 2  # semicircle on [-2, 2]... scaled
    lam = lam / np.max(np.abs(lam)) * 2.0
    # semicircle CDF on [-2, 2]
    x = np.clip(lam / 2, -1, 1)
    F = (x * np.sqrt(1 - x * x) + np.arcsin(x)) / np.pi + 0.5
    u = F * n
    mid = (u > 0.25 * n) & (u < 0.75 * n)
    u = u[mid]
    u = u - u[0] + 1.0
    return u[:K]


def spectral_density(xs, gam, T=None, smooth="gauss"):
    """Smoothed prime-power density from a spectrum:
        psi'(x) ~ 1 - 2 sum_g w(g) cos(g ln x) / sqrt(x)
    (the derivative of the explicit formula psi(x) = x - sum x^rho/rho,
    rho = 1/2 + i g). Peaks of height ~ Lambda(n) appear at prime powers n
    when the spectrum is the zeta zeros. w = Gaussian taper exp(-(g/T)^2 * 4)."""
    xs = np.asarray(xs, float)
    gam = np.asarray(gam, float)
    if T is None:
        T = gam.max()
    w = np.exp(-4.0 * (gam / T) ** 2) if smooth == "gauss" else np.ones_like(gam)
    L = np.log(xs)
    out = np.empty(xs.size)
    for i in range(0, xs.size, 2048):
        out[i:i + 2048] = 1 - 2 * (np.cos(np.outer(L[i:i + 2048], gam)) @ w) / np.sqrt(xs[i:i + 2048])
    return out


def surrogates(zeros, seed=5):
    """Spectra with the zeros' mean density but not their exact positions."""
    rng = np.random.default_rng(seed)
    K = zeros.size
    unit = zeta_counting(zeros)  # zeros in unit-spacing coordinates
    sp = np.diff(np.concatenate([[unit[0] - 1], unit]))
    gue = unfold_to_zeta(gue_levels(K, seed) + unit[0] - 1)
    poisson = unfold_to_zeta(np.cumsum(rng.exponential(1.0, K)) + unit[0] - 1)
    shuffled = unfold_to_zeta(np.cumsum(rng.permutation(sp)) + unit[0] - sp[0])
    return dict(zeta=zeros, gue=gue, shuffled=shuffled, poisson=poisson)


def jittered(zeros, eps, seed=9):
    """True zeros with each level shifted by eps mean spacings (Gaussian):
    a resonance measured with finite precision."""
    rng = np.random.default_rng(seed)
    spacing = 2 * np.pi / np.log(zeros / (2 * np.pi))
    return zeros + eps * spacing * rng.standard_normal(zeros.size)


def x5_spectra(zeros, X=600):
    n = np.arange(2, X + 1)
    isp = is_prime_table(X + 1)[2:]
    lam = von_mangoldt_upto(X)[2:]
    ispp = lam > 0
    sp = surrogates(zeros)
    rows = {}
    curves = {}
    xs = np.linspace(1.5, 60, 4000)
    for name, g in sp.items():
        s = spectral_density(n, g)
        rows[name] = dict(auc_prime_powers=auc(s, ispp), precision=topk_precision(s, ispp),
                          corr_lambda=float(np.corrcoef(s, lam)[0, 1]))
        curves[name] = spectral_density(xs, g)
    jit = {}
    for eps in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        g = jittered(zeros, eps)
        s = spectral_density(n, g)
        jit[str(eps)] = dict(auc=auc(s, ispp), precision=topk_precision(s, ispp))
    return dict(rows=rows, jitter=jit, X=X, K=int(zeros.size), T=float(zeros.max())), xs, curves


# --------------------------------------------------------------------------
# X6. Resonance bandwidth law
# --------------------------------------------------------------------------


def x6_bandwidth(zeros, centres=(30, 60, 100, 200, 400, 700, 1000, 1500, 2000, 3000), width=0.2, target=0.99):
    """For windows [x(1-w/2), x(1+w/2)], find the smallest cut-off T (number
    of zeros used) at which the spectral detector separates prime powers
    from the rest with precision >= target. Fit T*(x) = a x^b."""
    Ks = np.unique(np.round(np.logspace(1, math.log10(zeros.size), 60)).astype(int))
    rows = []
    for x in centres:
        lo, hi = int(x * (1 - width / 2)), int(x * (1 + width / 2))
        n = np.arange(max(2, lo), hi + 1)
        lam = von_mangoldt_upto(hi)[n]
        lab = lam > 0
        Tstar, Kstar, Tauc = None, None, None
        prec = []
        for K in Ks:
            s = peak_score(n, zeros[:K])
            p = topk_precision(s, lab)
            prec.append(p)
            if Tstar is None and p >= target:
                Tstar, Kstar = float(zeros[K - 1]), int(K)
            if Tauc is None and auc(s, lab) >= 0.90:
                Tauc = float(zeros[K - 1])
        rows.append(dict(x=x, T_star=Tstar, K_star=Kstar, T_auc90=Tauc, precision=prec))
    pts = [(r["x"], r["T_star"]) for r in rows if r["T_star"]]
    a = b = None
    if len(pts) >= 3:
        lx, lt = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
        b, la = np.polyfit(lx, lt, 1)
        a = float(math.exp(la))
        b = float(b)
    # ranking criterion (AUC >= 0.90), compared with Ebrahem (2026): x/ln x = 0.97 T/2pi
    ra = [r["T_auc90"] / (2 * math.pi * r["x"] / math.log(r["x"])) for r in rows if r["T_auc90"]]
    return dict(rows=rows, Ks=Ks.tolist(), fit_a=a, fit_b=b, target=target, width=width,
                auc_law_c=float(np.median(ra)) if ra else None)


# --------------------------------------------------------------------------
# N6. Bragg-spectral detector (candidate)
# --------------------------------------------------------------------------


def peak_score(n, zeros):
    """Spectral half, normalised so an isolated prime scores ~1:
    with the Gaussian taper w = exp(-4 g^2/T^2) the zero sum turns each prime
    power m into a bump of height Lambda(m)/m * T/(4 sqrt pi) at x = m, so
        S(n) = (psi'_T(n) - 1) * n * 4 sqrt(pi) / (T ln n).
    Neighbouring integers start to blur together once n ~ T/4."""
    n = np.asarray(n, np.int64)
    T = float(np.max(zeros))
    return (spectral_density(n, zeros) - 1.0) * n * 4 * math.sqrt(math.pi) / (T * np.log(n))


def n6_score(n, zeros, Q):
    """N6(n) = [gcd(n, Q#) = 1 or n <= Q] * S_T(n).
    Periodic half: the Bragg peaks with q | Q# remove every multiple of a
    prime <= Q (exact, costs nothing). Spectral half: the normalised zero sum
    S_T ranks what is left. n is called prime when N6(n) > 1/2."""
    n = np.asarray(n, np.int64)
    ps = [int(p) for p in primes_between(2, Q + 1)]
    rough = np.ones(n.size, bool)
    for p in ps:
        rough &= (n % p != 0) | (n == p)
    s = peak_score(n, zeros)
    return np.where(rough, s, -1.0), rough


def n6_trial(zeros, X=6000, Qs=(0, 7, 31, 97)):
    n = np.arange(2, X + 1)
    isp = is_prime_table(X + 1)[2:]
    out = {}
    edges = np.unique(np.round(np.logspace(math.log10(20), math.log10(X), 25)).astype(int))
    for Q in Qs:
        s, rough = n6_score(n, zeros, Q) if Q else (peak_score(n, zeros), np.ones(n.size, bool))
        call = s > 0.5
        wrong = call != isp
        first = int(n[np.flatnonzero(wrong)[0]]) if wrong.any() else None
        err = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (n >= lo) & (n < hi)
            err.append(float(wrong[m].mean()))
        out[str(Q)] = dict(first_error=first, error_rate=err, auc=auc(s, isp),
                           precision=topk_precision(s, isp), errors=int(wrong.sum()),
                           false_primes=int((call & ~isp).sum()), missed=int((~call & isp).sum()))
    return dict(rows=out, edges=edges.tolist(), X=X, T=float(zeros.max()), K=int(zeros.size))


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------


def _fig_cicadas(path, x1):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=100, gridspec_kw=dict(width_ratios=[1, 1.25]))
    ex = np.array(x1["excess_sample"])
    c = np.arange(2, 2 + ex.size)
    isp = is_prime_table(c.max() + 1)[c]
    ax.bar(c[~isp], ex[~isp], color=BLUE, width=0.8, label="composite cycle: shares years with some predator")
    ax.scatter(c[isp], np.zeros(isp.sum()), color=INK, s=16, zorder=3, label="prime cycle: meets no predator early")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("brood cycle c (years)")
    ax.set_ylabel("extra predator meetings  Σ (gcd(c,k) − 1)")
    ax.set_title("If predators had every cycle 2…c−1,\nonly prime broods would score zero (exact)", pad=10, fontsize=13)
    ax.legend(loc="upper left", fontsize=10.5)
    cols = {2: MUTED, 3: BLUE, 5: AQUA, 7: ORANGE, 13: RED}
    for K, col in cols.items():
        r = x1["short_predators"][str(K)]
        e = np.array(r["edges"])
        mid = np.sqrt(e[:-1] * e[1:])
        bx.semilogx(mid, r["precision"], color=col, lw=2.3,
                    label=f"predators with cycles ≤ {K}: first false prime {r['first_false_prime']}")
    bx.set_ylim(0, 1.02)
    bx.set_xlabel("cycle length c (log scale)")
    bx.set_ylabel("share of 'safe' cycles that are prime")
    bx.set_title("Real predators have short cycles (2–5 yr): a sieve by small primes\nonly, failing at the square of the next prime above K", pad=10, fontsize=13)
    bx.legend(loc="lower left", fontsize=10.5)
    return _finish(fig, path)


def _fig_clocks(path, x2):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=100)
    cols = [INK, RED, ORANGE, AQUA, BLUE]
    fit = x2.get("fit")
    x2 = {k: v for k, v in x2.items() if k != "fit"}
    for (k, r), col in zip(x2.items(), cols):
        e = np.array(r["edges"])
        mid = np.sqrt(e[:-1] * e[1:])
        y = np.array(r["err_rate"])
        lab = "perfect clocks (σ = 0): exact" if r["sigma"] == 0 else f"jitter σ = {r['sigma']:g}: first error at {r['first_error']:,}"
        ax.loglog(mid, np.maximum(y, 1e-6), color=col, lw=2.2, label=lab)
    ax.set_ylim(8e-7, 1.5)
    ax.set_xlabel("time n (log scale)")
    ax.set_ylabel("share of time steps called wrongly")
    ax.set_title("Clocks born at silence sieve the primes,\nuntil their drift adds up", pad=10, fontsize=13)
    ax.legend(loc="lower right", fontsize=10.5)
    s = np.array([r["sigma"] for r in x2.values() if r["sigma"] > 0 and r["first_error"]])
    fe = np.array([r["first_error"] for r in x2.values() if r["sigma"] > 0 and r["first_error"]])
    bx.loglog(s, fe, "o", color=RED, ms=9, label="measured first error")
    ss = np.logspace(math.log10(s.min()) - 0.3, math.log10(s.max()) + 0.3, 50)
    bx.loglog(ss, 0.5 / ss, color=MUTED, lw=1.6, ls="--", label="one-tick law  n* ≈ 1 / (2σ)")
    if fit:
        bx.loglog(ss, fit["c"] * ss ** fit["slope"], color=INK, lw=1.4,
                  label=f"fit  n* ≈ {fit['c']:.2f} · σ^{fit['slope']:.2f}")
    bx.set_xlabel("clock jitter σ (relative, per tick)")
    bx.set_ylabel("first wrong call n*")
    bx.set_title("The fault line: a clock whose period p has pσ > ½ misses\nits own next tick, so the sieve breaks near n ≈ 1/σ", pad=10, fontsize=13)
    bx.legend(fontsize=11)
    return _finish(fig, path)


def _fig_gauss(path, x3, ex):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=100)
    ells, a3, a24 = ex
    ax.vlines(ells, 0, a3, color=RED, lw=0.8, alpha=0.8, label="M = 3 terms")
    ax.vlines(ells, 0, a24, color=BLUE, lw=0.9, label="M = 24 terms")
    ax.axhline(x3["threshold"], color=MUTED, ls="--", lw=1.2)
    ax.text(1180, x3["threshold"] + 0.02, "factor threshold 1/√2", color=MUTED, ha="right", fontsize=11)
    ax.set_xlabel("trial factor ℓ")
    ax.set_ylabel("|interference amplitude|")
    ax.set_title("1,000,003 is prime, so nothing should reach 1.\nShort pulses (red) show ghost factors", pad=10, fontsize=13)
    ax.legend(loc="upper right", fontsize=11)
    cols = [MUTED, BLUE, AQUA, ORANGE, RED, INK]
    for (d, row), col in zip(x3["ghost_rate"].items(), cols):
        Ms = np.array([int(m) for m in row])
        v = np.array(list(row.values()))
        bx.semilogy(Ms, np.maximum(v, 1e-4), "o-", color=col, lw=2, label=f"primes near 10^{d}")
    bx.set_ylim(8e-5, 1.5)
    bx.set_xlabel("number of interference terms M (pulses)")
    bx.set_ylabel("share of primes wrongly called composite")
    bx.set_title("More digits need more pulses: ghost factors\nvanish only when M grows with N", pad=10, fontsize=13)
    bx.legend(fontsize=10.5, loc="upper right")
    msg = "plotted at 10⁻⁴ = none seen in the sample"
    if x3.get("fit"):
        msg = f"pulses needed for no ghosts:  M* ≈ {x3['fit']['a']:.2f} · N^{x3['fit']['b']:.2f}\n" + msg
    bx.text(0.02, 0.03, msg, transform=bx.transAxes, color=MUTED, fontsize=10.5)
    bx.set_xscale("log")
    return _finish(fig, path)


def _fig_bragg(path, x4, curves, lam):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(14, 9.5), dpi=100, gridspec_kw=dict(height_ratios=[1.3, 1]))
    n = np.arange(900, 900 + lam.size)
    rough = np.ones(n.size, bool)
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29):
        rough &= n % p != 0
    isp = lam > 0
    phin = np.array([sum(1 for k in range(1, m + 1) if math.gcd(k, m) == 1) / m for m in n])
    for Q, col in ((30, ORANGE), (1000, BLUE)):
        ax.plot(n, curves[Q], color=col, lw=1.3, label=f"crystal rebuilt from Bragg peaks q ≤ {Q}")
    ax.scatter(n[isp], lam[isp] * phin[isp], color=INK, s=14, zorder=4, label="target φ(n)/n · Λ(n) at the primes")
    fpn = n[rough & ~isp]
    ax.scatter(fpn, np.full(fpn.size, -2.6), marker="^", color=RED, s=50, zorder=4,
               label="no factor ≤ 29 but composite (31², 31·37, ...): q ≤ 30 calls them prime")
    ax.set_xlim(900, 1300)
    ax.set_ylim(-3, 11)
    ax.set_xlabel("n  (just past 31² = 961)")
    ax.set_title("Primes as a crystal: Bragg peaks up to Q rebuild 'no factor ≤ Q', which fails from the next prime's square", pad=10, fontsize=13)
    ax.legend(loc="upper right", fontsize=10, ncol=2)
    rows = x4["rows"]
    Qs = np.array([int(q) for q in rows])
    bx.semilogx(Qs, [rows[str(q)]["precision"] for q in Qs], "o-", color=BLUE, lw=2.2, label="precision, n ≤ 20,000")
    bx.semilogx(Qs, [rows[str(q)]["auc"] for q in Qs], "s-", color=AQUA, lw=2.2, label="AUC (rank quality)")
    bx.set_ylim(0, 1.02)
    bx.set_xlabel("largest Bragg peak denominator Q")
    bx.set_title("More peaks push the fault line out (to about Q²), never past it; Hardy's series converges only conditionally", pad=10, fontsize=12.5)
    bx.legend(loc="lower right", fontsize=11)
    fig.subplots_adjust(hspace=0.35)
    return _finish(fig, path)


def _fig_spectra(path, x5, xs, curves):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, axs = plt.subplots(4, 1, figsize=(14, 11), dpi=100, sharex=True)
    lab = {"zeta": ("Riemann zeros (the real spectrum)", INK), "gue": ("GUE random matrix (same statistics)", BLUE),
           "shuffled": ("zeros with spacings shuffled", ORANGE), "poisson": ("Poisson (uncorrelated) levels", AQUA)}
    pp = [int(q) for q in range(2, 61) if von_mangoldt_upto(60)[q] > 0]
    for ax, name in zip(axs, ("zeta", "gue", "shuffled", "poisson")):
        t, col = lab[name]
        for q in pp:
            ax.axvline(q, color=RED, lw=0.7, alpha=0.35)
        ax.plot(xs, curves[name], color=col, lw=1.3)
        r = x5["rows"][name]
        ax.set_title(f"{t}:  precision {r['precision']:.2f}, AUC {r['auc_prime_powers']:.2f} on n ≤ {x5['X']}",
                     fontsize=12.5, loc="left")
        y = curves[name]
        lo, hi = np.percentile(y, [0.5, 99.5])
        ax.set_ylim(min(lo, -4), max(hi, 6))
    axs[-1].set_xlabel("x   (red lines = prime powers; each panel has its own vertical scale: the surrogates do not cancel, so their noise is 10-100× larger)")
    fig.suptitle(f"Rebuilding the primes from a spectrum of {x5['K']:,} resonances: only the exact zeta zeros work",
                 fontsize=15, y=0.995)
    fig.tight_layout()
    return _finish(fig, path)


def _fig_jitter(path, x5):
    from .explained import _plt, _finish, BLUE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=100)
    j = x5["jitter"]
    e = np.array([float(k) for k in j])
    p = np.array([v["precision"] for v in j.values()])
    a = np.array([v["auc"] for v in j.values()])
    ee = np.where(e == 0, 3e-4, e)
    ax.semilogx(ee, p, "o-", color=BLUE, lw=2.4, ms=8, label="precision")
    ax.semilogx(ee, a, "s-", color=AQUA, lw=2.4, ms=8, label="AUC")
    base = x5["rows"]["gue"]["precision"]
    ax.axhline(base, color=RED, ls="--", lw=1.4)
    ax.text(ee.max(), base + 0.02, "GUE surrogate (no arithmetic)", color=RED, ha="right", fontsize=11)
    ax.set_xlabel("measurement error per resonance (fraction of the mean spacing; leftmost point = exact)")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"How precisely must nature tune its resonances? (n ≤ {x5['X']}, {x5['K']:,} zeros)", pad=10)
    ax.legend(loc="lower left", fontsize=11)
    return _finish(fig, path)


def _fig_bandwidth(path, x6):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=100)
    Ks = np.array(x6["Ks"])
    cols = plt.cm.viridis(np.linspace(0.1, 0.95, len(x6["rows"])))
    for r, col in zip(x6["rows"], cols):
        ax.semilogx(Ks, r["precision"], color=col, lw=1.8, label=f"x ≈ {r['x']:,}")
    ax.axhline(x6["target"], color=MUTED, ls="--")
    ax.set_xlabel("number of resonances (zeta zeros) used")
    ax.set_ylabel("precision picking the prime powers")
    ax.set_title("Bigger numbers need more resonances", pad=10, fontsize=13)
    ax.legend(fontsize=9.5, ncol=2, loc="upper left")
    pts = [(r["x"], r["T_star"]) for r in x6["rows"] if r["T_star"]]
    if pts:
        xx, tt = np.array(pts).T
        bx.loglog(xx, tt, "o", color=RED, ms=9, label=f"exact separation: precision ≥ {x6['target']}")
        pa = np.array([(r["x"], r["T_auc90"]) for r in x6["rows"] if r["T_auc90"]])
        if pa.size:
            bx.loglog(pa[:, 0], pa[:, 1], "s", color=BLUE, ms=8, label="ranking only: AUC ≥ 0.90")
            gg = np.logspace(math.log10(pa[:, 0].min()), math.log10(pa[:, 0].max()), 50)
            bx.loglog(gg, x6["auc_law_c"] * 2 * np.pi * gg / np.log(gg), color=BLUE, lw=1.2,
                      label=f"T ≈ {x6['auc_law_c']:.2f} · 2πx / ln x (Ebrahem 2026 reports 1.03)")
        if x6["fit_b"]:
            g = np.logspace(math.log10(xx.min()), math.log10(xx.max() * 3), 50)
            bx.loglog(g, x6["fit_a"] * g ** x6["fit_b"], color=INK, lw=1.8,
                      label=f"fit  T* ≈ {x6['fit_a']:.2f} · x^{x6['fit_b']:.2f}")
            bx.loglog(g, 4 * g, color=MUTED, ls="--", lw=1.4, label="Gaussian-taper prediction  T = 4x")
    bx.set_xlabel("size of the numbers x")
    bx.set_ylabel("highest resonance needed T*")
    bx.set_title("The fault line: telling every neighbour apart needs T ∝ x;\nranking alone needs T ∝ x / ln x", pad=10, fontsize=13)
    bx.legend(fontsize=10.5, loc="upper left")
    return _finish(fig, path)


def _fig_n6(path, n6):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7), dpi=100)
    e = np.array(n6["edges"])
    mid = np.sqrt(e[:-1] * e[1:])
    names = {"0": ("spectral half only (zeros)", RED), "7": ("N6, Q = 7", ORANGE), "31": ("N6, Q = 31", AQUA),
             "97": ("N6, Q = 97", BLUE)}
    for k, r in n6["rows"].items():
        t, col = names.get(k, (k, INK))
        fe = r["first_error"]
        ax.loglog(mid, np.maximum(r["error_rate"], 1e-4), "o-", color=col, lw=2.2, ms=5,
                  label=f"{t}: first error at n = {fe:,}" if fe else f"{t}: no error")
    ax.axvline(n6["T"] / 4, color=MUTED, ls="--")
    ax.text(n6["T"] / 4 * 1.05, 2e-4, "T/4: neighbours blur\n(predicted)", color=MUTED, fontsize=11)
    ax.set_ylim(8e-5, 1.2)
    ax.set_xlabel("n (log scale)")
    ax.set_ylabel("share of n called wrongly (prime vs not)")
    ax.set_title(f"N6 Bragg-spectral detector with {n6['K']:,} zeros: the periodic half buys range,\n"
                 "the spectral half still runs out at a fixed multiple of T", pad=10)
    ax.legend(loc="upper left", fontsize=11)
    return _finish(fig, path)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def run(out="nature", quick=False):
    from .formulas.counting import zeta_zeros
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    R = {}
    K = 600 if quick else 5000
    zeros = zeta_zeros(K)

    x1 = x1_cicadas()
    R["X1"] = x1
    _fig_cicadas(os.path.join(out, "n01_cicadas.jpg"), x1)
    print(f"X1 done {time.time() - t0:.0f}s")

    x2 = x2_clocks(N=10**5 if quick else 10**6)
    R["X2"] = x2
    _fig_clocks(os.path.join(out, "n02_clocks.jpg"), x2)
    print(f"X2 done {time.time() - t0:.0f}s")

    x3 = x3_gauss(decades=(3, 4, 5) if quick else (3, 4, 5, 6, 7, 8), per=500 if quick else 2000)
    R["X3"] = x3
    _fig_gauss(os.path.join(out, "n03_interference.jpg"), x3, x3_example())
    print(f"X3 done {time.time() - t0:.0f}s")

    x4, curves4, lam4 = x4_bragg(N=5000 if quick else 20000)
    R["X4"] = x4
    _fig_bragg(os.path.join(out, "n04_crystal.jpg"), x4, curves4, lam4)
    print(f"X4 done {time.time() - t0:.0f}s")

    x5, xs5, curves5 = x5_spectra(zeros, X=300 if quick else 600)
    R["X5"] = x5
    _fig_spectra(os.path.join(out, "n05_spectra.jpg"), x5, xs5, curves5)
    _fig_jitter(os.path.join(out, "n06_precision.jpg"), x5)
    print(f"X5 done {time.time() - t0:.0f}s")

    x6 = x6_bandwidth(zeros, centres=(30, 60, 100, 200) if quick else (30, 60, 100, 200, 400, 700, 1000, 1500, 2000, 3000))
    R["X6"] = x6
    _fig_bandwidth(os.path.join(out, "n07_bandwidth.jpg"), x6)
    print(f"X6 done {time.time() - t0:.0f}s")

    n6 = n6_trial(zeros, X=1500 if quick else 6000)
    R["N6"] = n6
    _fig_n6(os.path.join(out, "n08_bragg_spectral.jpg"), n6)
    print(f"N6 done {time.time() - t0:.0f}s")

    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "nature.json"), "w") as f:
        json.dump(R, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return R
