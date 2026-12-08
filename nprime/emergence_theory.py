"""Study G1: a general theory of emergence (one nat beyond the parts, and hierarchies of it).

Definitions (paper docs/paper/emergence-theory):
  collective information  C_N(phi) = KL(P^phi || P_perp^phi),  P_perp = product of the part marginals
                          (the "shuffle" null: same parts, correlations destroyed)
  emergent                C_N >= 1 nat
  new phase (onset)       twin information D_N = KL(P_{+eps}^phi || P_{-eps}^phi) >= 1 nat
  level l+1 over level l  C computed with the level-l macros as parts (block shuffle)

What this module checks (every number in the paper comes from `run()`; `--quick` for CI):
  E1  exact 4x4 Ising: nat ledger TC(X) >= sum over hierarchy nodes of C (Theorem 2), all T
  E2  Curie-Weiss, exact: C_N bounded / ~sqrt N / ~N below / at / above threshold (Theorem 3),
      the bounded value 1/2 (chi - 1 - ln chi), the extensive rate I(m*), and the two onset
      exponents (shuffle null 2 beta = 1, twin null 2 beta + gamma = 2)
  E3  hierarchical Curie-Weiss, exact: level-2 threshold G_c = n / <M_b^2> (renormalised coupling),
      level-2 onset counted in blocks K* eps^2 -> 0.8417 * lambda / 2 (lambda = block kurtosis)
  E4  modular Kuramoto (simulation): global sync of clusters at K2 r1^2 = 2 Delta2
  E5  block percolation (simulation): clusters of local giants merge at n S1^2 c_out = 1
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, xlogy

X1_CW = 0.8417   # one-nat Curie-Weiss constant N* eps^2 (study Q1 onset theorem, nprime PR #104)


# ----------------------------------------------------------------------------- helpers
def kl(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    ok = p > 0
    return float((p[ok] * (np.log(p[ok]) - np.log(np.maximum(q[ok], 1e-300)))).sum())


def entropy(p):
    p = np.asarray(p, float)
    return float(-xlogy(p, p).sum())


def kl_log(lp, lq):
    """KL from log-probabilities (both normalised)."""
    p = np.exp(lp)
    ok = p > 0
    return float((p[ok] * (lp[ok] - lq[ok])).sum())


def _norm_log(lw):
    return lw - logsumexp(lw)


def _cross(xs, ys, level):
    for i in range(1, len(xs)):
        if ys[i - 1] < level <= ys[i]:
            f = (math.log(level) - math.log(max(ys[i - 1], 1e-300))) / (math.log(ys[i]) - math.log(max(ys[i - 1], 1e-300)))
            return float(math.exp(math.log(xs[i - 1]) + f * (math.log(xs[i]) - math.log(xs[i - 1]))))
    return None


def _slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    A = np.vstack([x, np.ones_like(x)]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    se = math.sqrt((r ** 2).sum() / max(1, len(x) - 2) / ((x - x.mean()) ** 2).sum()) if len(x) > 2 else float("nan")
    return float(c[0]), se, float(math.exp(c[1]))


# ----------------------------------------------------------------------------- E1 exact 4x4 Ising ledger
def ising_states(L=4):
    n = L * L
    s = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.int8) * 2 - 1
    idx = np.arange(n).reshape(L, L)
    right, down = np.roll(idx, -1, 1).ravel(), np.roll(idx, -1, 0).ravel()
    E = -(s * s[:, right]).sum(1) - (s * s[:, down]).sum(1)
    return s, E.astype(float), idx


def ising_ledger(T, s, E, idx, b=2):
    L = idx.shape[0]
    lw = -E / T
    p = np.exp(_norm_log(lw))
    n = L * L
    TC = n * math.log(2) - entropy(p)                       # marginals are +-1 with 1/2 by symmetry
    blocks = [idx[i:i + b, j:j + b].ravel() for i in range(0, L, b) for j in range(0, L, b)]
    K, nb = len(blocks), b * b
    Mb = np.stack([s[:, bl].sum(1) for bl in blocks], 1)    # block magnetisations, values -nb..nb step 2
    vals = np.arange(-nb, nb + 1, 2)
    binom = np.exp(gammaln(nb + 1) - gammaln((nb + vals) // 2 + 1) - gammaln((nb - vals) // 2 + 1) - nb * math.log(2))
    C1, TCblocks, pm_b = [], [], []
    for k, bl in enumerate(blocks):
        pm = np.array([p[Mb[:, k] == v].sum() for v in vals])
        pm_b.append(pm)
        C1.append(kl(pm, binom))                             # level 1: block magnetisation vs shuffled spins
        # TC within the block: H(spins in block) from the joint marginal of the block spins
        code = ((s[:, bl] + 1) // 2) @ (1 << np.arange(nb))
        pb = np.bincount(code, weights=p, minlength=1 << nb)
        TCblocks.append(nb * math.log(2) - entropy(pb))
    M = Mb.sum(1)
    valsM = np.arange(-n, n + 1, 2)
    pM = np.array([p[M == v].sum() for v in valsM])
    conv = np.array([1.0])
    for pm in pm_b:                                          # level-2 null: blocks shuffled as wholes
        conv = np.convolve(conv, pm)
    C2 = kl(pM, conv)
    binomN = np.exp(gammaln(n + 1) - gammaln((n + valsM) // 2 + 1) - gammaln((n - valsM) // 2 + 1) - n * math.log(2))
    C_direct = kl(pM, binomN)                                # one-step coarse-graining, spins shuffled
    # TC between blocks (grouping property): TC(X) = sum TC(block) + TC(block_1, ..., block_K)
    return dict(T=T, TC=TC, TC_blocks=float(sum(TCblocks)), TC_between=TC - float(sum(TCblocks)),
                C1=[float(c) for c in C1], C1_sum=float(sum(C1)), C2=C2, C_direct=C_direct,
                ledger_rhs=float(sum(C1)) + C2, ledger_ok=bool(TC + 1e-9 >= sum(C1) + C2),
                level1_ok=bool(all(c <= t + 1e-9 for c, t in zip(C1, TCblocks))),
                level2_ok=bool(C2 <= TC - sum(TCblocks) + 1e-9))


def exp_ledger(quick=False):
    s, E, idx = ising_states(4)
    Ts = [1.0, 1.5, 2.0, 2.269, 2.5, 3.0, 4.0, 6.0] if not quick else [1.5, 2.269, 4.0]
    return dict(L=4, block=2, Tc_inf=2 / math.log(1 + math.sqrt(2)), rows=[ising_ledger(T, s, E, idx) for T in Ts])


# ----------------------------------------------------------------------------- E2 Curie-Weiss grades
def cw_logp(N, K):
    M = np.arange(-N, N + 1, 2)
    lb = gammaln(N + 1) - gammaln((N + M) // 2 + 1) - gammaln((N - M) // 2 + 1)
    return M, lb - N * math.log(2), _norm_log(lb + K * M.astype(float) ** 2 / (2 * N))


def cw_C(N, K):
    M, lnull, lp = cw_logp(N, K)
    return kl_log(lp, lnull)


def cw_twin(N, eps):
    _, _, lp = cw_logp(N, 1 + eps)
    _, _, lm = cw_logp(N, 1 - eps)
    return kl_log(lp, lm)


def cw_mstar(K):
    return brentq(lambda m: m - math.tanh(K * m), 1e-12, 1.0) if K > 1 else 0.0


def rate_binary(m):
    return 0.5 * ((1 + m) * math.log(1 + m) + (1 - m) * math.log(1 - m)) if m < 1 else math.log(2)


def exp_grades(quick=False):
    Ns = np.unique(np.round(np.logspace(1, 4.3 if quick else 6, 18 if quick else 40)).astype(int))
    out = {}
    for lab, K in (("below", 0.8), ("critical", 1.0), ("above", 1.2)):
        Cs = [cw_C(int(N), K) for N in Ns]
        out[lab] = dict(K=K, C=Cs)
    chi = 1 / (1 - 0.8)
    pred_below = 0.5 * (chi - 1 - math.log(chi))
    m = cw_mstar(1.2)
    big = Ns >= Ns[-1] / 30
    crit_slope = _slope(Ns[big], np.array(out["critical"]["C"])[big])
    above_rate = out["above"]["C"][-1] / Ns[-1]
    # onset sizes under the two nulls
    eps = np.logspace(-2.5 if not quick else -1.6, -0.7, 12 if not quick else 5)
    Ngrid = np.unique(np.round(np.logspace(1, 7 if not quick else 5, 70 if not quick else 30)).astype(int))
    shuf, twin = [], []
    for e in eps:
        cs = [cw_C(int(N), 1 + e) for N in Ngrid]
        ts = [cw_twin(int(N), e) for N in Ngrid]
        shuf.append(float(Ngrid[int(np.argmax(np.array(cs) >= 1.0))]) if max(cs) >= 1 else None)
        twin.append(_cross(Ngrid, ts, 1.0))
    ok = [i for i in range(len(eps)) if shuf[i] and twin[i] and eps[i] <= 0.05]
    if len(ok) < 3:
        ok = [i for i in range(len(eps)) if shuf[i] and twin[i]]
    s_sh = _slope(eps[ok], np.array(shuf)[ok])
    s_tw = _slope(eps[ok], np.array(twin)[ok])
    # precursor window below threshold: C_inf = 1/2 (chi - 1 - ln chi) >= 1  <=>  chi >= x0
    x0 = brentq(lambda x: x - 1 - math.log(x) - 2.0, 1.0001, 50)
    return dict(N=Ns.tolist(), grades=out, pred_below=pred_below, measured_below=out["below"]["C"][-1],
                crit_exponent=crit_slope[0], crit_se=crit_slope[1], above_rate=above_rate, pred_rate=rate_binary(m), mstar=m,
                onset=dict(eps=eps.tolist(), shuffle=shuf, twin=twin, exp_shuffle=-s_sh[0], se_shuffle=s_sh[1],
                           exp_twin=-s_tw[0], se_twin=s_tw[1],
                           shuffle_const=[shuf[i] * rate_binary(cw_mstar(1 + eps[i])) for i in ok],
                           twin_const=[twin[i] * eps[i] ** 2 for i in ok]),
                precursor_chi=x0, precursor_eps=1 / x0)


# ----------------------------------------------------------------------------- E3 hierarchical Curie-Weiss
def block_logw(n, J):
    """Single block of n spins with intra coupling J: log weight of block magnetisation (unnormalised)."""
    m = np.arange(-n, n + 1, 2)
    return m, gammaln(n + 1) - gammaln((n + m) // 2 + 1) - gammaln((n - m) // 2 + 1) + J * m.astype(float) ** 2 / (2 * n)


def conv_power_log(lp, K):
    """log of the K-fold self-convolution of a pmf on a step-2 lattice (log-domain safe via scaling)."""
    p = np.exp(lp - lp.max())
    p /= p.sum()
    res, base, k = None, p, K
    while k:
        if k & 1:
            res = base if res is None else _fftconv(res, base)
        k >>= 1
        if k:
            base = _fftconv(base, base)
    return np.log(np.maximum(res, 1e-300))


def _fftconv(a, b):
    n = len(a) + len(b) - 1
    nf = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(a, nf) * np.fft.rfft(b, nf), nf)[:n]
    c = np.maximum(c, 0)
    return c / c.sum()


def log_conv_power(m, lg, K, nh=48):
    """Exact-to-double-precision log of the K-fold convolution of a symmetric block pmf exp(lg) on
    the lattice m (step 2). Plain FFT loses the tails (relative error ~1e-16 of the peak), and the
    level-2 tilt exp(G M^2 / 2Kn) makes those tails matter, so each part of the range is computed
    from an exponentially tilted copy whose mean sits there (Cramer/Esscher tilting)."""
    mf = m.astype(float)
    M = np.arange(-len(m) // 2 * 0 + m[0] * K, m[-1] * K + 1, 2).astype(float)
    best = np.full(len(M), -np.inf)
    mean_max = float(mf.max())
    # tilts h >= 0 with tilted block means spread over [0, max m]
    targets = np.linspace(0, 0.999 * mean_max, nh)
    hs = [0.0]
    for t in targets[1:]:
        hs.append(brentq(lambda h: float(np.dot(np.exp(_norm_log(lg + h * mf)), mf)) - t, 0, 50 + 50 / max(1e-9, mean_max - t)))
    for h in hs:
        lt = lg + h * mf
        lZ = logsumexp(lt)
        p = np.exp(lt - lZ)
        res, base, k = None, p, K
        while k:
            if k & 1:
                res = base if res is None else _fftconv_raw(res, base)
            k >>= 1
            if k:
                base = _fftconv_raw(base, base)
        valid = res > 1e-11 * res.max()
        est = np.where(valid, np.log(np.where(valid, res, 1.0)) - h * M + K * lZ, -np.inf)
        best = np.maximum(best, est)
    # symmetry: fill negative side from positive side
    best = np.maximum(best, best[::-1])
    return M, best


def _fftconv_raw(a, b):
    n = len(a) + len(b) - 1
    nf = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(a, nf) * np.fft.rfft(b, nf), nf)[:n]
    return np.maximum(c, 0)


_LC_CACHE = {}


def hcw_level2(n, J, K, G):
    """log pmf of the total magnetisation M (step 2) for K blocks of n spins (intra coupling J) with
    inter coupling G M^2 / (2 K n), and the level-2 null (blocks shuffled = K-fold convolution)."""
    key = (n, J, K)
    if key not in _LC_CACHE:
        m, lw = block_logw(n, J)
        M, lc = log_conv_power(m, _norm_log(lw), K)
        _LC_CACHE.clear()
        _LC_CACHE[key] = (M, _norm_log(lc))
    M, lconv = _LC_CACHE[key]
    lp = _norm_log(lconv + G * M ** 2 / (2 * K * n))
    return M, lp, lconv


def block_stats(n, J):
    m, lw = block_logw(n, J)
    p = np.exp(_norm_log(lw))
    m2 = float((p * m.astype(float) ** 2).sum())
    m4 = float((p * m.astype(float) ** 4).sum())
    lam = -(m4 - 3 * m2 ** 2) / m2 ** 2        # minus the standardised 4th cumulant (2 for +-1 spins)
    return m2, lam


def x1_of_lambda(lam):
    """One-nat twin constant for the limit law exp(-lam y^4/24 + x y^2/2): x1(lam) = x1(2) sqrt(lam/2)."""
    def D(x):
        f = lambda y, s: math.exp(-lam * y ** 4 / 24 + s * x * y * y / 2)
        Zp = quad(lambda y: f(y, 1), -40, 40, limit=400)[0]
        Zm = quad(lambda y: f(y, -1), -40, 40, limit=400)[0]
        Ey2 = quad(lambda y: y * y * f(y, 1), -40, 40, limit=400)[0] / Zp
        return x * Ey2 - math.log(Zp / Zm) - 1.0     # KL(Q_x||Q_-x) = x E_x[y^2] - ln(Zx/Z-x)
    return brentq(D, 0.05, 20)


def exp_hierarchy(quick=False):
    J = 1.3
    ns = [20, 40, 80, 160] if quick else [10, 20, 40, 80, 160, 320, 640]
    rows = []
    for n in ns:
        m2, lam = block_stats(n, J)
        Gc = n / m2
        rows.append(dict(n=n, J=J, m2=m2, lam=lam, Gc=Gc, Gc_pred_hard=1 / (n * cw_mstar(J) ** 2)))
    # level-2 onset in K at fixed n (twin across G_c): K* eps2^2 -> x1(lam)^2 = 0.8417 lam / 2
    onset = []
    eps2 = [0.2, 0.1, 0.05] if quick else [0.2, 0.1, 0.05, 0.025]
    for n in ([40] if quick else [20, 80, 320]):
        m2, lam = block_stats(n, J)
        Gc = n / m2
        Kmax = 2000 if quick else (40000 if n <= 20 else (12000 if n <= 80 else 3000))
        Ks = np.unique(np.round(np.logspace(0.5, math.log10(Kmax), 16 if quick else 26)).astype(int))
        D = {e: [] for e in eps2}
        for K in Ks:
            for e in eps2:
                M, lp, _ = hcw_level2(n, J, int(K), Gc * (1 + e))
                _, lm, _ = hcw_level2(n, J, int(K), Gc * (1 - e))
                D[e].append(kl_log(lp, lm))
        for e in eps2:
            Ks_ = _cross(Ks, D[e], 1.0)
            onset.append(dict(n=n, lam=lam, eps2=e, Kstar=Ks_, Kstar_eps2=(Ks_ * e * e if Ks_ else None),
                              pred=X1_CW * lam / 2, N_total=(Ks_ * n if Ks_ else None)))
    # disordered blocks: J = 0.5, G_c = n / <M_b^2> -> 1 - J (the ordinary single transition)
    dis = []
    for n in ([40] if quick else [20, 80, 320]):
        m2, lam = block_stats(n, 0.5)
        dis.append(dict(n=n, J=0.5, Gc=n / m2, pred=1 - 0.5, lam=lam))
    # level-2 shuffle information C2 (blocks shuffled) vs K, at G = 2 Gc, n = 40: grows ~K (extensive)
    n = 40
    m2, lam = block_stats(n, J)
    Gc = n / m2
    Kc = [4, 8, 16, 32, 64, 128] if quick else [4, 8, 16, 32, 64, 128, 256, 512, 1024]
    C2 = []
    for K in Kc:
        M, lp, lconv = hcw_level2(n, J, K, 2 * Gc)
        C2.append(kl_log(lp, _norm_log(lconv)))
    return dict(J=J, mstar=cw_mstar(J), blocks=rows, onset=onset, disordered=dis,
                x1_check=dict(lam2=x1_of_lambda(2.0) ** 2), C2=dict(n=n, G_over_Gc=2.0, K=Kc, C=C2))


# ----------------------------------------------------------------------------- E4 modular Kuramoto
def lorentz_q(k, loc, width):
    u = (np.arange(k) + 0.5) / k
    return loc + width * np.tan(np.pi * (u - 0.5))


def modular_kuramoto(M, n, K1, K2, D1, D2, steps=3000, dt=0.05, seed=0):
    rng = np.random.default_rng(seed)
    Om = lorentz_q(M, 0.0, D2)
    rng.shuffle(Om)
    w = (Om[:, None] + lorentz_q(n, 0.0, D1)[None, :])
    th = rng.uniform(0, 2 * np.pi, (M, n))
    R1, R2 = [], []

    def f(th):
        z = np.exp(1j * th)
        za = z.mean(1)
        Z = za.mean()
        return w + K1 * np.imag(za[:, None] * np.conj(z)) + K2 * np.imag(Z * np.conj(z)), za

    for t in range(steps):
        k1, za = f(th)
        k2, _ = f(th + 0.5 * dt * k1)
        th = th + dt * k2
        if t >= steps // 2 and t % 5 == 0:
            r1 = np.abs(za)
            R1.append(r1.mean())
            R2.append(abs(np.mean(za / np.maximum(r1, 1e-12))))      # order of the cluster phases
    return float(np.mean(R1)), float(np.mean(R2))


def exp_kuramoto(quick=False):
    M, n = (40, 40) if quick else (200, 100)
    D1, D2 = 1.0, 0.1
    K1s = [3.0, 6.0] if quick else [2.5, 3.0, 4.0, 8.0]
    rows = []
    for K1 in K1s:
        r1p = math.sqrt(1 - 2 * D1 / K1)
        K2c = 2 * D2 / r1p ** 2
        grid = K2c * np.array([0.5, 1.0, 1.5, 2.5] if quick else [0.3, 0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0])
        pts = []
        for K2 in grid:
            r1, r2 = modular_kuramoto(M, n, K1, float(K2), D1, D2, steps=1200 if quick else 3000)
            pts.append(dict(K2=float(K2), r1=r1, R2=r2, x=float(K2) * r1 ** 2 / (2 * D2),
                            R2_pred=math.sqrt(max(0.0, 1 - 2 * D2 / (float(K2) * r1 ** 2)))))
        rows.append(dict(K1=K1, r1_pred=r1p, K2c_pred=K2c, naive_K2c=2 * D2, pts=pts))
    return dict(M=M, n=n, D1=D1, D2=D2, rows=rows)


# ----------------------------------------------------------------------------- E5 block percolation
def giant_frac(c):
    if c <= 1:
        return 0.0
    return brentq(lambda S: S - 1 + math.exp(-c * S), 1e-9, 1.0)


def block_percolation(M, n, cin, cout, seed=0):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rng = np.random.default_rng(seed)
    N = M * n
    e_in = rng.poisson(cin * n / 2 * M)
    blk = rng.integers(0, M, e_in)
    a = blk * n + rng.integers(0, n, e_in)
    b = blk * n + rng.integers(0, n, e_in)
    e_out = rng.poisson(cout * N / 2)
    a2 = rng.integers(0, N, e_out)
    b2 = rng.integers(0, N, e_out)
    keep = (a2 // n) != (b2 // n)
    u = np.concatenate([a, a2[keep]])
    v = np.concatenate([b, b2[keep]])
    A = coo_matrix((np.ones(len(u), np.int8), (u, v)), shape=(N, N))
    _, lab = connected_components(A, directed=False)
    # local giants: for each block, the label holding most of the block's nodes
    lb = lab.reshape(M, n)
    giants = np.array([np.bincount(row).argmax() for row in lb])
    S1 = float(np.mean([(row == g).mean() for row, g in zip(lb, giants)]))
    vals, cnt = np.unique(giants, return_counts=True)
    return S1, float(cnt.max() / M)


def exp_percolation(quick=False):
    M, n = (100, 300) if quick else (400, 1000)
    rows = []
    for cin in ([2.0] if quick else [1.5, 2.0, 3.0]):
        S1 = giant_frac(cin)
        mu_grid = [0.5, 1.0, 2.0, 4.0] if quick else [0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]
        pts = []
        for mu in mu_grid:
            cout = mu / (n * S1 ** 2)
            vals = [block_percolation(M, n, cin, cout, seed=s) for s in range(2 if quick else 6)]
            s1 = float(np.mean([v[0] for v in vals]))
            r2 = float(np.mean([v[1] for v in vals]))
            pts.append(dict(cout=cout, mu=mu, mu_meas=n * s1 ** 2 * cout, S1=s1, R2=r2, R2_pred=giant_frac(mu)))
        rows.append(dict(cin=cin, S1_pred=S1, naive_cout=max(0.0, 1 - cin), pts=pts))
    return dict(M=M, n=n, rows=rows)


# ----------------------------------------------------------------------------- run
def run(out="emergence_theory", quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = dict(study="G1 general theory of emergence", quick=quick)
    for name, fn in (("ledger", exp_ledger), ("grades", exp_grades), ("hierarchy", exp_hierarchy),
                     ("kuramoto", exp_kuramoto), ("percolation", exp_percolation)):
        t = time.time()
        res[name] = fn(quick)
        log(f"[G1] {name} done in {time.time() - t:.1f} s")
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res
