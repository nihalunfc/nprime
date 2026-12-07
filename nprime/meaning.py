"""Phase 7M: meanings for mathematics with no known use.

Each experiment takes a structure that is usually called "useless" and tests one
concrete reading of it through the project's three lenses: emergence onset
(at what size does a collective behaviour appear), networks (expansion, mixing,
spectra) and entropy / time (how fast information is produced, what clock a
process keeps). Every experiment returns plain numbers; `run` writes them to
JSON and `figures` draws them. Labels used in the write-up: Proven,
Established, Empirical, Speculative, Negative.

  E1  Moonshine and partitions as thermodynamics: the level n* where the
      Cardy (black-hole) entropy explains the state count to within eps.
  E2  Banach-Tarski rotations as a network: spectral gap of the two free
      rotations on spherical harmonics vs the Ramanujan bound sqrt(3)/2.
  E3  Primes as knots: the Legendre "linking" matrix of primes vs a random
      sign matrix (semicircle, spectral edge, triangle balance).
  E4  p-adic diffusion as a clock: entropy grows as (1/alpha) ln t, for every p.
  E5  Octonions: how many factors before bracketing order erases the product.
  E6  Sporadic and simple groups as networks: random Cayley graphs of M11, M12,
      A8, PSL(2,q) vs random 4-regular graphs and the Ramanujan bound.
  E7  Irregular primes (the primes inside exotic-sphere counts): Poisson(1/2)
      maximum-entropy law for the irregularity index.
  E8  Large cardinals and Goodstein: an unprovable clock (negative for
      physics, exact for time scales).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import numba

# ----------------------------------------------------------------------------
# E1  thermal onset of counting functions (eta^-c, j, mock theta f)
# ----------------------------------------------------------------------------


def sigma_list(N):
    s = [0] * (N + 1)
    for d in range(1, N + 1):
        for m in range(d, N + 1, d):
            s[m] += d
    return s


def eta_power_coeffs(c, N, sig=None):
    """Exact coefficients of prod (1-q^k)^(-c) via a(n) = (c/n) sum sigma(k) a(n-k)."""
    sig = sig or sigma_list(N)
    a = [0] * (N + 1)
    a[0] = 1
    for n in range(1, N + 1):
        t = 0
        for k in range(1, n + 1):
            t += sig[k] * a[n - k]
        t *= c
        assert t % n == 0
        a[n] = t // n
    return a


def j_coeffs(N, sig=None):
    """Coefficients c(n), n = -1..N-1, of j(q) - 744 = E4^3 / Delta. c(1) = 196884."""
    sig = sig or sigma_list(N + 1)
    s3 = [0] * (N + 2)
    for d in range(1, N + 2):
        for m in range(d, N + 2, d):
            s3[m] += d ** 3
    e4 = [1] + [240 * s3[n] for n in range(1, N + 2)]
    e42 = [sum(e4[i] * e4[n - i] for i in range(n + 1)) for n in range(N + 2)]
    e43 = [sum(e42[i] * e4[n - i] for i in range(n + 1)) for n in range(N + 2)]
    inv = eta_power_coeffs(24, N + 1, sig)          # 1/Delta = q^-1 sum inv[n] q^n
    j = [sum(e43[i] * inv[n - i] for i in range(n + 1)) for n in range(N + 2)]   # coeff of q^(n-1)
    out = {n - 1: j[n] for n in range(N + 2)}
    out[0] -= 744
    return out


def mock_theta_f(N):
    """Ramanujan's third-order mock theta f(q) = sum q^(n^2) / (-q;q)_n^2, exact to q^N."""
    tot = [0] * (N + 1)
    n = 0
    while n * n <= N:
        ser = [0] * (N + 1)
        ser[n * n] = 1
        for k in range(1, n + 1):          # divide twice by (1 + q^k)
            for _ in range(2):
                for m in range(k, N + 1):
                    ser[m] -= ser[m - k]
        for m in range(N + 1):
            tot[m] += ser[m]
        n += 1
    return tot


def _onset(ns, err, eps):
    """Smallest n with err(m) <= eps for all m >= n in the sample (None if never)."""
    ok = err <= eps
    if not ok[-1]:
        return None
    bad = np.where(~ok)[0]
    return int(ns[bad[-1] + 1]) if len(bad) else int(ns[0])


def e1_thermal_onset(N=2000, cs=(1, 2, 3, 4, 6, 8, 12, 24)):
    sig = sigma_list(N + 2)
    ns = np.arange(10, N + 1)
    fams = {}
    for c in cs:
        a = eta_power_coeffs(c, N, sig)
        fams[f"eta^-{c}"] = dict(c=c, lnA=[math.log(a[n]) for n in ns], shift=-c / 24)
    jc = j_coeffs(N, sig)
    fams["j (Monster)"] = dict(c=24, lnA=[math.log(jc[n]) for n in ns], shift=0.0)
    f = mock_theta_f(N)
    fams["mock theta f"] = dict(c=0.25, lnA=[math.log(abs(f[n])) for n in ns], shift=-1 / 24)
    res = {}
    for name, d in fams.items():
        c, lnA = d["c"], np.array(d["lnA"])
        S0 = 2 * math.pi * np.sqrt(c * (ns + d["shift"]) / 6)       # Cardy entropy
        err = np.abs(lnA - S0) / lnA
        # asymptotic model ln A = S0 - b ln n + a0 + a1/sqrt(n): fit on the top half
        top = ns > N // 2
        X = np.column_stack([-np.log(ns), np.ones_like(ns, float), 1 / np.sqrt(ns)])
        coef, *_ = np.linalg.lstsq(X[top], (lnA - S0)[top], rcond=None)
        # extrapolate onset with the fitted asymptotic for eps not reached in range
        big = np.unique(np.logspace(1, 9, 4000).astype(np.int64))
        S0b = 2 * math.pi * np.sqrt(c * (big + d["shift"]) / 6)
        lnAb = S0b + coef[0] * -np.log(big) + coef[1] + coef[2] / np.sqrt(big)
        errb = np.abs(lnAb - S0b) / lnAb
        on = {}
        for eps in (0.2, 0.1, 0.05, 0.01):
            exact = _onset(ns, err, eps)
            on[str(eps)] = dict(exact=exact, extrapolated=_onset(big, errb, eps))
        res[name] = dict(c=c, b_fit=float(coef[0]), b_theory=(c + 3) / 4 if name.startswith("eta") else None,
                         err_at=dict((str(n), float(err[n - 10])) for n in (100, 500, 1000, N) if n <= N), onset=on,
                         curve_n=ns[::20].tolist(), curve_err=err[::20].tolist())
    res["checks"] = dict(j1=jc[1] == 196884, j2=jc[2] == 21493760, mock_f_start=f[:8] == [1, 1, -2, 3, -3, 3, -5, 7],
                         p100=eta_power_coeffs(1, 100, sig)[100] == 190569292)
    return res


# ----------------------------------------------------------------------------
# E2  Banach-Tarski rotations on spherical harmonics
# ----------------------------------------------------------------------------


def _quad(l):
    x, w = np.polynomial.legendre.leggauss(l + 1)
    th = np.arccos(x)
    nphi = 2 * l + 2
    ph = np.arange(nphi) * 2 * np.pi / nphi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W = np.outer(w, np.full(nphi, 2 * np.pi / nphi))
    P = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1).reshape(-1, 3)
    return P, W.ravel()


def _Y(l, P):
    from scipy.special import sph_harm_y
    th = np.arccos(np.clip(P[:, 2], -1, 1))
    ph = np.arctan2(P[:, 1], P[:, 0])
    return np.stack([sph_harm_y(l, m, th, ph) for m in range(-l, l + 1)], 1)


def hecke_spectrum(rots, l):
    """Eigenvalues of T = (1/2k) sum (rho_l(R) + rho_l(R)^-1) on degree-l harmonics."""
    P, W = _quad(2 * l)
    Y0 = _Y(l, P)
    T = 0
    for R in rots:
        D = (Y0.conj() * W[:, None]).T @ _Y(l, P @ R)
        T = T + D + D.conj().T
    T = T / (2 * len(rots))
    return np.linalg.eigvalsh((T + T.conj().T) / 2)


def bt_rotations():
    c, s = 1 / 3, math.sqrt(8) / 3
    A = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    B = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return A, B


def free_check(A, B, L=9):
    """All reduced words of length <= L in A, B give distinct rotations (numerical, tol 1e-9)."""
    gens = [A, B, A.T, B.T]
    inv = {0: 2, 1: 3, 2: 0, 3: 1}
    level = [(np.eye(3), -1)]
    mats = [np.eye(3)]
    for _ in range(L):
        new = []
        for M, last in level:
            for g in range(4):
                if last >= 0 and g == inv[last]:
                    continue
                new.append((M @ gens[g], g))
        level = new
        mats += [m for m, _ in new]
    X = np.round(np.array([m.ravel() for m in mats]), 9)
    distinct = len(np.unique(X, axis=0))
    return dict(words=len(mats), distinct=int(distinct), free_to_length=L if distinct == len(mats) else None)


def e2_banach_tarski(L=40, seeds=4, quick=False):
    from scipy.spatial.transform import Rotation as Rot
    ls = list(range(1, L + 1))
    bound = math.sqrt(3) / 2
    A, B = bt_rotations()
    bt = [float(np.abs(hecke_spectrum([A, B], l)).max()) for l in ls]
    rnd = []
    for sd in range(seeds):
        R = Rot.random(2, random_state=100 + sd).as_matrix()
        rnd.append([float(np.abs(hecke_spectrum(list(R), l)).max()) for l in ls])
    # pooled eigenvalues of the BT operator vs Kesten-McKay for the 4-regular tree
    pool = np.concatenate([hecke_spectrum([A, B], l) for l in range(max(ls) - 9, max(ls) + 1)])
    fc = free_check(A, B, L=7 if quick else 9)
    h = 0.5 * math.log(3)          # Avez entropy of simple random walk on F2 (exact)
    return dict(ls=ls, bound=bound, bt=bt, random=rnd, bt_max=max(bt), bt_max_l=ls[int(np.argmax(bt))],
                random_exceed=[int(sum(v > bound + 1e-9 for v in r)) for r in rnd],
                pooled=pool.tolist(), free=fc, entropy_rate_nats=h, speed=0.5)


# ----------------------------------------------------------------------------
# E3  Legendre linking matrix of primes
# ----------------------------------------------------------------------------


@numba.njit(cache=True)
def _jacobi(a, n):
    a %= n
    r = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 == 3 or n % 8 == 5:
                r = -r
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            r = -r
        a %= n
    return r if n == 1 else 0


@numba.njit(cache=True)
def legendre_matrix(P):
    """M[i, j] = (P[j] / P[i]) (Legendre symbol), zero diagonal."""
    n = len(P)
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                S[i, j] = _jacobi(P[j], P[i])
    return S


def e3_prime_links(sizes=(250, 500, 1000, 2000, 4000), seeds=3):
    from sympy import primerange
    allp = np.array(list(primerange(5, 120000)), dtype=np.int64)
    out = {}
    for cls in (1, 3):
        Q = allp[allp % 4 == cls]
        rows = []
        for n in sizes:
            S = legendre_matrix(Q[:n])
            herm = S if cls == 1 else 1j * S
            sym_err = float(np.abs(S - S.T).max() if cls == 1 else np.abs(S + S.T).max())
            e = np.linalg.eigvalsh(herm) / math.sqrt(n)
            rs = []
            for sd in range(seeds):
                rng = np.random.default_rng(sd)
                R = np.triu(rng.choice([-1.0, 1.0], (n, n)), 1)
                R = R + R.T if cls == 1 else 1j * (R - R.T)
                rs.append(float(np.abs(np.linalg.eigvalsh(R)).max() / math.sqrt(n)))
            tri = float(np.real(np.trace(S @ S @ S)) / (n * (n - 1) * (n - 2))) if cls == 1 else None
            from scipy.stats import kstest
            semi = lambda x: np.where(x < -2, 0, np.where(x > 2, 1, 0.5 + (x * np.sqrt(np.clip(4 - x * x, 0, None)) / 4 + np.arcsin(np.clip(x / 2, -1, 1))) / math.pi))
            rows.append(dict(n=n, pmax=int(Q[n - 1]), edge=float(np.abs(e).max()), edge_random=float(np.mean(rs)),
                             edge_random_sd=float(np.std(rs)), ks_semicircle=float(kstest(e, semi).statistic),
                             triangle=tri, plus_share=float((S > 0).sum() / (n * (n - 1))), reciprocity_err=sym_err))
        out["p=1 mod 4 (symmetric)" if cls == 1 else "p=3 mod 4 (antisymmetric)"] = rows
    n = sizes[-1]
    S = legendre_matrix(Q[:n] if False else allp[allp % 4 == 1][:n])
    out["hist_eigs"] = (np.linalg.eigvalsh(S) / math.sqrt(n)).tolist()
    return out


# ----------------------------------------------------------------------------
# E4  p-adic (Vladimirov) diffusion entropy
# ----------------------------------------------------------------------------


def padic_entropy(p, L, alpha, ts):
    N = p ** L
    y = np.arange(N)
    v = np.zeros(N, int)
    for k in range(1, L):
        v[(y % p ** k) == 0] = k
    K = (float(p) ** v) ** (1 + alpha) / N      # |y|_p^(-1-alpha) d(Haar)
    K[0] = 0
    lam = np.real(np.fft.fft(K)) - K.sum()
    S = []
    for t in ts:
        P = np.real(np.fft.ifft(np.exp(t * lam)))
        P = np.clip(P, 1e-300, None)
        P /= P.sum()
        S.append(float(-(P * np.log(P)).sum()))
    return np.array(S)


def e4_padic_clock():
    ts = np.logspace(-6, 9, 61)
    rows, curves = [], {}
    for p, L in ((2, 16), (3, 10), (5, 7), (7, 6)):
        for a in (0.5, 1.0, 2.0):
            S = padic_entropy(p, L, a, ts)
            sl = np.gradient(S, np.log(ts))
            mid = (S > 0.25 * S.max()) & (S < 0.75 * S.max())
            rows.append(dict(p=p, L=L, alpha=a, slope=float(sl[mid].mean()), theory=1 / a,
                             S_final_over_max=float(S[-1] / math.log(p ** L))))
            if a == 1.0 or p == 3:
                curves[f"p={p},a={a}"] = S.tolist()
    # Euclidean control: 1-D lattice diffusion on a ring of 2^16 sites, slope 1/2
    N = 2 ** 16
    k = 2 * np.pi * np.fft.fftfreq(N)
    lam = 2 * (np.cos(k) - 1)
    Se = []
    for t in ts:
        P = np.clip(np.real(np.fft.ifft(np.exp(t * lam))), 1e-300, None)
        P /= P.sum()
        Se.append(float(-(P * np.log(P)).sum()))
    Se = np.array(Se)
    m = (Se > 2) & (Se < 0.75 * math.log(N))
    return dict(ts=ts.tolist(), rows=rows, curves=curves, ring_curve=Se.tolist(),
                ring_slope=float(np.gradient(Se, np.log(ts))[m].mean()))


# ----------------------------------------------------------------------------
# E5  octonion bracketing
# ----------------------------------------------------------------------------


def _qmul(a, b):
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3, a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                     a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1, a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0], -1)


def _qconj(a):
    return a * np.array([1, -1, -1, -1])


def omul(x, y):
    """Cayley-Dickson: (a,b)(c,d) = (ac - d*b, da + bc*)."""
    a, b, c, d = x[..., :4], x[..., 4:], y[..., :4], y[..., 4:]
    return np.concatenate([_qmul(a, c) - _qmul(_qconj(d), b), _qmul(d, a) + _qmul(b, _qconj(c))], -1)


def all_bracketings(xs, mul):
    n = len(xs)
    T = {(i, i + 1): xs[i][None, :] for i in range(n)}
    for span in range(2, n + 1):
        for i in range(n - span + 1):
            j = i + span
            parts = []
            for k in range(i + 1, j):
                L, R = T[(i, k)], T[(k, j)]
                parts.append(mul(L[:, None, :], R[None, :, :]).reshape(-1, xs.shape[1]))
            T[(i, j)] = np.concatenate(parts)
    return T[(0, n)]


def e5_octonions(nmax=11, trials=30, quick=False):
    rng = np.random.default_rng(7)
    nmax = 9 if quick else nmax
    rows = []
    for n in range(2, nmax + 1):
        R, ang, R4 = [], [], []
        for _ in range(trials):
            xs = rng.normal(size=(n, 8))
            xs /= np.linalg.norm(xs, axis=1, keepdims=True)
            prods = all_bracketings(xs, omul)
            m = prods.mean(0)
            R.append(float(np.linalg.norm(m)))
            ang.append(float(np.mean(prods @ prods[0])))
            qs = xs[:, :4] / np.linalg.norm(xs[:, :4], axis=1, keepdims=True)
            R4.append(float(np.linalg.norm(all_bracketings(qs, _qmul).mean(0))))
        M = len(prods)
        rows.append(dict(n=n, bracketings=M, R=float(np.mean(R)), R_sd=float(np.std(R)), quaternion_R=float(np.mean(R4)),
                         random_R=float(math.sqrt(1 / M)), mean_cos_to_first=float(np.mean(ang))))
    # norm check (octonions are a composition algebra)
    x, y = rng.normal(size=(2, 1000, 8))
    nerr = float(np.abs(np.linalg.norm(omul(x, y), axis=1) - np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)).max())
    # alternativity check x(xy) = (xx)y
    aerr = float(np.abs(omul(x, omul(x, y)) - omul(omul(x, x), y)).max())
    return dict(rows=rows, norm_err=nerr, alternative_err=aerr)


# ----------------------------------------------------------------------------
# E6  Cayley graphs of sporadic / simple groups
# ----------------------------------------------------------------------------


def _perm_group_elements(gens, n):
    gens = [np.array(g) for g in gens]
    start = tuple(range(n))
    idx = {start: 0}
    order = [np.array(start)]
    head = 0
    while head < len(order):
        p = order[head]
        head += 1
        for g in gens:
            q = tuple(g[p])
            if q not in idx:
                idx[q] = len(order)
                order.append(np.array(q))
    return np.array(order), idx


def _cycles_to_perm(n, cycles):
    p = list(range(n))
    for c in cycles:
        for i in range(len(c)):
            p[c[i] - 1] = c[(i + 1) % len(c)] - 1
    return p


GROUPS = {
    "M11": (11, [[(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)], [(3, 7, 11, 8), (4, 10, 5, 6)]], 7920),
    "M12": (12, [[(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)], [(3, 7, 11, 8), (4, 10, 5, 6)],
                 [(1, 12), (2, 11), (3, 6), (4, 8), (5, 9), (7, 10)]], 95040),
    "A8": (8, [[(1, 2, 3)], [(2, 3, 4, 5, 6, 7, 8)]], 20160),
}


def cayley_lambda(E, idx, a, b):
    """Second-largest |eigenvalue| of the 4-regular Cayley graph Cay(G, {a, b, a^-1, b^-1})."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    n = len(E)
    rows, cols = [], []
    keys = [tuple(e) for e in E]
    for s in (a, b):
        tgt = np.array([idx[tuple(s[e])] for e in E])
        rows += list(range(n))
        cols += tgt.tolist()
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    A = A + A.T
    ev = eigsh(A, k=4, which="LA", return_eigenvectors=False)
    ev2 = eigsh(A, k=2, which="SA", return_eigenvectors=False)
    top = sorted(ev)[::-1]
    return float(max(top[1], abs(min(ev2)))), float(top[0])


def e6_groups(pairs=4, quick=False):
    from .prime_uses import random_regular
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    rng = np.random.default_rng(11)
    out = {}
    names = ["M11", "A8"] if quick else ["M11", "A8", "M12"]
    for name in names:
        n, cyc, want = GROUPS[name]
        gens = [_cycles_to_perm(n, c) for c in cyc]
        E, idx = _perm_group_elements(gens, n)
        assert len(E) == want, (name, len(E))
        lam = []
        for _ in range(pairs):
            while True:
                a, b = E[rng.integers(len(E))], E[rng.integers(len(E))]
                # generate the whole group? check by BFS size
                if len(_perm_group_elements([a, b], n)[0]) == want:
                    break
            lam.append(cayley_lambda(E, idx, a, b)[0])
        rr = []
        for sd in range(pairs):
            A = random_regular(len(E), 4, seed=sd)
            ev = eigsh(A.astype(float), k=3, which="LA", return_eigenvectors=False)
            ev2 = eigsh(A.astype(float), k=1, which="SA", return_eigenvectors=False)
            rr.append(float(max(sorted(ev)[-2], abs(ev2[0]))))
        out[name] = dict(order=len(E), lambda2=lam, random_regular=rr, ramanujan=2 * math.sqrt(3))
    return out


# ----------------------------------------------------------------------------
# E7  irregular primes and Poisson(1/2)
# ----------------------------------------------------------------------------


@numba.njit(cache=True)
def _irreg_index(p):
    """Number of even k in [2, p-3] with p | numerator(B_k), via B_k mod p from
    the power-series inverse of (e^x - 1)/x mod p (O(p^2))."""
    # coefficients of (e^x-1)/x = sum x^n/(n+1)!  mod p
    inv = np.ones(p + 1, np.int64)
    for i in range(2, p + 1):
        inv[i] = (p - (p // i) * inv[p % i] % p) % p
    fact_inv = np.ones(p + 1, np.int64)
    for i in range(1, p):
        fact_inv[i] = fact_inv[i - 1] * inv[i] % p
    M = p - 2
    a = np.zeros(M + 1, np.int64)
    for n in range(M + 1):
        a[n] = fact_inv[n + 1] if n + 1 < p else 0
    b = np.zeros(M + 1, np.int64)      # b = 1/a,  B_n = n! b_n
    b[0] = 1
    for n in range(1, M + 1):
        s = 0
        for k in range(1, n + 1):
            s = (s + a[k] * b[n - k]) % p
        b[n] = (p - s) % p
    cnt = 0
    for k in range(2, p - 2, 2):
        if b[k] == 0:
            cnt += 1
    return cnt


def e7_irregular(pmax=6000):
    from sympy import primerange
    ps = list(primerange(5, pmax))
    idx = np.array([_irreg_index(p) for p in ps])
    known = [37, 59, 67, 101, 103, 131, 149, 157]
    first = [p for p, i in zip(ps, idx) if i > 0][:8]
    ks = np.arange(0, 5)
    emp = np.array([(idx == k).mean() for k in ks])
    pois = np.array([math.exp(-0.5) * 0.5 ** k / math.factorial(k) for k in ks])
    H = lambda q: float(-(q[q > 0] * np.log2(q[q > 0])).sum())
    return dict(pmax=pmax, n_primes=len(ps), irregular_share=float((idx > 0).mean()), theory=1 - math.exp(-0.5),
                index_dist=emp.tolist(), poisson=pois.tolist(), entropy_bits=H(emp), poisson_entropy_bits=H(pois),
                first_irregular=first, first_ok=first == known, max_index=int(idx.max()),
                max_index_prime=int(ps[int(np.argmax(idx))]))


# ----------------------------------------------------------------------------
# E8  Goodstein: an unprovable clock
# ----------------------------------------------------------------------------


def _hered(n, b):
    """Write n in hereditary base b, return a nested list [(exp_tree, coeff), ...]."""
    out = []
    e = 0
    while n:
        c = n % b
        if c:
            out.append((_hered(e, b), c))
        n //= b
        e += 1
    return out


def _eval(t, b):
    return sum(c * b ** _eval(e, b) for e, c in t)


def goodstein(n, steps=10 ** 6):
    seq = [n]
    b = 2
    while n and len(seq) < steps:
        n = _eval(_hered(n, b), b + 1) - 1
        b += 1
        seq.append(n)
    return seq


def e8_goodstein():
    rows = []
    for m in (1, 2, 3):
        s = goodstein(m)
        rows.append(dict(start=m, length=len(s) - 1, terminated=s[-1] == 0))
    s4 = goodstein(4, steps=60)
    digits = [len(str(v)) for v in s4]
    # exact length for m=4 (Kirby-Paris / known): 3 * 2^402653211 - 2 steps
    return dict(rows=rows, g4_first_digits=digits, g4_length_log10=float(math.log10(3) + 402653211 * math.log10(2)))


# ----------------------------------------------------------------------------


def run(out, quick=False):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {}
    R["E1"] = e1_thermal_onset(N=600 if quick else 2000, cs=(1, 24) if quick else (1, 2, 3, 4, 6, 8, 12, 24))
    print("E1", round(time.time() - t0), flush=True)
    R["E2"] = e2_banach_tarski(L=12 if quick else 40, seeds=2 if quick else 4, quick=quick)
    print("E2", round(time.time() - t0), flush=True)
    R["E3"] = e3_prime_links(sizes=(200, 400) if quick else (250, 500, 1000, 2000, 4000), seeds=2 if quick else 3)
    print("E3", round(time.time() - t0), flush=True)
    R["E4"] = e4_padic_clock()
    print("E4", round(time.time() - t0), flush=True)
    R["E5"] = e5_octonions(quick=quick)
    print("E5", round(time.time() - t0), flush=True)
    R["E6"] = e6_groups(pairs=2 if quick else 4, quick=quick)
    print("E6", round(time.time() - t0), flush=True)
    R["E7"] = e7_irregular(pmax=1500 if quick else 6000)
    print("E7", round(time.time() - t0), flush=True)
    R["E8"] = e8_goodstein()
    R["E10"] = e10_rotation_sets(L=6 if quick else 40, Lbt=6 if quick else 58)
    print("E10", round(time.time() - t0), flush=True)
    R["E12"] = e12_hecke(L=6 if quick else 40)
    print("E12", round(time.time() - t0), flush=True)
    R["E11"] = e11_jacobi_control(sizes=(300,) if quick else (1000, 2000, 4000, 8000))
    print("E11", round(time.time() - t0), flush=True)
    R["E9"] = e9_sato_tate(N=3000 if quick else 60000)
    print("E9", round(time.time() - t0), flush=True)
    R["checks"] = checks(R)
    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "M_meaning.json"), "w") as f:
        json.dump(R, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return R


def checks(R):
    c = dict(R["E1"]["checks"])
    c["E2_free"] = R["E2"]["free"]["free_to_length"] is not None
    c["E3_reciprocity"] = all(r["reciprocity_err"] == 0 for k, v in R["E3"].items() if k != "hist_eigs" for r in v)
    c["E4_slope_alpha1"] = all(abs(r["slope"] - 1) < 0.05 for r in R["E4"]["rows"] if r["alpha"] == 1.0)
    c["E5_composition"] = R["E5"]["norm_err"] < 1e-12 and R["E5"]["alternative_err"] < 1e-12
    c["E7_first_irregular"] = R["E7"]["first_ok"]
    c["E9_tau"] = R["E9"]["tau_ok"] and R["E9"]["deligne_ok"]
    c["E10_lps_ramanujan"] = R["E10"]["LPS p = 5 (all 6 generators; proven Ramanujan)"]["breaks"] == 0
    c["E12_bt_in_hecke"] = R["E12"]["contains_bt"] and R["E12"]["rotations"] == 40
    c["E8_goodstein_3"] = R["E8"]["rows"][2]["length"] == 5
    return c


# ----------------------------------------------------------------------------
# E9  Sato-Tate onset for Ramanujan's tau (discrepancy rate <-> RH for Sym^k)
# ----------------------------------------------------------------------------

_MODS = (2147483647, 2147483629, 2147483587, 2147483579)   # four primes < 2^31; product ~2^124 > 2 max|tau(n)| for n <= 1e5 (Deligne)


@numba.njit(cache=True)
def _tau_mod(N, m, sig):
    """tau(n) mod m for n <= N from Delta = q prod (1-q^k)^24:
    a(n) = (-24/n) sum_{k<=n} sigma(k) a(n-k) for prod (1-q^k)^24, tau(n+1) = a(n)."""
    a = np.zeros(N, np.int64)
    a[0] = 1
    for n in range(1, N):
        s = 0
        for k in range(1, n + 1):
            s = (s + (sig[k] % m) * a[n - k]) % m
        s = (m - (s * 24) % m) % m
        e, b, inv = m - 2, n % m, 1
        while e:
            if e & 1:
                inv = inv * b % m
            b = b * b % m
            e >>= 1
        a[n] = s * inv % m
    return a


def tau_exact(N):
    sig = np.array(sigma_list(N), dtype=np.int64)
    from sympy.ntheory.modular import crt
    rs = [_tau_mod(N, m, sig) for m in _MODS]
    M = math.prod(_MODS)
    out = [0] * (N + 1)
    for n in range(N):
        x = int(crt(list(_MODS), [int(r[n]) for r in rs])[0])
        if x > M // 2:
            x -= M
        out[n + 1] = x
    return out


def e9_sato_tate(N=30000):
    from sympy import primerange
    tau = tau_exact(N)
    ok = tau[1:8] == [1, -24, 252, -1472, 4830, -6048, -16744]
    ps = list(primerange(2, N + 1))
    x = np.array([tau[p] / (2 * p ** 5.5) for p in ps])        # cos(theta_p)
    deligne_ok = bool(np.all(np.abs(x) <= 1))
    th = np.arccos(np.clip(x, -1, 1))
    F = lambda t: (t - np.sin(t) * np.cos(t)) / math.pi       # Sato-Tate CDF of theta
    Ns = np.unique(np.logspace(1, math.log10(len(ps)), 30).astype(int))
    D = []
    for n in Ns:
        s = np.sort(th[:n])
        u = F(s)
        i = np.arange(1, n + 1)
        D.append(float(max((i / n - u).max(), (u - (i - 1) / n).max())))
    rng = np.random.default_rng(3)
    Dr = []
    for n in Ns:
        vals = []
        for _ in range(40):
            # sample theta from Sato-Tate by inverse CDF on a grid
            g = np.linspace(0, math.pi, 4001)
            s = np.sort(np.interp(rng.random(n), F(g), g))
            u = F(s)
            i = np.arange(1, n + 1)
            vals.append(max((i / n - u).max(), (u - (i - 1) / n).max()))
        Dr.append(float(np.mean(vals)))
    sl = np.polyfit(np.log(Ns[Ns > 50]), np.log(np.array(D)[Ns > 50]), 1)[0]
    slr = np.polyfit(np.log(Ns[Ns > 50]), np.log(np.array(Dr)[Ns > 50]), 1)[0]
    on = {}
    for eps in (0.1, 0.05, 0.02):
        Dn = np.array(D)
        bad = np.where(Dn > eps)[0]
        on[str(eps)] = int(ps[Ns[bad[-1] + 1] - 1]) if len(bad) and bad[-1] + 1 < len(Ns) else None
    return dict(N=N, primes=len(ps), tau_ok=ok, deligne_ok=deligne_ok, Ns=Ns.tolist(), D=D, D_random=Dr,
                slope=float(sl), slope_random=float(slr), onset_prime=on,
                theta_hist=np.histogram(th, bins=30, range=(0, math.pi), density=True)[0].tolist())


# ----------------------------------------------------------------------------
# E10  Is the Banach-Tarski result about arithmetic?  Other rotation sets.
# E11  Is the Legendre edge deficit about primes?  Jacobi matrix on square-free m.
# ----------------------------------------------------------------------------


def _rx(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_from_quaternion(q):
    a, b, c, d = np.array(q, float) / np.linalg.norm(q)
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def e10_rotation_sets(L=40, Lbt=58):
    t13 = math.acos(1 / 3)
    sets = {
        "Banach-Tarski arccos(1/3)": [_rx(t13), _rz(t13)],
        "Pythagorean arccos(3/5) (quaternions 2+i, 2+k, norm 5)": [_rx(math.acos(0.6)), _rz(math.acos(0.6))],
        "Banach-Tarski angle + 0.001 rad": [_rx(t13 + 1e-3), _rz(t13 + 1e-3)],
        "Banach-Tarski angle + 0.01 rad": [_rx(t13 + 1e-2), _rz(t13 + 1e-2)],
        "LPS p = 5 (all 6 generators; proven Ramanujan)": [rot_from_quaternion(q) for q in [(1, 2, 0, 0), (1, 0, 2, 0), (1, 0, 0, 2)]],
    }
    out = {}
    for k, R in sets.items():
        ls = range(1, (Lbt if k.startswith("Banach-Tarski arccos") else L) + 1)
        v = [float(np.abs(hecke_spectrum(R, l)).max()) for l in ls]
        q = 2 * len(R) - 1
        bound = 2 * math.sqrt(q) / (q + 1)
        out[k] = dict(values=v, bound=bound, max=max(v), breaks=int(sum(x > bound + 1e-9 for x in v)), degrees=len(v))
    return out


def e11_jacobi_control(sizes=(1000, 2000, 4000, 8000)):
    from sympy import primerange, factorint
    P = np.array([p for p in primerange(5, 200000) if p % 4 == 1], dtype=np.int64)
    Q = np.array([m for m in range(5, 40000, 4) if all(e == 1 for e in factorint(m).values())], dtype=np.int64)
    rows = []
    for n in sizes:
        e = np.linalg.eigvalsh(legendre_matrix(P[:n])) / math.sqrt(n)
        T = legendre_matrix(Q[:n])
        dens = float((T != 0).sum() / (n * (n - 1)))
        f = np.linalg.eigvalsh(T) / math.sqrt(n * dens)
        rows.append(dict(n=n, prime_edge=float(np.abs(e).max()), squarefree_edge=float(np.abs(f).max()),
                         squarefree_density=dens))
    return rows


# ----------------------------------------------------------------------------
# E12  The Hecke operator that contains the Banach-Tarski pair
# ----------------------------------------------------------------------------


def norm3_rotations():
    """Rotations from the 80 quaternions over Z[sqrt2] with sum of squares 3 (both
    embeddings): 40 distinct rotations = 10 classes modulo the 4 rotations from the
    units {+-1, +-i, +-j, +-k}. The Banach-Tarski rotations are sqrt2 + i, sqrt2 + k."""
    import itertools
    r2 = math.sqrt(2)
    out = []
    for v in itertools.product([0, 1, -1, r2, -r2], repeat=4):
        if abs(sum(x * x for x in v) - 3) < 1e-9:
            R = rot_from_quaternion(v)
            if not any(np.allclose(R, U) for U in out):
                out.append(R)
    return out


def e12_hecke(L=40):
    U = norm3_rotations()
    A, B = bt_rotations()
    contains = [any(np.allclose(X, U_) for U_ in U) for X in (A, B)]
    vals = [float(np.abs(_avg_spectrum(U, l)).max()) for l in range(1, L + 1)]
    bound = 2 * 3 / 10          # (q+1)-regular with q = N(3) = 9
    return dict(rotations=len(U), contains_bt=all(contains), values=vals, bound=bound, max=max(vals),
                breaks=int(sum(v > bound + 1e-9 for v in vals)))


def _avg_spectrum(Rs, l):
    """Eigenvalues of (1/|S|) sum_{R in S} rho_l(R) for an inverse-closed set S."""
    P, W = _quad(2 * l)
    Y0 = _Y(l, P)
    T = sum((Y0.conj() * W[:, None]).T @ _Y(l, P @ R) for R in Rs) / len(Rs)
    return np.linalg.eigvalsh((T + T.conj().T) / 2)
