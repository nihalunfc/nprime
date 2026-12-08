"""Independent check (review 2026-12-08) of the hierarchy theorem numbers (Sec. 5 two-level
Curie-Weiss, Table 2 block laws, Blume-Capel scan) in "When is something emergent?" v2.0.

Does not import nprime. Level-2 twin information is computed by a different route from the
study: the exact one-dimensional Hubbard-Stratonovich integral for ln Z(G) and its G-derivative,
instead of a K-fold convolution of the block law.
"""
import math
import itertools
import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.optimize import brentq, minimize_scalar


def cw_block(n, J):
    M = np.arange(-n, n + 1, 2).astype(float)
    k = (n + M) / 2
    lw = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + J * M * M / (2 * n)
    return M, lw - logsumexp(lw)


def enum_block(L, beta, af=False):
    n = L * L
    s = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    g = s.reshape(-1, L, L)
    E = (g * np.roll(g, 1, 1)).sum((1, 2)) + (g * np.roll(g, 1, 2)).sum((1, 2))
    lw = (-beta if af else beta) * E
    Mi = g.sum((1, 2))
    vals = np.arange(-n, n + 1, 2)
    lg = np.array([logsumexp(lw[Mi == v]) if (Mi == v).any() else -np.inf for v in vals])
    return vals.astype(float), lg - logsumexp(lg)


def stats(M, lg):
    p = np.exp(lg)
    s2 = float(p @ M**2)
    s4 = float(p @ M**4)
    return s2, -(s4 - 3 * s2 * s2) / s2**2


def Lam(M, lg, h):
    return float(logsumexp(lg + h * M))


def Gc_exact(M, lg, n):
    """G_c = n inf_h h^2/(2 Lambda(h)); scan + local refinement."""
    s2, _ = stats(M, lg)
    sd = math.sqrt(s2)
    hs = np.concatenate([np.linspace(1e-4, 3, 3000), np.linspace(3, 60, 3000)]) / sd
    r = np.array([h * h / (2 * Lam(M, lg, h)) for h in hs])
    i = int(np.argmin(r))
    lo, hi = hs[max(i - 1, 0)], hs[min(i + 1, len(hs) - 1)]
    res = minimize_scalar(lambda h: h * h / (2 * Lam(M, lg, h)), bounds=(lo, hi), method="bounded",
                          options=dict(xatol=1e-12))
    rmin = min(res.fun, r[i], 1 / s2)
    return n * rmin, n / s2


print("== Table 2: G_c / G_lin on exact block laws ==")
blocks = [("CW n=40 J=1.3", 40, cw_block(40, 1.3)), ("CW n=40 J=0.5", 40, cw_block(40, 0.5))]
for b in (0.2, 0.3, 0.44, 0.6):
    blocks.append(("4x4 lattice beta=%g" % b, 16, enum_block(4, b)))
for b in (0.15, 0.3, 0.6):
    blocks.append(("4x4 AF beta=%g" % b, 16, enum_block(4, b, af=True)))
for name, n, (M, lg) in blocks:
    s2, lam = stats(M, lg)
    Gc, Gl = Gc_exact(M, lg, n)
    print("  %-22s lambda=%7.3f  G_lin=%.4f  G_c=%.4f  ratio=%.4f" % (name, lam, Gl, Gc, Gc / Gl))

print("== GHS sanity: Lambda'''(h) <= 0 for h >= 0 on the ferromagnetic lattice blocks ==")
for b in (0.2, 0.44, 0.6):
    M, lg = enum_block(4, b)
    hs = np.linspace(0, 2, 801)
    L1 = np.array([float(np.exp(lg + h * M - logsumexp(lg + h * M)) @ M) for h in hs])
    d2 = np.diff(L1, 2)
    print("  beta=%g max second difference of <M>_h: %.2e" % (b, d2.max()))

print("== Blume-Capel blocks (n=10 spin-1, J=0.5, weight exp(-D s^2)): ratio vs kurtosis ==")


def bc_block(n, J, D):
    vals = np.arange(-n, n + 1).astype(float)
    lg = np.full(2 * n + 1, -np.inf)
    for a in range(n + 1):
        for b in range(n + 1 - a):
            z = n - a - b
            w = gammaln(n + 1) - gammaln(a + 1) - gammaln(b + 1) - gammaln(z + 1) - D * (a + b)
            lg[a - b + n] = np.logaddexp(lg[a - b + n], w)
    lg = lg + J * vals**2 / (2 * n)
    return vals, lg - logsumexp(lg)


prev = None
lam_root = ratio_leave = None
for D in np.linspace(0.0, 3.0, 301):
    M, lg = bc_block(10, 0.5, D)
    _, lam = stats(M, lg)
    Gc, Gl = Gc_exact(M, lg, 10)
    if prev is not None:
        if prev[1] >= 0 > lam and lam_root is None:
            lam_root = prev[0] + (D - prev[0]) * prev[1] / (prev[1] - lam)
        if prev[2] > 1 - 1e-5 and Gc / Gl < 1 - 1e-5 and ratio_leave is None:
            ratio_leave = D
    prev = (D, lam, Gc / Gl)
print("  kurtosis lambda changes sign at D = %.3f; ratio first below 1 - 1e-5 at D = %.3f (grid step 0.01)" % (lam_root, ratio_leave))

print("== Is lambda >= 0 sufficient for strict sub-Gaussianity? symmetric 3-point law P(+-1)=p/2 ==")
for p in (0.30, 1 / 3, 0.34, 0.36, 0.40, 0.5, 0.6, 2 / 3, 0.7):
    M = np.array([-1.0, 0.0, 1.0])
    lg = np.log(np.array([p / 2, 1 - p, p / 2]))
    s2, lam = stats(M, lg)
    Gc, Gl = Gc_exact(M, lg, 1)
    print("  p=%.4f  lambda=%+.4f  G_c/G_lin=%.6f" % (p, lam, Gc / Gl))

print("== Two-level Curie-Weiss: G_c vs 1/(n m*^2) ==")
mst = brentq(lambda m: m - math.tanh(1.3 * m), 1e-9, 1)
for n in (40, 160, 640):
    M, lg = cw_block(n, 1.3)
    s2, lam = stats(M, lg)
    Gc, Gl = Gc_exact(M, lg, n)
    print("  J=1.3 n=%d: G_c=%.6f (G_lin %.6f) 1/(n m*^2)=%.6f ratio %.4f lambda=%.3f" % (n, Gc, Gl, 1 / (n * mst**2), Gc * n * mst**2, lam))
for n in (20, 80, 320):
    M, lg = cw_block(n, 0.5)
    Gc, Gl = Gc_exact(M, lg, n)
    print("  J=0.5 n=%d: G_c=%.4f (1-J = 0.5)" % (n, Gc))

print("== Level-2 twin onset K* eps^2 by the exact HS integral ==")


def lnZ_and_dG(M, lg, n, K, G):
    """ln Z(G) (up to a G-independent constant) and d lnZ/dG for K blocks, exact HS integral."""
    s2, _ = stats(M, lg)
    sd = math.sqrt(s2)
    H = 6.0 / sd
    for _ in range(40):
        hs = np.linspace(-H, H, 40001)
        lam = logsumexp(lg[None, :] + hs[:, None] * M[None, :], axis=1)
        f = K * (lam - n * hs**2 / (2 * G))
        if f[0] < f.max() - 60:
            break
        H *= 1.5
    # tighten the grid around the bulk
    keep = f > f.max() - 60
    a, b = hs[keep][0], hs[keep][-1]
    hs = np.linspace(a, b, 60001)
    half = hs[hs >= 0]
    lamh = np.concatenate([logsumexp(lg[None, :] + hh[:, None] * M[None, :], axis=1) for hh in np.array_split(half, 20)])
    lam = np.interp(np.abs(hs), half, lamh)
    f = K * (lam - n * hs**2 / (2 * G))
    dh = hs[1] - hs[0]
    lI = logsumexp(f) + math.log(dh)
    w = np.exp(f - logsumexp(f))
    dG = -1 / (2 * G) + float(w @ (K * n * hs**2 / (2 * G * G)))
    lZ = 0.5 * math.log(K * n / (2 * math.pi * G)) + lI
    return lZ, dG


def twin_level2(M, lg, n, K, Gc, e):
    Gp, Gm = Gc * (1 + e), Gc * (1 - e)
    lp, dp = lnZ_and_dG(M, lg, n, K, Gp)
    lm, _ = lnZ_and_dG(M, lg, n, K, Gm)
    return (Gp - Gm) * dp - (lp - lm)


X1SQ = 0.84171
for n in (20, 80, 320):
    M, lg = cw_block(n, 1.3)
    s2, lam = stats(M, lg)
    Gc = n / s2
    res = []
    for e in (0.1, 0.05, 0.025):
        f = lambda K: twin_level2(M, lg, n, K, Gc, e) - 1
        lo, hi = 2.0, 4.0
        while f(hi) < 0:
            lo, hi = hi, hi * 2
        Ks = brentq(f, lo, hi, xtol=1e-3)
        res.append((e, Ks * e * e))
    es = np.array([r[0] for r in res])
    ys = np.array([r[1] for r in res])
    A = np.vstack([np.ones(3), es]).T
    c, ca = np.linalg.lstsq(A, ys, rcond=None)[0]
    print("  n=%d lambda=%.4f  K*eps^2: %s  extrapolated c=%.4f  prediction 0.8417*lambda/2=%.4f  diff %.2f%%"
          % (n, lam, ", ".join("%.4f@%g" % (y, e) for e, y in res), c, X1SQ * lam / 2, 100 * (c / (X1SQ * lam / 2) - 1)))
