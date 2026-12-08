"""Independent check (review 2026-12-08) of the G1 numbers in "When is something emergent?" v2.0.

Does not import nprime. Recomputes: Curie-Weiss grades (bounded 1.195, critical 0.585 sqrt N,
extensive rate I(m*)), the precursor window, shuffle and twin onsets, the one-nat twin constant
0.8417, and the 4x4 Ising nat ledger.
"""
import math
import numpy as np
from scipy.special import gammaln, gamma
from scipy.optimize import brentq
from scipy.integrate import quad


def lse(a):
    m = np.max(a)
    return m + math.log(np.sum(np.exp(a - m)))


def cw_log(N, K):
    """log pmf of S = sum of N +-1 spins under Curie-Weiss at coupling K, and under independence."""
    k = np.arange(N + 1)
    S = (N - 2 * k).astype(float)
    lb = gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1)
    l0 = lb - N * math.log(2)
    lw = lb + K * S * S / (2 * N)
    return S, lw - lse(lw), l0


def kl(lp, lq):
    p = np.exp(lp)
    return float(np.sum(p * (lp - lq)))


def C_cw(N, K):
    _, lp, l0 = cw_log(N, K)
    return kl(lp, l0)


def twin_cw(N, e):
    _, lp, _ = cw_log(N, 1 + e)
    _, lm, _ = cw_log(N, 1 - e)
    return kl(lp, lm)


def rate(m):
    return 0.5 * ((1 + m) * math.log(1 + m) + (1 - m) * math.log(1 - m))


print("== Grades (Curie-Weiss, exact) ==")
chi = 1 / (1 - 0.8)
print("bounded prediction 1/2(chi-1-ln chi) =", round(0.5 * (chi - 1 - math.log(chi)), 4), " exact C at N=1e6, K=0.8:", round(C_cw(10**6, 0.8), 4))
c_crit = math.sqrt(3) * gamma(0.75) / gamma(0.25)
print("critical constant sqrt3 G(3/4)/G(1/4) =", round(c_crit, 4))
for N in (10**4, 10**5, 10**6):
    print("  N=%d  C/sqrtN = %.4f" % (N, C_cw(N, 1.0) / math.sqrt(N)))
# leading correction: C - c sqrt N vs -(1/4) ln N
for N in (10**4, 10**6):
    print("  N=%d  C - c*sqrtN + (1/4)lnN = %.4f" % (N, C_cw(N, 1.0) - c_crit * math.sqrt(N) + 0.25 * math.log(N)))
m = brentq(lambda x: x - math.tanh(1.2 * x), 1e-9, 1)
print("extensive: m*(1.2) =", round(m, 5), " I(m*) =", round(rate(m), 5), " C/N at N=1e6 =", round(C_cw(10**6, 1.2) / 10**6, 5))

print("== Precursor window ==")
x0 = brentq(lambda x: 0.5 * (x - 1 - math.log(x)) - 1, 1.001, 50)
print("chi* =", round(x0, 4), " eps < 1/chi* =", round(1 / x0, 4))

print("== Shuffle onset (smallest N with C_N >= 1) and twin onset ==")
for e in (0.2, 0.1, 0.05, 0.02, 0.01, 0.0032):
    Na = next(N for N in range(2, 5000) if C_cw(N, 1 + e) >= 1)
    Nb = next((N for N in range(2, 5000) if C_cw(N, 1 - e) >= 1), None)
    print("  eps=%.4f  shuffle onset above: N=%d  below: %s" % (e, Na, Nb))


def x1(lam=2.0):
    def D(x):
        f = lambda y, s: math.exp(-lam * y**4 / 24 + s * x * y * y / 2)
        Zp = quad(lambda y: f(y, 1), -30, 30, limit=300)[0]
        Zm = quad(lambda y: f(y, -1), -30, 30, limit=300)[0]
        Ey2 = quad(lambda y: y * y * f(y, 1), -30, 30, limit=300)[0] / Zp
        return x * Ey2 - math.log(Zp / Zm) - 1
    return brentq(D, 0.05, 20)


x = x1()
print("twin constant x1^2 (limit law) =", round(x * x, 5), "  x1(lam=1.977)^2 =", round(x1(1.977) ** 2, 4), " 0.8417*1.977/2 =", round(0.8417 * 1.977 / 2, 4))
for e in (0.01, 0.0032):
    f = lambda N: twin_cw(int(round(N)), e) - 1
    lo, hi = 10, 10
    while f(hi) < 0:
        hi *= 2
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    print("  eps=%.4f  twin N* = %d   N* eps^2 = %.4f" % (e, hi, hi * e * e))

print("== 4x4 periodic Ising nat ledger (exact enumeration of 2^16 states) ==")
L = 4
st = ((np.arange(2**16)[:, None] >> np.arange(16)) & 1) * 2 - 1
grid = st.reshape(-1, L, L)
E = -(grid * np.roll(grid, 1, 1)).sum((1, 2)) - (grid * np.roll(grid, 1, 2)).sum((1, 2))
blocks = [grid[:, i:i + 2, j:j + 2].sum((1, 2)) for i in (0, 2) for j in (0, 2)]
Mtot = grid.sum((1, 2))
pb_null = np.array([1, 4, 6, 4, 1]) / 16.0  # law of sum of 4 independent +-1 (values -4,-2,0,2,4)


def law(vals, w, support):
    return np.array([w[vals == s].sum() for s in support])


for T in (1.0, 2.269, 4.0):
    w = np.exp(-(E - E.min()) / T)
    w /= w.sum()
    H = -np.sum(w * np.log(w))
    TC = 16 * math.log(2) - H
    supp4 = np.arange(-4, 5, 2)
    Cb = []
    blaws = []
    for b in blocks:
        p = law(b, w, supp4)
        blaws.append(p)
        Cb.append(float(np.sum(p[p > 0] * np.log(p[p > 0] / pb_null[p > 0]))))
    conv = blaws[0]
    for p in blaws[1:]:
        conv = np.convolve(conv, p)
    supp16 = np.arange(-16, 17, 2)
    pM = law(Mtot, w, supp16)
    Cg = float(np.sum(pM[pM > 0] * np.log(pM[pM > 0] / conv[pM > 0])))
    from math import comb
    null16 = np.array([comb(16, k) for k in range(17)])[::-1] / 2**16
    Cdir = float(np.sum(pM[pM > 0] * np.log(pM[pM > 0] / null16[pM > 0])))
    print("  T=%.3f  TC=%.3f  block C=%.3f each  global C=%.3f  ledger sum=%.3f  C(M | spins shuffled)=%.3f  holds=%s"
          % (T, TC, Cb[0], Cg, sum(Cb) + Cg, Cdir, sum(Cb) + Cg <= TC + 1e-9))
