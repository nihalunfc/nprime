"""Harish-Chandra study, congruence groups: test B = -(cusps - Tr Phi(1/2)) on Gamma_0(N).

The weighted geodesic count of a finite-index subgroup G' of SL(2,Z) is the SL(2,Z) count with
each conjugacy class {gamma} weighted by the permutation character of SL(2,Z) on the cosets
SL(2,Z)/G' (the Selberg trace formula for the induced representation):

    psi_{G'}(x) = sum_{N(gamma) <= x} Lambda(gamma) * Fix(gamma),

Fix(gamma) = number of cosets fixed by gamma. For G' = Gamma_0(N) the cosets are P^1(Z/N), so for
squarefree N, Fix = prod_{p | N} Fix_p, and for a prime p
    Fix_p(gamma) = p + 1                        if gamma = +-I (mod p),
                 = 1 + (t^2 - 4 | p)            otherwise (Legendre symbol, with 0 -> 1).
Every reduced form (a, b, c) of discriminant t^2 - 4 corresponds to gamma = [[(t-b)/2, -c], [a, (t+b)/2]],
and gamma = +-I (mod p) iff p divides a, b and c. Fix is a class function, so it can be applied
form by form inside the exact enumeration of harish.py.

Prediction. Gamma_0(N), N squarefree with k prime factors, has 2^k cusps, and its scattering
matrix at s = 1/2 is -I (the level-1 factor phi(1/2) = -1 times a matrix that is the identity at
1/2), so Tr Phi(1/2) = -2^k and
    B = -(2^k - (-2^k)) = -2^(k+1):   -4 for N prime, -8 for N = 6, 10, ...
It is tested by the integrated count, as in harish.py: psi1(x) = int psi carries (2B/3) x^{3/2}.
"""
from __future__ import annotations
import json, math, time, sys
import numpy as np
from numba import njit, prange
from .harish import _numba

LEVELS = (1, 2, 3, 5, 6, 7, 10, 11)


def _primes_of(N):
    out, m, p = [], N, 2
    while m > 1:
        if m % p == 0:
            out.append(p)
            m //= p
        else:
            p += 1
    return out


@njit(parallel=True, cache=True)
def _weights(T, spf, NP, PL):
    """c[l, t] for each level l: NP[l] = number of primes, PL[l, :] = its primes."""
    L = NP.shape[0]
    out = np.zeros((L, T + 1))
    for t in prange(3, T + 1):
        D = t * t - 4
        s = math.sqrt(D)
        acc = np.zeros(L)
        divs = np.empty(4096, np.int64)
        ps = np.empty(32, np.int64)
        es = np.empty(32, np.int64)
        # Legendre (D | p) for the level primes
        leg = np.zeros((L, 8), np.int64)
        for l in range(L):
            for k in range(NP[l]):
                p = PL[l, k]
                r = D % p
                if r == 0:
                    leg[l, k] = 0
                elif p == 2:
                    leg[l, k] = 1 if r % 8 in (1, 7) else -1  # unused: D odd => see below
                else:
                    # Euler criterion
                    e = (p - 1) // 2
                    v = 1
                    base = r
                    while e:
                        if e & 1:
                            v = (v * base) % p
                        base = (base * base) % p
                        e >>= 1
                    leg[l, k] = 1 if v == 1 else -1
        b = 2 - (t % 2)
        while b < s:
            N = (D - b * b) // 4
            m = N
            k = 0
            while m > 1:
                p = spf[m]
                e = 0
                while m % p == 0:
                    m //= p
                    e += 1
                ps[k] = p
                es[k] = e
                k += 1
            nd = 1
            divs[0] = 1
            for i in range(k):
                cur = nd
                pp = 1
                for e in range(es[i]):
                    pp *= ps[i]
                    for j in range(cur):
                        divs[nd] = divs[j] * pp
                        nd += 1
            lo = (s - b) / 2
            hi = (s + b) / 2
            for j in range(nd):
                a = divs[j]
                if a > lo and a < hi:
                    w = math.log((b + s) / (2 * a))
                    c = N // a
                    for l in range(L):
                        f = 1.0
                        for kk in range(NP[l]):
                            p = PL[l, kk]
                            if a % p == 0 and b % p == 0 and c % p == 0:
                                f *= p + 1
                            elif p == 2:
                                # fixed points of gamma on P^1(F_2): count directly
                                g11 = ((t - b) // 2) % 2; g12 = (-c) % 2; g21 = a % 2; g22 = ((t + b) // 2) % 2
                                cnt = 0
                                # points [1:0], [0:1], [1:1]
                                if g21 == 0: cnt += 1
                                if g12 == 0: cnt += 1
                                if (g11 + g12) % 2 == (g21 + g22) % 2: cnt += 1
                                f *= cnt
                            else:
                                f *= 1 + leg[l, kk] if leg[l, kk] != 0 else 1
                        acc[l] += w * f
            b += 2
        for l in range(L):
            out[l, t] = 4 * acc[l]
    return out


def run(T=30000, levels=LEVELS):
    spf_sieve, _ = _numba()
    spf = spf_sieve((T * T) // 4 + 1)
    NP = np.array([len(_primes_of(N)) for N in levels], np.int64)
    PL = np.zeros((len(levels), 8), np.int64)
    for i, N in enumerate(levels):
        for k, p in enumerate(_primes_of(N)):
            PL[i, k] = p
    t0 = time.time()
    C = _weights(T, spf, NP, PL)
    secs = time.time() - t0
    t = np.arange(T + 1, dtype=float)
    lam = (t + np.sqrt(np.maximum(t * t - 4, 0))) / 2
    tt = t[3:]
    u = 2 * np.log(lam[3:])
    x = np.exp(u)
    rows = []
    for i, N in enumerate(levels):
        c = C[i]
        psi = np.cumsum(c)[3:]
        psi1 = np.concatenate([[0.0], np.cumsum(psi[:-1] * np.diff(x))])
        E1 = (psi1 - x * x / 2) / x ** 1.5
        m1 = tt >= 300
        A1 = np.vstack([np.ones(m1.sum()), np.exp(-u[m1] / 2), u[m1] * np.exp(-u[m1] / 2)]).T
        co = np.linalg.lstsq(A1, E1[m1], rcond=None)[0]
        bl = np.array_split(E1[m1] - (A1 @ co - co[0]), 12)
        se = float(np.std([b_.mean() for b_ in bl], ddof=1) / math.sqrt(12))
        k = len(_primes_of(N))
        Bpred = -2.0 if N == 1 else -2.0 ** (k + 1)
        E = (psi - c[3:] / 2 - x) / np.sqrt(x)
        rows.append(dict(N=N, cusps=2 ** k, B_pred=Bpred, B_from_psi1=float(1.5 * co[0]), B_se=float(1.5 * se),
                         mean_E_last_decade=float(E[tt >= T / math.sqrt(10)].mean()),
                         psi_over_x=float(psi[-1] / x[-1])))
    return dict(T=T, x_max=float(x[-1]), seconds=round(secs, 1), rows=rows)


if __name__ == '__main__':
    T = int(float(sys.argv[1])) if len(sys.argv) > 1 else 30000
    r = run(T)
    print(json.dumps(r, indent=1))
    if len(sys.argv) > 2:
        json.dump(r, open(sys.argv[2], 'w'), indent=1)
