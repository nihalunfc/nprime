"""Parameter-free Hardy–Littlewood prediction of the Fano factor of Goldbach counts.

Model: for fixed primes p, p' <= y and random 2n (all residues mod every odd
prime ell equally likely), q = 2n - p is prime with probability
(2/ln q) prod_ell [ell does not divide q] * ell/(ell-1)   (HL local densities),
and q, q' jointly with the product of the two-point local densities.
The estimator used on the data is z = (G_y - mu S)/sqrt(mu S), S = S(2n),
mu = E[G_y / S]. Averaging the local factors over 2n mod ell gives exactly

  F = Var z = 1 + ( P - 2AB + A^2 ) / A,
  A = sum_p 1/(c_p ln q),  B = sum_p 1/ln q,
  P = sum_{p != p'} Q(p'-p) / (f_p f_p' ln q ln q'),

with c_l = l(l-2)/(l-1)^2, f_l = 1 - 1/((l-1)(l-2)) and
Q(d) = prod_{odd l} f_l * prod_{l | d} l / ((l-1) f_l).
No parameter is fitted.

The factor 2 in (2/ln q) is the Hardy-Littlewood local factor of the prime 2:
q = 2n - p is always odd, and an odd number near x is prime with probability
2/ln x, not 1/ln x. Version 1.1 of the study used 1/ln q. Every term of
(P - 2AB + A^2)/A is homogeneous of degree one in that density, so dropping
the factor halved 1 - F at every (X, y): this was the "missing factor of two"
(ratio 0.488 +- 0.020). `predicted_fano(..., parity=False)` reproduces v1.1.

`predicted_fano_sieved` is an independent derivation for the z-sieved local
model (z=None: all odd primes, i.e. full HL); it agrees with the corrected
formula and with Monte Carlo draws of the sieved model (tests/test_goldbach.py).
"""
from __future__ import annotations
import math
import numpy as np
from .sieve import primes_between


def q_table(dmax: int, lmax: int | None = None) -> np.ndarray:
    """Q(d) for even d = 2j, j = 0..dmax//2 (index j)."""
    J = dmax // 2 + 1
    ells = primes_between(3, max(dmax, 3) + 1)
    f = 1.0 - 1.0 / ((ells - 1.0) * (ells - 2.0))
    logC = float(np.log(f).sum())
    # tail of the product over ell > dmax: log prod f ~ -sum 1/ell^2 ~ -1/(dmax ln dmax)
    logC += -1.0 / (max(dmax, 3) * math.log(max(dmax, 3)))
    lq = np.zeros(J)
    for l, fl in zip(ells, f):
        # ell | d=2j  <=> ell | j
        lq[int(l)::int(l)] += math.log(l / ((l - 1.0) * fl))
    return np.exp(lq + logC)


def predicted_fano(X: float, y: int, Q: np.ndarray | None = None, parity: bool = True) -> dict:
    import scipy.fft as sf
    p = primes_between(3, int(y) + 1).astype(np.float64)
    lq = np.log(X - p)
    if parity:                      # density of primes among odd q is 2/ln q
        lq = lq / 2.0
    c = p * (p - 2) / (p - 1) ** 2
    f = 1.0 - 1.0 / ((p - 1) * (p - 2))
    A = float(np.sum(1.0 / (c * lq)))
    B = float(np.sum(1.0 / lq))
    g = 1.0 / (f * lq)
    L = (int(y) - 1) // 2 + 1
    arr = np.zeros(L)
    arr[((p - 1) // 2).astype(np.int64)] = g
    n = sf.next_fast_len(2 * L, real=True)
    F_ = sf.rfft(arr, n)
    corr = sf.irfft(F_ * np.conj(F_), n)[:L]       # corr[j] = sum_k a_k a_{k+j}
    if Q is None or Q.size < L:
        Q = q_table(2 * (L - 1))
    P = 2.0 * float(np.dot(Q[1:L], corr[1:L]))
    # same-sign cross-check of the leading cancellation
    return {"X": X, "y": int(y), "A": A, "B": B, "P": P,
            "F_pred": 1.0 + (P - 2 * A * B + A * A) / A}


def predicted_fano_sieved(X: float, y: int, z: int | None = None, zconst: int = 2 * 10**7) -> float:
    """F of the estimator for the z-sieved local model, derived prime by prime.

    q odd is 'prime' with probability w = (2/ln q) prod_{3<=l<=z} l/(l-1) [l does not divide q],
    independently given 2n; 2n uniform mod every l <= z. Exact expectations per l:
    E[t/s] = c_l = 1 - 1/m^2 (m = l-1), pair factor 1 - 2/m^2 - 1/m^3 (l does not divide d),
    l^2(l-2)/m^3 (l | d), l(l-2)/m^2 (l = p), E[s] = 1 + 1/(m^2-1).
    F = (E[G^2/S] - 2 mu E[G] + mu^2 E[S]) / mu,  mu = E[G/S].
    z=None takes every odd prime (constants to zconst, tail O(1/zconst)).
    """
    import scipy.fft as sf
    p = primes_between(3, int(y) + 1).astype(np.float64)
    zz = zconst if z is None else int(z)
    L = primes_between(3, zz + 1).astype(np.float64)
    m = L - 1
    logC = float(np.log1p(-1 / m**2).sum())
    logPD = float(np.log(1 - 2 / m**2 - 1 / m**3).sum())
    logES = float(np.log1p(1 / (m**2 - 1)).sum())
    ratio = (L**2 * (L - 2) / m**3) / (1 - 2 / m**2 - 1 / m**3)
    u = 2.0 / np.log(X - p)
    inz = p <= zz
    cp = np.where(inz, p * (p - 2) / (p - 1) ** 2, 1.0)
    hp = np.where(inz, cp / (1 - 2 / (p - 1) ** 2 - 1 / (p - 1) ** 3), 1.0)
    J = (int(y) - 1) // 2 + 1
    lr = np.zeros(J)
    for l, r in zip(L, ratio):
        li = int(l)
        if li >= J:
            break
        lr[li::li] += math.log(r)
    R = np.exp(lr)
    a = np.zeros(J)
    a[((p - 1) // 2).astype(np.int64)] = u * hp
    n = sf.next_fast_len(2 * J, real=True)
    Fa = sf.rfft(a, n)
    corr = sf.irfft(Fa * np.conj(Fa), n)[:J]
    T2 = math.exp(logPD) * 2.0 * float(np.dot(R[1:], corr[1:]))
    mu = math.exp(logC) * float(np.sum(u / cp))
    EG = float(u.sum())
    return (mu + T2 - 2 * mu * EG + mu * mu * math.exp(logES)) / mu
