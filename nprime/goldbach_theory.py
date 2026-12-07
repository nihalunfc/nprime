"""Parameter-free Hardy–Littlewood prediction of the Fano factor of Goldbach counts.

Model: for fixed primes p, p' <= y and random 2n (all residues mod every odd
prime ell equally likely), q = 2n - p is prime with probability
(1/ln q) prod_ell [ell does not divide q] * ell/(ell-1)   (HL local densities),
and q, q' jointly with the product of the two-point local densities.
The estimator used on the data is z = (G_y - mu S)/sqrt(mu S), S = S(2n),
mu = E[G_y / S]. Averaging the local factors over 2n mod ell gives exactly

  F = Var z = 1 + ( P - 2AB + A^2 ) / A,
  A = sum_p 1/(c_p ln q),  B = sum_p 1/ln q,
  P = sum_{p != p'} Q(p'-p) / (f_p f_p' ln q ln q'),

with c_l = l(l-2)/(l-1)^2, f_l = 1 - 1/((l-1)(l-2)) and
Q(d) = prod_{odd l} f_l * prod_{l | d} l / ((l-1) f_l).
No parameter is fitted.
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


def predicted_fano(X: float, y: int, Q: np.ndarray | None = None) -> dict:
    import scipy.fft as sf
    p = primes_between(3, int(y) + 1).astype(np.float64)
    lq = np.log(X - p)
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
