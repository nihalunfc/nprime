"""Study TT: shared helpers (information, Markov chains, exact counter laws).

The counter law is computed exactly with the tilted generator: for a current K_t that adds
C[i, j] on each jump i -> j, the joint law of (state, K) is the inverse discrete Fourier
transform over theta of exp(L(theta) t) p0, with L(theta)[j, i] = W[i, j] exp(i theta C[i, j]).
Aliasing is controlled by the K window (checked against a doubled window).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm, null_space
from scipy.special import xlogy

F0 = 1.14218  # unbiased-counter constant (continuum), quantity-of-time paper L0


def ent(p, axis=None):
    p = np.asarray(p, float)
    return -xlogy(p, p).sum(axis=axis)


def kl(p, q):
    p = np.asarray(p, float).ravel(); q = np.asarray(q, float).ravel()
    m = p > 1e-300
    return float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-300))).sum())


def mi_rows(P):
    """I(t; X) in nats with t uniform over the rows of P (each row a pmf)."""
    P = np.clip(np.asarray(P, float), 0, None)
    P = P / P.sum(1, keepdims=True)
    return float(ent(P.mean(0)) - np.mean(ent(P, axis=1)))


def generator(W):
    """Column generator L (dp/dt = L p) from rates W[i, j] = rate i -> j."""
    L = W.T.copy()
    np.fill_diagonal(L, 0.0)
    L -= np.diag(W.sum(1) - np.diag(W))
    return L


def stationary(W):
    L = generator(W)
    v = null_space(L)[:, 0]
    v = np.abs(v)
    return v / v.sum()


def epr(p, W):
    """Schnakenberg entropy production rate (nats per unit time)."""
    a = p[:, None] * W
    b = a.T
    m = (a > 0) & (b > 0)
    np.fill_diagonal(m, False)
    return float(0.5 * ((a - b)[m] * np.log(a[m] / b[m])).sum())


def counter_rows(W, C, T, M=200, readout="K", p0=None, Kpad=1.0):
    """Exact joint law of (state, K) at the M midpoints of [0, T].

    Returns rows (M, nK) for readout "K" or (M, d * nK) for readout "xK", the marginal state
    laws (M, d) and the time grid."""
    d = len(W)
    pi = stationary(W) if p0 is None else np.asarray(p0, float)
    out = W.sum(1)
    rmax = float(out.max())
    mean_jumps = rmax * T
    Kmax = int(Kpad * (mean_jumps + 9 * math.sqrt(mean_jumps + 1) + 12))
    nK = 2 * Kmax + 1
    theta = 2 * np.pi * np.arange(nK) / nK
    Lt = np.zeros((nK, d, d), complex)
    for i in range(d):
        for j in range(d):
            if i != j and W[i, j] > 0:
                Lt[:, j, i] = W[i, j] * np.exp(1j * theta * C[i, j])
    for i in range(d):
        Lt[:, i, i] = -out[i]
    dt = T / M
    E = expm(Lt * dt)
    Eh = expm(Lt * (dt / 2))
    G = np.einsum("tji,i->tj", Eh, pi.astype(complex))
    rows, marg = [], []
    for m in range(M):
        # p(j, k) = (1/nK) sum_theta exp(-i k theta) G(theta)_j  -> numpy ifft convention
        pk = np.fft.ifft(G, axis=0).real  # (nK, d), index k mod nK
        pk = np.clip(pk, 0, None)
        pk = np.roll(pk, Kmax, axis=0)  # K = -Kmax .. Kmax
        marg.append(pk.sum(0))
        rows.append(pk.sum(1) if readout == "K" else pk.T.ravel())
        G = np.einsum("tji,ti->tj", E, G)
    tgrid = (np.arange(M) + 0.5) * dt
    return np.array(rows), np.array(marg), tgrid


def counter_NT(W, C, T, M=200, readout="K", p0=None, Kpad=1.0):
    """(N_T, Sigma_total over [0, T]) for the counter, steady start unless p0 is given."""
    rows, marg, tg = counter_rows(W, C, T, M, readout, p0, Kpad)
    NT = math.exp(mi_rows(rows))
    if p0 is None:
        S = epr(stationary(W), W) * T
    else:
        # entropy production along the relaxation, midpoint rule plus a fine start
        S = sum(epr(np.clip(m, 1e-300, None) / np.clip(m, 1e-300, None).sum(), W) for m in marg) * (T / M)
    return NT, S


def ceiling(S):
    return F0 + math.sqrt(max(S, 0.0) / (4 * math.pi))
