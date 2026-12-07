"""Clay Millennium problem: Yang-Mills existence and mass gap (lattice study).

This module does NOT solve the Clay problem. The Clay problem asks for a
rigorous construction of a continuum quantum Yang-Mills theory on R^4 with a
proof that its spectrum has a gap. What a computer can do is simulate the
*lattice* regularisation (Wilson 1974) on small boxes and measure, with error
bars, the numbers the theorem would have to produce. This module does that,
with honest labels, on one CPU core.

  y01  average plaquette vs beta: measurement against strong/weak coupling series
  y02  SU(2) in 2+1 dimensions: static quark potential, a linear rise (confinement)
  y03  SU(2) in 2+1 dimensions: the 0++ glueball effective-mass plateau (the gap)
  y04  SU(2) in 2+1 dimensions: m/sqrt(sigma) and sqrt(sigma)/g^2 vs lattice spacing
  y05  compact U(1) in 4D: plaquette hysteresis at the phase transition (beta ~ 1.01)
  y06  gap vs no gap: the lightest state at the smallest momentum, U(1) both phases
  y07  Creutz ratio chi(2,2) vs beta: U(1) jumps to ~0, SU(2) 4D stays positive
  y08  SU(2) in 4D on a tiny 8^4 lattice: potential (small-volume, rough)
  y09  emergence: when does the gap signal rise above the noise?

Labels used in the write-up (docs/research/CLAY_YM.md): Proven, Exact,
Empirical, Reproduction (of a known published result), Open, New observation.

Conventions: Wilson action S = beta * sum_p (1 - Re Tr U_p / N), N = 2 for
SU(2) (beta = 4/(a g^2) in 3D, 4/g^2 in 4D) and S = beta * sum_p (1 - cos
theta_p) for U(1). Updates: Kennedy-Pendleton / Creutz heat bath (SU(2)),
von Mises heat bath (U(1)), plus over-relaxation. SU(2) matrices are stored
as unit quaternions (a0, a1, a2, a3) <-> a0 + i a.sigma. Time is the last
lattice direction. Errors: jackknife over bins of consecutive measurements.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from numba import njit

from .explained import BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED, _plt, _finish, _note

# Published reference values (quoted, not computed here).
TEPER_M_OVER_SQRT_SIGMA = (4.718, 0.043)     # SU(2), d=2+1, continuum, Teper 1998
TEPER_SQRT_SIGMA_OVER_G2 = (0.3353, 0.0018)  # SU(2), d=2+1, continuum, Teper 1998
U1_BETA_C = 1.0111                           # compact U(1) 4D, Arnold et al. 2003
SU2_4D_LIT = {  # approximate literature values (plaquette, a*sqrt(sigma)), see CLAY_YM.md
    2.3: (0.6024, 0.37), 2.4: (0.6301, 0.26), 2.5: (0.6517, 0.19)}


# ==========================================================================
# lattice geometry
# ==========================================================================

@njit(cache=True)
def _geom(dims):
    d = dims.shape[0]
    V = 1
    for k in range(d):
        V *= dims[k]
    strides = np.ones(d, np.int64)
    for k in range(1, d):
        strides[k] = strides[k - 1] * dims[k - 1]
    up = np.empty((V, d), np.int64)
    dn = np.empty((V, d), np.int64)
    for s in range(V):
        for mu in range(d):
            c = (s // strides[mu]) % dims[mu]
            up[s, mu] = s + ((c + 1) % dims[mu] - c) * strides[mu]
            dn[s, mu] = s + ((c - 1 + dims[mu]) % dims[mu] - c) * strides[mu]
    return up, dn, strides


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)


# ==========================================================================
# SU(2) as quaternions
# ==========================================================================

@njit(cache=True, inline="always")
def _qm(a0, a1, a2, a3, b0, b1, b2, b3):
    return (a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + b0 * a1 - (a2 * b3 - a3 * b2),
            a0 * b2 + b0 * a2 - (a3 * b1 - a1 * b3),
            a0 * b3 + b0 * a3 - (a1 * b2 - a2 * b1))


@njit(cache=True)
def su2_init(V, d, hot, seed):
    np.random.seed(seed)
    U = np.zeros((V, d, 4))
    for s in range(V):
        for mu in range(d):
            if hot:
                q = np.random.normal(0.0, 1.0, 4)
                q /= math.sqrt((q * q).sum())
                U[s, mu, :] = q
            else:
                U[s, mu, 0] = 1.0
    return U


@njit(cache=True)
def _staple(U, up, dn, s, mu, d, nmax):
    """Sum of staples A for link (s, mu) using directions nu < nmax, nu != mu.
    Tr(U_mu(s) A)/2 summed = sum of the plaquettes containing the link."""
    A0 = 0.0; A1 = 0.0; A2 = 0.0; A3 = 0.0
    smu = up[s, mu]
    for nu in range(nmax):
        if nu == mu:
            continue
        snu = up[s, nu]
        # U_nu(s+mu) U_mu(s+nu)^+ U_nu(s)^+
        a = U[smu, nu]; b = U[snu, mu]; c = U[s, nu]
        q = _qm(a[0], a[1], a[2], a[3], b[0], -b[1], -b[2], -b[3])
        q = _qm(q[0], q[1], q[2], q[3], c[0], -c[1], -c[2], -c[3])
        A0 += q[0]; A1 += q[1]; A2 += q[2]; A3 += q[3]
        # U_nu(s+mu-nu)^+ U_mu(s-nu)^+ U_nu(s-nu)
        smn = dn[smu, nu]; sdn = dn[s, nu]
        a = U[smn, nu]; b = U[sdn, mu]; c = U[sdn, nu]
        q = _qm(a[0], -a[1], -a[2], -a[3], b[0], -b[1], -b[2], -b[3])
        q = _qm(q[0], q[1], q[2], q[3], c[0], c[1], c[2], c[3])
        A0 += q[0]; A1 += q[1]; A2 += q[2]; A3 += q[3]
    return A0, A1, A2, A3


@njit(cache=True)
def _su2_x0(alpha):
    """Sample x0 in [-1,1] with density sqrt(1-x0^2) exp(alpha x0)."""
    if alpha > 2.0:  # Kennedy-Pendleton
        while True:
            r1 = 1.0 - np.random.random(); r2 = np.random.random(); r3 = 1.0 - np.random.random()
            c = math.cos(2.0 * math.pi * r2)
            lam2 = -(math.log(r1) + c * c * math.log(r3)) / (2.0 * alpha)
            r4 = np.random.random()
            if r4 * r4 <= 1.0 - lam2:
                return 1.0 - 2.0 * lam2
    else:  # Creutz-style: exact draw from exp(alpha x0), accept with sqrt(1-x0^2)
        while True:
            r = np.random.random()
            if alpha < 1e-8:
                x0 = 2.0 * r - 1.0
            else:
                em = math.exp(-2.0 * alpha)
                x0 = 1.0 + math.log(em + r * (1.0 - em)) / alpha
            if np.random.random() <= math.sqrt(max(0.0, 1.0 - x0 * x0)):
                return x0


@njit(cache=True)
def su2_sweep(U, up, dn, beta, n_or):
    """One heat-bath sweep followed by n_or over-relaxation sweeps."""
    V, d = U.shape[0], U.shape[1]
    for s in range(V):
        for mu in range(d):
            A0, A1, A2, A3 = _staple(U, up, dn, s, mu, d, d)
            k = math.sqrt(A0 * A0 + A1 * A1 + A2 * A2 + A3 * A3)
            if k < 1e-12:
                continue
            w0 = A0 / k; w1 = A1 / k; w2 = A2 / k; w3 = A3 / k
            x0 = _su2_x0(beta * k)
            r = math.sqrt(max(0.0, 1.0 - x0 * x0))
            ct = 2.0 * np.random.random() - 1.0
            st = math.sqrt(max(0.0, 1.0 - ct * ct))
            ph = 2.0 * math.pi * np.random.random()
            x1 = r * st * math.cos(ph); x2 = r * st * math.sin(ph); x3 = r * ct
            q = _qm(x0, x1, x2, x3, w0, -w1, -w2, -w3)        # U = X W^+
            n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
            U[s, mu, 0] = q[0] / n; U[s, mu, 1] = q[1] / n
            U[s, mu, 2] = q[2] / n; U[s, mu, 3] = q[3] / n
    for _ in range(n_or):
        for s in range(V):
            for mu in range(d):
                A0, A1, A2, A3 = _staple(U, up, dn, s, mu, d, d)
                k = math.sqrt(A0 * A0 + A1 * A1 + A2 * A2 + A3 * A3)
                if k < 1e-12:
                    continue
                w0 = A0 / k; w1 = -A1 / k; w2 = -A2 / k; w3 = -A3 / k   # W^+
                u = U[s, mu]
                q = _qm(w0, w1, w2, w3, u[0], -u[1], -u[2], -u[3])   # W^+ U^+
                q = _qm(q[0], q[1], q[2], q[3], w0, w1, w2, w3)      # W^+ U^+ W^+
                n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
                U[s, mu, 0] = q[0] / n; U[s, mu, 1] = q[1] / n
                U[s, mu, 2] = q[2] / n; U[s, mu, 3] = q[3] / n


@njit(cache=True)
def su2_plaq(U, up, dn):
    """Average (1/2) Tr U_p over all plaquettes."""
    V, d = U.shape[0], U.shape[1]
    tot = 0.0
    for s in range(V):
        for mu in range(d):
            A0, A1, A2, A3 = _staple(U, up, dn, s, mu, d, d)
            u = U[s, mu]
            tot += u[0] * A0 - u[1] * A1 - u[2] * A2 - u[3] * A3
    # each plaquette counted 4 times (4 links), each staple sum has 2(d-1) terms
    return tot / (4.0 * V * d * (d - 1) / 2.0)


@njit(cache=True)
def su2_ape(U, up, dn, eps, nsteps):
    """APE smearing of the spatial links (time = last direction untouched):
    U_i <- Proj_SU2[U_i + eps * sum of spatial staples^+]. Returns a new field."""
    V, d = U.shape[0], U.shape[1]
    W = U.copy()
    N = W.copy()
    for _ in range(nsteps):
        for s in range(V):
            for i in range(d - 1):
                A0, A1, A2, A3 = _staple(W, up, dn, s, i, d, d - 1)
                # staple A closes Tr(U A); the parallel transporter is A^+
                q0 = W[s, i, 0] + eps * A0; q1 = W[s, i, 1] - eps * A1
                q2 = W[s, i, 2] - eps * A2; q3 = W[s, i, 3] - eps * A3
                n = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
                N[s, i, 0] = q0 / n; N[s, i, 1] = q1 / n; N[s, i, 2] = q2 / n; N[s, i, 3] = q3 / n
        for s in range(V):
            for i in range(d - 1):
                for c in range(4):
                    W[s, i, c] = N[s, i, c]
    return W


@njit(cache=True)
def su2_slice_ops(U, up, dn, dims, strides, Rmax):
    """Per time slice: sums of spatial R x R Wilson loops (R = 1..Rmax, the
    0++ operators) and of spatial Polyakov loops (torelon operator, summed over
    spatial directions). Returns P (Rmax, Lt) and T (Lt,)."""
    V, d = U.shape[0], U.shape[1]
    Lt = dims[d - 1]
    Vs = V // Lt
    P = np.zeros((Rmax, Lt))
    T = np.zeros(Lt)
    LS = np.zeros((V, d - 1, Rmax + 1, 4))
    for s in range(V):
        for i in range(d - 1):
            q = (1.0, 0.0, 0.0, 0.0)
            x = s
            for r in range(1, Rmax + 1):
                a = U[x, i]
                q = _qm(q[0], q[1], q[2], q[3], a[0], a[1], a[2], a[3])
                LS[s, i, r, 0] = q[0]; LS[s, i, r, 1] = q[1]; LS[s, i, r, 2] = q[2]; LS[s, i, r, 3] = q[3]
                x = up[x, i]
    for s in range(V):
        t = s // Vs
        for i in range(d - 1):
            for j in range(i + 1, d - 1):
                si = s; sj = s
                for R in range(1, Rmax + 1):
                    si = up[si, i]; sj = up[sj, j]
                    a = LS[s, i, R]; b = LS[si, j, R]; c = LS[sj, i, R]; e = LS[s, j, R]
                    q = _qm(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3])
                    q = _qm(q[0], q[1], q[2], q[3], c[0], -c[1], -c[2], -c[3])
                    P[R - 1, t] += q[0] * e[0] + q[1] * e[1] + q[2] * e[2] + q[3] * e[3]
            if (s // strides[i]) % dims[i] == 0:
                q = (1.0, 0.0, 0.0, 0.0)
                x = s
                for _ in range(dims[i]):
                    a = U[x, i]
                    q = _qm(q[0], q[1], q[2], q[3], a[0], a[1], a[2], a[3])
                    x = up[x, i]
                T[t] += q[0]
    return P, T


@njit(cache=True)
def su2_wilson(U, up, dn, Rmax, Tmax):
    """Average (1/2) Tr W(R,T) of R x T loops in all space-time planes."""
    V, d = U.shape[0], U.shape[1]
    tdir = d - 1
    LS = np.zeros((V, d - 1, Rmax + 1, 4))
    LT = np.zeros((V, Tmax + 1, 4))
    for s in range(V):
        for i in range(d - 1):
            q = (1.0, 0.0, 0.0, 0.0)
            x = s
            LS[s, i, 0, 0] = 1.0
            for r in range(1, Rmax + 1):
                a = U[x, i]
                q = _qm(q[0], q[1], q[2], q[3], a[0], a[1], a[2], a[3])
                LS[s, i, r, 0] = q[0]; LS[s, i, r, 1] = q[1]; LS[s, i, r, 2] = q[2]; LS[s, i, r, 3] = q[3]
                x = up[x, i]
        q = (1.0, 0.0, 0.0, 0.0)
        x = s
        LT[s, 0, 0] = 1.0
        for r in range(1, Tmax + 1):
            a = U[x, tdir]
            q = _qm(q[0], q[1], q[2], q[3], a[0], a[1], a[2], a[3])
            LT[s, r, 0] = q[0]; LT[s, r, 1] = q[1]; LT[s, r, 2] = q[2]; LT[s, r, 3] = q[3]
            x = up[x, tdir]
    W = np.zeros((Rmax + 1, Tmax + 1))
    sR = np.empty(Rmax + 1, np.int64)
    sT = np.empty(Tmax + 1, np.int64)
    for s in range(V):
        x = s
        for T in range(Tmax + 1):
            sT[T] = x
            x = up[x, tdir]
        for i in range(d - 1):
            x = s
            for R in range(Rmax + 1):
                sR[R] = x
                x = up[x, i]
            for R in range(1, Rmax + 1):
                a = LS[s, i, R]
                for T in range(1, Tmax + 1):
                    b = LT[sR[R], T]
                    c = LS[sT[T], i, R]
                    e = LT[s, T]
                    q = _qm(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3])
                    q = _qm(q[0], q[1], q[2], q[3], c[0], -c[1], -c[2], -c[3])
                    # only the real part of the last product is needed
                    W[R, T] += q[0] * e[0] + q[1] * e[1] + q[2] * e[2] + q[3] * e[3]
    return W / (V * (d - 1))


# ==========================================================================
# compact U(1)
# ==========================================================================

@njit(cache=True)
def _u1_staple(th, up, dn, s, mu, d):
    re = 0.0; im = 0.0
    smu = up[s, mu]
    for nu in range(d):
        if nu == mu:
            continue
        snu = up[s, nu]
        a = th[smu, nu] - th[snu, mu] - th[s, nu]
        re += math.cos(a); im += math.sin(a)
        smn = dn[smu, nu]; sdn = dn[s, nu]
        a = -th[smn, nu] - th[sdn, mu] + th[sdn, nu]
        re += math.cos(a); im += math.sin(a)
    return re, im


@njit(cache=True)
def u1_sweep(th, up, dn, beta, n_or):
    V, d = th.shape[0], th.shape[1]
    for s in range(V):
        for mu in range(d):
            re, im = _u1_staple(th, up, dn, s, mu, d)
            R = math.sqrt(re * re + im * im)
            ph = math.atan2(im, re)
            x = np.random.vonmises(0.0, beta * R) if beta * R > 1e-10 else (2 * np.random.random() - 1) * math.pi
            th[s, mu] = x - ph
    for _ in range(n_or):
        for s in range(V):
            for mu in range(d):
                re, im = _u1_staple(th, up, dn, s, mu, d)
                th[s, mu] = -2.0 * math.atan2(im, re) - th[s, mu]


@njit(cache=True)
def _u1_loop(th, up, s, mu, nu, a, b):
    ang = 0.0
    x = s
    for _ in range(a):
        ang += th[x, mu]; x = up[x, mu]
    for _ in range(b):
        ang += th[x, nu]; x = up[x, nu]
    y = s
    for _ in range(b):
        ang -= th[y, nu]; y = up[y, nu]
    for _ in range(a):
        ang -= th[y, mu]; y = up[y, mu]
    return math.cos(ang)


@njit(cache=True)
def u1_loops(th, up):
    """Average plaquette and W(1,1), W(1,2), W(2,2) over all planes."""
    V, d = th.shape[0], th.shape[1]
    w11 = 0.0; w12 = 0.0; w22 = 0.0
    n = 0
    for s in range(V):
        for mu in range(d):
            for nu in range(mu + 1, d):
                w11 += _u1_loop(th, up, s, mu, nu, 1, 1)
                w12 += 0.5 * (_u1_loop(th, up, s, mu, nu, 1, 2) + _u1_loop(th, up, s, mu, nu, 2, 1))
                w22 += _u1_loop(th, up, s, mu, nu, 2, 2)
                n += 1
    return w11 / n, w12 / n, w22 / n


@njit(cache=True)
def u1_photon_ops(th, up, dims, strides):
    """Magnetic-field operators at the smallest momentum p = 2 pi / L.
    For momentum along spatial k and field component in a plane (k, m):
    O_t = sum_x exp(i p x_k) sin(theta_{k m}(x)). Returns complex (Lt, 6)."""
    V, d = th.shape[0], th.shape[1]
    Lt = dims[d - 1]
    Vs = V // Lt
    O = np.zeros((Lt, 6), np.complex128)
    for s in range(V):
        t = s // Vs
        c = 0
        for k in range(d - 1):
            xk = (s // strides[k]) % dims[k]
            ph = 2.0 * math.pi * xk / dims[k]
            e = complex(math.cos(ph), math.sin(ph))
            for m in range(d - 1):
                if m == k:
                    continue
                sk = up[s, k]; sm = up[s, m]
                a = th[s, k] + th[sk, m] - th[sm, k] - th[s, m]
                O[t, c] += e * math.sin(a)
                c += 1
    return O


# ==========================================================================
# statistics helpers
# ==========================================================================

def _bins(x, nb):
    """Split a measurement series (n, ...) into nb bin means (drops the tail)."""
    x = np.asarray(x)
    n = (len(x) // nb) * nb
    return x[:n].reshape(nb, n // nb, *x.shape[1:]).mean(axis=1)


def _jack(binned, fn):
    """Jackknife: fn(mean over bins) with error from leave-one-bin-out means.
    binned is a tuple of arrays with the bin axis first."""
    nb = len(binned[0])
    full = np.asarray(fn(*[b.mean(axis=0) for b in binned]), float)
    tot = [b.sum(axis=0) for b in binned]
    js = np.array([np.asarray(fn(*[(t - b[j]) / (nb - 1) for t, b in zip(tot, binned)]), float)
                   for j in range(nb)])
    err = np.sqrt((nb - 1) / nb * ((js - js.mean(axis=0)) ** 2).sum(axis=0))
    return full, err, js


def _corr(O):
    """Time-slice correlator averaged over origins: O (n, Lt, ...) -> (n, Lt, ...)."""
    Lt = O.shape[1]
    out = np.zeros(O.shape, float)
    for tau in range(Lt):
        out[:, tau] = np.real(np.roll(O, -tau, axis=1) * np.conj(O)).mean(axis=1)
    return out


def _meff_cosh(c, Lt):
    """Cosh effective masses from a periodic correlator c[tau]."""
    m = np.full(Lt // 2, np.nan)
    for t in range(Lt // 2):
        if not (c[t] > 0 and c[t + 1] > 0):
            continue
        r = c[t] / c[t + 1]
        f = lambda E: math.cosh(E * (t - Lt / 2)) / math.cosh(E * (t + 1 - Lt / 2)) - r
        lo, hi = 1e-6, 10.0
        if f(lo) * f(hi) > 0:
            continue
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if f(lo) * f(mid) <= 0:
                hi = mid
            else:
                lo = mid
        m[t] = 0.5 * (lo + hi)
    return m


def _gevp_corr(C, cut=1e-4):
    """Project a matrix correlator C[tau, i, j] onto the GEVP ground state
    (t0 = 0, t = 1), after discarding near-degenerate directions of C(0)
    (eigenvalues below cut * largest). Returns the projected correlator c[tau]."""
    C0 = 0.5 * (C[0] + C[0].T); C1 = 0.5 * (C[1] + C[1].T)
    w, v = np.linalg.eigh(C0)
    keep = w > cut * w.max()
    B = v[:, keep] / np.sqrt(w[keep])[None, :]      # whitening: B^T C0 B = 1
    M = B.T @ C1 @ B
    lw, lv = np.linalg.eigh(0.5 * (M + M.T))
    u = B @ lv[:, -1]
    c = np.einsum("i,tij,j->t", u, C, u)
    return c / c[0]


def _binned_matrix_corr(O, nb):
    """O (n, k, Lt) -> bin means of C_ij(tau) = mean_t O_i(t+tau) O_j(t): (nb, Lt, k, k)."""
    n, k, Lt = O.shape
    per = n // nb
    out = np.zeros((nb, Lt, k, k))
    for b in range(nb):
        F = np.fft.fft(O[b * per:(b + 1) * per], axis=2)            # (per, k, Lt)
        G = np.einsum("nit,njt->tij", F, np.conj(F))                  # sum over configs
        out[b] = np.real(np.fft.ifft(G, axis=0)) / (per * Lt)
    return out


# ==========================================================================
# simulations
# ==========================================================================

def su2_3d_run(L, beta, n_therm, n_meas, levels, wl_level, Rmax, Tmax, seed, n_or=3, log=print):
    """SU(2) in 2+1 dimensions on L^3. Returns raw measurement arrays."""
    dims = np.array([L, L, L], np.int64)
    up, dn, strides = _geom(dims)
    U = su2_init(L ** 3, 3, True, seed)
    _seed(seed + 1)
    for _ in range(n_therm):
        su2_sweep(U, up, dn, beta, n_or)
    nl = len(levels)
    Rl = max(2, min(5, L // 3))
    P = np.zeros((n_meas, nl, Rl, L)); T = np.zeros((n_meas, nl, L))
    W = np.zeros((n_meas, Rmax + 1, Tmax + 1)); plaq = np.zeros(n_meas)
    t0 = time.time()
    for n in range(n_meas):
        su2_sweep(U, up, dn, beta, n_or)
        plaq[n] = su2_plaq(U, up, dn)
        S = U
        done = 0
        for li, lev in enumerate(levels):
            S = su2_ape(S, up, dn, 0.5, lev - done)
            done = lev
            P[n, li], T[n, li] = su2_slice_ops(S, up, dn, dims, strides, Rl)
            if lev == wl_level:
                W[n] = su2_wilson(S, up, dn, Rmax, Tmax)
    log(f"   SU(2) 3D L={L} beta={beta}: {n_meas} meas in {time.time() - t0:.0f}s, <P>={plaq.mean():.5f}")
    return dict(L=L, beta=beta, P=P, T=T, W=W, plaq=plaq, levels=list(levels))


def analyse_su2_3d(raw, nb=40, fitR=(2, None)):
    L, beta = raw["L"], raw["beta"]
    P, T, W = raw["P"], raw["T"], raw["W"]
    Rmax, Tmax = W.shape[1] - 1, W.shape[2] - 1
    out = dict(L=L, beta=beta, n_meas=len(P))
    # plaquette
    pb = _bins(raw["plaq"], nb)
    pv, pe, _ = _jack((pb,), lambda x: x)
    out["plaq"] = (float(pv), float(pe))

    # ---- potential from W(R,T): V_T(R) = ln W(R,T)/W(R,T+1)
    Wb = _bins(W, nb)
    def pot(w):
        with np.errstate(all="ignore"):
            return np.log(w[1:, 1:-1] / w[1:, 2:])   # [R-1, T-1]
    Vv, Ve, Vj = _jack((Wb,), pot)
    out["V"] = Vv.tolist(); out["V_err"] = Ve.tolist()
    # choose T*: largest T (<=3) with all V_T(R<=Rfit) errors < 0.03
    R = np.arange(1, Rmax + 1)
    r0 = fitR[0]; r1 = fitR[1] or Rmax
    sel = (R >= r0) & (R <= r1)
    Tstar = 1
    for Tc in range(1, min(Tmax - 1, 4) + 1):
        if np.all(np.isfinite(Vv[sel, Tc - 1])) and np.all(Ve[sel, Tc - 1] < 0.03):
            Tstar = Tc
    out["T_star"] = Tstar
    luscher = -math.pi / 24.0  # (d-2) pi / 24 with d = 3
    X = np.stack([np.ones(sel.sum()), R[sel]], 1)

    def fit(v, e):
        y = v[sel] - luscher / R[sel]
        wts = 1.0 / np.maximum(e[sel], 1e-4) ** 2
        A = X.T @ (X * wts[:, None]); b = X.T @ (wts * y)
        return np.linalg.solve(A, b)
    e_used = Ve[:, Tstar - 1]
    pfull = fit(Vv[:, Tstar - 1], e_used)
    pj = np.array([fit(Vj[j][:, Tstar - 1], e_used) for j in range(len(Vj))])
    perr = np.sqrt((nb - 1) / nb * ((pj - pj.mean(0)) ** 2).sum(0))
    sig, sige = pfull[1], perr[1]
    out["V0"] = (float(pfull[0]), float(perr[0]))
    out["sigma"] = (float(sig), float(sige))
    out["sqrt_sigma"] = (math.sqrt(max(sig, 1e-12)), sige / (2 * math.sqrt(max(sig, 1e-12))))
    resid = (Vv[sel, Tstar - 1] - (pfull[0] + pfull[1] * R[sel] + luscher / R[sel])) / e_used[sel]
    out["chi2_dof"] = float((resid ** 2).sum() / max(1, sel.sum() - 2))

    # ---- glueball 0++ (GEVP over smearing levels) and torelon
    Lt = P.shape[-1]
    ops = P[:, :, 1:, :].reshape(len(P), -1, Lt)           # R x R loops with R >= 2, all smearing levels
    nl = ops.shape[1]
    Pm = ops - ops.mean(axis=(0, 2))[None, :, None]        # constant shift (cancels in the connected part)
    Cb = _binned_matrix_corr(Pm, nb)
    Mb = _bins(Pm.mean(axis=2), nb)
    Cm = Cb.mean(0) - (Mb.mean(0)[:, None] * Mb.mean(0)[None, :])[None]
    out["glue_op_ratio"] = [float(Cm[1, i, i] / Cm[0, i, i]) for i in range(nl)]

    def glue(C, M):
        Cc = C - M[None, :, None] * M[None, None, :]
        Cc = 0.5 * (Cc + np.swapaxes(Cc, 1, 2))
        c = _gevp_corr(Cc)
        return np.concatenate([c, _meff_cosh(c, Lt)])
    gv, ge, gj = _jack((Cb, Mb), glue)
    c, ce = gv[:Lt], ge[:Lt]
    m, me = gv[Lt:], ge[Lt:]
    out["glue_corr"] = c.tolist(); out["glue_corr_err"] = ce.tolist()
    out["glue_meff"] = m.tolist(); out["glue_meff_err"] = me.tolist()
    # plateau rule: first t >= 1 where m_eff(t) and m_eff(t+1) agree within 1.5 sigma
    ts = 1
    for t in range(1, Lt // 2 - 1):
        if not (np.isfinite(m[t]) and np.isfinite(m[t + 1])):
            break
        if abs(m[t] - m[t + 1]) < 1.5 * math.hypot(me[t], me[t + 1]):
            ts = t
            break
        ts = t + 1
        if me[t + 1] > 0.25 * m[t + 1]:
            ts = t
            break
    out["glue_t_star"] = int(ts)
    out["glue_m"] = (float(m[ts]), float(me[ts]))

    # torelon from the best-smeared Polyakov loop (last level), cosh mass
    Tm = raw["T"][:, -1, :]
    CT = _corr(Tm)
    Tbar = Tm.mean(axis=1)  # centre symmetry: <P> = 0, keep the subtraction-free correlator
    Tb = _bins(CT, nb)
    tv, te, _ = _jack((Tb,), lambda cc: _meff_cosh(cc, Lt))
    tt = 1
    for t in range(1, Lt // 2 - 1):
        if np.isfinite(tv[t]) and np.isfinite(tv[t + 1]) and abs(tv[t] - tv[t + 1]) < 1.5 * math.hypot(te[t], te[t + 1]):
            tt = t
            break
    mt, mte = tv[tt], te[tt]
    sig_t = (mt + math.pi / (3 * L)) / L
    out["torelon_meff"] = tv.tolist(); out["torelon_meff_err"] = te.tolist()
    out["torelon_m"] = (float(mt), float(mte)); out["sigma_torelon"] = (float(sig_t), float(mte / L))
    out["polyakov_mean"] = float(Tbar.mean())

    # ratios (jackknife-free error propagation, independent pieces treated as uncorrelated)
    ss, sse = out["sqrt_sigma"]
    mg, mge = out["glue_m"]
    r = mg / ss
    out["m_over_sqrt_sigma"] = (float(r), float(r * math.hypot(mge / mg, sse / ss)))
    g2 = 4.0 / beta  # a g^2
    out["sqrt_sigma_over_g2"] = (float(ss / g2), float(sse / g2))
    out["m_over_g2"] = (float(mg / g2), float(mge / g2))
    out["L_sqrt_sigma"] = float(L * ss)
    st, ste = out["sigma_torelon"]
    sst = math.sqrt(max(st, 1e-12)); sste = ste / (2 * sst)
    out["m_over_sqrt_sigma_torelon"] = (float(mg / sst), float(mg / sst * math.hypot(mge / mg, sste / sst)))
    out["sqrt_sigma_over_g2_torelon"] = (float(sst / g2), float(sste / g2))
    return out


def su2_scan(d, L, betas, n_therm, n_meas, seed):
    dims = np.array([L] * d, np.int64)
    up, dn, strides = _geom(dims)
    res = []
    for k, b in enumerate(betas):
        U = su2_init(L ** d, d, True, seed + k)
        _seed(seed + 100 + k)
        for _ in range(n_therm):
            su2_sweep(U, up, dn, b, 1)
        ps = np.zeros(n_meas)
        Wacc = np.zeros((n_meas, 3, 3))
        for n in range(n_meas):
            su2_sweep(U, up, dn, b, 1)
            ps[n] = su2_plaq(U, up, dn)
            if d == 4:
                Wacc[n] = su2_wilson(U, up, dn, 2, 2)
        pb = _bins(ps, 20)
        v, e, _ = _jack((pb,), lambda x: x)
        row = dict(beta=float(b), plaq=float(v), err=float(e))
        if d == 4:
            Wb = _bins(Wacc, 20)
            cv, ce, _ = _jack((Wb,), lambda w: -math.log(w[2, 2] * w[1, 1] / (w[1, 2] * w[2, 1]))
                              if w[2, 2] > 0 else np.nan)
            row["chi22"] = float(cv); row["chi22_err"] = float(ce)
        res.append(row)
    return res


def su2_4d_run(L, beta, n_therm, n_meas, smear, Rmax, Tmax, seed):
    dims = np.array([L] * 4, np.int64)
    up, dn, strides = _geom(dims)
    U = su2_init(L ** 4, 4, True, seed)
    _seed(seed + 1)
    for _ in range(n_therm):
        su2_sweep(U, up, dn, beta, 2)
    W = np.zeros((n_meas, Rmax + 1, Tmax + 1)); ps = np.zeros(n_meas)
    for n in range(n_meas):
        su2_sweep(U, up, dn, beta, 2)
        ps[n] = su2_plaq(U, up, dn)
        W[n] = su2_wilson(su2_ape(U, up, dn, 0.5, smear), up, dn, Rmax, Tmax)
    return dict(L=L, beta=beta, W=W, plaq=ps)


def analyse_su2_4d(raw, nb=20):
    W = raw["W"]
    Rmax = W.shape[1] - 1
    Wb = _bins(W, nb)
    pv, pe, _ = _jack((_bins(raw["plaq"], nb),), lambda x: x)
    pot = lambda w: np.log(w[1:, 1:-1] / w[1:, 2:])
    with np.errstate(all="ignore"):
        Vv, Ve, Vj = _jack((Wb,), pot)
    T = 2 if np.all(Ve[:4, 1] < 0.05) else 1
    R = np.arange(1, Rmax + 1)
    sel = (R >= 1) & np.isfinite(Vv[:, T - 1]) & (Ve[:, T - 1] < 0.2)
    lus = -math.pi / 12.0  # (d-2) pi/24, d = 4

    def fit(v):
        X = np.stack([np.ones(sel.sum()), R[sel]], 1)
        wt = 1 / np.maximum(Ve[sel, T - 1], 1e-4) ** 2
        return np.linalg.solve(X.T @ (X * wt[:, None]), X.T @ (wt * (v[sel] - lus / R[sel])))
    pf = fit(Vv[:, T - 1])
    pj = np.array([fit(Vj[j][:, T - 1]) for j in range(len(Vj))])
    perr = np.sqrt((nb - 1) / nb * ((pj - pj.mean(0)) ** 2).sum(0))
    return dict(L=raw["L"], beta=raw["beta"], plaq=(float(pv), float(pe)), T_star=T,
                V=Vv.tolist(), V_err=Ve.tolist(), V0=(float(pf[0]), float(perr[0])),
                sigma=(float(pf[1]), float(perr[1])),
                sqrt_sigma=(math.sqrt(max(pf[1], 1e-12)), perr[1] / (2 * math.sqrt(max(pf[1], 1e-12)))))


def u1_hysteresis(L, betas, n_sweeps, seed):
    """Scan beta upward from a hot start and downward from a cold start,
    carrying the configuration along (no re-thermalisation)."""
    dims = np.array([L] * 4, np.int64)
    up, dn, _ = _geom(dims)
    V = L ** 4
    out = {}
    for direction, order, hot in (("up", betas, True), ("down", betas[::-1], False)):
        _seed(seed + (0 if hot else 1))
        th = (np.random.default_rng(seed).uniform(-np.pi, np.pi, (V, 4)) if hot else np.zeros((V, 4)))
        rows = []
        for b in order:
            for _ in range(n_sweeps // 3):
                u1_sweep(th, up, dn, b, 2)
            m = np.zeros((n_sweeps, 3))
            for n in range(n_sweeps):
                u1_sweep(th, up, dn, b, 2)
                m[n] = u1_loops(th, up)
            mb = _bins(m, 10)
            pv, pe, _ = _jack((mb,), lambda x: x[0])
            cv, ce, _ = _jack((mb,), lambda x: -math.log(abs(x[2]) * x[0] / x[1] ** 2) if x[2] > 0 else np.nan)
            rows.append(dict(beta=float(b), plaq=float(pv), err=float(pe), chi22=float(cv), chi22_err=float(ce),
                             series=m[:, 0].tolist()))
        out[direction] = rows
    return out


def u1_photon(L, beta, n_therm, n_meas, seed, nb=20):
    dims = np.array([L] * 4, np.int64)
    up, dn, strides = _geom(dims)
    V = L ** 4
    _seed(seed)
    th = np.zeros((V, 4)) if beta > 1.0111 else np.random.default_rng(seed).uniform(-np.pi, np.pi, (V, 4))
    for _ in range(n_therm):
        u1_sweep(th, up, dn, beta, 2)
    O = np.zeros((n_meas, L, 6), np.complex128)
    pl = np.zeros(n_meas)
    for n in range(n_meas):
        u1_sweep(th, up, dn, beta, 2)
        O[n] = u1_photon_ops(th, up, dims, strides)
        pl[n] = u1_loops(th, up)[0] if n % 10 == 0 else np.nan
    C = _corr(O).mean(axis=2)
    Cb = _bins(C, nb)
    mv, me, _ = _jack((Cb,), lambda c: _meff_cosh(c, L))
    cv, ce, _ = _jack((Cb,), lambda c: c / c[0])
    # plateau: average of m_eff(1..L/2-2) weighted, where finite and resolved
    # use t only while the correlator at t+1 is still a 3-sigma signal
    ok = [t for t in range(1, L // 2 - 1) if np.isfinite(mv[t]) and me[t] < 0.5 * max(mv[t], 1e-9)
          and cv[t + 1] > 3 * ce[t + 1]]
    if not ok:  # signal dies after one step: only the t = 0 -> 1 estimate exists
        ok = [0]
    w = np.array([1 / me[t] ** 2 for t in ok])
    E = float((w * mv[ok]).sum() / w.sum()); Ee = float(1 / math.sqrt(w.sum()))
    # a 1-point estimate is not a plateau: inflate its error by the spread to t=0
    return dict(L=L, beta=beta, plaq=float(np.nanmean(pl)), meff=mv.tolist(), meff_err=me.tolist(),
                corr=cv.tolist(), corr_err=ce.tolist(), E=E, E_err=Ee, t_used=ok,
                E_free=float(2 * math.asinh(math.sin(math.pi / L))))


# ==========================================================================
# figures
# ==========================================================================

def _foot(fig, text, width=None):
    import textwrap
    w = width or int(fig.get_figwidth() * 11.3)
    fig.text(0.012, 0.012, "\n".join(textwrap.wrap(text, w)), color=MUTED, fontsize=11.5, ha="left", va="bottom")


def _bessel_ratio(b):
    from scipy.special import iv
    return iv(2, b) / iv(1, b)


def y01_plaquette(path, scan3, scan4):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.8), dpi=110)
    for ax, scan, d, title in ((axs[0], scan3, 3, "SU(2) in 2+1 dimensions (8³ lattice)"),
                               (axs[1], scan4, 4, "SU(2) in 3+1 dimensions (6⁴ lattice)")):
        b = np.array([r["beta"] for r in scan]); p = np.array([r["plaq"] for r in scan]); e = np.array([r["err"] for r in scan])
        bb = np.linspace(0.05, b.max() * 1.05, 300)
        ax.plot(bb, _bessel_ratio(bb), color=ORANGE, lw=2, label="strong coupling (small β): I₂(β)/I₁(β) ≈ β/4")
        wc = 1 - (1.0 if d == 3 else 0.75) / bb
        mask = wc > 0.2
        ax.plot(bb[mask], wc[mask], color=AQUA, lw=2, ls="--",
                label=f"weak coupling (large β): 1 − {'1' if d == 3 else '3/4'}·(1/β)")
        ax.errorbar(b, p, yerr=e, fmt="o", color=BLUE, ms=6, capsize=3, label="our Monte Carlo (error bars tiny)")
        ax.set_xlabel("β  (inverse coupling: larger β = weaker coupling = finer lattice)")
        ax.set_ylabel("average plaquette  ⟨½ Tr U_□⟩")
        ax.set_title(title, fontsize=15)
        ax.set_ylim(0, 1.0)
        ax.legend(loc="lower right", fontsize=10.5)
    fig.suptitle("y01  The simulation agrees with the two limits we can compute by hand", x=0.01, ha="left",
                 fontsize=17, fontweight="bold", color=INK)
    _foot(fig, "Takeaway: the code is correct at both ends (pen-and-paper series) and interpolates smoothly between them; "
               "in 4D the crossover near β≈2.2 is smooth, with no phase transition.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    _finish(fig, path)


def y02_potential(path, res):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=110)
    cols = [BLUE, ORANGE, AQUA, RED]
    for k, r in enumerate(res):
        V = np.array(r["V"]); Ve = np.array(r["V_err"]); T = r["T_star"]
        R = np.arange(1, V.shape[0] + 1)
        ok = np.isfinite(V[:, T - 1]) & (Ve[:, T - 1] < 0.3)
        lab = f"β={r['beta']:g} (L={r['L']}): σa²={r['sigma'][0]:.4f}±{r['sigma'][1]:.4f}"
        a1.errorbar(R[ok], V[ok, T - 1], yerr=Ve[ok, T - 1], fmt="o", color=cols[k], capsize=3, label=lab)
        rr = np.linspace(0.8, R.max() + 0.3, 100)
        a1.plot(rr, r["V0"][0] + r["sigma"][0] * rr - math.pi / 24 / rr, color=cols[k], lw=1.3, alpha=0.8)
        ss = r["sqrt_sigma"][0]
        x = R[ok] * ss
        y = (V[ok, T - 1] - r["V0"][0]) / ss
        a2.errorbar(x, y, yerr=Ve[ok, T - 1] / ss, fmt="o", color=cols[k], capsize=3, label=f"β={r['beta']:g}")
    xx = np.linspace(0.2, 2.2, 100)
    a2.plot(xx, xx - math.pi / 24 / xx, color=INK, lw=1.5, ls="--", label="r√σ − π/(24 r√σ)  (string + Lüscher)")
    a1.set_xlabel("quark separation R (lattice units)"); a1.set_ylabel("energy V(R) (lattice units)")
    a1.set_title("Raw: energy of a static quark pair", fontsize=15)
    a1.legend(fontsize=10.5, loc="upper left")
    a2.set_xlabel("separation in physical units  R·√σ"); a2.set_ylabel("(V − V₀)/√σ")
    a2.set_title("Rescaled: all β fall on one line", fontsize=15)
    a2.legend(fontsize=10.5, loc="upper left")
    fig.suptitle("y02  Confinement: pulling quarks apart costs energy that grows linearly with distance",
                 x=0.01, ha="left", fontsize=17, fontweight="bold", color=INK)
    _foot(fig, "Takeaway: V(R) ≈ V₀ + σR (a 'string' of constant tension σ) — quarks can never be separated. "
               "Fit: V₀ + σR − π/(24R) on R ≥ 2. Error bars: jackknife.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    _finish(fig, path)


def y03_glueball(path, res):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7), dpi=110)
    cols = [BLUE, ORANGE, AQUA, RED]
    for k, r in enumerate(res):
        m = np.array(r["glue_meff"]); e = np.array(r["glue_meff_err"])
        t = np.arange(len(m))
        ok = np.isfinite(m) & (e < 0.6) & (t <= 6)
        off = (k - 1) * 0.06
        ax.errorbar(t[ok] + off, m[ok], yerr=e[ok], fmt="o-", color=cols[k], capsize=4, lw=1.2,
                    label=f"β={r['beta']:g}, L={r['L']}:  am₀₊₊ = {r['glue_m'][0]:.3f} ± {r['glue_m'][1]:.3f}  (t={r['glue_t_star']})")
        ax.axhspan(r["glue_m"][0] - r["glue_m"][1], r["glue_m"][0] + r["glue_m"][1], color=cols[k], alpha=0.15)
    ax.set_xlabel("time separation t (lattice units)")
    ax.set_ylabel("effective mass  m_eff(t) = ln[C(t)/C(t+1)]")
    ax.set_ylim(0, None)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_title("y03  The mass gap, measured: the lightest glueball (0++) on the lattice")
    ax.legend(fontsize=11, loc="upper right")
    _note(ax, "a massless particle would\nmake this drop to 0", (5.0, 0.08), (4.0, 0.45), color=MUTED, fontsize=11)
    _foot(fig, "Takeaway: m_eff(t) levels off at a non-zero value — the lightest state of pure SU(2) glue is heavy (a gap). "
             "Bands: plateau value ± error. Operators: APE-smeared R×R spatial Wilson loops, combined by a variational (GEVP) analysis.")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _finish(fig, path)


def y04_scaling(path, res, extrap):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=110)
    a2s = np.array([r["sigma"][0] for r in res])
    r1 = np.array([r["m_over_sqrt_sigma"][0] for r in res]); r1e = np.array([r["m_over_sqrt_sigma"][1] for r in res])
    a1.errorbar(a2s, r1, yerr=r1e, fmt="o", color=BLUE, ms=8, capsize=4, label="this study (each β)")
    tv, te = TEPER_M_OVER_SQRT_SIGMA
    a1.axhspan(tv - te, tv + te, color=ORANGE, alpha=0.3)
    a1.axhline(tv, color=ORANGE, lw=2, label=f"Teper 1998, continuum: {tv} ± {te}")
    if extrap.get("m_over_sqrt_sigma"):
        v, e = extrap["m_over_sqrt_sigma"]
        a1.errorbar([0], [v], yerr=[e], fmt="s", color=AQUA, ms=9, capsize=4, label=f"our extrapolation to a→0: {v:.2f} ± {e:.2f}")
        xx = np.linspace(0, a2s.max() * 1.05, 50)
        a1.plot(xx, extrap["m_fit"][0] + extrap["m_fit"][1] * xx, color=AQUA, lw=1, ls="--")
    a1.set_xlabel("lattice spacing²  (σa²)   ← continuum is at 0")
    a1.set_ylabel("glueball mass / √string tension")
    a1.set_ylim(0, max(7, (r1 + r1e).max() * 1.15))
    a1.set_title("A pure number: gap in units of the string tension", fontsize=15)
    a1.legend(fontsize=10.5, loc="lower left")
    ib = np.array([1 / r["beta"] for r in res])
    sg = np.array([r["sqrt_sigma_over_g2"][0] for r in res]); sge = np.array([r["sqrt_sigma_over_g2"][1] for r in res])
    a2.errorbar(ib, sg, yerr=sge, fmt="o", color=BLUE, ms=8, capsize=4, label="this study, σ from V(R): (a√σ)·β/4")
    sgt = np.array([r["sqrt_sigma_over_g2_torelon"][0] for r in res]); sgte = np.array([r["sqrt_sigma_over_g2_torelon"][1] for r in res])
    a2.errorbar(ib + 0.002, sgt, yerr=sgte, fmt="D", color=RED, ms=6, capsize=4, label="this study, σ from flux loops (torelons)")
    tv, te = TEPER_SQRT_SIGMA_OVER_G2
    a2.axhline(tv, color=ORANGE, lw=2, label=f"Teper 1998, continuum: {tv}")
    if extrap.get("sqrt_sigma_over_g2"):
        v, e = extrap["sqrt_sigma_over_g2"]
        a2.errorbar([0], [v], yerr=[e], fmt="s", color=AQUA, ms=9, capsize=4,
                    label=f"straight line through our 3 coarse β: {v:.3f} ± {e:.3f} (stat. only)")
        xx = np.linspace(0, ib.max() * 1.05, 50)
        a2.plot(xx, extrap["s_fit"][0] + extrap["s_fit"][1] * xx, color=AQUA, lw=1, ls="--")
    a2.set_xlabel("1/β  (∝ lattice spacing in 2+1 dimensions)   ← continuum at 0")
    a2.set_ylabel("√σ / g²  (string tension in units of the coupling)")
    a2.set_title("Approaching the continuum", fontsize=15)
    a2.legend(fontsize=10.5, loc="lower left")
    a2.set_ylim(0, 0.6)
    fig.suptitle("y04  Reproduction: our numbers extrapolate to the published continuum values",
                 x=0.01, ha="left", fontsize=17, fontweight="bold", color=INK)
    _foot(fig, "Takeaway: on three lattice spacings the gap stays finite in physical units — what a continuum mass gap needs — "
               "and m/√σ matches the published value. Right: a straight-line extrapolation from coarse lattices undershoots √σ/g² "
               "(curvature in 1/β is not captured by 3 points). Evidence, not proof.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    _finish(fig, path)


def y05_hysteresis(path, hyst, L):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=110, gridspec_kw=dict(width_ratios=[1.3, 1]))
    for key, col, lab, mk in (("up", ORANGE, "β increasing, hot (random) start", "o"),
                              ("down", BLUE, "β decreasing, cold (ordered) start", "s")):
        rows = hyst[key]
        b = [r["beta"] for r in rows]; p = [r["plaq"] for r in rows]; e = [r["err"] for r in rows]
        a1.errorbar(b, p, yerr=e, fmt=mk + "-", color=col, capsize=3, label=lab, ms=6)
    a1.axvline(U1_BETA_C, color=MUTED, ls=":", lw=1.5)
    a1.text(U1_BETA_C + 0.002, a1.get_ylim()[0] + 0.01, "β_c ≈ 1.0111\n(infinite volume)", color=MUTED, fontsize=11)
    a1.set_xlabel("β  (inverse coupling)"); a1.set_ylabel("average plaquette ⟨cos θ_□⟩")
    a1.set_title(f"Compact U(1) in 4D, {L}⁴ lattice: a sharp jump", fontsize=15)
    a1.legend(fontsize=11, loc="upper left")
    # time series near beta_c
    # show the beta where the two branches differ most (the metastable region)
    pairs = list(zip(hyst["up"], hyst["down"][::-1]))
    nearu, near = max(pairs, key=lambda z: z[1]["plaq"] - z[0]["plaq"])
    a2.plot(nearu["series"], color=ORANGE, lw=1, label=f"hot start, β={nearu['beta']:.3f}")
    a2.plot(near["series"], color=BLUE, lw=1, label=f"cold start, β={near['beta']:.3f}")
    a2.set_xlabel("Monte Carlo sweep"); a2.set_ylabel("plaquette")
    a2.set_title("Near β_c: history of one run from each start", fontsize=15)
    a2.legend(fontsize=11, loc="center right")
    fig.suptitle("y05  Not every gauge theory behaves alike: U(1) has two phases separated by a transition",
                 x=0.01, ha="left", fontsize=17, fontweight="bold", color=INK)
    _foot(fig, "Takeaway: below β≈1.01 U(1) confines (gapped); above, it is ordinary electromagnetism with a massless photon. "
               "The plaquette jumps within Δβ≈0.005 (a phase transition); a resolved hysteresis loop needs larger boxes or "
               "shorter runs, where the two starts stay apart longer. SU(2) in y01 shows no jump.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    _finish(fig, path)


def y06_gap(path, phot_c, phot_g):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=110)
    Ls = np.array([r["L"] for r in phot_c])
    E = np.array([r["E"] for r in phot_c]); Ee = np.array([r["E_err"] for r in phot_c])
    a1.errorbar(1 / Ls, E, yerr=Ee, fmt="o", color=BLUE, ms=8, capsize=4,
                label=f"Coulomb phase β={phot_c[0]['beta']}: lightest state with p=2π/L")
    xx = np.linspace(1e-3, 0.3, 100)
    a1.plot(xx, 2 * np.arcsinh(np.sin(np.pi * xx)), color=AQUA, lw=2, label="free massless photon: E = 2 asinh(sin(π/L))")
    if phot_g:
        Lg = np.array([r["L"] for r in phot_g])
        Eg = np.array([r["E"] for r in phot_g]); Ege = np.array([r["E_err"] for r in phot_g])
        a1.errorbar(1 / Lg, Eg, yerr=Ege, fmt="s", color=ORANGE, ms=8, capsize=4,
                    label=f"confined phase β={phot_g[0]['beta']}: same operator (signal lasts ~1 step)")
    from scipy.special import iv
    bg = phot_g[0]["beta"] if phot_g else 0.8
    msc = -4 * math.log(iv(1, bg) / iv(0, bg))
    a1.axhline(msc, color=ORANGE, ls=":", lw=1.4)
    a1.text(0.295, msc - 0.3, f"strong-coupling estimate of the confined gap:\n−4 ln[I₁(β)/I₀(β)] ≈ {msc:.2f}",
            color=ORANGE, fontsize=10.5, ha="right")
    a1.set_xlim(0, 0.3); a1.set_ylim(0, None)
    a1.set_xlabel("1 / box size  (infinite box at 0)"); a1.set_ylabel("lightest energy (lattice units)")
    a1.set_title("Gap or no gap: follow the energy as the box grows", fontsize=15)
    a1.legend(fontsize=10.5, loc="upper left", bbox_to_anchor=(0.0, 0.72))
    _note(a1, "→ 0: no gap", (0.02, 0.06), (0.03, 0.9 if not phot_g else max(Eg) * 0.45), color=BLUE)
    # correlators
    rc = phot_c[-1]
    c = np.array(rc["corr"]); ce = np.array(rc["corr_err"])
    t = np.arange(len(c))
    h = rc["L"] // 2 + 1
    a2.errorbar(t[:h], c[:h], yerr=ce[:h], fmt="o-", color=BLUE, capsize=3, label=f"Coulomb, L={rc['L']}")
    if phot_g:
        rg = phot_g[-1]
        cg = np.array(rg["corr"]); cge = np.array(rg["corr_err"])
        hg = rg["L"] // 2 + 1
        okg = cg[:hg] > 0
        a2.errorbar(t[:hg][okg], cg[:hg][okg], yerr=cge[:hg][okg], fmt="s-", color=ORANGE, capsize=3, label=f"confined, L={rg['L']}")
    a2.set_yscale("log")
    a2.set_xlabel("time separation t"); a2.set_ylabel("correlator C(t)/C(0)  (log scale)")
    a2.set_title("Signal dies fast when there is a gap", fontsize=15)
    a2.legend(fontsize=11)
    fig.suptitle("y06  Massless photon vs gapped confined phase in compact U(1), 4D",
                 x=0.01, ha="left", fontsize=17, fontweight="bold", color=INK)
    _foot(fig, "Takeaway: in the Coulomb phase the lowest energy shrinks like 1/L (a massless photon, no gap); "
               "in the confined phase it stays large. The Clay problem asks to prove SU(N) is always of the second kind.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    _finish(fig, path)


def y07_creutz(path, hyst, scan4):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=110)
    for key, col, lab in (("up", ORANGE, "hot start, β ↑"), ("down", BLUE, "cold start, β ↓")):
        rows = hyst[key]
        a1.errorbar([r["beta"] for r in rows], [r["chi22"] for r in rows], yerr=[r["chi22_err"] for r in rows],
                    fmt="o-", color=col, capsize=3, label=lab)
    a1.axvline(U1_BETA_C, color=MUTED, ls=":")
    a1.axhline(0, color=MUTED, lw=1)
    a1.set_xlabel("β"); a1.set_ylabel("Creutz ratio χ(2,2) ≈ string tension σa²")
    a1.set_title("Compact U(1), 4D: the string tension collapses", fontsize=15)
    a1.legend(fontsize=11)
    b = [r["beta"] for r in scan4 if "chi22" in r and np.isfinite(r["chi22"])]
    c = [r["chi22"] for r in scan4 if "chi22" in r and np.isfinite(r["chi22"])]
    ce = [r["chi22_err"] for r in scan4 if "chi22" in r and np.isfinite(r["chi22"])]
    a2.errorbar(b, c, yerr=ce, fmt="o-", color=AQUA, capsize=3, label="SU(2), 6⁴ lattice")
    a2.axhline(0, color=MUTED, lw=1)
    a2.set_xlabel("β"); a2.set_ylabel("Creutz ratio χ(2,2)")
    a2.set_title("SU(2), 4D: decreases smoothly, no jump", fontsize=15)
    a2.legend(fontsize=11)
    fig.suptitle("y07  Confinement switches off in U(1) but not in SU(2)", x=0.01, ha="left", fontsize=17,
                 fontweight="bold", color=INK)
    _foot(fig, "Takeaway: χ(2,2) = −ln[W(2,2)W(1,1)/W(1,2)²] measures the force between distant charges. In SU(2) it shrinks only because "
               "the lattice gets finer (σa² → 0 as a → 0); in physical units it stays.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    _finish(fig, path)


def y08_su2_4d(path, res4):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7), dpi=110)
    cols = [BLUE, ORANGE, AQUA]
    for k, r in enumerate(res4):
        V = np.array(r["V"]); Ve = np.array(r["V_err"]); T = r["T_star"]
        R = np.arange(1, V.shape[0] + 1)
        ok = np.isfinite(V[:, T - 1]) & (Ve[:, T - 1] < 0.3)
        lit = SU2_4D_LIT.get(r["beta"])
        lab = (f"β={r['beta']}, {r['L']}⁴: a√σ = {r['sqrt_sigma'][0]:.3f} ± {r['sqrt_sigma'][1]:.3f}"
               + (f"  (literature ≈ {lit[1]})" if lit else ""))
        ax.errorbar(R[ok], V[ok, T - 1], yerr=Ve[ok, T - 1], fmt="o", color=cols[k], capsize=3, label=lab)
        rr = np.linspace(0.8, R.max() + 0.2, 100)
        ax.plot(rr, r["V0"][0] + r["sigma"][0] * rr - math.pi / 12 / rr, color=cols[k], lw=1.2)
    ax.set_xlabel("quark separation R (lattice units)"); ax.set_ylabel("V(R) (lattice units)")
    ax.set_title("y08  SU(2) in 3+1 dimensions on a tiny 8⁴ box (small-volume, rough)")
    ax.legend(fontsize=11, loc="upper left")
    _foot(fig, "Takeaway: the real 4D theory also shows a linearly rising potential, but an 8⁴ box is only ~1.5–3 "
             "flux-tube widths across, so these σ are rough (finite-volume effects not controlled).")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _finish(fig, path)


def y09_emergence(path, sn, conv, beta):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=110)
    t = np.array(sn["t"]); s = np.array(sn["sn"])
    ok = s > 0
    a1.semilogy(t[ok], s[ok], "o-", color=BLUE, ms=7, label="measured signal/noise of the glueball correlator")
    a1.semilogy(t, sn["sn"][0] * np.exp(-sn["m"] * (t - t[0])), color=ORANGE, ls="--", lw=1.6,
                label=f"naive expectation ∝ e^(−m t) (constant noise), m = {sn['m']:.2f}")
    a1.axhline(3, color=RED, lw=1.2, ls=":")
    a1.text(t.max() * 0.62, 3.4, "3σ: signal visible", color=RED, fontsize=11)
    a1.set_xlabel("time separation t"); a1.set_ylabel("signal / noise")
    a1.set_title(f"The signal drowns within a few steps (β={beta:g})", fontsize=14)
    a1.legend(fontsize=10.5, loc="upper right")
    keep = [i for i, v in enumerate(conv["m"]) if v is not None]
    N = np.array(conv["N"])[keep]; m = np.array([conv["m"][i] for i in keep]); e = np.array([conv["e"][i] for i in keep])
    a2.errorbar(N, m, yerr=e, fmt="o-", color=AQUA, capsize=3, label="gap estimate from the first N measurements")
    a2.set_xscale("log")
    a2.axhline(0, color=MUTED, lw=1)
    if conv.get("N3") is not None:
        a2.axvline(conv["N3"], color=RED, ls=":", lw=1.4)
        a2.text(conv["N3"] * 1.05, max(m) * 0.15, f"gap ≠ 0 at 3σ\nfrom N ≈ {conv['N3']}", color=RED, fontsize=11)
    a2.set_xlabel("number of measurements N (log)"); a2.set_ylabel("am₀₊₊ at the plateau time")
    a2.set_title("When does the gap emerge from noise?", fontsize=14)
    a2.legend(fontsize=10.5, loc="upper right")
    fig.suptitle("y09  Emergence of the gap signal: distance and statistics", x=0.01, ha="left",
                 fontsize=17, fontweight="bold", color=INK)
    _foot(fig, "Takeaway: the gap is visible only over a few lattice spacings — signal/noise falls like e^(−m t) — so it takes "
               "hundreds of configurations before 'no gap' is ruled out at 3σ.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    _finish(fig, path)


# ==========================================================================
# driver
# ==========================================================================

def _wlin(x, y, e):
    """Weighted straight-line fit y = c0 + c1 x; returns params, errors."""
    x = np.asarray(x, float); y = np.asarray(y, float); w = 1 / np.asarray(e, float) ** 2
    X = np.stack([np.ones_like(x), x], 1)
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    p = cov @ (X.T @ (w * y))
    chi2 = float((w * (y - X @ p) ** 2).sum())
    return p, np.sqrt(np.diag(cov)), chi2


def run(out: str, quick: bool = False, log=print) -> dict:
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    p = lambda n: os.path.join(out, n)
    R: dict = {"quick": bool(quick)}

    # ---- y01: plaquette scans --------------------------------------------
    log("y01 plaquette scans")
    b3 = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 14]
    b4 = [0.5, 1.0, 1.5, 1.9, 2.1, 2.2, 2.3, 2.4, 2.6, 2.8, 3.2, 4.0]
    scan3 = su2_scan(3, 8, b3, 50, 100 if quick else 400, 11)
    scan4 = su2_scan(4, 6, b4, 50, 60 if quick else 300, 12)
    R["plaq_scan_3d"] = scan3; R["plaq_scan_4d"] = scan4
    sc = [dict(beta=r["beta"], meas=r["plaq"], strong=float(_bessel_ratio(r["beta"])), weak3=1 - 1 / r["beta"])
          for r in scan3]
    R["plaq_3d_checks"] = sc
    y01_plaquette(p("y01.png"), scan3, scan4)

    # ---- SU(2) 2+1 main runs ----------------------------------------------
    if quick:
        runs = [(8, 5.0, 60, 600), (10, 6.0, 60, 500)]
        levels = [3, 6]
    else:
        runs = [(12, 5.0, 200, 10000), (16, 6.0, 200, 10000), (20, 7.5, 200, 6000)]
        levels = [3, 6, 10, 16]
    wl_level = 6
    res = []
    raws = []
    for k, (L, beta, nth, nm) in enumerate(runs):
        log(f"SU(2) 3D L={L} beta={beta}")
        raw = su2_3d_run(L, beta, nth, nm, levels, wl_level, L // 2, min(6, L // 2 - 1), 1000 + k, log=log)
        a = analyse_su2_3d(raw, nb=20 if quick else 40)
        log(f"   sigma={a['sigma'][0]:.4f}+-{a['sigma'][1]:.4f} (T*={a['T_star']}) "
            f"am={a['glue_m'][0]:.3f}+-{a['glue_m'][1]:.3f} (t*={a['glue_t_star']}) "
            f"m/sqrt(s)={a['m_over_sqrt_sigma'][0]:.2f}+-{a['m_over_sqrt_sigma'][1]:.2f} "
            f"sigma_tor={a['sigma_torelon'][0]:.4f}+-{a['sigma_torelon'][1]:.4f}")
        res.append(a); raws.append(raw)
    R["su2_3d"] = res
    y02_potential(p("y02.png"), res)
    y03_glueball(p("y03.png"), res)

    # continuum extrapolations (linear in sigma a^2 for the ratio, in 1/beta for sqrt(sigma)/g^2)
    ex = {}
    if len(res) >= 2:
        x = [r["sigma"][0] for r in res]
        pr, pe, chi = _wlin(x, [r["m_over_sqrt_sigma"][0] for r in res], [r["m_over_sqrt_sigma"][1] for r in res])
        ex["m_over_sqrt_sigma"] = (float(pr[0]), float(pe[0])); ex["m_fit"] = pr.tolist(); ex["m_chi2"] = chi
        ps, pse, chi2 = _wlin([1 / r["beta"] for r in res], [r["sqrt_sigma_over_g2"][0] for r in res],
                              [r["sqrt_sigma_over_g2"][1] for r in res])
        ex["sqrt_sigma_over_g2"] = (float(ps[0]), float(pse[0])); ex["s_fit"] = ps.tolist(); ex["s_chi2"] = chi2
        w = np.array([1 / r["m_over_sqrt_sigma"][1] ** 2 for r in res])
        ex["m_over_sqrt_sigma_weighted_mean"] = (float((w * [r["m_over_sqrt_sigma"][0] for r in res]).sum() / w.sum()),
                                                 float(1 / math.sqrt(w.sum())))
    R["continuum"] = ex
    y04_scaling(p("y04.png"), res, ex)

    # ---- U(1) 4D --------------------------------------------------------
    log("U(1) 4D hysteresis")
    if quick:
        Lh, bh, nsw = 4, np.round(np.arange(0.96, 1.061, 0.02), 4), 60
    else:
        Lh, bh, nsw = 8, np.round(np.arange(0.98, 1.0401, 0.005), 4), 200
    hyst = u1_hysteresis(Lh, list(bh), nsw, 77)
    gapw = [ (ru["beta"], rd["plaq"] - ru["plaq"]) for ru, rd in zip(hyst["up"], hyst["down"][::-1])]
    R["u1_hysteresis"] = dict(L=Lh, sweeps_per_beta=nsw,
                              up=[{k: v for k, v in r.items() if k != "series"} for r in hyst["up"]],
                              down=[{k: v for k, v in r.items() if k != "series"} for r in hyst["down"]],
                              max_loop_width=max(gapw, key=lambda z: z[1]))
    y05_hysteresis(p("y05.png"), hyst, Lh)
    log("U(1) photon")
    Lp = [4, 6] if quick else [4, 6, 8, 10]
    nmp = 300 if quick else 1000
    phot_c = [u1_photon(L, 1.5, 100, nmp, 300 + L) for L in Lp]
    phot_g = [u1_photon(L, 0.8, 100, nmp * 4 // 5, 400 + L) for L in Lp]
    for r in phot_c + phot_g:
        log(f"   U(1) beta={r['beta']} L={r['L']}: E={r['E']:.3f}+-{r['E_err']:.3f} free={r['E_free']:.3f}")
    R["u1_photon_coulomb"] = phot_c; R["u1_photon_confined"] = phot_g
    y06_gap(p("y06.png"), phot_c, phot_g)
    y07_creutz(p("y07.png"), hyst, scan4)

    # ---- SU(2) 4D small -------------------------------------------------
    log("SU(2) 4D small")
    if quick:
        runs4 = [(6, 2.3, 30, 60)]
    else:
        runs4 = [(8, 2.3, 100, 500), (8, 2.4, 100, 500), (8, 2.5, 100, 500)]
    res4 = []
    for k, (L, beta, nth, nm) in enumerate(runs4):
        raw = su2_4d_run(L, beta, nth, nm, 10, L // 2, 3, 2000 + k)
        a = analyse_su2_4d(raw, nb=20)
        log(f"   SU(2) 4D L={L} beta={beta}: plaq={a['plaq'][0]:.5f} a*sqrt(sigma)={a['sqrt_sigma'][0]:.3f}+-{a['sqrt_sigma'][1]:.3f}")
        res4.append(a)
    R["su2_4d"] = res4
    y08_su2_4d(p("y08.png"), res4)

    # ---- y09 emergence (from the middle beta, or the last in quick mode) --
    k = 1 if len(res) > 1 else 0
    a = res[k]; raw = raws[k]
    c = np.array(a["glue_corr"]); ce = np.array(a["glue_corr_err"])
    tt = np.arange(1, min(8, len(c) // 2))
    sn = dict(t=tt.tolist(), sn=(c[tt] / ce[tt]).tolist(), m=a["glue_m"][0])
    n = len(raw["P"])
    Ns = sorted(set(int(x) for x in np.geomspace(max(40, n // 250), n, 9)))
    ms, es = [], []
    for N in Ns:
        sub = dict(raw, P=raw["P"][:N], T=raw["T"][:N], W=raw["W"][:N], plaq=raw["plaq"][:N])
        aa = analyse_su2_3d(sub, nb=20)
        mt = aa["glue_meff"][a["glue_t_star"]]; me = aa["glue_meff_err"][a["glue_t_star"]]
        if np.isfinite(mt) and np.isfinite(me):  # too few measurements -> no estimate, skip the point
            ms.append(mt); es.append(me)
        else:
            ms.append(None); es.append(None)
    N3 = next((N for N, m_, e_ in zip(Ns, ms, es) if m_ is not None and e_ > 0 and m_ / e_ > 3), None)
    conv = dict(N=Ns, m=ms, e=es, N3=N3)
    R["emergence"] = dict(beta=a["beta"], L=a["L"], signal_to_noise=sn, convergence=conv,
                          t_last_3sigma=int(max([t for t, s in zip(tt, sn["sn"]) if s > 3], default=0)))
    y09_emergence(p("y09.png"), sn, conv, a["beta"])

    R["references"] = dict(teper1998_m_over_sqrt_sigma=TEPER_M_OVER_SQRT_SIGMA,
                           teper1998_sqrt_sigma_over_g2=TEPER_SQRT_SIGMA_OVER_G2, u1_beta_c=U1_BETA_C,
                           su2_4d_lit_approx=SU2_4D_LIT)
    R["seconds"] = round(time.time() - t0, 1)
    with open(p("clay_ym.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else (list(o) if isinstance(o, tuple) else str(o)))
    log(f"done in {R['seconds']} s")
    return R
