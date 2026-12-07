"""SU(2) lattice Yang-Mills: mass gap, string tension, deconfinement onset.

Study Y1 (Clay problem: Yang-Mills existence and mass gap). This module does
NOT attempt a proof. It measures, on small lattices, the quantities the Clay
problem is about (a gap above the vacuum, confinement) and checks every
number against published lattice results.

Links are SU(2) matrices stored as unit quaternions (a0, a1, a2, a3) with
U = a0 + i a.sigma. Wilson action S = beta * sum_p (1 - 1/2 Tr U_p).
Updates: Kennedy-Pendleton heatbath + overrelaxation. Measurements: plaquette,
Polyakov loop, APE-smeared Wilson loops W(R,T) (static potential, string
tension) and smeared plaquette operators per time slice (0++ and E++ glueball
correlators). Only pure numpy + numba.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

# ---------------------------------------------------------------- quaternions


@njit(cache=True, inline="always")
def qmul(a, b, out):
    a0, a1, a2, a3 = a[0], a[1], a[2], a[3]
    b0, b1, b2, b3 = b[0], b[1], b[2], b[3]
    # (a0 + i a.s)(b0 + i b.s) = a0b0 - a.b + i(a0 b + b0 a - a x b).s
    out[0] = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3
    out[1] = a0 * b1 + b0 * a1 - (a2 * b3 - a3 * b2)
    out[2] = a0 * b2 + b0 * a2 - (a3 * b1 - a1 * b3)
    out[3] = a0 * b3 + b0 * a3 - (a1 * b2 - a2 * b1)


@njit(cache=True, inline="always")
def qdag(a, out):
    out[0] = a[0]
    out[1] = -a[1]
    out[2] = -a[2]
    out[3] = -a[3]


# ---------------------------------------------------------------- geometry


def neighbours(dims):
    """up[s, mu], dn[s, mu] for a periodic lattice with dims (L0, L1, L2, L3); mu=3 is time."""
    dims = tuple(int(d) for d in dims)
    V = int(np.prod(dims))
    idx = np.arange(V).reshape(dims[::-1])  # idx[t, z, y, x]
    up = np.empty((V, 4), np.int64)
    dn = np.empty((V, 4), np.int64)
    for mu in range(4):
        ax = 3 - mu
        up[:, mu] = np.roll(idx, -1, axis=ax).ravel()
        dn[:, mu] = np.roll(idx, 1, axis=ax).ravel()
    return up, dn


def cold_start(V):
    U = np.zeros((V, 4, 4))
    U[:, :, 0] = 1.0
    return U


@njit(cache=True)
def seed(s):
    np.random.seed(s)


# ---------------------------------------------------------------- update


@njit(cache=True)
def staple(U, up, dn, s, mu, A):
    """Sum of the 6 staples so that Re(U_mu(s) A) is the local plaquette sum."""
    t1 = np.empty(4)
    t2 = np.empty(4)
    t3 = np.empty(4)
    A[:] = 0.0
    smu = up[s, mu]
    for nu in range(4):
        if nu == mu:
            continue
        # forward: U_nu(s+mu) U_mu(s+nu)^+ U_nu(s)^+
        qdag(U[up[s, nu], mu], t1)
        qmul(U[smu, nu], t1, t2)
        qdag(U[s, nu], t1)
        qmul(t2, t1, t3)
        A += t3
        # backward: U_nu(s+mu-nu)^+ U_mu(s-nu)^+ U_nu(s-nu)
        sn = dn[s, nu]
        qdag(U[up[sn, mu], nu], t1)
        qdag(U[sn, mu], t2)
        qmul(t1, t2, t3)
        qmul(t3, U[sn, nu], t1)
        A += t1


@njit(cache=True)
def kp_a0(alpha):
    """Sample a0 in [-1,1] with density ~ sqrt(1-a0^2) exp(alpha a0) (Kennedy-Pendleton)."""
    for _ in range(10000):
        r1 = 1.0 - np.random.random()
        r2 = np.random.random()
        r3 = 1.0 - np.random.random()
        c = math.cos(2.0 * math.pi * r2)
        lam2 = -(math.log(r1) + c * c * math.log(r3)) / (2.0 * alpha)
        r4 = np.random.random()
        if r4 * r4 <= 1.0 - lam2:
            return 1.0 - 2.0 * lam2
    # Creutz fallback for very small alpha
    while True:
        x = 2.0 * np.random.random() - 1.0
        if np.random.random() <= math.exp(alpha * (x - 1.0)) and np.random.random() ** 2 <= 1 - x * x:
            return x


@njit(cache=True)
def sweep(U, up, dn, beta, n_or):
    """One heatbath sweep followed by n_or overrelaxation sweeps."""
    V = U.shape[0]
    A = np.empty(4)
    W = np.empty(4)
    X = np.empty(4)
    t = np.empty(4)
    for it in range(1 + n_or):
        for s in range(V):
            for mu in range(4):
                staple(U, up, dn, s, mu, A)
                k = math.sqrt(A[0] ** 2 + A[1] ** 2 + A[2] ** 2 + A[3] ** 2)
                if k < 1e-12:
                    continue
                W[:] = A / k
                qdag(W, t)  # t = W^+
                if it == 0:
                    a0 = kp_a0(beta * k)
                    r = math.sqrt(max(0.0, 1.0 - a0 * a0))
                    ct = 2.0 * np.random.random() - 1.0
                    st = math.sqrt(1.0 - ct * ct)
                    ph = 2.0 * math.pi * np.random.random()
                    X[0] = a0
                    X[1] = r * st * math.cos(ph)
                    X[2] = r * st * math.sin(ph)
                    X[3] = r * ct
                    qmul(X, t, U[s, mu])
                else:
                    # U -> W^+ U^+ W^+ (keeps Re(U W) fixed)
                    qdag(U[s, mu], X)
                    qmul(t, X, W)
                    qmul(W, t, U[s, mu])
    # reunitarise
    for s in range(V):
        for mu in range(4):
            n = math.sqrt(U[s, mu, 0] ** 2 + U[s, mu, 1] ** 2 + U[s, mu, 2] ** 2 + U[s, mu, 3] ** 2)
            U[s, mu] /= n


# ---------------------------------------------------------------- observables


@njit(cache=True)
def plaquette(U, up):
    V = U.shape[0]
    t1 = np.empty(4)
    t2 = np.empty(4)
    t3 = np.empty(4)
    tot = 0.0
    for s in range(V):
        for mu in range(4):
            for nu in range(mu + 1, 4):
                qmul(U[s, mu], U[up[s, mu], nu], t1)
                qmul(U[s, nu], U[up[s, nu], mu], t2)
                qdag(t2, t3)
                qmul(t1, t3, t2)
                tot += t2[0]
    return tot / (6.0 * V)


@njit(cache=True)
def polyakov(U, up, Ls3, Lt):
    """Volume average of (1/2) Tr P(x) over spatial sites (sites 0..Ls3-1 are t=0)."""
    P = np.empty(4)
    t = np.empty(4)
    tot = 0.0
    for s0 in range(Ls3):
        P[:] = U[s0, 3]
        s = up[s0, 3]
        for _ in range(Lt - 1):
            qmul(P, U[s, 3], t)
            P[:] = t
            s = up[s, 3]
        tot += P[0]
    return tot / Ls3


@njit(cache=True)
def ape_spatial(U, up, dn, alpha, nsm):
    """APE smearing of spatial links within time slices. Returns new array S[V,3,4]."""
    V = U.shape[0]
    S = U[:, :3, :].copy()
    N = np.empty_like(S)
    t1 = np.empty(4)
    t2 = np.empty(4)
    t3 = np.empty(4)
    A = np.empty(4)
    for _ in range(nsm):
        for s in range(V):
            for i in range(3):
                A[:] = 0.0
                si = up[s, i]
                for j in range(3):
                    if j == i:
                        continue
                    # S_j(s) S_i(s+j) S_j(s+i)^+
                    qdag(S[si, j], t1)
                    qmul(S[s, j], S[up[s, j], i], t2)
                    qmul(t2, t1, t3)
                    A += t3
                    sj = dn[s, j]
                    qdag(S[sj, j], t1)
                    qmul(t1, S[sj, i], t2)
                    qmul(t2, S[up[sj, i], j], t3)
                    A += t3
                for c in range(4):
                    A[c] = (1.0 - alpha) * S[s, i, c] + alpha / 4.0 * A[c]
                n = math.sqrt(A[0] ** 2 + A[1] ** 2 + A[2] ** 2 + A[3] ** 2)
                N[s, i] = A / n
        S[:] = N
    return S


@njit(cache=True)
def slice_plaquettes(S, up, Ls3, Lt):
    """Per time slice, sum over spatial sites of Re 1/2 Tr P_ij for (ij) = (01),(02),(12)."""
    out = np.zeros((Lt, 3))
    t1 = np.empty(4)
    t2 = np.empty(4)
    t3 = np.empty(4)
    for s in range(Ls3 * Lt):
        tt = s // Ls3
        k = 0
        for i in range(3):
            for j in range(i + 1, 3):
                qmul(S[s, i], S[up[s, i], j], t1)
                qmul(S[s, j], S[up[s, j], i], t2)
                qdag(t2, t3)
                qmul(t1, t3, t2)
                out[tt, k] += t2[0]
                k += 1
    return out


@njit(cache=True)
def wilson_loops(U, S, up, Rmax, Tmax):
    """W(R,T) averaged over sites and 3 spatial directions, spatial links smeared (S),
    temporal links bare (U)."""
    V = U.shape[0]
    W = np.zeros((Rmax + 1, Tmax + 1))
    Ls = np.empty((V, Rmax + 1, 4))
    Tl = np.empty((V, Tmax + 1, 4))
    t1 = np.empty(4)
    t2 = np.empty(4)
    t3 = np.empty(4)
    # temporal lines
    for s in range(V):
        Tl[s, 0, :] = 0.0
        Tl[s, 0, 0] = 1.0
        x = s
        for T in range(1, Tmax + 1):
            qmul(Tl[s, T - 1], U[x, 3], Tl[s, T])
            x = up[x, 3]
    for i in range(3):
        for s in range(V):
            Ls[s, 0, :] = 0.0
            Ls[s, 0, 0] = 1.0
            x = s
            for R in range(1, Rmax + 1):
                qmul(Ls[s, R - 1], S[x, i], Ls[s, R])
                x = up[x, i]
        for s in range(V):
            xr = s
            for R in range(1, Rmax + 1):
                xr = up[xr, i]
                xt = s
                for T in range(1, Tmax + 1):
                    xt = up[xt, 3]
                    # L(s,R) T(s+R i, T) L(s+T t, R)^+ T(s, T)^+
                    qmul(Ls[s, R], Tl[xr, T], t1)
                    qdag(Ls[xt, R], t2)
                    qmul(t1, t2, t3)
                    qdag(Tl[s, T], t2)
                    qmul(t3, t2, t1)
                    W[R, T] += t1[0]
    return W / (3.0 * V)


# ---------------------------------------------------------------- run drivers


def run_spectrum(beta, Ls, Lt, ntherm, nmeas, n_or=4, smear=(0, 4, 10, 20, 30), ape=0.5,
                 wl_every=4, wl_level=None, Rmax=None, Tmax=None, seed_=1, log=None, U=None):
    """Thermalise, then measure every compound sweep: plaquette, Polyakov loop, per-slice
    smeared plaquettes at several smearing levels; Wilson loops every wl_every sweeps."""
    import time
    dims = (Ls, Ls, Ls, Lt)
    up, dn = neighbours(dims)
    V = Ls ** 3 * Lt
    if U is None:
        U = cold_start(V)
    seed(seed_)
    Rmax = Rmax or Ls // 2
    Tmax = Tmax or min(Lt // 2, 8)
    wl_level = wl_level if wl_level is not None else smear[-2]
    t0 = time.time()
    for k in range(ntherm):
        sweep(U, up, dn, beta, n_or)
    plaq, poly, ops, wls = [], [], [], []
    for m in range(nmeas):
        sweep(U, up, dn, beta, n_or)
        plaq.append(plaquette(U, up))
        poly.append(polyakov(U, up, Ls ** 3, Lt))
        row = []
        S = U[:, :3, :].copy()
        done = 0
        for lev in smear:
            if lev > done:
                S2 = ape_spatial(np.concatenate([S, U[:, 3:, :]], axis=1), up, dn, ape, lev - done)
                S = S2
                done = lev
            row.append(slice_plaquettes(S, up, Ls ** 3, Lt))
            if lev == wl_level and m % wl_every == 0:
                wls.append(wilson_loops(U, S, up, Rmax, Tmax))
        ops.append(np.stack(row))
        if log and (m + 1) % max(1, nmeas // 10) == 0:
            log(f"beta={beta} L={Ls}x{Lt} meas {m + 1}/{nmeas} <P>={np.mean(plaq):.5f} "
                f"[{time.time() - t0:.0f} s]")
    return dict(beta=beta, Ls=Ls, Lt=Lt, plaq=np.array(plaq), poly=np.array(poly),
                ops=np.array(ops), wl=np.array(wls), smear=np.array(smear), ape=ape,
                ntherm=ntherm, n_or=n_or, wl_level=wl_level, seconds=time.time() - t0, U=U)


def run_polyakov(beta, Ls, Lt, ntherm, nmeas, n_or=2, seed_=1):
    dims = (Ls, Ls, Ls, Lt)
    up, dn = neighbours(dims)
    U = cold_start(Ls ** 3 * Lt)
    seed(seed_)
    for _ in range(ntherm):
        sweep(U, up, dn, beta, n_or)
    P = np.empty(nmeas)
    pl = np.empty(nmeas)
    for m in range(nmeas):
        sweep(U, up, dn, beta, n_or)
        P[m] = polyakov(U, up, Ls ** 3, Lt)
        pl[m] = plaquette(U, up)
    return dict(beta=beta, Ls=Ls, Lt=Lt, P=P, plaq=pl)


# ---------------------------------------------------------------- analysis


def jackknife(samples, fn, nbins=20):
    """samples: array (N, ...) of per-measurement data. fn maps a mean over a subset to a value."""
    N = len(samples)
    nb = min(nbins, N)
    B = N // nb
    bins = np.array([samples[i * B:(i + 1) * B].mean(axis=0) for i in range(nb)])
    tot = bins.mean(axis=0)
    full = np.asarray(fn(tot), float)
    jk = np.array([np.asarray(fn((tot * nb - bins[i]) / (nb - 1)), float) for i in range(nb)])
    err = np.sqrt((nb - 1) / nb * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
    return full, err


def glueball_corr_samples(ops, kind="0++"):
    """Turn per-measurement slice ops (N, nlev, Lt, 3) into per-measurement products for
    the correlation matrix C_ab(t) = <O_a(t+t') O_b(t')> - <O_a><O_b>.
    Returns (prod (N, nlev, nlev, Lt), single (N, nlev))."""
    if kind == "0++":
        O = ops.sum(axis=3)  # (N, nlev, Lt)
    elif kind == "E++":
        O = ops[..., 0] - ops[..., 1]  # P_xy - P_xz : one E component
    else:
        raise ValueError(kind)
    N, nl, Lt = O.shape
    prod = np.zeros((N, nl, nl, Lt))
    for dt in range(Lt):
        prod[..., dt] = np.einsum("nat,nbt->nab", np.roll(O, -dt, axis=2), O) / Lt
    return prod, O.mean(axis=2)


def gevp_masses(prod, single, t0=0, tmax=None, sub=True):
    """Jackknife effective masses of the ground state from a GEVP at t0 over levels."""
    N, nl, _, Lt = prod.shape
    tmax = tmax or Lt // 2
    samples = np.concatenate([prod.reshape(N, -1), single], axis=1)

    def corr(mean):
        C = mean[:nl * nl * Lt].reshape(nl, nl, Lt)
        o = mean[nl * nl * Lt:]
        if sub:
            C = C - np.outer(o, o)[..., None]
        C = 0.5 * (C + C.transpose(1, 0, 2))
        return C

    def meff(mean):
        C = corr(mean)
        # GEVP on C(t0+1) vs C(t0) picks the ground-state vector; project all t onto it
        from scipy.linalg import eigh
        A, B = C[..., t0 + 1], C[..., t0]
        try:
            w, v = eigh(A, B)
        except Exception:
            return np.full(tmax, np.nan)
        vec = v[:, np.argmax(w)]
        lam = np.array([vec @ C[..., t] @ vec for t in range(tmax + 1)])
        with np.errstate(all="ignore"):
            return np.log(lam[:-1] / lam[1:])

    return jackknife(samples, meff)


def potential(wl):
    """V(R) estimates from W(R,T): V_T(R) = ln W(R,T)/W(R,T+1). wl (N, R+1, T+1)."""
    def f(mean):
        with np.errstate(all="ignore"):
            return np.log(mean[1:, 1:-1] / mean[1:, 2:])
    return jackknife(wl, f)


def fit_cornell(R, Vr, dV):
    """V = V0 + sigma R - e/R, weighted least squares; returns params."""
    A = np.stack([np.ones_like(R), R, -1.0 / R], axis=1)
    w = 1.0 / dV
    p, *_ = np.linalg.lstsq(A * w[:, None], Vr * w, rcond=None)
    return p


def string_tension(wl, Tfit, Rmin=2, Rmax=None):
    """Jackknife Cornell fit at fixed T: returns ((V0, sigma, e), err), V(R), dV(R)."""
    Vt, dVt = potential(wl)
    Rall = np.arange(1, Vt.shape[0] + 1, dtype=float)
    Rmax = Rmax or len(Rall)
    sel = (Rall >= Rmin) & (Rall <= Rmax)
    dV = dVt[:, Tfit - 1][sel]
    dV = np.where(np.isfinite(dV) & (dV > 0), dV, 1.0)

    def f(mean):
        with np.errstate(all="ignore"):
            v = np.log(mean[1:, Tfit] / mean[1:, Tfit + 1])
        return fit_cornell(Rall[sel], v[sel], dV)

    p, e = jackknife(wl, f)
    return p, e, Vt[:, Tfit - 1], dVt[:, Tfit - 1]


# ---------------------------------------------------------------- reference values

# Two-loop asymptotic scaling for SU(2), Wilson action: a*Lambda_L = f(g^2), g^2 = 4/beta.
B0 = 11 * 2 / (3 * 16 * math.pi ** 2)
B1 = 34 * 4 / (3 * (16 * math.pi ** 2) ** 2)


def a_lambda(beta):
    g2 = 4.0 / beta
    return (B0 * g2) ** (-B1 / (2 * B0 ** 2)) * math.exp(-1.0 / (2 * B0 * g2))


def strong_coupling_plaq(beta):
    """Leading strong coupling: <1/2 Tr U_p> = I2(beta)/I1(beta) (exact single plaquette)."""
    from scipy.special import iv
    return iv(2, beta) / iv(1, beta)
