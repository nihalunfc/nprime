"""SU(3) lattice gauge theory (Yang-Mills page, open part "SU(3) and larger lattices").

Wilson action S = beta * sum_P (1 - Re tr U_P / 3). Update: Cabibbo-Marinari heatbath over the
three SU(2) subgroups (Kennedy-Pendleton for each), plus subgroup overrelaxation, with
reunitarisation every sweep. Observables: average plaquette, Wilson loops W(R, T) (for the
static potential and string tension) and the Polyakov loop (for the deconfinement transition).

Checks against the literature: plaquette 0.5937 at beta = 6.0 (e.g. Boyd et al. 1996);
deconfinement at N_t = 4 near beta_c = 5.6925 (Boyd et al. 1996); T_c / sqrt(sigma) about
0.63-0.65 in the continuum (Lucini, Teper, Wenger 2004).

    python -m nprime.su3 -> docs/results/YM_su3.json
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

from .yangmills import neighbours, kp_a0

SUB = np.array([[0, 1], [0, 2], [1, 2]], np.int64)


@njit(cache=True)
def seed(s):
    np.random.seed(s)


def cold(V):
    U = np.zeros((V, 4, 3, 3), np.complex128)
    for c in range(3):
        U[:, :, c, c] = 1.0
    return U


@njit(cache=True)
def mm(a, b, out):
    for i in range(3):
        for j in range(3):
            out[i, j] = a[i, 0] * b[0, j] + a[i, 1] * b[1, j] + a[i, 2] * b[2, j]


@njit(cache=True)
def mmd(a, b, out):
    """out = a b^dagger"""
    for i in range(3):
        for j in range(3):
            out[i, j] = a[i, 0] * b[j, 0].conjugate() + a[i, 1] * b[j, 1].conjugate() + a[i, 2] * b[j, 2].conjugate()


@njit(cache=True)
def mdm(a, b, out):
    """out = a^dagger b"""
    for i in range(3):
        for j in range(3):
            out[i, j] = a[0, i].conjugate() * b[0, j] + a[1, i].conjugate() * b[1, j] + a[2, i].conjugate() * b[2, j]


@njit(cache=True)
def staple(U, up, dn, s, mu, A, t1, t2):
    """Sum of staples so that Re tr(U_mu(s) A) is the local plaquette sum."""
    A[:, :] = 0.0
    smu = up[s, mu]
    for nu in range(4):
        if nu == mu:
            continue
        # U_nu(s+mu) U_mu(s+nu)^+ U_nu(s)^+
        mmd(U[smu, nu], U[up[s, nu], mu], t1)
        mmd(t1, U[s, nu], t2)
        A += t2
        # U_nu(s+mu-nu)^+ U_mu(s-nu)^+ U_nu(s-nu)
        sn = dn[s, nu]
        mm(U[sn, mu], U[up[sn, mu], nu], t1)      # U_mu(s-nu) U_nu(s-nu+mu)
        mdm(t1, U[sn, nu], t2)                    # (..)^+ U_nu(s-nu)
        A += t2


@njit(cache=True)
def reunit(M):
    n = math.sqrt((abs(M[0, 0]) ** 2 + abs(M[0, 1]) ** 2 + abs(M[0, 2]) ** 2))
    for j in range(3):
        M[0, j] /= n
    d = M[1, 0] * M[0, 0].conjugate() + M[1, 1] * M[0, 1].conjugate() + M[1, 2] * M[0, 2].conjugate()
    for j in range(3):
        M[1, j] -= d * M[0, j]
    n = math.sqrt((abs(M[1, 0]) ** 2 + abs(M[1, 1]) ** 2 + abs(M[1, 2]) ** 2))
    for j in range(3):
        M[1, j] /= n
    M[2, 0] = (M[0, 1] * M[1, 2] - M[0, 2] * M[1, 1]).conjugate()
    M[2, 1] = (M[0, 2] * M[1, 0] - M[0, 0] * M[1, 2]).conjugate()
    M[2, 2] = (M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]).conjugate()


@njit(cache=True)
def sweep(U, up, dn, beta, n_or):
    V = U.shape[0]
    A = np.empty((3, 3), np.complex128)
    W = np.empty((3, 3), np.complex128)
    t1 = np.empty((3, 3), np.complex128)
    t2 = np.empty((3, 3), np.complex128)
    for it in range(1 + n_or):
        for s in range(V):
            for mu in range(4):
                staple(U, up, dn, s, mu, A, t1, t2)
                for sg in range(3):
                    i = SUB[sg, 0]
                    j = SUB[sg, 1]
                    mm(U[s, mu], A, W)
                    # SU(2) part of the 2x2 block: [[r, q], [-q*, r*]]
                    r = 0.5 * (W[i, i] + W[j, j].conjugate())
                    q = 0.5 * (W[i, j] - W[j, i].conjugate())
                    k = math.sqrt(abs(r) ** 2 + abs(q) ** 2)
                    if k < 1e-12:
                        continue
                    # V0 = [[r, q], [-q*, r*]] / k ; we want R with R V0 = X (heatbath) or R = V0^+ V0^+ (OR)
                    v00 = r / k
                    v01 = q / k
                    # V0^+ = [[r*, -q], [q*, r]] / k
                    d00 = v00.conjugate()
                    d01 = -v01
                    d10 = v01.conjugate()
                    d11 = v00
                    if it == 0:
                        a0 = kp_a0(2.0 * beta * k / 3.0)
                        rr = math.sqrt(max(0.0, 1.0 - a0 * a0))
                        ct = 2.0 * np.random.random() - 1.0
                        st = math.sqrt(1.0 - ct * ct)
                        ph = 2.0 * math.pi * np.random.random()
                        x1 = rr * st * math.cos(ph)
                        x2 = rr * st * math.sin(ph)
                        x3 = rr * ct
                        # X = a0 + i x.sigma = [[a0 + i x3, x2 + i x1], [-x2 + i x1, a0 - i x3]]
                        X00 = complex(a0, x3)
                        X01 = complex(x2, x1)
                        X10 = complex(-x2, x1)
                        X11 = complex(a0, -x3)
                        R00 = X00 * d00 + X01 * d10
                        R01 = X00 * d01 + X01 * d11
                        R10 = X10 * d00 + X11 * d10
                        R11 = X10 * d01 + X11 * d11
                    else:
                        R00 = d00 * d00 + d01 * d10
                        R01 = d00 * d01 + d01 * d11
                        R10 = d10 * d00 + d11 * d10
                        R11 = d10 * d01 + d11 * d11
                    # U <- R U (R acts on rows i, j)
                    for c in range(3):
                        ui = U[s, mu, i, c]
                        uj = U[s, mu, j, c]
                        U[s, mu, i, c] = R00 * ui + R01 * uj
                        U[s, mu, j, c] = R10 * ui + R11 * uj
        for s in range(V):
            for mu in range(4):
                reunit(U[s, mu])


@njit(cache=True)
def plaquette(U, up):
    V = U.shape[0]
    t1 = np.empty((3, 3), np.complex128)
    t2 = np.empty((3, 3), np.complex128)
    t3 = np.empty((3, 3), np.complex128)
    tot = 0.0
    for s in range(V):
        for mu in range(4):
            for nu in range(mu + 1, 4):
                mm(U[s, mu], U[up[s, mu], nu], t1)
                mmd(t1, U[up[s, nu], mu], t2)
                mmd(t2, U[s, nu], t3)
                tot += (t3[0, 0] + t3[1, 1] + t3[2, 2]).real / 3.0
    return tot / (6 * V)


@njit(cache=True)
def polyakov(U, up, Ls3, Lt):
    t1 = np.empty((3, 3), np.complex128)
    P = np.empty((3, 3), np.complex128)
    tot = 0.0 + 0.0j
    for s0 in range(Ls3):
        s = s0
        P[:, :] = U[s, 3]
        s = up[s, 3]
        for _ in range(Lt - 1):
            mm(P, U[s, 3], t1)
            P[:, :] = t1
            s = up[s, 3]
        tot += (P[0, 0] + P[1, 1] + P[2, 2]) / 3.0
    return tot / Ls3


@njit(cache=True)
def wilson_loops(U, up, Rmax, Tmax):
    """W(R, T) averaged over sites and the 3 spatial directions (time = direction 3)."""
    V = U.shape[0]
    W = np.zeros((Rmax + 1, Tmax + 1))
    L = np.empty((3, 3), np.complex128)
    Tm = np.empty((3, 3), np.complex128)
    t1 = np.empty((3, 3), np.complex128)
    sp = np.empty((Rmax + 1, 3, 3), np.complex128)
    for s in range(V):
        for mu in range(3):
            # spatial lines from s of length R
            sp[0, :, :] = 0.0
            for c in range(3):
                sp[0, c, c] = 1.0
            x = s
            for R in range(1, Rmax + 1):
                mm(sp[R - 1], U[x, mu], sp[R])
                x = up[x, mu]
            # time lines at s and at s + R mu, built step by step
            for R in range(1, Rmax + 1):
                xr = s
                for _ in range(R):
                    xr = up[xr, mu]
                L[:, :] = 0.0
                Tm[:, :] = 0.0
                for c in range(3):
                    L[c, c] = 1.0
                    Tm[c, c] = 1.0
                y0 = s
                y1 = xr
                for T in range(1, Tmax + 1):
                    mm(L, U[y0, 3], t1); L[:, :] = t1
                    mm(Tm, U[y1, 3], t1); Tm[:, :] = t1
                    y0 = up[y0, 3]
                    y1 = up[y1, 3]
                    # spatial line at time T from y0: rebuild
                    S = np.empty((3, 3), np.complex128)
                    S[:, :] = 0.0
                    for c in range(3):
                        S[c, c] = 1.0
                    z = y0
                    for _ in range(R):
                        mm(S, U[z, mu], t1); S[:, :] = t1
                        z = up[z, mu]
                    # loop: sp[R] Tm S^+ L^+
                    A1 = np.empty((3, 3), np.complex128)
                    A2 = np.empty((3, 3), np.complex128)
                    mm(sp[R], Tm, A1)
                    mmd(A1, S, A2)
                    mmd(A2, L, A1)
                    W[R, T] += (A1[0, 0] + A1[1, 1] + A1[2, 2]).real / 3.0
    return W / (3 * V)


def run_plaquette(beta, L=6, ntherm=150, nmeas=100, n_or=3, seed_=1):
    up, dn = neighbours((L, L, L, L))
    seed(seed_)
    U = cold(L ** 4)
    for _ in range(ntherm):
        sweep(U, up, dn, beta, n_or)
    ps = []
    for _ in range(nmeas):
        sweep(U, up, dn, beta, n_or)
        ps.append(plaquette(U, up))
    ps = np.array(ps)
    return float(ps.mean()), float(ps.std() / math.sqrt(len(ps) / 5))


def run_polyakov(beta, Ls=8, Lt=4, ntherm=200, nmeas=400, n_or=3, seed_=1):
    up, dn = neighbours((Ls, Ls, Ls, Lt))
    seed(seed_)
    U = cold(Ls ** 3 * Lt)
    for _ in range(ntherm):
        sweep(U, up, dn, beta, n_or)
    P = []
    for _ in range(nmeas):
        sweep(U, up, dn, beta, n_or)
        P.append(abs(polyakov(U, up, Ls ** 3, Lt)))
    P = np.array(P)
    return dict(beta=beta, absP=float(P.mean()), chi=float(Ls ** 3 * P.var()), n=int(len(P)))


def run_loops(beta, L=8, ntherm=200, nmeas=120, every=2, Rmax=4, Tmax=4, n_or=3, seed_=3):
    up, dn = neighbours((L, L, L, L))
    seed(seed_)
    U = cold(L ** 4)
    for _ in range(ntherm):
        sweep(U, up, dn, beta, n_or)
    Ws = []
    for _ in range(nmeas):
        for _ in range(every):
            sweep(U, up, dn, beta, n_or)
        Ws.append(wilson_loops(U, up, Rmax, Tmax))
    return np.array(Ws)


def string_tension(Ws, T1=2, T2=3, nb=10):
    """V(R) = ln W(R,T1)/W(R,T2) per unit T; Cornell fit V = V0 - c/R + sigma R; jackknife."""
    def fit(Wm):
        R = np.arange(1, Wm.shape[0])
        V = np.log(Wm[1:, T1] / Wm[1:, T2]) / (T2 - T1)
        A = np.c_[np.ones_like(R, float), -1.0 / R, R.astype(float)]
        return np.linalg.lstsq(A, V, rcond=None)[0], V
    full, V = fit(Ws.mean(0))
    blocks = np.array_split(np.arange(len(Ws)), nb)
    js = []
    for b in blocks:
        m = np.ones(len(Ws), bool); m[b] = False
        js.append(fit(Ws[m].mean(0))[0])
    js = np.array(js)
    err = np.sqrt((nb - 1) / nb * ((js - js.mean(0)) ** 2).sum(0))
    return dict(V0=float(full[0]), c=float(full[1]), sigma=float(full[2]), sigma_err=float(err[2]),
                c_err=float(err[1]), V=V.tolist())


def main():
    t0 = time.time()
    res = {}
    res["plaquette_6.0"] = run_plaquette(6.0, L=6)
    res["polyakov_scan"] = [run_polyakov(b) for b in (5.55, 5.6, 5.65, 5.68, 5.7, 5.72, 5.75, 5.8, 5.9)]
    Ws = run_loops(5.69, L=8)
    res["loops_5.69"] = string_tension(Ws)
    res["W_5.69"] = Ws.mean(0).tolist()
    res["seconds"] = time.time() - t0
    out = Path(__file__).resolve().parents[1] / "docs" / "results" / "YM_su3.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "W_5.69"}, indent=1))


if __name__ == "__main__":
    main()


@njit(cache=True)
def _proj_su3(X, out):
    u, s, vh = np.linalg.svd(X)
    W = u @ vh
    d = np.linalg.det(W)
    ph = d / abs(d)
    c = ph ** (-1.0 / 3.0)
    for i in range(3):
        for j in range(3):
            out[i, j] = W[i, j] * c


@njit(cache=True)
def ape_spatial(U, up, dn, alpha, nsm):
    """APE smearing of the spatial links (directions 0-2), time links untouched."""
    V = U.shape[0]
    S = U.copy()
    t1 = np.empty((3, 3), np.complex128)
    t2 = np.empty((3, 3), np.complex128)
    X = np.empty((3, 3), np.complex128)
    for _ in range(nsm):
        Sn = S.copy()
        for s in range(V):
            for mu in range(3):
                X[:, :] = (1 - alpha) * S[s, mu]
                for nu in range(3):
                    if nu == mu:
                        continue
                    # U_nu(s) U_mu(s+nu) U_nu(s+mu)^+
                    mm(S[s, nu], S[up[s, nu], mu], t1)
                    mmd(t1, S[up[s, mu], nu], t2)
                    X += alpha / 4 * t2
                    # U_nu(s-nu)^+ U_mu(s-nu) U_nu(s-nu+mu)
                    sn = dn[s, nu]
                    mdm(S[sn, nu], S[sn, mu], t1)
                    mm(t1, S[up[sn, mu], nu], t2)
                    X += alpha / 4 * t2
                _proj_su3(X, Sn[s, mu])
        S = Sn
    return S


@njit(cache=True)
def wilson_loops_mixed(U, S, up, Rmax, Tmax):
    """W(R,T) with smeared spatial links S and original time links U."""
    V = U.shape[0]
    W = np.zeros((Rmax + 1, Tmax + 1))
    t1 = np.empty((3, 3), np.complex128)
    A1 = np.empty((3, 3), np.complex128)
    A2 = np.empty((3, 3), np.complex128)
    Lt = np.empty((Tmax + 1, 3, 3), np.complex128)
    for s in range(V):
        # time line from s
        Lt[0] = 0
        for c in range(3):
            Lt[0, c, c] = 1.0
        y = s
        for T in range(1, Tmax + 1):
            mm(Lt[T - 1], U[y, 3], Lt[T]); y = up[y, 3]
        for mu in range(3):
            sp = np.empty((3, 3), np.complex128)
            sp[:, :] = 0
            for c in range(3):
                sp[c, c] = 1.0
            x = s
            for R in range(1, Rmax + 1):
                mm(sp, S[x, mu], t1); sp[:, :] = t1; x = up[x, mu]
                # time line at x (= s + R mu)
                Tm = np.empty((3, 3), np.complex128)
                Tm[:, :] = 0
                for c in range(3):
                    Tm[c, c] = 1.0
                yr = x
                y0 = s
                for T in range(1, Tmax + 1):
                    mm(Tm, U[yr, 3], t1); Tm[:, :] = t1
                    yr = up[yr, 3]; y0 = up[y0, 3]
                    # spatial line at time T from y0
                    Sp = np.empty((3, 3), np.complex128)
                    Sp[:, :] = 0
                    for c in range(3):
                        Sp[c, c] = 1.0
                    z = y0
                    for _ in range(R):
                        mm(Sp, S[z, mu], t1); Sp[:, :] = t1; z = up[z, mu]
                    mm(sp, Tm, A1)
                    mmd(A1, Sp, A2)
                    mmd(A2, Lt[T], A1)
                    W[R, T] += (A1[0, 0] + A1[1, 1] + A1[2, 2]).real / 3.0
    return W / (3 * V)


def run_loops_smeared(beta, L=8, ntherm=200, nmeas=200, every=4, Rmax=4, Tmax=6, nsm=10, alpha=0.5, seed_=5):
    up, dn = neighbours((L, L, L, L))
    seed(seed_)
    U = cold(L ** 4)
    for _ in range(ntherm):
        sweep(U, up, dn, beta, 3)
    Ws = []
    for _ in range(nmeas):
        for _ in range(every):
            sweep(U, up, dn, beta, 3)
        S = ape_spatial(U, up, dn, alpha, nsm)
        Ws.append(wilson_loops_mixed(U, S, up, Rmax, Tmax))
    return np.array(Ws)
