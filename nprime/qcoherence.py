"""Study QC: why quantum coherence buys more instants per nat than any classical clock.

Background. Study TT (test TT2) found that open quantum systems reach a Holevo time count of 0.39-0.53
nats per nat of excess entropy D(rho_0 || sigma), against at most 0.08 for classical chains of the
same dimension. This module explains the gap and derives the quantum ceiling.

Parts (all numbers go to docs/results/QC_quantum_coherence.json):

P1  Spectrum theorem. The Laplacian L_d of the complete graph on the energy ladder {0..d-1} with
    weights 1/|k-j| has eigenvalues exactly 2 H_n, n = 0..d-1 (harmonic numbers), whatever d. The
    proof is triangularity on polynomials (L maps k^n to 2 H_n k^n + lower degree). Checked in exact
    rational arithmetic for d <= 12 and in floating point to d = 2048.
P2  Local optimality of the phase reading for every d. The Hessian of the log-Sobolev functional at
    the flat clock is ||v||^2 + Re v^T J v - E_d(v) on the tangent space; with P1 its top eigenvalue
    is 2 - 2 H_1 = 0 (the time-translation symmetry) and the next is 2 - 2 H_2 = -1. Checked
    numerically, and for the best (non-flat) states as well.
P3  Global search for counterexamples to the log-Sobolev inequality Phi(c) <= sum nu_k |c_k|^2
    (flat clock to d = 256, best states to d = 64) and free POVM searches for the best states.
P4  The best-state loss c* = lim (ln d - I_best(d)): free amplitudes to d = 16384, extrapolated,
    with the continuum characterisation (minimum spectral entropy of a time-limited pulse) and the
    Hirschman lower bound 1 - ln 2.
P5  Classical ceiling: the largest I(t; X_t) of any d-state continuous-time Markov chain (free
    search d <= 5, unidirectional ladders with free rates to d = 64, smooth rate profiles to d = 512,
    equal-rate ladders to d = 16384): grows as (1/2) ln d, against ln d - c* for a quantum clock.
P6  Split theorem: for dynamics covariant under the clock's own time translation,
    chi_T <= mean_t C_r(rho_t) + I_pop(T) <= C_r(rho_0) + I_pop(T), where C_r is the relative entropy
    of coherence in the energy basis and I_pop the classical time information of the populations.
    Tested on random covariant GKSL generators; non-covariant generators reported separately.
P7  Shares per nat: weakly damped qubits and qutrits approach share C_r/D; the best classical share
    at the same dimension and fixed point is far lower. Spin chains (XXZ, N = 3..6) with the quantum
    count against the dephased (classical) count.
P8  Hardware: IBM device calibration snapshots shipped in qiskit-ibm-runtime (T1, T2, prob_meas1_prep0
    for several thousand qubits): quantum share per qubit against the classical two-state ceiling.

Run: python -m nprime.qcoherence --out DIR [--quick] [--hw WHEEL_OR_DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
import zipfile
from fractions import Fraction

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize, minimize_scalar
from scipy.special import xlogy

EULER = 0.5772156649015329


# ------------------------------------------------------------------ helpers
def harmonic(n: int) -> float:
    return float(sum(1.0 / k for k in range(1, n + 1)))


def ent(p, axis=None):
    p = np.asarray(p, float)
    return -xlogy(p, p).sum(axis=axis)


def mi_rows(P):
    P = np.clip(np.asarray(P, float), 0, None)
    P = P / P.sum(1, keepdims=True)
    return float(ent(P.mean(0)) - np.mean(ent(P, axis=1)))


def kl(p, q):
    p = np.asarray(p, float).ravel(); q = np.asarray(q, float).ravel()
    m = p > 1e-300
    return float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-300))).sum())


def vn(r):
    w = np.linalg.eigvalsh((r + r.conj().T) / 2)
    w = w[w > 1e-15]
    return float(-(w * np.log(w)).sum())


def qrel(r, s):
    w, v = np.linalg.eigh((s + s.conj().T) / 2)
    w = np.clip(w, 1e-300, None)
    logs = (v * np.log(w)) @ v.conj().T
    return float(-vn(r) - np.real(np.trace(r @ logs)))


# ------------------------------------------------------------------ P1 spectrum theorem
def ladder_laplacian(d: int) -> np.ndarray:
    k = np.arange(d)
    D = np.abs(k[:, None] - k[None, :]).astype(float)
    W = np.where(D > 0, 1.0 / np.where(D > 0, D, 1.0), 0.0)
    return np.diag(W.sum(1)) - W


def spectrum_exact(d: int) -> bool:
    """Exact check that L_d is upper-triangular on the monomial basis with diagonal 2 H_n:
    (L - 2 H_n) k^n lies in span{k^0..k^(n-1)} for every n < d (rational arithmetic)."""
    pts = list(range(d))
    for n in range(d):
        v = [Fraction(k) ** n for k in pts]
        Lv = []
        for k in pts:
            s = Fraction(0)
            for j in pts:
                if j != k:
                    s += (v[k] - v[j]) / abs(k - j)
            Lv.append(s)
        Hn = sum(Fraction(1, m) for m in range(1, n + 1))
        r = [Lv[i] - 2 * Hn * v[i] for i in range(d)]
        # r must be a polynomial of degree < n on d >= n+1 points: its n-th finite difference is 0
        diff = r[:]
        for _ in range(n):
            diff = [diff[i + 1] - diff[i] for i in range(len(diff) - 1)]
        if n == 0:
            if any(x != 0 for x in r):
                return False
        elif any(x != 0 for x in diff):
            return False
    return True


def p1_spectrum(dmax=2048, exact_max=12):
    out = {"exact_dmax": exact_max, "exact_ok": all(spectrum_exact(d) for d in range(2, exact_max + 1))}
    errs = {}
    for d in [2, 3, 5, 8, 16, 64, 256, 1024, dmax]:
        ev = np.linalg.eigvalsh(ladder_laplacian(d))
        target = np.array([2 * harmonic(n) for n in range(d)])
        errs[d] = float(np.max(np.abs(np.sort(ev) - target)))
    out["float_max_abs_err"] = errs
    out["first_eigenvalues"] = [0.0, 2.0, 3.0, 11 / 3, 25 / 6]
    return out


# ------------------------------------------------------------------ Phi and its multipliers
def _B(c, M):
    return np.fft.ifft(np.concatenate([c, np.zeros(M - len(c), complex)])) * M


def phi(c, M):
    """Phi(c) = <|B|^2 ln |B|^2> - s ln s, s = ||c||^2, B(theta) = sum c_k e^{ik theta}."""
    B = _B(np.asarray(c, complex), M)
    u = np.abs(B) ** 2
    s = float(np.sum(np.abs(c) ** 2))
    return float(np.mean(xlogy(u, u)) - s * math.log(s))


def phi_grad(c, M):
    """d Phi / d conj(c_k) (Wirtinger), as a complex vector."""
    c = np.asarray(c, complex)
    d = len(c)
    B = _B(c, M)
    u = np.abs(B) ** 2
    lu = np.log(np.maximum(u, 1e-300))
    g = np.fft.fft((1 + lu) * B)[:d] / M
    s = float(np.sum(np.abs(c) ** 2))
    return g - (1 + math.log(s)) * c


def multipliers(a, M):
    """nu_k with grad Phi(a) = nu_k a_k (stationarity of the reading for state a)."""
    g = phi_grad(np.asarray(a, complex), M)
    return np.real(g / np.asarray(a, complex))


def lam_flat(d):
    return np.array([harmonic(k) + harmonic(d - 1 - k) - math.log(d) for k in range(d)])


# ------------------------------------------------------------------ P2 Hessian
def hessian_tangent(a, M):
    """Top eigenvalues of the second variation of Phi(c) - sum nu |c|^2 at c = a (real, unit),
    on the real tangent space {v : Re<a, v> = 0} of C^d = R^{2d}."""
    a = np.asarray(a, float); a = a / np.linalg.norm(a)
    d = len(a)
    nu = multipliers(a, M)
    # midpoint grid theta_m = 2 pi (m + 1/2) / M avoids sampling ln u0 at zeros of the reading density
    sh = np.exp(1j * np.pi * np.arange(d) / M)
    A = _B(a.astype(complex) * sh, M)
    u0 = np.abs(A) ** 2
    lu = np.log(np.maximum(u0, 1e-300))
    ph = np.conj(A) / np.where(np.abs(A) > 1e-300, A, 1.0)  # conj(A)/A
    n = np.arange(M)
    n = np.where(n < M // 2, n, n - M)          # signed frequency of each fft bin
    lf = np.fft.fft(lu) / M * np.exp(-1j * np.pi * n / M)   # <ln u0 e^{-i n theta}>
    pf = np.fft.ifft(ph) * np.exp(1j * np.pi * n / M)       # <ph e^{+i n theta}>
    k = np.arange(d)
    T = lf[(k[:, None] - k[None, :]) % M]
    S = pf[(k[:, None] + k[None, :]) % M]
    Tr, Ti = np.real(T), np.imag(T)
    Sr, Si = np.real(S), np.imag(S)
    N = np.diag(nu)
    I = np.eye(d)
    # v^H T v = x^T Tr x + y^T Tr y + 2 x^T(-Ti)... use block form of Hermitian T
    Hq = np.block([[Tr + I - N + Sr, -Ti - Si], [Ti - Si, Tr + I - N - Sr]])
    Hq = (Hq + Hq.T) / 2
    aa = np.concatenate([a, np.zeros(d)])
    Hq -= 2 * np.outer(aa, aa)
    P = np.eye(2 * d) - np.outer(aa, aa)
    ev = np.linalg.eigvalsh(P @ Hq @ P)
    # remove the normal direction (eigenvalue 0 from projection) - keep the sorted list
    return np.sort(ev)[::-1]


def p2_local(best_states, M_fac=1024):
    rows = []
    for d in [2, 3, 4, 8, 16, 32, 64, 128, 256]:
        a = np.ones(d) / math.sqrt(d)
        ev = hessian_tangent(a, max(65536, M_fac * d))
        rows.append(dict(state="flat", d=d, top=[float(x) for x in ev[:4]]))
    for d, a in best_states.items():
        if d > 256:
            continue
        ev = hessian_tangent(a, max(65536, M_fac * d))
        rows.append(dict(state="best", d=int(d), top=[float(x) for x in ev[:4]]))
    return rows


# ------------------------------------------------------------------ P3 global search
def ls_gap_search(a, starts=30, seed=0, M_fac=32, extra_starts=()):
    """max over unit c of Phi(c) - sum nu_k |c_k|^2 (should be 0 at c = a). Returns (max, at_a, argmax overlap)."""
    a = np.asarray(a, float); a = a / np.linalg.norm(a)
    d = len(a)
    M = max(2048, M_fac * d)
    nu = multipliers(a, M)

    def G(x):
        c = x[:d] + 1j * x[d:]
        s = float(np.sum(np.abs(c) ** 2))
        if s < 1e-30:
            return 0.0, np.zeros_like(x)
        val = phi(c, M) - float(np.sum(nu * np.abs(c) ** 2))
        g = phi_grad(c, M) - nu * c       # d/d conj(c)
        gx = 2 * np.concatenate([np.real(g), np.imag(g)])
        # homogeneous degree 2: maximise val / s
        f = val / s
        gf = gx / s - 2 * val * x / s ** 2
        return -f, -gf

    rng = np.random.default_rng(seed)
    best, arg = -np.inf, None
    inits = []
    for _ in range(starts):
        kind = rng.integers(4)
        if kind == 0:
            z = rng.normal(size=d) + 1j * rng.normal(size=d)
        elif kind == 1:  # near the state
            z = a * np.exp(1j * rng.normal(0, 0.5, d)) * np.exp(rng.normal(0, 0.3, d))
        elif kind == 2:  # concentrated seeds
            z = np.zeros(d, complex); j = rng.integers(d); w = max(1, int(rng.integers(1, max(2, d // 3))))
            z[max(0, j - w): j + w] = 1 + 0.1 * rng.normal(size=len(z[max(0, j - w): j + w]))
        else:  # chirps
            k = np.arange(d)
            z = a * np.exp(1j * rng.normal(0, 3) * (k / d) ** 2 * np.pi)
        inits.append(z)
    inits += list(extra_starts)
    for z in inits:
        x0 = np.concatenate([np.real(z), np.imag(z)])
        r = minimize(G, x0, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
        if -r.fun > best:
            best = -r.fun
            c = r.x[:d] + 1j * r.x[d:]
            arg = float(abs(np.vdot(np.abs(c) / np.linalg.norm(c), a)))
    at_a = float(phi(a.astype(complex), M) - np.sum(nu * a ** 2))
    return float(best), at_a, arg


# ------------------------------------------------------------------ P4 best state
def best_state(d, M=None, x0=None):
    M = M or max(4096, 64 * d)

    def f(x):
        n = np.linalg.norm(x)
        a = x / n
        A = _B(a.astype(complex), M)
        u = np.abs(A) ** 2
        lu = np.log(np.maximum(u, 1e-300))
        I = float(np.mean(u * lu))
        g = 2 * np.real(np.fft.fft((1 + lu) * A)[:d] / M)
        gx = (g - a * np.dot(g, a)) / n
        return -I, -gx

    if x0 is None:
        u = (np.arange(d) + 0.5) / d
        x0 = np.sin(np.pi * u) ** 0.5 + 0.2
    r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 20000, "gtol": 1e-12, "ftol": 1e-15})
    a = np.abs(r.x) / np.linalg.norm(r.x)
    return math.log(d) + r.fun, a


def p4_cstar(quick=False):
    ds = [2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024]
    if not quick:
        ds += [2048, 4096, 8192, 16384]
    rows, states, prev = [], {}, None
    for d in ds:
        x0 = None if prev is None else np.interp(np.linspace(0, 1, d), np.linspace(0, 1, len(prev)), prev)
        c64, a = best_state(d, M=max(4096, 64 * d), x0=x0)
        c16, _ = best_state(d, M=max(1024, 16 * d), x0=a)
        rows.append(dict(d=d, loss=c64, loss_M16=c16, flat_loss=math.log(d) - (2 * (harmonic(d) - 1) - math.log(d))))
        prev = a
        if d <= 256:
            states[d] = a
    # extrapolation: last three points, geometric tail of the differences in d -> 2d
    big = [r for r in rows if r["d"] >= 1024]
    if len(big) >= 3:
        x = [r["loss"] for r in big]
        q = (x[-1] - x[-2]) / (x[-2] - x[-3])
        tail = (x[-1] - x[-2]) * q / (1 - q)
        quad = big[-1]["loss"] - big[-1]["loss_M16"]  # quadrature correction estimate (M=16d -> 64d)
        cstar = x[-1] + tail + quad / 15.0
        err = abs(tail) * 0.5 + abs(quad) / 15.0 + 1e-6
    else:
        cstar, err, q = rows[-1]["loss"], 1e-3, None
    hirschman = 1 - math.log(2)
    out = dict(rows=rows, cstar=float(cstar), cstar_err=float(err), tail_ratio=q,
               lower_bound_hirschman=hirschman, flat_limit=2 - 2 * EULER,
               d3_exact=dict(amplitudes=[0.5, 1 / math.sqrt(2), 0.5], loss=math.log(3) - 2 * (1 - math.log(2))))
    # candidate closed forms tested
    cands = {"2(1-ln2)": 2 * (1 - math.log(2)), "1-ln2": 1 - math.log(2), "2-2gamma": 2 - 2 * EULER,
             "ln(e/2)+gamma/2": math.log(math.e / 2) + EULER / 2, "1/phi": 2 / (1 + math.sqrt(5)),
             "ln(pi e/2)-1": math.log(math.pi * math.e / 2) - 1, "gamma+ln2/... (none)": float("nan")}
    out["candidates"] = {k: v for k, v in cands.items() if v == v}
    return out, states


def window_losses(d=4096):
    M = 64 * d
    u = (np.arange(d) + 0.5) / d

    def loss(w):
        w = np.asarray(w, float); w = w / np.linalg.norm(w)
        A = _B(w.astype(complex), M)
        uu = np.abs(A) ** 2
        return float(math.log(d) - np.mean(xlogy(uu, uu)))

    out = {"flat": loss(np.ones(d)), "sine": loss(np.sin(np.pi * u)), "sqrt_sine": loss(np.sin(np.pi * u) ** 0.5)}
    for beta in (2.0, 2.5, 3.0):
        out[f"kaiser_{beta}"] = loss(np.i0(beta * np.sqrt(1 - (2 * u - 1) ** 2)))
    return out


def povm_check(states, ds=(3, 4, 5)):
    from .quantum_clock import general_povm_search
    rows = []
    for d in ds:
        a = states[d]
        # a coarse time grid (48 points) lets free searches exploit the discreteness of the ensemble
        # (excess up to 2e-4 at d = 5); 192 points resolves the continuum problem
        best, cov = general_povm_search(a, M=192, K=3 * d + 4, restarts=4, seed=d)
        b48, c48 = general_povm_search(a, M=48, K=3 * d + 4, restarts=2, seed=d)
        rows.append(dict(d=d, free=best, canonical=cov, excess=best - cov, excess_M48=b48 - c48))
    return rows


# ------------------------------------------------------------------ P5 classical ceiling
def _traj(L, p0, M):
    E = expm(L / M)
    p = expm(L / (2 * M)) @ p0
    out = []
    for _ in range(M):
        out.append(p)
        p = E @ p
    return np.array(out)


def _gen_full(x, d):
    W = np.zeros((d, d))
    idx = ~np.eye(d, dtype=bool)
    W[idx] = np.exp(np.clip(x, -30, 30))     # W[i, j] = rate j -> i
    return W - np.diag(W.sum(0))


def classical_free(d, starts=12, seed=0, M=300):
    """Best I(t; X_t) over all d-state generators (t uniform on [0, 1]) from a pure start."""
    rng = np.random.default_rng(seed)
    p0 = np.zeros(d); p0[0] = 1
    best = -1.0
    for _ in range(starts):
        r = minimize(lambda x: -mi_rows(_traj(_gen_full(x, d), p0, M)), rng.normal(0, 2, d * (d - 1)),
                     method="L-BFGS-B", options={"maxiter": 400})
        best = max(best, -r.fun)
    return best


def _ladder_I(x, d, M):
    r = np.exp(np.clip(x, -30, 30))
    A = np.zeros((d, d))
    for k in range(d - 1):
        A[k + 1, k] += r[k]; A[k, k] -= r[k]
    p0 = np.zeros(d); p0[0] = 1
    return mi_rows(_traj(A, p0, M))


def classical_ladder(d, M=600):
    r = minimize(lambda x: -_ladder_I(x, d, M), np.full(d - 1, math.log(d)), method="L-BFGS-B",
                 options={"maxiter": 2000})
    return -r.fun


def classical_smooth(d, deg=6, M=1500, c0=None):
    u = np.linspace(0, 1, d - 1)
    V = np.vander(2 * u - 1, deg + 1, increasing=True)
    if c0 is None:
        c0 = np.zeros(deg + 1); c0[0] = math.log(d)
    r = minimize(lambda c: -_ladder_I(V @ c, d, M), c0, method="Nelder-Mead",
                 options={"maxiter": 3000, "xatol": 1e-6, "fatol": 1e-9})
    return -r.fun, r.x


def classical_equal(d, M=4000):
    from scipy.stats import poisson
    t = (np.arange(M) + 0.5) / M
    k = np.arange(d - 1)

    def I(ln):
        mu = math.exp(ln) * t
        P = poisson.pmf(k[None, :], mu[:, None])
        return mi_rows(np.column_stack([P, np.clip(1 - P.sum(1), 0, None)]))

    r = minimize_scalar(lambda x: -I(x), bounds=(0, math.log(50 * d)), method="bounded")
    return -r.fun, math.exp(r.x)


def p5_classical(cstar_rows, quick=False):
    out = {"free": [], "ladder": [], "smooth": [], "equal": []}
    for d in ([2, 3, 4] if quick else [2, 3, 4, 5]):
        out["free"].append(dict(d=d, I=classical_free(d, starts=6 if quick else 12)))
    for d in ([2, 3, 4, 8, 16] if quick else [2, 3, 4, 5, 8, 16, 32, 64]):
        out["ladder"].append(dict(d=d, I=classical_ladder(d)))
    c0 = None
    for d in ([64] if quick else [64, 128, 256, 512]):
        I, c0 = classical_smooth(d, c0=c0)
        out["smooth"].append(dict(d=d, I=I))
        c0 = c0.copy(); c0[0] += math.log(2)
    for d in [8, 64, 512] + ([] if quick else [4096]):
        I, n = classical_equal(d)
        out["equal"].append(dict(d=d, I=I, n_over_d=n / d))
    out["equal_limit"] = "I - 0.5 ln d -> 0.5 ln(1/2pi) = -0.9189"
    q = {r["d"]: r["loss"] for r in cstar_rows}
    best_cl = {}
    for key in ("free", "ladder", "smooth"):
        for r in out[key]:
            best_cl[r["d"]] = max(best_cl.get(r["d"], -1), r["I"])
    out["compare"] = [dict(d=d, classical=best_cl[d], quantum_holevo=math.log(d),
                           quantum_best_reading=(math.log(d) - q[d]) if d in q else None,
                           quantum_flat_reading=2 * (harmonic(d) - 1) - math.log(d),
                           classical_minus_half_ln_d=best_cl[d] - 0.5 * math.log(d))
                      for d in sorted(best_cl)]
    return out


# ------------------------------------------------------------------ P6 split theorem
def lindblad_super(H, Ls):
    d = H.shape[0]
    I = np.eye(d)
    S = -1j * (np.kron(I, H) - np.kron(H.T, I))
    for L in Ls:
        LdL = L.conj().T @ L
        S += np.kron(L.conj(), L) - 0.5 * np.kron(I, LdL) - 0.5 * np.kron(LdL.T, I)
    return S


def history(S, rho0, T, M=200):
    d = rho0.shape[0]
    E = expm(S * (T / M))
    v = expm(S * (T / M / 2)) @ rho0.reshape(-1, order="F")
    out = []
    for _ in range(M):
        r = v.reshape(d, d, order="F")
        out.append((r + r.conj().T) / 2)
        v = E @ v
    return out


def holevo(rhos):
    return vn(sum(rhos) / len(rhos)) - float(np.mean([vn(r) for r in rhos]))


def coh_rel(r):
    """Relative entropy of coherence in the computational (= energy) basis."""
    return vn(np.diag(np.diag(r))) - vn(r)


def fixed_point(S, d):
    w, V = np.linalg.eig(S)
    i = int(np.argmin(np.abs(w)))
    r = V[:, i].reshape(d, d, order="F")
    r = (r + r.conj().T) / 2
    return r / np.trace(r).real


def rand_state(rng, d, pure):
    if pure:
        v = rng.normal(size=d) + 1j * rng.normal(size=d)
        v /= np.linalg.norm(v)
        return np.outer(v, v.conj())
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    r = A @ A.conj().T
    return r / np.trace(r).real


def covariant_generator(rng, d, Q=None):
    """Phase-covariant GKSL: diagonal H with non-degenerate gaps, jumps |i><j| between levels,
    pure dephasing in the energy basis. Q sets the ratio of level spacing to damping."""
    E = np.sort(rng.uniform(0, 1, d)) * d
    E = E + 0.37 * np.arange(d) ** 1.3  # non-degenerate gaps
    H = np.diag(E).astype(complex)
    g = 1.0 if Q is None else float(np.mean(np.diff(E))) / Q
    Ls = []
    for i in range(d):
        for j in range(d):
            if i != j and rng.random() < 0.7:
                L = np.zeros((d, d), complex); L[i, j] = math.sqrt(g * math.exp(rng.normal(0, 1)))
                Ls.append(L)
    Ls.append(np.diag(np.sqrt(g * rng.uniform(0, 1, d))).astype(complex))
    return lindblad_super(H, Ls), E, g


def pop_info(S, rho0, T, M=200):
    rhos = history(S, rho0, T, M)
    P = np.array([np.real(np.diag(r)) for r in rhos])
    return rhos, mi_rows(P)


def p6_split(quick=False, seed=7):
    rng = np.random.default_rng(seed)
    n = 60 if quick else 600
    rows = []
    for _ in range(n):
        d = int(rng.choice([2, 3, 4, 5]))
        Q = float(rng.choice([0.3, 1, 3, 10, 30]))
        S, E, g = covariant_generator(rng, d, Q)
        rho0 = rand_state(rng, d, pure=bool(rng.random() < 0.6))
        T = float(rng.choice([0.5, 2, 8, 32])) / g
        rhos, Ipop = pop_info(S, rho0, T, M=240)
        chi = holevo(rhos)
        mC = float(np.mean([coh_rel(r) for r in rhos]))
        rows.append(dict(d=d, Q=Q, chi=chi, Ipop=Ipop, meanC=mC, C0=coh_rel(rho0),
                         margin1=mC + Ipop - chi, margin2=coh_rel(rho0) + Ipop - chi))
    viol1 = sum(r["margin1"] < -1e-9 for r in rows)
    viol2 = sum(r["margin2"] < -1e-9 for r in rows)
    # non-covariant generators (TT2 style): the same split, measured in the basis of H
    nc = []
    for _ in range(n // 2):
        d = int(rng.choice([2, 3]))
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        H = (A + A.conj().T) / 2 * float(rng.choice([1.0, 5.0]))
        w, U = np.linalg.eigh(H)
        Ls = [(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) * float(rng.choice([0.1, 0.3, 1.0]))
              for _ in range(int(rng.integers(1, 3)))]
        Hd = np.diag(w).astype(complex)
        Ls = [U.conj().T @ L @ U for L in Ls]   # work in the energy basis of H
        S = lindblad_super(Hd, Ls)
        rho0 = rand_state(rng, d, pure=bool(rng.random() < 0.6))
        ev = np.linalg.eigvals(S); gap = np.sort(-ev.real)[1]
        T = float(rng.choice([0.5, 2, 8])) / max(gap, 1e-6)
        rhos, Ipop = pop_info(S, rho0, T, M=200)
        chi = holevo(rhos)
        nc.append(dict(d=d, chi=chi, bound=coh_rel(rho0) + Ipop, margin=coh_rel(rho0) + Ipop - chi))
    return dict(n=len(rows), violations_mean_bound=viol1, violations_initial_bound=viol2,
                min_margin_mean=float(min(r["margin1"] for r in rows)),
                min_margin_initial=float(min(r["margin2"] for r in rows)),
                coherent_fraction_median=float(np.median([min(1, r["C0"] / max(r["chi"], 1e-12)) for r in rows if r["chi"] > 0.05])),
                noncovariant_n=len(nc), noncovariant_violations=sum(r["margin"] < -1e-9 for r in nc),
                noncovariant_worst=float(min(r["margin"] for r in nc)), sample=rows[:20])


# ------------------------------------------------------------------ P7 shares per nat
def qubit_share_fast(T1, T2, p_exc, theta=math.pi / 2, Tgrid=None):
    """Holevo share of a precessing qubit with T1 (to thermal p_exc), T2, in the fast-rotation limit
    (many periods in the window: the time-averaged state is phase-averaged). Returns best
    (chi / D(rho0||sigma), chi, D, T)."""
    z_inf = 1 - 2 * p_exc
    z0, r0 = math.cos(theta), math.sin(theta)

    sig = np.diag([1 - p_exc, p_exc])
    rho0 = 0.5 * np.array([[1 + z0, r0], [r0, 1 - z0]], complex)
    D = qrel(rho0, sig)
    best = (0, 0, D, 0)
    Ts = Tgrid if Tgrid is not None else np.geomspace(1e-3, 30, 120) * T1
    tt = (np.arange(400) + 0.5) / 400

    def hv(r):
        r = np.clip(r, 0.0, 1.0)
        a, b = (1 + r) / 2, (1 - r) / 2
        return -(xlogy(a, a) + xlogy(b, b))
    for T in Ts:
        t = tt * T
        z = z_inf + (z0 - z_inf) * np.exp(-t / T1)
        r = r0 * np.exp(-t / T2)
        chi = float(hv(abs(np.mean(z))) - np.mean(hv(np.hypot(z, r))))
        if chi / D > best[0]:
            best = (chi / D, chi, D, float(T))
    return best


def classical_share_2(p_exc):
    """Best I(t; X_t) / D(p0 || pi) for a two-state chain with stationary (1-p, p)."""
    pi = np.array([1 - p_exc, p_exc])
    best = (0, None)
    for q0 in np.linspace(0, 1, 41):
        p0 = np.array([1 - q0, q0])
        D = kl(p0, pi)
        if D < 1e-6:
            continue
        for kT in np.geomspace(0.05, 50, 60):
            t = (np.arange(400) + 0.5) / 400 * kT
            q = p_exc + (q0 - p_exc) * np.exp(-t)
            I = mi_rows(np.column_stack([1 - q, q]))
            if I / D > best[0]:
                best = (I / D, dict(q0=float(q0), kT=float(kT), I=I, D=D))
    return best


def classical_share_d(d, starts=8, seed=3, M=120):
    """Best I / D(p0 || pi) over d-state generators and starts (free search)."""
    rng = np.random.default_rng(seed)
    best = 0.0

    def f(x):
        L = _gen_full(x[: d * (d - 1)], d)
        z = np.clip(x[d * (d - 1):], -30, 30); p0 = np.exp(z - z.max()); p0 /= p0.sum()
        w, V = np.linalg.eig(L)
        pi = np.real(V[:, int(np.argmin(np.abs(w)))]); pi = np.abs(pi) / np.abs(pi).sum()
        D = kl(p0, pi)
        if not np.isfinite(D) or D < 1e-4:
            return 0.0
        return -mi_rows(_traj(L, p0, M)) / D

    for _ in range(starts):
        x0 = np.concatenate([rng.normal(0, 2, d * (d - 1)), rng.normal(0, 3, d)])
        r = minimize(f, x0, method="L-BFGS-B", options={"maxiter": 300})
        best = max(best, -r.fun)
    return best


def quantum_share_weak(d, Q, T_over_period=(1, 2, 4, 8, 16, 64), seed=5):
    """Equally spaced d-level clock, flat pure state, depolarising-to-uniform damping at rate
    omega/Q: share chi / D(rho0 || I/d), best window."""
    omega = 1.0
    g = omega / Q
    H = np.diag(np.arange(d) * omega).astype(complex)
    Ls = []
    for i in range(d):
        for j in range(d):
            if i != j:
                L = np.zeros((d, d), complex); L[i, j] = math.sqrt(g / d); Ls.append(L)
    Ls.append(np.diag(np.sqrt(np.full(d, g / 2))).astype(complex))
    S = lindblad_super(H, Ls)
    psi = np.ones(d) / math.sqrt(d)
    rho0 = np.outer(psi, psi).astype(complex)
    D = math.log(d)
    best = 0.0
    for m in T_over_period:
        T = 2 * math.pi * m
        rhos = history(S, rho0, T, M=max(200, 40 * m * d))
        best = max(best, holevo(rhos) / D)
    return best


def xxz(n, J=1.0, Delta=0.5, h=0.3):
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1]).astype(complex)

    def op(o, k):
        out = np.array([[1.0]], complex)
        for i in range(n):
            out = np.kron(out, o if i == k else np.eye(2))
        return out
    H = sum(J * (op(sx, k) @ op(sx, k + 1) + op(sy, k) @ op(sy, k + 1) + Delta * op(sz, k) @ op(sz, k + 1))
            for k in range(n - 1)) + h * sum((k + 1) / n * op(sz, k) for k in range(n))
    return H, [op(sz, k) for k in range(n)]


def p7_chains(quick=False):
    rows = []
    for n in ([3, 4] if quick else [3, 4, 5]):
        H, Zs = xxz(n)
        w, U = np.linalg.eigh(H)
        d = 2 ** n
        for gam in (0.003, 0.03, 0.3):
            # local dephasing plus weak boundary damping (unique full-rank fixed point), energy basis
            sm = np.array([[0, 0], [1, 0]], complex)
            def site(o, k):
                out = np.array([[1.0]], complex)
                for i in range(n):
                    out = np.kron(out, o if i == k else np.eye(2))
                return out
            Ls = [math.sqrt(gam) * U.conj().T @ Z @ U for Z in Zs]
            Ls += [math.sqrt(gam) * U.conj().T @ site(sm, 0) @ U, math.sqrt(gam / 3) * U.conj().T @ site(sm.T, n - 1) @ U]
            S = lindblad_super(np.diag(w).astype(complex), Ls)
            # classical counterpart: dephased dynamics (Pauli master equation on populations)
            for name, psi in (("neel", None), ("plus", None), ("domain", None)):
                if name == "neel":
                    v = np.zeros(d); v[int("01" * (n // 2) + "0" * (n % 2), 2)] = 1
                elif name == "domain":
                    v = np.zeros(d); v[int("1" * (n // 2) + "0" * (n - n // 2), 2)] = 1
                else:
                    v = np.ones(d) / math.sqrt(d)
                v = U.conj().T @ v.astype(complex)
                rho0 = np.outer(v, v.conj())
                sig = fixed_point(S, d)
                D = qrel(rho0, sig) if np.linalg.eigvalsh(sig).min() > 1e-12 else float("nan")
                best_q, best_c = 0.0, 0.0
                ev = np.linalg.eigvals(S); gaps = np.sort(-ev.real); g1 = gaps[gaps > 1e-9][0]
                rho0d = np.diag(np.diag(rho0))
                for Tg in (0.01, 0.1, 1.0, 10.0):
                    T = Tg / g1
                    M = int(min(4000, max(200, 4 * T * (w.max() - w.min()))))
                    rhos = history(S, rho0, T, M=M)
                    best_q = max(best_q, holevo(rhos))
                    rc = history(S, rho0d, T, M=200)
                    best_c = max(best_c, holevo(rc))
                rows.append(dict(n=n, d=d, gamma=gam, state=name, chi_quantum=best_q, chi_dephased=best_c,
                                 C0=coh_rel(rho0), D0=D, share=best_q / D if D == D and D > 0 else None))
    return rows


# ------------------------------------------------------------------ P8 hardware
def load_ibm(path):
    files = []
    if os.path.isdir(path):
        for f in glob.glob(os.path.join(path, "**", "props_*.json"), recursive=True):
            files.append((f, open(f).read()))
    else:
        z = zipfile.ZipFile(path)
        for f in z.namelist():
            if "props_" in f and f.endswith(".json"):
                files.append((f, z.read(f).decode()))
    out = []
    for f, txt in files:
        p = json.loads(txt)
        for qi, q in enumerate(p.get("qubits", [])):
            v = {x["name"]: x["value"] for x in q}
            if "T1" in v and "T2" in v:
                out.append(dict(backend=p.get("backend_name"), qubit=qi, T1=v["T1"], T2=v["T2"],
                                f=v.get("frequency"), p10=v.get("prob_meas1_prep0"), date=p.get("last_update_date")))
    return out


def p8_hardware(path, quick=False, log=print):
    qs = load_ibm(path)
    ok = [q for q in qs if q["T1"] and q["T2"] and q["T1"] > 0 and q["T2"] > 0]
    if quick:
        ok = ok[:60]
    cl_cache = {}
    rows = []
    for q in ok:
        p = q["p10"] if q["p10"] is not None else 0.01
        p = float(min(max(p, 1e-3), 0.2))
        T1, T2 = float(q["T1"]), float(min(q["T2"], 2 * q["T1"]))
        share_q, chi, D, T = qubit_share_fast(T1, T2, p)
        key = float(f"{p:.3g}")
        if key not in cl_cache:
            cl_cache[key] = classical_share_2(key)[0]
        f = q["f"] if q["f"] else 5.0  # GHz
        periods_T2 = f * 1e9 * T2 * 1e-6
        rows.append(dict(backend=q["backend"], qubit=q["qubit"], T1=T1, T2=T2, p_exc=p, share_q=share_q,
                         share_cl=cl_cache[key], chi=chi, D=D, coherent_periods=periods_T2,
                         T2_clipped=q["T2"] > 2 * q["T1"]))
    beats = sum(r["share_q"] > r["share_cl"] for r in rows)
    ratio = np.array([r["share_q"] / r["share_cl"] for r in rows])
    return dict(n_qubits=len(rows), n_backends=len({r["backend"] for r in rows}), beats_classical=beats,
                ratio_median=float(np.median(ratio)), ratio_min=float(ratio.min()), ratio_max=float(ratio.max()),
                share_q_median=float(np.median([r["share_q"] for r in rows])),
                share_cl_median=float(np.median([r["share_cl"] for r in rows])),
                periods_min=float(min(r["coherent_periods"] for r in rows)),
                t2_clipped=sum(r["T2_clipped"] for r in rows), rows=rows)


# ------------------------------------------------------------------ driver
def run(out, quick=False, hw=None, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {"study": "QC quantum coherence and the time count", "quick": quick}
    R["P1_spectrum"] = p1_spectrum(dmax=512 if quick else 2048, exact_max=8 if quick else 12)
    log(f"P1 {time.time()-t0:.0f}s {R['P1_spectrum']['exact_ok']}")
    R["P4_cstar"], states = p4_cstar(quick)
    R["P4_windows"] = window_losses(1024 if quick else 4096)
    log(f"P4 c*={R['P4_cstar']['cstar']:.7f} {time.time()-t0:.0f}s")
    R["P2_local"] = p2_local({d: a for d, a in states.items() if d <= (32 if quick else 256)})
    log(f"P2 {time.time()-t0:.0f}s")
    ls = []
    for d in ([3, 4, 8, 16] if quick else [3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]):
        g, at, ov = ls_gap_search(np.ones(d) / math.sqrt(d), starts=8 if quick else (30 if d <= 64 else 12), seed=d)
        ls.append(dict(state="flat", d=d, max_gap=g, at_state=at, overlap=ov))
    for d in ([3, 4, 8] if quick else [3, 4, 6, 8, 12, 16, 24, 32, 48, 64]):
        g, at, ov = ls_gap_search(states[d], starts=8 if quick else 30, seed=100 + d)
        ls.append(dict(state="best", d=d, max_gap=g, at_state=at, overlap=ov))
    R["P3_global"] = ls
    R["P3_povm"] = povm_check(states, ds=(3, 4) if quick else (3, 4, 5, 6))
    log(f"P3 {time.time()-t0:.0f}s")
    R["P5_classical"] = p5_classical(R["P4_cstar"]["rows"], quick)
    log(f"P5 {time.time()-t0:.0f}s")
    R["P6_split"] = p6_split(quick)
    log(f"P6 {time.time()-t0:.0f}s viol={R['P6_split']['violations_initial_bound']}")
    R["P7_shares"] = dict(
        quantum_weak=[dict(d=d, Q=Q, share=quantum_share_weak(d, Q)) for d in (2, 3, 4) for Q in (1, 10, 100, 1000)],
        classical_best={d: classical_share_d(d, starts=4 if quick else 10) for d in (2, 3, 4)},
        classical_two_state_uniform=classical_share_2(0.5)[0])
    R["P7_chains"] = p7_chains(quick)
    log(f"P7 {time.time()-t0:.0f}s")
    if hw:
        R["P8_hardware"] = p8_hardware(hw, quick)
        log(f"P8 {time.time()-t0:.0f}s")
    R["runtime_s"] = time.time() - t0
    with open(os.path.join(out, "QC_quantum_coherence.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    np.save(os.path.join(out, "best_states.npy"), np.array([states[d] for d in (8, 16, 32, 64)], dtype=object), allow_pickle=True)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="qcoherence")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--hw", default=None, help="qiskit-ibm-runtime wheel or unpacked dir with props_*.json")
    a = ap.parse_args()
    run(a.out, a.quick, a.hw)


if __name__ == "__main__":
    main()
