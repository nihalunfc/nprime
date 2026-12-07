"""Sabra shell model of turbulence (L'vov, Podivilov, Pomyalov, Procaccia, Vandembroucq 1998).

    du_n/dt = i (a k_{n+1} u_{n+2} u*_{n+1} + b k_n u_{n+1} u*_{n-1} - c k_{n-1} u_{n-1} u_{n-2})
              - nu k_n^2 u_n + f_n

with k_n = k0 lambda^n, lambda = 2, a = 1, b = c = -1/2 (energy and helicity conserved).
Forcing is constant power on shells 0 and 1. RK4 with an exact integrating factor for
viscosity, compiled with Numba. The model reaches Reynolds numbers of 10^9 on a laptop,
which is why it is the standard testbed for anomalous scaling; it is a caricature of
Navier-Stokes, not Navier-Stokes.
"""
from __future__ import annotations

import numpy as np
from numba import njit

A, B, C = 1.0, -0.5, -0.5


@njit(cache=True)
def _nl(u, k, eps_in, out):
    n = u.shape[0]
    for i in range(n):
        s = 0j
        if i + 2 < n:
            s += A * k[i + 1] * u[i + 2] * np.conj(u[i + 1])
        if i + 1 < n and i - 1 >= 0:
            s += B * k[i] * u[i + 1] * np.conj(u[i - 1])
        if i - 2 >= 0:
            s -= C * k[i - 1] * u[i - 1] * u[i - 2]
        out[i] = 1j * s
    # constant-power forcing on shells 0,1: f = eps_in * u / (2 E_f)
    ef = 0.5 * (abs(u[0]) ** 2 + abs(u[1]) ** 2)
    if ef > 0:
        g = eps_in / (2 * ef)
        out[0] += g * u[0]
        out[1] += g * u[1]


@njit(cache=True)
def integrate(u, k, nu, eps_in, dt, nsteps, every, rec):
    """Advance nsteps of RK4 (integrating factor); store u every `every` steps into rec."""
    n = u.shape[0]
    e1 = np.exp(-nu * k * k * dt * 0.5)
    e2 = e1 * e1
    k1 = np.empty(n, np.complex128)
    k2 = np.empty(n, np.complex128)
    k3 = np.empty(n, np.complex128)
    k4 = np.empty(n, np.complex128)
    tmp = np.empty(n, np.complex128)
    r = 0
    for s in range(nsteps):
        _nl(u, k, eps_in, k1)
        for i in range(n):
            tmp[i] = (u[i] + 0.5 * dt * k1[i]) * e1[i]
        _nl(tmp, k, eps_in, k2)
        for i in range(n):
            tmp[i] = u[i] * e1[i] + 0.5 * dt * k2[i]
        _nl(tmp, k, eps_in, k3)
        for i in range(n):
            tmp[i] = u[i] * e2[i] + dt * k3[i] * e1[i]
        _nl(tmp, k, eps_in, k4)
        for i in range(n):
            u[i] = u[i] * e2[i] + dt / 6.0 * (k1[i] * e2[i] + 2 * (k2[i] + k3[i]) * e1[i] + k4[i])
        if (s + 1) % every == 0 and r < rec.shape[0]:
            for i in range(n):
                rec[r, i] = u[i]
            r += 1
    return r


def run(nshell=30, nu=1e-9, eps_in=1.0, k0=1.0, t_spin=50.0, t_run=500.0, samples=200000, seed=0):
    """Return (k, records[samples, nshell]) after a spin-up. dt from the Kolmogorov time."""
    k = k0 * 2.0 ** np.arange(nshell)
    rng = np.random.default_rng(seed)
    u = (1e-2 * (rng.standard_normal(nshell) + 1j * rng.standard_normal(nshell)) * k ** (-1 / 3)).astype(np.complex128)
    u[:2] = 0.5
    # time step: fraction of the fastest *active* nonlinear time, tau_eta = sqrt(nu/eps)
    tau_eta = np.sqrt(nu / eps_in)
    dt = min(0.04 * tau_eta, 1e-3)
    dummy = np.zeros((1, nshell), np.complex128)
    integrate(u, k, nu, eps_in, dt, int(t_spin / dt), 10 ** 12, dummy)
    nsteps = int(t_run / dt)
    every = max(1, nsteps // samples)
    rec = np.zeros((nsteps // every, nshell), np.complex128)
    integrate(u, k, nu, eps_in, dt, nsteps, every, rec)
    return k, rec, dict(nu=nu, eps_in=eps_in, dt=dt, t_run=t_run, every=every, nshell=nshell)


def flux_moments(k, rec, ps):
    """Structure functions from the energy flux through shell n (Pi_n), the cleanest Sabra observable:
    S_p(k_n) = < |Im(k_{n+1} u_{n+2} u*_{n+1} u*_n + (1+c) k_n u_{n+1} u*_n u*_{n-1})|^{p/3} >."""
    u = rec
    n = u.shape[1]
    T = np.zeros((u.shape[0], n), float)
    for i in range(1, n - 2):
        T[:, i] = np.imag(k[i + 1] * u[:, i + 2] * np.conj(u[:, i + 1]) * np.conj(u[:, i])
                          + (1 + C) * k[i] * u[:, i + 1] * np.conj(u[:, i]) * np.conj(u[:, i - 1]))
    a = np.abs(T)
    return np.array([[np.mean(a[:, i] ** (p / 3)) for i in range(n)] for p in ps])


def amp_moments(rec, ps):
    a = np.abs(rec)
    return np.array([np.mean(a ** p, axis=0) for p in ps])
