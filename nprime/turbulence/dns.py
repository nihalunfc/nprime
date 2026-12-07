"""Forced homogeneous isotropic turbulence: a small 3D pseudo-spectral Navier-Stokes solver.

Periodic box [0, 2pi)^3, N^3 points, rotational form u x omega, 2/3-rule dealiasing,
integrating factor for viscosity, Heun (RK2) time stepping, constant-power forcing on
the shells |k| <= kf (power eps_in is injected exactly every step, so the mean
dissipation is known in advance).

The solver exists because the Johns Hopkins Turbulence Database is not reachable from
the cloud sandbox this study ran in. Everything here is standard (Rogallo 1981; Canuto
et al.); nothing in the solver is new.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import scipy.fft as sfft

W = os.cpu_count() or 1


class Box:
    def __init__(self, N: int, nu: float, eps_in: float = 0.1, kf: float = 2.5, seed: int = 0):
        self.N, self.nu, self.eps_in, self.kf = N, nu, eps_in, kf
        k = sfft.fftfreq(N, 1.0 / N).astype(np.float32)
        kz = sfft.rfftfreq(N, 1.0 / N).astype(np.float32)
        self.kx = k[:, None, None]
        self.ky = k[None, :, None]
        self.kz = kz[None, None, :]
        self.k2 = self.kx ** 2 + self.ky ** 2 + self.kz ** 2
        self.k2inv = np.where(self.k2 == 0, 0, 1.0 / np.where(self.k2 == 0, 1, self.k2)).astype(np.float32)
        kmax = N // 3
        self.dealias = ((np.abs(self.kx) < kmax) & (np.abs(self.ky) < kmax) & (np.abs(self.kz) < kmax))
        self.kmag = np.sqrt(self.k2)
        self.forced = (self.kmag <= kf) & (self.kmag > 0)
        self.kmax = kmax
        # weights for energy sums over the half spectrum (kz=0 and kz=N/2 planes count once)
        w = np.full(self.kz.shape, 2.0, np.float32)
        w[..., 0] = 1.0
        if N % 2 == 0:
            w[..., -1] = 1.0
        self.w = w
        self.t = 0.0
        rng = np.random.default_rng(seed)
        self.uh = self._random_field(rng)

    # ---------- transforms ----------
    def fwd(self, a):
        return sfft.rfftn(a, axes=(-3, -2, -1), workers=W) / self.N ** 3

    def inv(self, ah):
        return sfft.irfftn(ah, s=(self.N,) * 3, axes=(-3, -2, -1), workers=W) * self.N ** 3

    def project(self, ah):
        kd = (self.kx * ah[0] + self.ky * ah[1] + self.kz * ah[2]) * self.k2inv
        ah[0] -= self.kx * kd
        ah[1] -= self.ky * kd
        ah[2] -= self.kz * kd
        return ah

    def _random_field(self, rng, k0=3.0):
        shape = (3,) + self.k2.shape
        uh = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
        amp = self.kmag ** 2 * np.exp(-(self.kmag / k0) ** 2)
        uh *= amp
        uh *= self.dealias
        uh = self.project(uh)
        u = self.inv(uh)  # enforce Hermitian symmetry by a round trip
        uh = self.fwd(u.astype(np.float32))
        e = self.energy(uh)
        return (uh * np.sqrt(0.5 / e)).astype(np.complex64)

    def energy(self, uh=None):
        uh = self.uh if uh is None else uh
        return float(0.5 * np.sum(self.w * (np.abs(uh) ** 2).sum(0)))

    def dissipation(self, uh=None):
        uh = self.uh if uh is None else uh
        return float(self.nu * np.sum(self.w * self.k2 * (np.abs(uh) ** 2).sum(0)))

    def spectrum(self, uh=None):
        uh = self.uh if uh is None else uh
        e = 0.5 * self.w * (np.abs(uh) ** 2).sum(0)
        shell = np.rint(self.kmag).astype(int)
        return np.bincount(shell.ravel(), e.ravel(), minlength=self.N)[: self.N // 2]

    # ---------- dynamics ----------
    def rhs(self, uh):
        u = self.inv(uh)
        wh = np.empty_like(uh)
        wh[0] = 1j * (self.ky * uh[2] - self.kz * uh[1])
        wh[1] = 1j * (self.kz * uh[0] - self.kx * uh[2])
        wh[2] = 1j * (self.kx * uh[1] - self.ky * uh[0])
        w = self.inv(wh)
        c = np.empty_like(u)
        c[0] = u[1] * w[2] - u[2] * w[1]
        c[1] = u[2] * w[0] - u[0] * w[2]
        c[2] = u[0] * w[1] - u[1] * w[0]
        nh = self.fwd(c).astype(np.complex64)
        nh *= self.dealias
        nh = self.project(nh)
        # constant-power forcing: f = eps_in * u_f / (2 E_f) on |k|<=kf
        ef = float(0.5 * np.sum((self.w * (np.abs(uh) ** 2).sum(0))[self.forced]))
        if ef > 0:
            nh += (self.eps_in / (2 * ef)) * uh * self.forced
        return nh, float(np.abs(u).max())

    def step(self, dt):
        E = np.exp(-self.nu * self.k2 * dt).astype(np.float32)
        n1, umax = self.rhs(self.uh)
        u1 = (self.uh + dt * n1) * E
        n2, _ = self.rhs(u1)
        self.uh = (0.5 * self.uh * E + 0.5 * (u1 + dt * n2)).astype(np.complex64)
        self.t += dt
        return umax

    def velocity(self):
        return self.inv(self.uh).astype(np.float32)

    def stats(self):
        E = self.energy()
        eps = self.dissipation()
        up = np.sqrt(2 * E / 3)
        lam = np.sqrt(15 * self.nu * up ** 2 / eps)
        eta = (self.nu ** 3 / eps) ** 0.25
        spec = self.spectrum()
        k = np.arange(len(spec))
        L = np.pi / (2 * up ** 2) * np.sum(spec[1:] / k[1:])
        return dict(t=self.t, E=E, eps=eps, urms=up, lam=lam, Re_lam=up * lam / self.nu, eta=eta,
                    kmax_eta=self.kmax * eta, L=L, T_L=L / up)

    def regrid(self, N2):
        """Zero-pad the spectrum onto an N2 grid (spin up coarse, continue fine)."""
        old = self.uh
        N1 = self.N
        b = Box(N2, self.nu, self.eps_in, self.kf)
        new = np.zeros((3,) + b.k2.shape, np.complex64)
        h = N1 // 2
        for sx, dx in ((slice(0, h), slice(0, h)), (slice(N1 - h, N1), slice(N2 - h, N2))):
            for sy, dy in ((slice(0, h), slice(0, h)), (slice(N1 - h, N1), slice(N2 - h, N2))):
                new[:, dx, dy, :h] = old[:, sx, sy, :h]
        b.uh = b.project(new * b.dealias)
        b.t = self.t
        return b


def run(N, nu, t_spin, t_run, out, snap_every, N_spin=None, eps_in=0.1, cfl=0.4, seed=0, log=print):
    """Spin up (optionally on a coarser grid), then run and write velocity snapshots as float16 npz."""
    os.makedirs(out, exist_ok=True)
    b = Box(N_spin or N, nu, eps_in, seed=seed)
    hist = []
    t0 = time.time()
    dt = 1e-3
    phase = "spin"
    next_snap = None
    k = 0
    while True:
        if phase == "spin" and b.t >= t_spin:
            if N_spin and N_spin != N:
                b = b.regrid(N)
            phase = "run"
            t_end = b.t + t_run
            next_snap = b.t + snap_every * 0.5  # let the regrid settle first
        if phase == "run" and b.t >= t_end:
            break
        umax = b.step(dt)
        dx = 2 * np.pi / b.N
        dt = min(cfl * dx / max(umax, 1e-6), 0.02)
        k += 1
        if k % 20 == 0:
            s = b.stats()
            s.update(N=b.N, wall=time.time() - t0, dt=dt, phase=phase)
            hist.append(s)
            log(json.dumps({kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in s.items()}))
        if phase == "run" and b.t >= next_snap:
            u = b.velocity()
            fn = os.path.join(out, f"u_N{b.N}_t{b.t:07.3f}.npy")
            np.save(fn, u)
            s = b.stats()
            s["spectrum"] = b.spectrum().tolist()
            s["file"] = os.path.basename(fn)
            with open(fn.replace(".npy", ".json"), "w") as f:
                json.dump(s, f)
            next_snap += snap_every
    with open(os.path.join(out, "history.json"), "w") as f:
        json.dump(hist, f)
    return b
