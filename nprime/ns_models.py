"""Navier-Stokes blow-up probe: solvers.

Three model problems, all pseudo-spectral with 2/3 dealiasing and RK4:

1. gclm_run   1D generalised Constantin-Lax-Majda (Okamoto-Sakajo-Wunsch) family
              w_t + a u w_x = w H(w) + nu w_xx,  u_x = H(w)
2. hl_run     1D Hou-Luo wall model (the trace on the wall of the Hou-Luo /
              Chen-Hou axisymmetric Euler scenario)
              w_t + u w_x = theta_x + nu w_xx,  theta_t + u theta_x = nu theta_xx,  u_x = H(w)
3. tg_run     3D incompressible Navier-Stokes, Taylor-Green vortex, triply periodic

Every run returns a time series of norms plus the quantities used by the study:
  winf    max |vorticity|
  ell     a length scale  = winf / max|grad w|
  delta   analyticity-strip width from an exponential fit to the spectrum tail
  S       spectral (Shannon) entropy of the normalised enstrophy spectrum
No claim of proof is made anywhere in this module: these are numerical probes.
"""
from __future__ import annotations
import numpy as np

fft = np.fft


def _spec_entropy(shell_energy):
    p = np.asarray(shell_energy, float)
    p = p[p > 0]
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def _delta_fit(k, Ek, kmax):
    """Fit log E(k) = A - n log k - 2 delta k over the upper-middle of the resolved range."""
    floor = Ek.max() * 1e-26  # stay above round-off
    sel = (k > 0.25 * kmax) & (k < 0.9 * kmax) & (Ek > floor)
    if sel.sum() < 4:
        return np.nan
    kk, y = k[sel], np.log(Ek[sel])
    X = np.vstack([np.ones_like(kk), np.log(kk), kk]).T
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(-c[2] / 2)


# ---------------------------------------------------------------- 1D gCLM
def gclm_run(a=0.0, nu=0.0, N=8192, tmax=5.0, cfl=0.25, wstop=1e6, tail_tol=1e-10,
             w0=None, save_every=1):
    x = 2 * np.pi * np.arange(N) / N - np.pi
    k = fft.rfftfreq(N, 1.0 / N)
    kmax = N // 3
    mask = (k <= kmax).astype(float)
    sgn = np.sign(k)
    if w0 is None:
        w0 = -np.sin(x)
    wh = fft.rfft(w0) * mask
    ik = 1j * k
    ikinv = np.zeros_like(ik); ikinv[1:] = 1.0 / ik[1:]

    def rhs(wh):
        Hh = -1j * sgn * wh
        w = fft.irfft(wh, N); H = fft.irfft(Hh, N)
        u = fft.irfft(ikinv * Hh, N)
        wx = fft.irfft(ik * wh, N)
        nl = w * H - a * u * wx
        return fft.rfft(nl) * mask, w, H, u, wx

    t = 0.0
    out = {k_: [] for k_ in ("t", "winf", "ell", "delta", "S", "tail")}
    step = 0
    status = "tmax"
    while t < tmax:
        f, w, H, u, wx = rhs(wh)
        winf = np.abs(w).max(); gx = np.abs(wx).max()
        E = np.abs(wh) ** 2
        tail = E[(k > 0.8 * kmax) & (k <= kmax)].sum() / E.sum()
        if step % save_every == 0:
            out["t"].append(t); out["winf"].append(winf); out["ell"].append(winf / max(gx, 1e-300))
            out["delta"].append(_delta_fit(k[1:], E[1:], kmax)); out["S"].append(_spec_entropy((k ** 2 * E)[1:kmax]))
            out["tail"].append(tail)
        if winf > wstop:
            status = "wstop"; break
        if tail > tail_tol and nu == 0:
            status = "resolution"; break
        if not np.isfinite(winf):
            status = "nan"; break
        dt = cfl * min(1.0 / max(np.abs(H).max(), winf, 1e-12),
                       (2 * np.pi / N) / max(abs(a) * np.abs(u).max(), 1e-12))
        dt = min(dt, tmax - t, 0.01)
        # integrating factor for viscosity
        E1 = np.exp(-nu * k ** 2 * dt / 2); E2 = E1 ** 2
        k1 = f
        k2 = rhs(E1 * (wh + dt / 2 * k1))[0]
        k3 = rhs(E1 * wh + dt / 2 * k2)[0]
        k4 = rhs(E2 * wh + dt * E1 * k3)[0]
        wh = E2 * wh + dt / 6 * (E2 * k1 + 2 * E1 * (k2 + k3) + k4)
        t += dt; step += 1
    res = {k_: np.array(v) for k_, v in out.items()}
    res.update(status=status, a=a, nu=nu, N=N)
    return res


# ---------------------------------------------------------------- 1D Hou-Luo wall model
def hl_run(nu=0.0, N=8192, tmax=5.0, cfl=0.25, wstop=1e6, tail_tol=1e-10, theta0=None,
           save_every=1):
    """1D Hou-Luo model (Choi, Hou, Kiselev, Luo, Sverak, Yao 2017): the trace on the
    wall of the Hou-Luo axisymmetric Euler scenario.
        w_t + u w_x = theta_x + nu w_xx,   theta_t + u theta_x = nu theta_xx,   u_x = H(w)
    Periodic on [-pi, pi). Default theta0 = cos(x)^2... chosen so the wall flow converges
    on x = 0 and compresses theta there (the hyperbolic point of Hou-Luo)."""
    x = 2 * np.pi * np.arange(N) / N - np.pi
    k = fft.rfftfreq(N, 1.0 / N)
    kmax = N // 3
    mask = (k <= kmax).astype(float)
    sgn = np.sign(k)
    ik = 1j * k
    ikinv = np.zeros_like(ik); ikinv[1:] = 1.0 / ik[1:]
    if theta0 is None:
        theta0 = np.sin(x) ** 2
    wh = np.zeros(len(k), complex)
    th = fft.rfft(theta0) * mask

    def rhs(wh, th):
        u = fft.irfft(ikinv * (-1j * sgn * wh), N)
        wx = fft.irfft(ik * wh, N); tx = fft.irfft(ik * th, N)
        fw = fft.rfft(-u * wx) * mask + ik * th
        ft = fft.rfft(-u * tx) * mask
        return fw, ft, u, wx, tx

    out = {k_: [] for k_ in ("t", "winf", "ell", "gth", "delta", "S", "tail", "xpk")}
    t = 0.0; step = 0; status = "tmax"
    while t < tmax:
        fw, ft, u, wx, tx = rhs(wh, th)
        w = fft.irfft(wh, N)
        winf = np.abs(w).max(); gth = np.abs(tx).max()
        Et = np.abs(th) ** 2; Ew = np.abs(wh) ** 2
        tail = (Et[(k > 0.8 * kmax) & (k <= kmax)].sum() / Et[1:].sum())
        if step % save_every == 0:
            out["t"].append(t); out["winf"].append(winf)
            out["ell"].append(winf / max(np.abs(wx).max(), 1e-300)); out["gth"].append(gth)
            out["delta"].append(_delta_fit(k[1:], Et[1:], kmax)); out["S"].append(_spec_entropy(Ew[1:kmax]) if Ew[1:].sum() > 0 else np.nan)
            out["tail"].append(tail); out["xpk"].append(x[np.argmax(np.abs(w))])
        if winf > wstop or not np.isfinite(winf):
            status = "wstop" if np.isfinite(winf) else "nan"; break
        if nu == 0 and tail > tail_tol:
            status = "resolution"; break
        dt = cfl * min((2 * np.pi / N) / max(np.abs(u).max(), 1e-12), 1.0 / max(winf, 1e-9),
                       1.0 / np.sqrt(max(gth, 1e-9)))
        dt = min(dt, tmax - t, 0.01)
        E1 = np.exp(-nu * k ** 2 * dt / 2); E2 = E1 ** 2
        a1, b1 = fw, ft
        a2, b2 = rhs(E1 * (wh + dt / 2 * a1), E1 * (th + dt / 2 * b1))[:2]
        a3, b3 = rhs(E1 * wh + dt / 2 * a2, E1 * th + dt / 2 * b2)[:2]
        a4, b4 = rhs(E2 * wh + dt * E1 * a3, E2 * th + dt * E1 * b3)[:2]
        wh = E2 * wh + dt / 6 * (E2 * a1 + 2 * E1 * (a2 + a3) + a4)
        th = E2 * th + dt / 6 * (E2 * b1 + 2 * E1 * (b2 + b3) + b4)
        t += dt; step += 1
    res = {k_: np.array(v) for k_, v in out.items()}
    res.update(status=status, nu=nu, N=N)
    return res


# ---------------------------------------------------------------- 3D Taylor-Green
def tg_run(nu=0.01, N=64, tmax=10.0, cfl=0.5, save_dt=0.1, verbose=False):
    k1 = fft.fftfreq(N, 1.0 / N)
    kz = fft.rfftfreq(N, 1.0 / N)
    KX, KY, KZ = np.meshgrid(k1, k1, kz, indexing="ij")
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    K2i = np.where(K2 > 0, 1.0 / np.where(K2 > 0, K2, 1), 0.0)
    kmax = N // 3
    mask = ((np.abs(KX) <= kmax) & (np.abs(KY) <= kmax) & (KZ <= kmax)).astype(float)
    x = 2 * np.pi * np.arange(N) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = np.sin(X) * np.cos(Y) * np.cos(Z)
    v = -np.cos(X) * np.sin(Y) * np.cos(Z)
    w = np.zeros_like(u)
    U = [fft.rfftn(c) * mask for c in (u, v, w)]
    Kv = (KX, KY, KZ)
    shells = np.rint(np.sqrt(K2)).astype(int).ravel()
    wts = np.where(KZ == 0, 1.0, 2.0).ravel()
    S = lambda a: fft.irfftn(a, (N, N, N), axes=(0, 1, 2))

    def proj(F):
        div = (KX * F[0] + KY * F[1] + KZ * F[2]) * K2i
        return [F[i] - Kv[i] * div for i in range(3)]

    def rhs(U):
        u = [S(c) for c in U]
        Wh = [1j * (KY * U[2] - KZ * U[1]), 1j * (KZ * U[0] - KX * U[2]), 1j * (KX * U[1] - KY * U[0])]
        W = [S(c) for c in Wh]
        cr = [u[1] * W[2] - u[2] * W[1], u[2] * W[0] - u[0] * W[2], u[0] * W[1] - u[1] * W[0]]
        F = proj([fft.rfftn(c) * mask for c in cr])
        return F, u, W

    out = {k_: [] for k_ in ("t", "winf", "Z", "E", "delta", "S", "ell", "spec")}
    t = 0.0; next_save = 0.0
    while t < tmax - 1e-12:
        F, u, W = rhs(U)
        if t >= next_save - 1e-9:
            wm = np.sqrt(W[0] ** 2 + W[1] ** 2 + W[2] ** 2)
            Ek = sum(np.abs(c) ** 2 for c in U).ravel() * wts / N ** 6 / 2
            shE = np.bincount(shells, Ek, minlength=N)[: kmax + 1]
            ks = np.arange(kmax + 1, dtype=float)
            out["t"].append(t); out["winf"].append(wm.max())
            out["Z"].append(0.5 * (wm ** 2).mean()); out["E"].append(0.5 * sum((c ** 2).mean() for c in u))
            out["delta"].append(_delta_fit(ks[1:], shE[1:], kmax)); out["spec"].append(shE.copy())
            out["S"].append(_spec_entropy((ks ** 2 * shE)[1:]))
            out["ell"].append(np.sqrt(out["E"][-1] / max(out["Z"][-1], 1e-300)))
            if verbose:
                print(f"t={t:.2f} winf={wm.max():.3f} Z={out['Z'][-1]:.4f} delta={out['delta'][-1]:.4f}", flush=True)
            next_save += save_dt
        umax = max(np.abs(c).max() for c in u)
        dt = min(cfl * (2 * np.pi / N) / umax, tmax - t, next_save - t if next_save - t > 1e-9 else save_dt)
        E1 = np.exp(-nu * K2 * dt / 2); E2 = E1 ** 2
        a1 = F
        a2 = rhs([E1 * (U[i] + dt / 2 * a1[i]) for i in range(3)])[0]
        a3 = rhs([E1 * U[i] + dt / 2 * a2[i] for i in range(3)])[0]
        a4 = rhs([E2 * U[i] + dt * E1 * a3[i] for i in range(3)])[0]
        U = [E2 * U[i] + dt / 6 * (E2 * a1[i] + 2 * E1 * (a2[i] + a3[i]) + a4[i]) for i in range(3)]
        t += dt
    res = {k_: np.array(v) for k_, v in out.items()}
    res.update(nu=nu, N=N)
    return res
