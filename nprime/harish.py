"""Phase 7H: Harish-Chandra's tools at work on the primes of the modular surface.

The Selberg trace formula is Harish-Chandra's Plancherel theorem for SL(2,R) (its density is
|c(r)|^-2 = r tanh(pi r) / ... the Harish-Chandra c-function) applied to the quotient
PSL(2,Z) \\ H. Its 'primes' are the primitive closed geodesics; their lengths are
2 arccosh(t/2) for integer traces t >= 3, and their multiplicities are class numbers of
indefinite binary quadratic forms. This module

  * counts every hyperbolic conjugacy class of SL(2,Z) with trace t <= T EXACTLY, by enumerating
    the Gauss-reduced forms (a, b, c) of discriminant t^2 - 4 (all of them, imprimitive included)
    and summing the cycle weights log((b + sqrt D) / 2|a|); summed over a cycle these give the
    regulator, so 4 * sum_{a>0} weight = sum over classes of log N(P0) (the von Mangoldt weight).
    No class-number formula, no L-values, no floating approximations beyond one log per form.
  * builds psi_Gamma(x) = sum_{N(P) <= x} Lambda(P) to x = lambda_T^2 (T = 60,000 gives x = 3.6e9),
  * tests the explicit formula  psi_Gamma(x) = x + sum_j 2 Re(x^{s_j}/s_j) + B x^{1/2} + ...
    with the first 50 Maass cusp-form spectral parameters r_j of PSL(2,Z) (LMFDB, s_j = 1/2 + i r_j),
    by least squares with free cosine/sine coefficient per r_j (prediction: 1 and 0),
  * recovers the Maass spectrum blind (Fourier transform of the normalised error),
  * measures the constant B (the 'geodesic Chebyshev bias'),
  * looks for the Riemann zeros, which enter as resonances s = rho/2 (size x^{1/4}).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

# Maass cusp forms for PSL(2,Z), spectral parameters r_j (LMFDB, level 1, labels 1.1 - 1.50)
MAASS_R = np.array([
    9.53369526, 12.1730083, 13.7797513, 14.3585095, 16.1380731, 16.6442592, 17.7385633,
    18.1809178, 19.4234814, 19.4847138, 20.1066946, 21.3157959, 21.4790575, 22.1946739,
    22.7859084, 23.2013961, 23.2637115, 24.1123527, 24.4197154, 25.0508548, 25.8262437,
    26.0569177, 26.1520854, 26.4469964, 27.2843840, 27.3327080, 27.7759207, 28.5102777,
    28.5307476, 28.8633943, 29.1375875, 29.5463881, 30.2790484, 30.4043270, 30.4106788,
    31.0565339, 31.5265821, 31.5662754, 31.9161824, 32.0184064, 32.5081177, 32.8911702,
    32.9324655, 33.4923312, 33.5709896, 34.0278842, 34.1859699, 34.4562715, 34.6953104,
    35.4316646])


def _numba():
    from numba import njit, prange

    @njit(cache=True)
    def spf_sieve(n):
        s = np.zeros(n + 1, np.int32)
        for i in range(2, n + 1):
            if s[i] == 0:
                s[i] = i
                if i * i <= n:
                    for j in range(i * i, n + 1, i):
                        if s[j] == 0:
                            s[j] = i
        return s

    @njit(parallel=True, cache=True)
    def trace_weights(T, spf):
        out = np.zeros(T + 1)
        nred = np.zeros(T + 1, np.int64)
        for t in prange(3, T + 1):
            D = t * t - 4
            s = math.sqrt(D)
            acc = 0.0
            cnt = 0
            divs = np.empty(4096, np.int64)
            ps = np.empty(32, np.int64)
            es = np.empty(32, np.int64)
            b = 2 - (t % 2)
            while b < s:
                N = (D - b * b) // 4
                m = N
                k = 0
                while m > 1:
                    p = spf[m]
                    e = 0
                    while m % p == 0:
                        m //= p
                        e += 1
                    ps[k] = p
                    es[k] = e
                    k += 1
                nd = 1
                divs[0] = 1
                for i in range(k):
                    cur = nd
                    pp = 1
                    for e in range(es[i]):
                        pp *= ps[i]
                        for j in range(cur):
                            divs[nd] = divs[j] * pp
                            nd += 1
                lo = (s - b) / 2
                hi = (s + b) / 2
                for j in range(nd):
                    a = divs[j]
                    if a > lo and a < hi:
                        acc += math.log((b + s) / (2 * a))
                        cnt += 1
                b += 2
            out[t] = 4 * acc
            nred[t] = 2 * cnt
        return out, nred

    return spf_sieve, trace_weights


def trace_weights(T):
    """c[t] = sum over SL(2,Z) hyperbolic classes of trace t of log N(P0); nred[t] = #reduced forms."""
    spf_sieve, tw = _numba()
    spf = spf_sieve((T * T) // 4 + 1)
    return tw(T, spf)


def classes_bruteforce(t):
    """Independent check for small t: walk the reduced-form cycles explicitly (proper rho steps),
    return list of (cycle length, regulator) for discriminant t^2 - 4."""
    D = t * t - 4
    s = math.sqrt(D)
    red = set()
    for a in range(-int(s) - 1, int(s) + 2):
        if a == 0:
            continue
        for b in range(1, int(s) + 1):
            if (b * b - D) % (4 * a) == 0 and s - b < 2 * abs(a) < s + b:
                red.add((a, b, (b * b - D) // (4 * a)))
    seen, cyc = set(), []
    for f in sorted(red):
        if f in seen:
            continue
        g, L, reg = f, 0, 0.0
        while True:
            seen.add(g)
            a, b, c = g
            reg += math.log((b + s) / (2 * abs(a)))
            # rho: (a,b,c) -> (c, b', c'), b' = -b mod 2c in (s - 2|c|, s)
            m = 2 * abs(c)
            bp = (-b) % m
            while bp > s:
                bp -= m
            while bp < s - m:
                bp += m
            g = (c, bp, (bp * bp - D) // (4 * c))
            L += 1
            if g == f:
                break
        cyc.append((L, reg))
    return cyc


def explicit_fit(u, E, R=MAASS_R, zeros=None, vmin=None):
    """Least squares of E(u) = B + sum_j [a_j 2Re(e^{i r u}/s) + b_j 2Im(...)] + z * zeta-part."""
    m = np.ones_like(u, bool) if vmin is None else u >= vmin
    v, y = u[m], E[m]
    cols, names = [np.ones_like(v)], ["B"]
    for r in R:
        z = 2 * np.exp(1j * r * v) / (0.5 + 1j * r)
        cols += [z.real, z.imag]
        names += [f"c{r:.4f}", f"s{r:.4f}"]
    if zeros is not None:
        Z = np.zeros_like(v)
        for g in zeros:
            Z += (2 * np.exp(-v / 4) * np.exp(1j * g * v / 2) / ((0.5 + 1j * g) / 2)).real
        cols.append(Z)
        names.append("zeta")
    A = np.vstack(cols).T
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    resid = y - A @ coef
    return dict(coef=coef, names=names, resid_std=float(resid.std()), E_std=float(y.std()), n=int(v.size),
                model=A @ coef, v=v, y=y)


def blind_spectrum(u, E, rmax=36.0, nr=3600, vmin=6.0, ngrid=60000):
    """|Fourier transform| of the normalised error on a uniform grid in u (Hann window)."""
    v = np.linspace(max(vmin, u[0]), u[-1], ngrid)
    y = np.interp(v, u, E)
    y = y - y.mean()
    w = np.hanning(v.size)
    r = np.linspace(0.5, rmax, nr)
    F = np.empty(nr)
    for i in range(0, nr, 200):
        rr = r[i:i + 200]
        F[i:i + 200] = np.abs(np.exp(-1j * np.outer(rr, v)) @ (y * w)) * 2 / w.sum()
    return r, F


def run(out="harish", T=60000, quick=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import find_peaks

    os.makedirs(out, exist_ok=True)
    if quick:
        T = min(T, 3000)
    t0 = time.time()
    cache = os.path.join(out, f"trace_weights_T{T}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        c, nred = z["c"], z["nred"]
    else:
        c, nred = trace_weights(T)
        np.savez_compressed(cache, c=c, nred=nred)
    tsec = time.time() - t0
    t = np.arange(T + 1, dtype=float)
    lam = (t + np.sqrt(np.maximum(t * t - 4, 0))) / 2
    tt = t[3:]
    u = 2 * np.log(lam[3:])
    x = np.exp(u)
    psi = np.cumsum(c)[3:]
    cc = c[3:]
    E = (psi - cc / 2 - x) / np.sqrt(x)       # midpoint convention at each jump

    # small-t audit against explicit cycle walk
    audit = []
    for tq in range(3, 41):
        cyc = classes_bruteforce(tq)
        audit.append(dict(t=tq, classes=len(cyc), sum_log_NP0=2 * sum(r for _, r in cyc),
                          fast=float(c[tq]), ok=bool(abs(2 * sum(r for _, r in cyc) - c[tq]) < 1e-9)))

    # bias by range
    bias = []
    edges = [30, 100, 300, 1000, 3000, 10000, 30000, 60001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        msk = (tt >= lo) & (tt < hi)
        if msk.sum() > 10:
            bias.append(dict(t_lo=lo, t_hi=hi, x_lo=float(lo * lo), x_hi=float(min(hi, T) ** 2),
                             mean_E=float(E[msk].mean()), std_E=float(E[msk].std())))

    fit = explicit_fit(u, E, zeros=_zeta_ordinates(30), vmin=2 * math.log(30))
    fit_nz = explicit_fit(u, E, zeros=None, vmin=2 * math.log(30))
    co = fit["coef"]
    maass_rows = []
    for j, r in enumerate(MAASS_R):
        a, b = co[1 + 2 * j], co[2 + 2 * j]
        maass_rows.append(dict(r=float(r), cos=float(a), sin=float(b), amp=float(math.hypot(a, b))))
    # how much of the error do the first K quantum energies explain?
    ksweep = []
    for K in (0, 1, 2, 4, 8, 16, 32, 50):
        fk = explicit_fit(u, E, R=MAASS_R[:K], vmin=2 * math.log(30))
        ksweep.append(dict(K=K, resid_std=fk["resid_std"], B=float(fk["coef"][0])))

    # Riemann zeros as resonances s = rho/2: subtract B + 50 Maass waves (coefficient 1, no fitting)
    # and compare the windowed Fourier coefficient at gamma_k/2 with the prediction, amplitude and phase.
    G = _zeta_ordinates(40)
    zpart = np.zeros_like(u)
    for g in G:
        zpart += (2 * np.exp(-u / 4) * np.exp(1j * g * u / 2) / ((0.5 + 1j * g) / 2)).real
    mpart = np.zeros_like(u)
    for rj in MAASS_R:
        mpart += (2 * np.exp(1j * rj * u) / (0.5 + 1j * rj)).real
    res = E - (mpart + co[0])
    vmin_z = 4.0
    rng = np.random.default_rng(0)
    ctrl = [abs(_coef_at(u, res, rr, vmin_z)) for rr in rng.uniform(2, 6, 40)]
    zeta_rows = []
    for k in range(8):
        rr = G[k] / 2
        d, p = _coef_at(u, res, rr, vmin_z), _coef_at(u, zpart, rr, vmin_z)
        zeta_rows.append(dict(k=k + 1, gamma=G[k], r=rr, data_re=float(d.real), data_im=float(d.imag),
                              pred_re=float(p.real), pred_im=float(p.imag), ratio=float(abs(d) / abs(p)),
                              phase_deg=float(np.degrees(np.angle(d / p))), snr=float(abs(d) / np.median(ctrl))))
    # error bar on B: scatter of block means of the residual after the 50-wave fit
    blocks = np.array_split(fit["y"] - (fit["model"] - co[0]), 12)
    B_se = float(np.std([b.mean() for b in blocks], ddof=1) / math.sqrt(len(blocks)))

    # theory for B: the trace-formula term (h(0)/4) Tr(I - Phi(1/2)) with one cusp and phi(1/2) = -1;
    # for g(u) = 2 sinh(|u|/2) on |u| <= log x, h(0) ~ 4 sqrt(x), so B = -(1 - phi(1/2)) = -2.
    phi_half = _phi_half()
    B_theory = -(1 - phi_half)
    # equivalent arithmetic form: sum_{n<=N} c(n) / (2 sqrt(n^2-4)) = N + (B/2) log N + O(1)
    nn = np.arange(3, T + 1, dtype=float)
    Ln = c[3:] / (2 * np.sqrt(nn * nn - 4))
    S = np.cumsum(Ln)
    sel = nn >= 100
    a_fit = np.linalg.lstsq(np.vstack([np.log(nn[sel]), np.ones(sel.sum())]).T, (S - (nn - 2))[sel], rcond=None)[0]

    # second route: the integrated count psi1(x) = int_0^x psi. A term B x^{1/2} in psi becomes
    # B x^{3/2} / (3/2) in psi1, while Maass terms shrink to 2Re x^{s+1}/(s(s+1)) ~ 2/r^2: far less noise.
    psi1 = np.concatenate([[0.0], np.cumsum(psi[:-1] * np.diff(x))])
    E1 = (psi1 - x * x / 2) / x ** 1.5
    m1 = tt >= 1000
    cols1 = [np.ones(m1.sum()), np.exp(-u[m1] / 2)]
    for rj in MAASS_R:
        w1 = 2 * np.exp(1j * rj * u[m1]) / ((0.5 + 1j * rj) * (1.5 + 1j * rj))
        cols1 += [w1.real, w1.imag]
    A1 = np.vstack(cols1).T
    co1 = np.linalg.lstsq(A1, E1[m1], rcond=None)[0]
    bl1 = np.array_split(E1[m1] - (A1 @ co1 - co1[0]), 12)
    psi1_const = float(co1[0])
    psi1_se = float(np.std([b.mean() for b in bl1], ddof=1) / math.sqrt(12))

    r, F = blind_spectrum(u, E, vmin=max(6.0, u[0]))
    pk, _ = find_peaks(F, height=0.12 if not quick else 0.15, distance=8)
    peaks = []
    for p in pk:
        near = MAASS_R[np.argmin(np.abs(MAASS_R - r[p]))]
        peaks.append(dict(r=float(r[p]), amp=float(F[p]), nearest_maass=float(near), diff=float(r[p] - near)))

    # expected size of the Riemann-zero resonance part vs residual
    g1 = _zeta_ordinates(1)[0]
    zeta_amp_at = {f"x=1e{k}": float(2 * (10 ** k) ** -0.25 / abs((0.5 + 1j * g1) / 2)) for k in (4, 6, 8)}

    R = dict(
        T=T, x_max=float(x[-1]), seconds=round(tsec, 1), classes_weight_audit=audit,
        audit_ok=bool(all(a["ok"] for a in audit)),
        psi_over_x_at_max=float(psi[-1] / x[-1]),
        reduced_forms_total=int(nred.sum()),
        bias_by_range=bias,
        B_fit=float(co[0]), B_se_blocks=B_se, phi_half=float(phi_half), B_theory=float(B_theory),
        L_mean_logN_coef=float(a_fit[0]), psi1_const=psi1_const, psi1_se_blocks=psi1_se,
        psi1_pred=float(B_theory / 1.5), B_from_psi1=float(1.5 * psi1_const), L_mean_const=float(a_fit[1]), maass_sweep=ksweep,
        zeta_resonances=zeta_rows, zeta_control_median=float(np.median(ctrl)), zeta_control_max=float(max(ctrl)),
        zeta_coef=float(co[-1]), resid_std=fit["resid_std"], resid_std_without_zeta=fit_nz["resid_std"],
        E_std=fit["E_std"], n_fit=fit["n"],
        maass=maass_rows, blind_peaks=peaks,
        zeta_term_size=zeta_amp_at,
    )
    with open(os.path.join(out, "harish.json"), "w") as f:
        json.dump(R, f, indent=1)
    if quick:
        return R

    _figures(out, tt, u, x, psi, E, fit, r, F, maass_rows, bias, T)
    _fig_zeta(out, u, res, zpart, G, vmin_z)
    return R


def _coef_at(u, y, rr, vmin, ngrid=60000):
    """Hann-windowed Fourier coefficient of y(u) at frequency rr on [vmin, u_max] (amplitude units)."""
    v = np.linspace(vmin, u[-1], ngrid)
    w = np.hanning(v.size)
    yy = np.interp(v, u, y)
    yy = yy - yy.mean()
    return (np.exp(-1j * rr * v) @ (yy * w)) * 2 / w.sum()


def _fig_zeta(out, u, res, zpart, G, vmin):
    import matplotlib.pyplot as plt
    blue, orange, green, red, grey = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"
    m = u >= vmin
    r, Fd = blind_spectrum(u[m], res[m], rmax=20, nr=3000, vmin=vmin)
    _, Fz = blind_spectrum(u[m], zpart[m], rmax=20, nr=3000, vmin=vmin)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(r, Fd, color=blue, lw=1.3, label="exact data minus (-2 + 50 Maass waves), nothing fitted")
    ax.plot(r, Fz, color=orange, lw=1.2, ls="--", label="prediction: Riemann zeros as resonances s = rho/2")
    for g in G:
        if g / 2 < 20:
            ax.axvline(g / 2, color=red, lw=0.7, alpha=0.5)
    ax.set_xlim(1, 20)
    ax.set_ylim(0, 1.35 * max(Fd[(r > 5) & (r < 20)].max(), Fz[(r > 5) & (r < 20)].max()))
    ax.set_xlabel("r  (red lines: half the imaginary parts of the Riemann zeros, 7.067, 10.511, 12.505, ...)")
    ax.set_ylabel("|Fourier coefficient|")
    ax.set_title("The Riemann zeros inside the geodesic count of the modular surface")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "h05_riemann_zeros_resonances.png")); plt.close(fig)


def _phi_half():
    """Scattering coefficient of PSL(2,Z) at s = 1/2: phi(s) = sqrt(pi) Gamma(s-1/2) zeta(2s-1) / (Gamma(s) zeta(2s))."""
    import mpmath as mp
    mp.mp.dps = 30
    f = lambda s: mp.sqrt(mp.pi) * mp.gamma(s - mp.mpf(1) / 2) * mp.zeta(2 * s - 1) / (mp.gamma(s) * mp.zeta(2 * s))
    return float(f(mp.mpf(1) / 2 + mp.mpf(10) ** -20))


def _zeta_ordinates(n):
    import mpmath as mp
    mp.mp.dps = 15
    return [float(mp.zetazero(k).imag) for k in range(1, n + 1)]


def _figures(out, tt, u, x, psi, E, fit, r, F, maass_rows, bias, T):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    blue, orange, green, red, grey = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"

    # h01: the count and the bias
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(x, psi, color=blue, lw=1.2, label=r"$\psi_\Gamma(x)$ exact (class numbers)")
    ax[0].loglog(x, x, color=grey, ls="--", lw=1, label="$x$")
    ax[0].set_xlabel("x = N(P) = e^(length)"); ax[0].set_ylabel("weighted count")
    ax[0].set_title("Prime geodesic theorem, modular surface"); ax[0].legend(frameon=False)
    step = max(1, len(u) // 20000)
    ax[1].plot(u[::step], E[::step], ",", color=blue, alpha=0.5)
    k = 400
    if len(E) > 2 * k:
        rm = np.convolve(E, np.ones(k) / k, mode="valid")
        ax[1].plot(u[k // 2:k // 2 + rm.size], rm, color=orange, lw=1.5, label=f"running mean ({k} traces)")
    ax[1].axhline(-2, color=red, lw=1, ls="--", label="-2")
    ax[1].axhline(0, color=grey, lw=0.6)
    ax[1].set_xlabel("u = log x  (geodesic length)"); ax[1].set_ylabel(r"$(\psi_\Gamma(x)-x)/\sqrt{x}$")
    ax[1].set_title("Error, normalised: it sits near -2, not 0"); ax[1].legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "h01_count_and_bias.png")); plt.close(fig)

    # h02: blind spectrum
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(r, F, color=blue, lw=1)
    for j, rj in enumerate(MAASS_R):
        ax.axvline(rj, color=green, lw=0.8, alpha=0.6, ymax=0.08 if j else 0.08)
    ax.set_xlabel("r   (Laplace eigenvalue = 1/4 + r^2)"); ax.set_ylabel("|Fourier transform| of normalised error")
    ax.set_title("Quantum energies of the modular surface heard in the geodesic count (green ticks: LMFDB Maass forms)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "h02_blind_spectrum.png")); plt.close(fig)

    # h03: fitted coefficients
    fig, ax = plt.subplots(figsize=(11, 3.8))
    rr = [m["r"] for m in maass_rows]
    ax.plot(rr, [m["cos"] for m in maass_rows], "o", color=blue, ms=4, label="fitted cosine coefficient (prediction 1)")
    ax.plot(rr, [m["sin"] for m in maass_rows], "s", color=orange, ms=3, label="fitted sine coefficient (prediction 0)")
    ax.axhline(1, color=blue, lw=0.6, ls="--"); ax.axhline(0, color=orange, lw=0.6, ls="--")
    ax.set_ylim(-3, 4); ax.set_xlabel("r_j of Maass cusp form"); ax.legend(frameon=False, ncol=2)
    ax.set_title("Selberg explicit formula, term by term, tested on exact data")
    fig.tight_layout(); fig.savefig(os.path.join(out, "h03_explicit_formula_coefficients.png")); plt.close(fig)

    # h04: reconstruction on a window
    v, y, mdl = fit["v"], fit["y"], fit["model"]
    msk = (v > 12) & (v < 14)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(v[msk], y[msk], color=blue, lw=0.8, label="exact data")
    ax.plot(v[msk], mdl[msk], color=orange, lw=1.2, label="-2 + 50 Maass waves (fitted)")
    ax.set_xlabel("u = log x"); ax.set_ylabel(r"$(\psi_\Gamma-x)/\sqrt{x}$"); ax.legend(frameon=False)
    ax.set_title("Reconstruction of the geodesic count from 50 quantum energies")
    fig.tight_layout(); fig.savefig(os.path.join(out, "h04_reconstruction.png")); plt.close(fig)
