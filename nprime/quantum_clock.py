"""Study Q1c: the quantity of time for quantum clocks.

The quantity of time is N_T = exp I(t; X_t), with t uniform over the history (study Q1). For a
quantum clock the state at time t is rho_t = U_t rho U_t^dagger and the count an observer can reach is
exp of the accessible information. This module computes, and checks by independent methods:

* ceiling (Theorem Q1): chi_T <= C_r(rho) = S(Delta rho) - S(rho) <= S_th(E), for every T,
  with equality as T -> infinity for a non-degenerate spectrum;
* the ideal (Salecker-Wigner-Peres) d-level clock over one period, canonical phase measurement:
  I = 2(H_d - 1) - ln d exactly, so N_T / d -> exp(2(gamma - 1));
  checked against a free search over all POVMs for d = 2, 3, 4;
* the best d-level clock state (numerical): deficit ln d - I -> c* ~ 0.605;
* Gaussian (continuum) clock: accessible / Holevo -> 2/e, and the Fisher (Efroimovich) bound
  ln N_T <= ln(T dE / hbar) + (1/2) ln(2 / (pi e)) is attained;
* Page-Wootters: entanglement E = chi, so e^E overstates the count by the deficit above.

`nprime qclock --out DIR [--quick]` writes results.json and fig5_quantum.pdf/png.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

GAMMA = 0.5772156649015329


def harmonic(d: int) -> float:
    return float(sum(1.0 / k for k in range(1, d + 1)))


def ideal_closed(d: int) -> float:
    """Accessible information (nats) of the flat d-level clock over one period: 2(H_d - 1) - ln d."""
    return 2.0 * (harmonic(d) - 1.0) - math.log(d)


def covariant_mi(c, M: int | None = None) -> float:
    """I(t; theta) for clock amplitudes c (energy ladder 0..d-1, one period) with the phase-aligned
    canonical phase measurement: p(theta|t) = |sum_n |c_n| e^{i n (theta - t)}|^2 / 2 pi."""
    c = np.abs(np.asarray(c, float))
    c = c / np.linalg.norm(c)
    d = len(c)
    M = M or max(4096, 64 * d)
    f = np.abs(np.fft.fft(c, M)) ** 2 / (2 * np.pi)
    w = 2 * np.pi / M
    fl = np.where(f > 1e-300, f * np.log(np.maximum(f, 1e-300)), 0.0)
    return float(math.log(2 * math.pi) + fl.sum() * w)


def _mi_table(P):
    M = P.shape[0]
    pk = P.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(P > 1e-300, P * np.log(P / pk), 0.0)
    return float(r.sum() / M)


def general_povm_search(c, M=64, K=None, restarts=6, seed=1):
    """Free search over rank-one POVMs with K outcomes for the ensemble {psi_t}, t on M points of one
    period (no covariance assumed). Returns (best general value, covariant value at the same M)."""
    from scipy.optimize import minimize

    c = np.asarray(c, complex) / np.linalg.norm(c)
    d = len(c)
    K = K or 4 * d + 8
    t = 2 * np.pi * np.arange(M) / M
    psi = np.exp(-1j * np.outer(t, np.arange(d))) * c

    def povm(x):
        V = (x[: d * K] + 1j * x[d * K:]).reshape(K, d)
        A = V.T @ V.conj()
        w, U = np.linalg.eigh(A)
        Ais = U @ np.diag(w ** -0.5) @ U.conj().T
        return V @ Ais.T

    def neg(x):
        E = povm(x)
        return -_mi_table(np.abs(psi @ E.conj().T) ** 2)

    rng = np.random.default_rng(seed)
    best = -1.0
    for _ in range(restarts):
        r = minimize(neg, rng.normal(size=2 * d * K), method="L-BFGS-B", options={"maxiter": 3000})
        best = max(best, -r.fun)
    E = np.exp(-1j * np.outer(t, np.arange(d))) / np.sqrt(M)
    cov = _mi_table(np.abs(psi @ E.conj().T) ** 2)
    return best, cov


def optimal_state(d: int, modes: int = 6):
    """Best amplitudes for a d-level clock (phase measurement), smooth profile with `modes` cosine
    modes for large d, free amplitudes for small d. Returns (I, amplitudes)."""
    from scipy.optimize import minimize

    if d <= 24:
        best = None
        for x0 in (np.ones(d), np.sin(np.pi * (np.arange(d) + 1) / (d + 1)) + 0.2):
            r = minimize(lambda c: -covariant_mi(c), x0, method="L-BFGS-B", options={"maxiter": 5000})
            if best is None or r.fun < best.fun:
                best = r
        c = np.abs(best.x)
        return -best.fun, c / np.linalg.norm(c)
    u = (np.arange(d) + 0.5) / d

    def prof(a):
        F = np.ones(d)
        for k, ak in enumerate(a):
            F = F + ak * np.cos(2 * np.pi * (k + 1) * (u - 0.5))
        return np.abs(F)

    r = minimize(lambda a: -covariant_mi(prof(a), M=64 * d), np.zeros(modes), method="Nelder-Mead",
                 options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-12})
    c = prof(r.x)
    return -r.fun, c / np.linalg.norm(c)


def _vn(rho):
    w = np.linalg.eigvalsh(rho)
    w = w[w > 1e-15]
    return float(-(w * np.log(w)).sum())


def holevo_T(rho, energies, T):
    """chi_T = S(rho_bar_T) - S(rho), rho_bar_T = (1/T) int_0^T U_t rho U_t^dag dt (hbar = 1)."""
    E = np.asarray(energies, float)
    dE = E[:, None] - E[None, :]
    x = dE * T / 2
    kern = np.exp(-1j * x) * np.sinc(x / np.pi)
    return _vn(rho * kern) - _vn(rho)


def coherence(rho):
    return _vn(np.diag(np.diag(rho)).real) - _vn(rho)


def thermal_entropy(energies, Emean):
    """Gibbs entropy at mean energy Emean on the given spectrum (bisection on beta)."""
    E = np.asarray(energies, float)

    def mean(b):
        w = np.exp(-b * (E - E.min()))
        p = w / w.sum()
        return (p * E).sum(), p

    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mean(mid)[0] > Emean:
            lo = mid
        else:
            hi = mid
    p = mean((lo + hi) / 2)[1]
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def gaussian_clock(sigma: float):
    """Gaussian amplitudes over many levels: Holevo ln N = H(p); accessible = covariant value;
    Fisher bound ln(T dE) + 0.5 ln(2/(pi e)) with T = 2 pi (period), dE = sigma (hbar = omega = 1)."""
    d = int(16 * sigma) + 1
    n = np.arange(d) - (d - 1) / 2
    p = np.exp(-n ** 2 / (2 * sigma ** 2))
    p /= p.sum()
    c = np.sqrt(p)
    hol = float(-(p * np.log(p)).sum())
    acc = covariant_mi(c, M=64 * d)
    dE = math.sqrt((p * n ** 2).sum())
    fisher = math.log(2 * math.pi * dE) + 0.5 * math.log(2 / (math.pi * math.e))
    return {"sigma": sigma, "holevo": hol, "accessible": acc, "fisher_bound": fisher,
            "ratio": math.exp(acc - hol)}


def pw_deficit(d: int, M: int = 4096):
    """Page-Wootters history with an M-tick clock register and a flat d-level system: entanglement E
    (exact, from the Gram matrix) and the accessible count at the same discretisation."""
    t = 2 * np.pi * np.arange(M) / M
    psi = np.exp(-1j * np.outer(t, np.arange(d))) / np.sqrt(d)
    rho_S = psi.T @ psi.conj() / M
    E = _vn(rho_S)
    I = covariant_mi(np.ones(d), M=max(M, 64 * d))
    return {"d": d, "E": E, "I_acc": I, "deficit": E - I}


def run(out: str, quick: bool = False):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    R: dict = {"study": "Q1c quantum time count", "gamma": GAMMA}

    ds = [1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128, 256, 1024] + ([] if quick else [4096, 16384])
    R["ideal"] = [{"d": d, "closed": ideal_closed(d), "numeric": covariant_mi(np.ones(d), M=max(8192, 128 * d)),
                   "holevo": math.log(d)} for d in ds]
    R["ideal_limit_deficit"] = 2 * (1 - GAMMA)
    R["ideal_limit_ratio"] = math.exp(2 * (GAMMA - 1))

    R["general_search"] = []
    for d in ([2, 3] if quick else [2, 3, 4]):
        g, cv = general_povm_search(np.ones(d), restarts=3 if quick else 6)
        R["general_search"].append({"d": d, "general": g, "covariant_same_grid": cv, "closed": ideal_closed(d)})

    R["optimal"] = []
    for d in ([2, 3, 4, 8, 16] if quick else [2, 3, 4, 6, 8, 12, 16, 32, 64, 256, 1024]):
        I, c = optimal_state(d)
        R["optimal"].append({"d": d, "I": I, "deficit": math.log(d) - I,
                             "holevo_of_state": float(-(c ** 2 * np.log(c ** 2 + 1e-300)).sum()),
                             "amplitudes": [float(x) for x in c] if d <= 16 else None})

    R["gaussian"] = [gaussian_clock(s) for s in ([4, 16] if quick else [2, 4, 8, 16, 32, 64])]
    R["gaussian_ratio_limit"] = 2 / math.e

    # ceiling: random non-degenerate spectrum, pure and mixed states, chi_T against T
    rng = np.random.default_rng(7)
    d = 8
    En = np.sort(rng.uniform(0, 1, d))
    a = rng.normal(size=d) + 1j * rng.normal(size=d)
    a /= np.linalg.norm(a)
    pure = np.outer(a, a.conj())
    q = 0.6
    mixed = q * pure + (1 - q) * np.diag(np.abs(a) ** 2)
    Ts = np.logspace(-1, 3.5, 40 if quick else 120)
    Emean = float((np.abs(a) ** 2 * En).sum())
    R["ceiling"] = {"energies": En.tolist(), "T": Ts.tolist(),
                    "chi_pure": [holevo_T(pure, En, T) for T in Ts],
                    "chi_mixed": [holevo_T(mixed, En, T) for T in Ts],
                    "Cr_pure": coherence(pure), "Cr_mixed": coherence(mixed),
                    "S_thermal": thermal_entropy(En, Emean),
                    "thermal_state_chi": holevo_T(np.diag(np.exp(-En) / np.exp(-En).sum()), En, 100.0)}
    R["ceiling"]["max_violation"] = float(max(
        max(x - R["ceiling"]["Cr_pure"] for x in R["ceiling"]["chi_pure"]),
        max(x - R["ceiling"]["Cr_mixed"] for x in R["ceiling"]["chi_mixed"])))

    R["page_wootters"] = [pw_deficit(d) for d in [2, 4, 16, 64, 256]]
    R["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    figure(R, out)
    print(f"Q1c done in {R['seconds']:.0f} s -> {out}")
    return R


def figure(R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .paper_quantity import _style, BLUE, ORANGE, GREEN, PURPLE, GREY, INK
    plt = _style()
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    a = ax[0]
    d = np.array([r["d"] for r in R["ideal"]])
    a.plot(d, [r["holevo"] for r in R["ideal"]], color=GREY, ls="--", lw=1.4, label=r"Holevo $\ln d$")
    a.plot(d, [r["closed"] for r in R["ideal"]], color=BLUE, label=r"ideal clock $2(H_d-1)-\ln d$")
    a.plot([r["d"] for r in R["optimal"]], [r["I"] for r in R["optimal"]], "o", ms=3.2, color=ORANGE, label="best state (numerical)")
    a.plot([r["d"] for r in R["general_search"]], [r["general"] for r in R["general_search"]], "x", ms=6, color=INK,
           label="any measurement (search)")
    a.set_xscale("log"); a.set_xlabel("clock levels $d$"); a.set_ylabel(r"$\ln N_T$ (nats)")
    a.set_title("(a) one period", fontsize=8.5, loc="left"); a.set_ylim(-0.3, 11.5); a.legend(loc="upper left", fontsize=6.0, handlelength=1.4)
    b = ax[1]
    C = R["ceiling"]
    b.plot(C["T"], C["chi_pure"], color=BLUE, label="pure")
    b.plot(C["T"], C["chi_mixed"], color=GREEN, label="partly mixed")
    b.axhline(C["Cr_pure"], color=BLUE, ls=":", lw=1.2)
    b.axhline(C["Cr_mixed"], color=GREEN, ls=":", lw=1.2)
    b.axhline(C["S_thermal"], color=PURPLE, ls="--", lw=1.2, label=r"$S_{\rm th}(\bar E)$")
    b.set_xscale("log"); b.set_xlabel(r"time window $T$ ($\hbar=1$, levels in $[0,1]$)"); b.set_ylabel(r"$\chi_T$ (nats)")
    b.set_title("(b) ceiling $e^{C_r}$", fontsize=8.5, loc="left"); b.legend(loc="center right", fontsize=6.2)
    c = ax[2]
    pw = R["page_wootters"]
    c.plot([r["d"] for r in pw], [r["deficit"] for r in pw], "o-", color=BLUE, ms=3.5, label=r"$E-I_{\rm acc}$, flat")
    c.axhline(R["ideal_limit_deficit"], color=ORANGE, ls="--", lw=1.2, label=r"$2(1-\gamma)$")
    g = R["gaussian"]
    c.plot([r["sigma"] ** 2 for r in g], [r["holevo"] - r["accessible"] for r in g], "s-", color=GREEN, ms=3,
           label=r"Gaussian ($x=\sigma^2$)")
    c.axhline(1 - math.log(2), color=GREY, ls=":", lw=1.2, label=r"$1-\ln 2$")
    c.set_xscale("log"); c.set_xlabel("$d$"); c.set_ylabel("nats lost to measurement")
    c.set_ylim(0, 1.0)
    c.set_title("(c) Page–Wootters deficit", fontsize=8.5, loc="left"); c.legend(fontsize=6.2, loc="center right")
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "fig5_quantum.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "fig5_quantum.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
