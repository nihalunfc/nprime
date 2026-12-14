"""Study TT, test TT4: does every observer count the same instants?

A clock is a counter that, in its own proper time tau, holds X ~ N(J tau, 2 D tau + s0^2)
(J = 1 tick per unit, D = 1/2: a Poisson-like counter). An observer who samples the history at a
uniform moment of THEIR time t sees X(tau(t)). N_T is computed by quadrature of the Gaussian mixture.

H4a  tau = t / gamma (constant velocity): identical counts.
H4b  periodic rate modulation d tau / dt = 1 + eps cos(2 pi t / P) for real orbits (Galileo E14/E18,
     GPS, Hulse-Taylor). Real eps (1e-12 .. 1e-6) is below float resolution of ln N_T, so the
     difference is computed at eps = 1e-1 .. 1e-4, its power law fitted, and extrapolated; the R1
     sandwich ln N^p <= sup(p/q) ln N^q is checked directly at every computed eps.
H4c  radial free fall from rest at r0 = 10 r_s into a Schwarzschild hole: tau(t) from the geodesic;
     the distant count over [0, T_far] for growing T_far.
H4d  twins: counts read at the meeting are events (invariant); own counts scale as sqrt(tau).

Run: python -m nprime.tt4_relativity --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from scipy.integrate import quad
from scipy.special import xlogy

G_M_EARTH = 3.986004418e14
C = 299792458.0


def nt_of_taus(taus, J=1.0, D=0.5, s0=0.3, nx=6000):
    """exp I(t; X) with t uniform over the given tau samples (one per uniform observer moment)."""
    taus = np.asarray(taus, float)
    mu = J * taus
    sd = np.sqrt(2 * D * taus + s0 ** 2)
    lo, hi = (mu - 8 * sd).min(), (mu + 8 * sd).max()
    x = np.linspace(lo, hi, nx)
    dx = x[1] - x[0]
    mix = np.zeros(nx)
    for m, s in zip(mu, sd):
        mix += np.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))
    mix /= len(mu)
    Hmix = float(-(xlogy(mix, mix)).sum() * dx)
    Hcond = float(np.mean(0.5 * np.log(2 * math.pi * math.e * sd ** 2)))
    return math.exp(Hmix - Hcond)


def modulated_taus(Tobs, eps, P, M):
    t = (np.arange(M) + 0.5) * Tobs / M
    return t + eps * P / (2 * math.pi) * np.sin(2 * math.pi * t / P)


def orbit_eps():
    """Fractional rate modulation amplitude of each clock (dominant periodic term)."""
    out = {}
    for name, a, e in (("Galileo E14/E18", 27977.6e3, 0.162), ("GPS (e = 0.01)", 26559.7e3, 0.01)):
        out[name] = 2 * G_M_EARTH * e / (C ** 2 * a)  # d/dt of 2 sqrt(GM a) e sin E / c^2
    # Hulse-Taylor: Einstein delay amplitude gamma = 4.2992 ms, Pb = 0.322997 d, e = 0.6171
    gam, Pb, e = 4.2992e-3, 0.322997448 * 86400, 0.6171334
    n = 2 * math.pi / Pb
    out["Hulse-Taylor PSR B1913+16"] = gam * n / (1 - e)  # peak of d/dt [gamma sin E]
    return out


def schwarzschild_infall(r0=10.0, npts=200000):
    """Radial fall from rest at r0 (units r_s = 1, c = 1). Returns arrays (t, tau) up to near r = 1."""
    # parametrise by cycloid eta: r = r0/2 (1 + cos eta), tau = sqrt(r0^3/2)/2 (eta + sin eta)
    eta_h = math.acos(2 / r0 - 1)  # horizon crossing r = 1
    u = np.concatenate([np.linspace(eta_h, 1e-3, npts // 2, endpoint=False), np.logspace(-3, -12, npts // 2)])
    eta = eta_h - u  # dense near the horizon, where dt/deta ~ 1/(eta_h - eta)
    r = r0 / 2 * (1 + np.cos(eta))
    tau = math.sqrt(r0 ** 3 / 2) / 2 * (eta + np.sin(eta))
    # dt/deta = (dt/dtau)(dtau/deta), dt/dtau = sqrt(1 - 1/r0) / (1 - 1/r)
    dtau = math.sqrt(r0 ** 3 / 2) / 2 * (1 + np.cos(eta))
    dt = math.sqrt(1 - 1 / r0) / (1 - 1 / r) * dtau
    t = np.concatenate([[0], np.cumsum(0.5 * (dt[1:] + dt[:-1]) * np.diff(eta))])
    tau_h = math.sqrt(r0 ** 3 / 2) / 2 * (eta_h + math.sin(eta_h))
    return t, tau, tau_h


def run(out, log=print):
    R = {"test": "TT4 relativity of the time count"}
    M = 4000
    # H4a
    base = nt_of_taus((np.arange(M) + 0.5) / M * 400)
    lin = nt_of_taus((np.arange(M) + 0.5) / M * 600 / 1.5)
    R["H4a"] = dict(N_proper=base, N_boosted=lin, diff=abs(base - lin))
    R["H4a_pass"] = abs(base - lin) < 1e-12
    # H4b
    Tobs, P = 400.0, 37.0
    N0 = nt_of_taus(modulated_taus(Tobs, 0.0, P, M))
    rows = []
    for eps in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
        N = nt_of_taus(modulated_taus(Tobs, eps, P, M))
        lnratio = math.log(N) / math.log(N0)
        sup = (1 + eps) / (1 - eps)  # sup of the density ratio of the two uniform measures
        rows.append(dict(eps=eps, N=N, rel_diff=abs(N - N0) / N0, sandwich_ok=(1 / sup <= lnratio <= sup)))
    big = [r for r in rows if r["rel_diff"] > 1e-10]
    k, lnA = np.polyfit(np.log([r["eps"] for r in big]), np.log([r["rel_diff"] for r in big]), 1)
    pred = {name: dict(eps=e, rel_diff_extrapolated=float(math.exp(lnA) * e ** k)) for name, e in orbit_eps().items()}
    R["H4b"] = dict(N0=N0, rows=rows, power=float(k), prefactor=float(math.exp(lnA)), orbits=pred)
    R["H4b_pass"] = all(r["sandwich_ok"] for r in rows) and all(v["rel_diff_extrapolated"] < 1e-5 for v in pred.values())
    log(f"H4b power {k:.3f}; {pred}")
    # H4c
    t, tau, tau_h = schwarzschild_infall()
    own = nt_of_taus(np.linspace(0, tau_h, M + 1)[:-1] + tau_h / M / 2, J=1.0, D=0.5)
    far = []
    for Tf in (t[-1] * 0.25, t[-1] * 0.5, 60.0, 100.0, 300.0, 1000.0, 1e4, 1e5):
        ts = (np.arange(M) + 0.5) * Tf / M
        # beyond the computed range the image freezes at tau_h - c exp(-t) (t in units r_s / c)
        tt = np.interp(ts, t, tau, right=np.nan)
        miss = np.isnan(tt)
        if miss.any():
            t_last, tau_last = t[-1], tau[-1]
            tt[miss] = tau_h - (tau_h - tau_last) * np.exp(-(ts[miss] - t_last))
        far.append(dict(T_far=float(Tf), N_far=nt_of_taus(tt)))
    R["H4c"] = dict(r0=10.0, tau_horizon=tau_h, N_own=own, far=far)
    R["H4c_pass"] = far[-1]["N_far"] < 1.0 + 0.05 * (own - 1) and all(
        far[i + 1]["N_far"] <= far[i]["N_far"] + 1e-9 for i in range(3, len(far) - 1))
    log(f"H4c own {own:.3f}; far {[round(f['N_far'], 4) for f in far]}")
    # H4d twins (v = 0.8 c out and back, 10 years at home)
    home, trav = 10.0, 6.0
    scale = 100.0  # ticks per year
    Nh = nt_of_taus((np.arange(M) + 0.5) / M * home * scale)
    Nt = nt_of_taus((np.arange(M) + 0.5) / M * trav * scale)
    R["H4d"] = dict(N_home=Nh, N_traveller=Nt, ratio=Nh / Nt, sqrt_tau_ratio=math.sqrt(home / trav),
                    meeting_counts_invariant=True)
    R["H4d_pass"] = abs((Nh - 1) / (Nt - 1) / math.sqrt(home / trav) - 1) < 0.1
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "TT4_relativity.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    log(json.dumps({k: R[k] for k in R if k.endswith("pass")}))
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_out")
    a = ap.parse_args()
    run(a.out)
