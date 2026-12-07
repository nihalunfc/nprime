"""Navier-Stokes blow-up probe: analysis helpers (no solver code here)."""
from __future__ import annotations
import numpy as np


def fit_blowup(t, w, ell, frac=0.35, wmin_ratio=1.5):
    """Fit w ~ A (T-t)^-c_w and ell ~ B (T-t)^c_l on the late part of a run.
    T is chosen by grid search to make both log-log fits straightest.
    Returns dict(T, c_w, c_l, gamma=c_l/c_w, margin=2*c_l-c_w, r2_w, r2_l, n).
    Viscosity is negligible near T iff 2 c_l < c_w (gamma < 1/2): the viscous term
    nu w_xx / (w H w) scales like nu (T-t)^(c_w - 2 c_l)."""
    t, w, ell = map(np.asarray, (t, w, ell))
    ok = np.isfinite(w) & np.isfinite(ell) & (w > 0) & (ell > 0)
    t, w, ell = t[ok], w[ok], ell[ok]
    if len(t) < 10:
        return None
    t0 = t[-1] - frac * (t[-1] - t[0])
    sel = (t >= t0) & (w >= wmin_ratio * w[t >= t0].min())
    if sel.sum() < 6:
        sel = t >= t0
    ts, ws, ls = t[sel], w[sel], ell[sel]
    span = t[-1] - ts[0]
    best = None
    for T in t[-1] + span * np.geomspace(1e-3, 3.0, 400):
        x = np.log(T - ts)
        cw = np.polyfit(x, np.log(ws), 1, full=True)
        cl = np.polyfit(x, np.log(ls), 1, full=True)
        res = (cw[1][0] if len(cw[1]) else 0) / max(np.var(np.log(ws)) * len(x), 1e-30) + \
              (cl[1][0] if len(cl[1]) else 0) / max(np.var(np.log(ls)) * len(x), 1e-30)
        if best is None or res < best[0]:
            best = (res, T, -cw[0][0], cl[0][0])
    res, T, c_w, c_l = best
    return dict(T=float(T), c_w=float(c_w), c_l=float(c_l), gamma=float(c_l / c_w) if c_w > 0 else np.nan,
                margin=float(2 * c_l - c_w), r2=float(1 - res / 2), n=int(sel.sum()),
                w_range=[float(ws.min()), float(ws.max())], ell_range=[float(ls.min()), float(ls.max())])


def predicted_arrest_exponent(gamma):
    """If a viscous run follows the inviscid self-similar collapse until
    nu (T-t)^(c_w - 2 c_l) ~ 1, the peak w scales as nu^(-q), q = c_w/(2 c_l - c_w)
    = 1/(2 gamma - 1) (gamma = c_l/c_w > 1/2)."""
    return 1.0 / (2 * gamma - 1) if gamma > 0.5 else np.inf


def fit_power(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    p = np.polyfit(x, y, 1)
    r = y - np.polyval(p, x)
    r2 = 1 - (r ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30)
    return float(p[0]), float(np.exp(p[1])), float(r2)


def delta_from_spectra(t, spec, kmax, tmin=1.0):
    """Analyticity-strip width from shell spectra: log E(k) = A - 2 delta k fitted on
    0.5 kmax <= k <= 0.9 kmax (far dissipation range). Returns (delta(t), t) for t > tmin."""
    spec = np.asarray(spec, float); k = np.arange(spec.shape[1])
    sel = (k >= 0.5 * kmax) & (k <= 0.9 * kmax)
    out = np.array([-np.polyfit(k[sel], np.log(np.maximum(r[sel], 1e-300)), 1)[0] / 2 for r in spec])
    m = np.asarray(t) > tmin
    return out[m], np.asarray(t)[m]
