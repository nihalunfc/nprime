"""Study K2, theory: the quantity of time held by a dated archive.

A chronology reads an age  t_hat = t + e(t)  from depth, with e Gaussian of standard deviation
sigma(t). The true year t is uniform on {1, ..., T}. The quantity of time of the archive is
N_T(T) = exp I(t; round(t_hat)), computed here exactly on integer years (the discretised
Gaussian channel), so it is correct both when sigma << 1 yr (every year distinct, N_T -> T) and
when sigma >> 1 yr.

Closed forms (continuous limit, sigma >> 1 yr, edge effects neglected), checked by the tests:

* R, indexed record, sigma constant:      N_T = T / (sqrt(2 pi e) sigma)        (linear, law L2)
* C, counted layers, sigma^2 = q t:       N_T = sqrt(T / (2 pi q))              (square root, law L1)
* S, systematic rate error, sigma = c t:  N_T = sqrt(e / 2 pi) / c  = 0.658/c   (ceiling)
* H, general power law sigma = c t^H:     N_T = e^H T^(1-H) / (sqrt(2 pi e) c)  (R: H=0, C: H=1/2, S: H=1)

C is the case of a layer count: a missed or doubled layer shifts every older age by one year,
so independent miscounts add up as a random walk. S is the case of a rate bias (a fixed fraction
of layers missed everywhere). Derivation of C: I = h(t_hat) - E h(t_hat | t) with
h(t_hat) ~ ln T and E[1/2 ln(2 pi e q t)] = 1/2 ln(2 pi e q) + 1/2 (ln T - 1).
"""
from __future__ import annotations

import math

import numpy as np

SQ2PIE = math.sqrt(2 * math.pi * math.e)
CEIL_S = math.sqrt(math.e / (2 * math.pi))  # 0.6577...


def _disc_gauss(mu_frac: float, sigma: float, half: int) -> np.ndarray:
    """Probabilities of round(mu_frac + sigma Z) on offsets -half..half (mu_frac in [0,1))."""
    from scipy.special import ndtr
    k = np.arange(-half, half + 1, dtype=float)
    if sigma <= 1e-9:
        p = np.zeros_like(k)
        p[half + int(round(mu_frac))] = 1.0
        return p
    hi = ndtr((k + 0.5 - mu_frac) / sigma)
    lo = ndtr((k - 0.5 - mu_frac) / sigma)
    p = hi - lo
    return p / p.sum()


def h_disc(sigma: float) -> float:
    """Entropy (nats) of round(sigma Z) for an integer-centred Gaussian."""
    if sigma < 1e-9:
        return 0.0
    if sigma > 8:
        return 0.5 * math.log(2 * math.pi * math.e * sigma * sigma)
    half = int(12 * sigma) + 2
    p = _disc_gauss(0.0, sigma, half)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def time_count(T: int, sigma_fn, bias_fn=None, stride_frac: float = 0.1) -> float:
    """ln N_T = I(t; round(t + bias(t) + sigma(t) Z)) for t uniform on 1..T (exact on integers).

    Years with sigma >= 10 are represented by a sub-grid of stride ~stride_frac*sigma (the output
    distribution is smooth on that scale); smaller sigma uses every year.
    """
    t_all = np.arange(1, T + 1, dtype=float)
    sig = np.asarray(sigma_fn(t_all), dtype=float) * np.ones(T)
    bias = np.zeros(T) if bias_fn is None else np.asarray(bias_fn(t_all), dtype=float) * np.ones(T)
    pad = int(8 * sig.max()) + 4
    lo_edge = -pad
    p_out = np.zeros(T + 2 * pad + 2)
    # conditional entropy
    hcond = 0.0
    cache: dict[float, float] = {}
    i = 0
    from scipy.special import ndtr
    while i < T:
        s = sig[i]
        step = 1 if s < 10 else max(1, int(stride_frac * s))
        j = min(T, i + step)
        w = (j - i) / T
        key = round(float(s), 3)
        if key not in cache:
            cache[key] = h_disc(s)
        hcond += w * cache[key]
        mu = t_all[i] + 0.5 * (step - 1) + bias[i]
        if s < 1e-9:
            k = int(round(mu)) - lo_edge
            p_out[k] += w
        else:
            half = int(8 * s) + 2
            c = int(math.floor(mu))
            k = np.arange(c - half, c + half + 1)
            pr = ndtr((k + 0.5 - mu) / s) - ndtr((k - 0.5 - mu) / s)
            idx = k - lo_edge
            ok = (idx >= 0) & (idx < len(p_out))
            p_out[idx[ok]] += w * pr[ok] / pr.sum()
        i = j
    p = p_out[p_out > 0]
    p = p / p.sum()
    h_out = float(-(p * np.log(p)).sum())
    return h_out - hcond


def closed_form(regime: str, T: float, par: float) -> float:
    if regime == "R":
        return T / (SQ2PIE * par)
    if regime == "C":
        return math.sqrt(T / (2 * math.pi * par))
    if regime == "S":
        return CEIL_S / par
    if regime.startswith("H"):
        c, H = par
        return math.exp(H) * T ** (1 - H) / (SQ2PIE * c)
    raise ValueError(regime)


def counted_with_anchors(T: int, q: float, spacing: int, s_anchor: float = 0.0) -> float:
    """ln N_T for a layer count reset at absolute anchors every `spacing` years (anchor error s)."""
    return time_count(T, lambda t: np.sqrt(q * (t % spacing) + s_anchor ** 2 + 1e-12))


def theory_table() -> dict:
    """Exact versus closed form for the three regimes and anchored counts."""
    out = {"R": [], "C": [], "S": [], "anchors": []}
    for sig in (5.0, 20.0):
        for T in (2000, 10000):
            ex = math.exp(time_count(T, lambda t, s=sig: s + 0 * t))
            out["R"].append({"sigma": sig, "T": T, "exact": ex, "closed": closed_form("R", T, sig)})
    for q in (0.01, 0.1):
        for T in (10000, 60000):
            ex = math.exp(time_count(T, lambda t, q=q: np.sqrt(q * t)))
            out["C"].append({"q": q, "T": T, "exact": ex, "closed": closed_form("C", T, q)})
    for c in (0.01, 0.04):
        for T in (10000, 60000):
            ex = math.exp(time_count(T, lambda t, c=c: c * t))
            out["S"].append({"c": c, "T": T, "exact": ex, "closed": closed_form("S", T, c)})
    out["H"] = []
    for H in (0.25, 0.75):
        for T in (10000, 60000):
            ex = math.exp(time_count(T, lambda t, H=H: 0.5 * t ** H))
            out["H"].append({"c": 0.5, "H": H, "T": T, "exact": ex, "closed": closed_form("H", T, (0.5, H))})
    for sp in (500, 2000, 60000):
        ex = math.exp(counted_with_anchors(60000, 0.05, sp, 1.0))
        out["anchors"].append({"q": 0.05, "spacing": sp, "T": 60000, "exact": ex})
    # small-sigma limit: every year distinct
    out["sharp"] = {"T": 1000, "sigma": 0.1, "exact": math.exp(time_count(1000, lambda t: 0.1 + 0 * t))}
    return out
