"""Controlled test of hypothesis H-E1 (``nprime he1``).

H-E1: in a crowd of different individuals, the size at which synchrony emerges is set by how
unevenly the differences are laid out (their discrepancy), not only by their spread.

Controlled design
-----------------
* System: mean-field Kuramoto, the same integrator as the emergence study (``emergence.kura_batch``).
* Spread held fixed by hand: every population's natural frequencies are mapped through the same
  Gaussian quantile function and then rescaled to sample mean 0 and sample standard deviation
  exactly 1. Two populations therefore differ only in *where* the frequencies sit.
* Layout set by hand: 13 layouts of the underlying uniform numbers u_i in (0, 1):
  i.i.d. random; block-jittered with block size b = N^alpha (alpha = 0.75, 0.5, 0.25, 0: a
  one-parameter family that moves the discrepancy exponent continuously from 1/2 to 1);
  evenly spaced quantiles; Weyl sequences frac(i*phi), frac(i*sqrt2); van der Corput base 2
  (the 1-D Sobol sequence) and base 3 (1-D Halton); frac(sqrt n); frac(sqrt p); frac(p*phi).
* Measurements per layout: the star-discrepancy exponent delta_D (D*_N ~ N^-delta_D); the decay
  exponent delta_r of the below-threshold order (r ~ N^-delta_r at fixed eps); the twin-test onset
  exponent nu_bar (N* ~ eps^-nu_bar, 2x criterion); and N* at fixed eps.
* Prediction under H-E1 (derived in the paper): the ordered twin sits at r_inf ~ eps^beta, the
  disordered twin at r ~ A eps^(-gamma/2) N^(-delta), so N* ~ eps^-(beta + gamma/2)/delta;
  with Kuramoto beta = 1/2, gamma = 1: nu_bar = 1/delta. If the disorder decays like the
  discrepancy (delta = delta_D), the layout alone predicts nu_bar.
"""
from __future__ import annotations

import math

import numpy as np

from . import emergence as E

PHI = E.GOLD
SQRT2 = math.sqrt(2.0) - 1.0

LAYOUTS = ("random", "block75", "block50", "block25", "stratified", "regular",
           "golden", "sqrt2", "vdc2", "vdc3", "sqrtn", "sqrtp", "pphi")
STOCHASTIC = {"random", "block75", "block50", "block25", "stratified"}

NAMES = {
    "random": "i.i.d. random", "block75": "block-jittered, b = N^0.75", "block50": "block-jittered, b = N^0.5",
    "block25": "block-jittered, b = N^0.25", "stratified": "stratified (one per cell)",
    "regular": "evenly spaced", "golden": "frac(i·φ)", "sqrt2": "frac(i·√2)", "vdc2": "van der Corput 2 (Sobol)",
    "vdc3": "van der Corput 3 (Halton)", "sqrtn": "frac(√n)", "sqrtp": "frac(√p)", "pphi": "frac(p·φ)",
}


def _vdc(n, base):
    out = np.zeros(n)
    for i in range(n):
        k, f, x = i + 1, 1.0 / base, 0.0
        while k:
            x += (k % base) * f
            k //= base
            f /= base
        out[i] = x
    return out


_PRIMES = None


def _primes(n):
    global _PRIMES
    if _PRIMES is None or len(_PRIMES) < n:
        from nprime.sieve import primes_between
        lim = max(1000, int(n * (math.log(n + 2) + math.log(math.log(n + 3)) + 3)))
        _PRIMES = primes_between(2, lim).astype(np.float64)
    return _PRIMES[:n]


def uniforms(n, scheme, rng):
    """The uniform numbers behind a layout, in (0, 1). Deterministic sequences get one random
    rotation (mod 1) per sample, which keeps their discrepancy and gives independent samples."""
    i = np.arange(1, n + 1, dtype=np.float64)
    if scheme == "random":
        return rng.random(n)
    if scheme.startswith("block") or scheme == "stratified":
        alpha = 0.0 if scheme == "stratified" else int(scheme[5:]) / 100
        b = max(1, int(round(n ** alpha)))
        cells = max(1, int(round(n / b)))
        cell = (np.arange(n) * cells) // n  # every cell holds n/cells points (to within one)
        return (cell + rng.random(n)) / cells
    if scheme == "regular":
        return (i - 0.5) / n
    shift = rng.random()
    if scheme == "golden":
        u = i * PHI
    elif scheme == "sqrt2":
        u = i * SQRT2
    elif scheme == "vdc2":
        u = _vdc(n, 2)
    elif scheme == "vdc3":
        u = _vdc(n, 3)
    elif scheme == "sqrtn":
        u = np.sqrt(i)
    elif scheme == "sqrtp":
        u = np.sqrt(_primes(n))
    elif scheme == "pphi":
        u = _primes(n) * PHI
    else:
        raise ValueError(scheme)
    return np.mod(u + shift, 1.0)


def frequencies(n, scheme, rng):
    u = np.clip(uniforms(n, scheme, rng), 0.5 / n, 1 - 0.5 / n)
    w = E._norm_ppf(u)
    w = w - w.mean()
    return w / w.std()  # spread fixed by hand: sample sd exactly 1


def discrepancy_exponent(scheme, Ns=(64, 256, 1024, 4096, 16384, 65536), reps=8, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for n in Ns:
        r = reps if (scheme in STOCHASTIC or scheme not in ("regular",)) else 1
        d.append(float(np.mean([E.star_discrepancy(uniforms(n, scheme, rng)) for _ in range(r)])))
    slope = -np.polyfit(np.log(Ns), np.log(d), 1)[0]
    return {"N": list(Ns), "D": d, "delta_D": float(slope)}


def run_layout(scheme, Ns, eps, T_burn, T_meas, budget, seed=0):
    Ks = np.sort(np.concatenate([E.KC * (1 - np.asarray(eps)), E.KC * (1 + np.asarray(eps))]))
    r = []
    for n in Ns:
        samples = int(np.clip(budget / n, 6 if scheme in STOCHASTIC else 4, 300 if scheme in STOCHASTIC else 40))
        row = []
        for j, K in enumerate(Ks):
            rng = np.random.default_rng(seed + 7919 * j + n)
            W = np.stack([frequencies(n, scheme, rng) for _ in range(samples)])
            TH = rng.uniform(0, 2 * np.pi, (samples, n))
            row.append(float(E.kura_batch(W, TH, K, 0.1, int(T_burn / 0.1), int(T_meas / 0.1)).mean()))
        r.append(row)
    return {"K": Ks.tolist(), "r": r}


def compute(quick=False, layouts=LAYOUTS, log=print):
    Ns = [12, 25, 50, 100] if quick else [12, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
    eps = np.logspace(-1.7, -0.3, 3 if quick else 8)
    T_burn, T_meas = (40.0, 30.0) if quick else (200.0, 100.0)
    budget = 2e3 if quick else 1.2e5
    res = {"N": Ns, "eps": eps.tolist(), "Kc": E.KC, "layouts": {}}
    for sc in layouts:
        log(f"he1: {sc}")
        out = run_layout(sc, Ns, eps, T_burn, T_meas, budget if sc in STOCHASTIC else budget / 6)
        out["discrepancy"] = discrepancy_exponent(sc, Ns=(64, 256, 1024) if quick else (64, 256, 1024, 4096, 16384, 65536))
        res["layouts"][sc] = out
    return res


def analyze(res, ratio=2.0, eps_mid_index=None):
    Ns, eps = res["N"], res["eps"]
    A = {"layouts": {}}
    j_mid = eps_mid_index if eps_mid_index is not None else len(eps) // 2
    for sc, d in res["layouts"].items():
        up, dn = E.split_sides(d["K"], d["r"], res["Kc"], eps, rel=True)
        ns = E.twin_crossing(Ns, eps, up, dn, ratio)
        fit = E.fit_power(eps, ns)
        # decay of the below-threshold (disordered) twin with N, at a middle eps, large-N half
        y = np.log(np.maximum(dn[:, j_mid], 1e-12))
        x = np.log(np.array(Ns, float))
        half = len(Ns) // 2
        delta_r = float(-np.polyfit(x[half:], y[half:], 1)[0])
        A["layouts"][sc] = {"name": NAMES.get(sc, sc), "nstar": ns, "fit": fit,
                            "delta_D": d["discrepancy"]["delta_D"], "delta_r": delta_r,
                            "pred_nu_from_delta_D": 1.0 / d["discrepancy"]["delta_D"],
                            "pred_nu_from_delta_r": 1.0 / delta_r if delta_r > 0 else None}
    # cross-layout tests
    rows = [(v["delta_D"], v["delta_r"], v["fit"]["nu_bar"] if v["fit"] else None, sc) for sc, v in A["layouts"].items()]
    good = [r for r in rows if r[2] is not None]
    if len(good) >= 3:
        dD = np.array([r[0] for r in good])
        dr = np.array([r[1] for r in good])
        nu = np.array([r[2] for r in good])
        A["corr_deltaD_deltar"] = float(np.corrcoef(dD, dr)[0, 1])
        A["corr_invdeltaD_nu"] = float(np.corrcoef(1 / dD, nu)[0, 1])
        A["corr_invdeltar_nu"] = float(np.corrcoef(1 / dr, nu)[0, 1])
        from scipy.stats import spearmanr
        A["spearman_deltaD_nu"] = float(spearmanr(dD, nu).statistic)
        A["mean_abs_err_nu_vs_1_over_deltaD"] = float(np.mean(np.abs(nu - 1 / dD)))
        A["mean_abs_err_nu_vs_1_over_deltar"] = float(np.mean(np.abs(nu - 1 / dr)))
    # onset size at a fixed eps relative to random
    jr = j_mid
    base = A["layouts"].get("random", {}).get("nstar", [None] * len(eps))[jr]
    A["eps_ref"] = eps[jr]
    A["nstar_ratio_vs_random"] = {sc: (base / v["nstar"][jr]) if (base and v["nstar"][jr]) else None
                                  for sc, v in A["layouts"].items()}
    return A
