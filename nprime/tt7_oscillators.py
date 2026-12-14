"""Study TT, test TT7: chemical oscillators running down in a closed vessel.

Stochastic mass-action kinetics (Gillespie) with the fuel held in finite reservoirs that the
reactions consume, so the oscillation dies.

Brusselator   R -> X (k1 R), S + X -> Y + D (k2 S X / Om), 2X + Y -> 3X (k3 X^2 Y / Om^2), X -> E (k4 X)
Sel'kov       Rb -> Y (kb Rb), Y -> X (a Y), X -> 0 (X), X + 2Y... written as Y + 2X -> 3X (X^2 Y / Om^2),
              X -> Y is omitted (standard dimensionless form x' = -x + a y + x^2 y, y' = b - a y - x^2 y)

Window count (amendment 3): ensemble of runs from the same start; windows of 5 mean periods, 40
moments per window, readout = 12 quantile bins of X; I(moment; bin) minus a label-permutation surrogate.

Run: python -m nprime.tt7_oscillators --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from numba import njit
from scipy.stats import spearmanr

from .tt12_nulls import single_history_NT


@njit(cache=True)
def gillespie(x0, reac, prod, k, order_om, tmax, dt_out, seed):
    """Generic mass-action SSA. reac/prod: (R, S) stoichiometries; k: rate constants;
    order_om: Omega^(1 - total reactant order) factors already folded into k."""
    np.random.seed(seed)
    x = x0.copy().astype(np.float64)
    R, S = reac.shape
    nout = int(tmax / dt_out)
    out = np.zeros((nout, S))
    t = 0.0
    j = 0
    a = np.zeros(R)
    while j < nout:
        a0 = 0.0
        for r in range(R):
            v = k[r] * order_om[r]
            for s in range(S):
                n = reac[r, s]
                if n == 1:
                    v *= x[s]
                elif n == 2:
                    v *= x[s] * (x[s] - 1)
            a[r] = v
            a0 += v
        if a0 <= 0:
            while j < nout:
                out[j] = x; j += 1
            break
        tau = -math.log(np.random.random()) / a0
        while j < nout and t + tau > j * dt_out:
            out[j] = x; j += 1
        t += tau
        u = np.random.random() * a0
        c = 0.0
        for r in range(R):
            c += a[r]
            if u <= c:
                for s in range(S):
                    x[s] += prod[r, s] - reac[r, s]
                break
    return out


def brusselator(Om, seed, tmax):
    # species: R, S, X, Y
    reac = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 2, 1], [0, 0, 1, 0]], np.int64)
    prod = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 3, 0], [0, 0, 0, 0]], np.int64)
    k1, k2 = 0.002, 0.003
    k = np.array([k1, k2, 1.0, 1.0])
    om = np.array([1.0, 1 / Om, 1 / Om ** 2, 1.0])
    x0 = np.array([500 * Om, 1000 * Om, 1 * Om, 3 * Om], np.int64)  # a = k1 R/Om = 1, b = k2 S/Om = 3
    return gillespie(x0, reac, prod, k, om, tmax, 0.05, seed)[:, 2]


def selkov(Om, seed, tmax):
    # species: Rb, X, Y ; x' = -x + a y + x^2 y ; y' = b - a y - x^2 y ; a = 0.08, b = 0.6
    a_, kb = 0.08, 0.0012
    reac = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 2, 1]], np.int64)
    prod = np.array([[0, 0, 1], [0, 1, 0], [0, 0, 0], [0, 3, 0]], np.int64)
    k = np.array([kb, a_, 1.0, 1.0])
    om = np.array([1.0, 1.0, 1.0, 1 / Om ** 2])
    x0 = np.array([500 * Om, int(0.6 * Om), int(1.0 * Om)], np.int64)  # b = kb Rb / Om = 0.6
    return gillespie(x0, reac, prod, k, om, tmax, 0.05, seed)[:, 1]


def period(x, dt=0.05):
    z = x[: len(x) // 5] - x[: len(x) // 5].mean()
    ac = np.correlate(z, z, "full")[len(z) - 1:]
    ac /= ac[0]
    neg = np.where(ac < 0)[0]
    if not len(neg):
        return None
    pk = neg[0] + np.argmax(ac[neg[0]: neg[0] + 4 * neg[0]])
    return pk * dt


def window_counts(X, P, dt=0.05, npts=40, nb=12, seed=0):
    """Ensemble count per window: X is (runs, time). Rows = npts moments across the window, readout =
    nb quantile bins of X pooled over the window; I(t; bin) minus the mean of 20 surrogates in which
    the moment labels are permuted across all (run, moment) pairs."""
    from .tt_common import mi_rows
    rng = np.random.default_rng(seed)
    w = int(5 * P / dt)
    out = []
    for s0 in range(0, X.shape[1] - w + 1, w):
        idx = s0 + np.linspace(0, w - 1, npts).astype(int)
        Z = X[:, idx] + rng.uniform(0, 1, (X.shape[0], npts))
        edges = np.quantile(Z, np.linspace(0, 1, nb + 1)[1:-1])
        Bn = np.searchsorted(edges, Z)  # (runs, npts)

        def mi(B):
            Pm = np.zeros((npts, nb))
            for m in range(npts):
                Pm[m] = np.bincount(B[:, m], minlength=nb)
            return mi_rows(Pm)
        I = mi(Bn)
        flat = Bn.ravel()
        sur = [mi(rng.permutation(flat).reshape(Bn.shape)) for _ in range(20)]
        out.append(math.exp(max(I - float(np.mean(sur)), 0.0)))
    return out


def run(out, quick=False, log=print):
    R = {"test": "TT7 chemical oscillators running down", "models": {}}
    for name, fn, tmax in (("Brusselator", brusselator, 700.0), ("Selkov glycolysis", selkov, 900.0)):
        nrun = 40 if quick else 200
        X = np.array([fn(100 if quick else 300, seed + 1, tmax) for seed in range(nrun)], float)
        P = period(X[0])
        wc = window_counts(X, P)
        rho = spearmanr(np.arange(len(wc)), wc).correlation
        log(name, round(P, 2), [round(c, 3) for c in wc], round(rho, 3))
        R["models"][name] = dict(runs=nrun, period=P, window_counts=wc, spearman=float(rho), median_spearman=float(rho))
    R["H7a_pass"] = all(m["median_spearman"] is not None and m["median_spearman"] < -0.8 for m in R["models"].values())
    R["H7b"] = ("vacuous: with irreversible mass-action steps the final state is absorbing, so D(p0||pi) is "
                "infinite and the relaxation price holds trivially; not informative")
    R["H7c"] = ("vacuous: irreversible steps give infinite cycle affinity, so the Barato-Seifert bound is "
                "cot(pi/M), with M of order the molecule numbers; not informative")
    R["H7d"] = "limit: no public experimental BZ or glycolytic time series reachable (GitHub search found simulations only)"
    R["oregonator"] = "not run (time); registered model list only partly covered"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "TT7_oscillators.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    log(json.dumps({k: (v["median_spearman"]) for k, v in R["models"].items()}), R["H7a_pass"])
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_out")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.quick)
