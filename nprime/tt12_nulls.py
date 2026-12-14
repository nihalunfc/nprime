"""Study TT, test TT12: equilibrium and stationary nulls.

H12a  exact: a stationary chain read at the present instant has N_T = 1 (500 random chains,
      reversible and driven; p_t = pi for all t).
H12b  single finite histories (Ising 16 x 16 at T = 3, magnetisation; harmonic-trap Langevin):
      N_T from the history cut into B = 10 blocks, readout = 8 quantile bins of the present value,
      I(block; bin) minus the mean over 200 circular-shift surrogates (same law under stationarity).
H12c  the same estimator on the DeepCalib trap recordings (Argun et al., Appl. Phys. Rev. 7,
      041404, 2020): harmonic trap, double well, fixed low/high stiffness, rotational NESS (x only).
H12d  readout with history (displacement from the start), ensemble over starts: free diffusion
      tends to F0 = 1.142, a trap tends to 1 (Gaussian quadrature).

Run: python -m nprime.tt12_nulls --out DIR [--data DIR_WITH_MAT_FILES]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import urllib.request

import numpy as np
from numba import njit
from scipy.io import loadmat
from scipy.linalg import expm

from .tt_common import mi_rows, stationary
from .tt4_relativity import nt_of_taus  # noqa: F401  (same quadrature family)

DEEPCALIB = "https://raw.githubusercontent.com/softmatterlab/DeepCalib/master/"


def block_mi(z, B=10, nb=8):
    n = len(z) // B * B
    z = z[:n]
    edges = np.quantile(z, np.linspace(0, 1, nb + 1)[1:-1])
    b = np.searchsorted(edges, z)
    blk = np.repeat(np.arange(B), n // B)
    P = np.zeros((B, nb))
    np.add.at(P, (blk, b), 1)
    return mi_rows(P)


def single_history_NT(z, B=10, nb=8, nsur=200, seed=0):
    z = np.asarray(z, float).ravel()
    rng = np.random.default_rng(seed)
    I = block_mi(z, B, nb)
    sur = np.array([block_mi(np.roll(z, int(rng.integers(len(z) // 10, len(z) - len(z) // 10))), B, nb)
                    for _ in range(nsur)])
    return dict(n=len(z), I_raw=I, I_sur_mean=float(sur.mean()), I_sur_95=float(np.percentile(sur, 95)),
                NT_corrected=math.exp(I - sur.mean()), p_value=float((sur >= I).mean()))


@njit(cache=True)
def ising_mag(L, T, sweeps, seed):
    np.random.seed(seed)
    s = np.ones((L, L), np.int64)
    for i in range(L):
        for j in range(L):
            s[i, j] = 1 if np.random.random() < 0.5 else -1
    out = np.empty(sweeps)
    for sw in range(sweeps + 2000):
        for _ in range(L * L):
            i = np.random.randint(L); j = np.random.randint(L)
            h = s[(i + 1) % L, j] + s[(i - 1) % L, j] + s[i, (j + 1) % L] + s[i, (j - 1) % L]
            dE = 2 * s[i, j] * h
            if dE <= 0 or np.random.random() < np.exp(-dE / T):
                s[i, j] = -s[i, j]
        if sw >= 2000:
            out[sw - 2000] = s.sum() / (L * L)
    return out


def ou(n, a=0.98, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n) * math.sqrt(1 - a * a)
    x = np.empty(n); x[0] = rng.normal()
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def gauss_count(var_fn, T, M=4000, nx=8000):
    t = (np.arange(M) + 0.5) * T / M
    sd = np.sqrt(var_fn(t))
    x = np.linspace(-8 * sd.max(), 8 * sd.max(), nx); dx = x[1] - x[0]
    mix = np.zeros(nx)
    for s in sd:
        mix += np.exp(-0.5 * (x / s) ** 2) / (s * math.sqrt(2 * math.pi))
    mix /= M
    m = mix > 0
    H = float(-(mix[m] * np.log(mix[m])).sum() * dx)
    return math.exp(H - float(np.mean(0.5 * np.log(2 * math.pi * math.e * sd ** 2))))


def fetch(i, data):
    os.makedirs(data, exist_ok=True)
    p = os.path.join(data, f"Data_Example{i}b.mat")
    if not os.path.exists(p):
        urllib.request.urlretrieve(DEEPCALIB + f"Data_Example{i}b.mat", p)
    return loadmat(p)


def run(out, data, log=print, seed=51):
    rng = np.random.default_rng(seed)
    R = {"test": "TT12 equilibrium and stationary nulls"}
    # H12a
    worst = 0.0
    for k in range(500):
        d = int(rng.integers(2, 7))
        W = np.exp(rng.normal(0, 1, (d, d))); np.fill_diagonal(W, 0)
        if k % 2:  # reversible
            pi0 = rng.dirichlet(np.ones(d)); S = (W + W.T) / 2
            W = S * np.sqrt(pi0[None, :] / pi0[:, None])
        pi = stationary(W)
        L = W.T.copy(); np.fill_diagonal(L, 0); L -= np.diag(W.sum(1))
        E = expm(L * 0.37)
        rows, p = [], pi.copy()
        for _ in range(100):
            rows.append(p); p = E @ p
        worst = max(worst, mi_rows(np.array(rows)))
    R["H12a"] = dict(max_lnNT=worst)
    R["H12a_pass"] = worst < 1e-10
    # H12b
    sims = {"Ising 16x16 T=3 (magnetisation)": ising_mag(16, 3.0, 100000, 7), "OU / harmonic trap (Langevin)": ou(1_000_000)}
    R["H12b"] = {k: single_history_NT(v) for k, v in sims.items()}
    R["H12b_pass"] = all(0.99 <= v["NT_corrected"] <= 1.01 for v in R["H12b"].values())
    log(json.dumps(R["H12b"], indent=0))
    # H12c
    d1, d2, d3, d4 = (fetch(i, data) for i in (1, 2, 3, 4))
    sets = {"harmonic trap (1b)": d1["x"], "double well trace 1 (2b)": d2["x"][0], "double well trace 2 (2b)": d2["x"][1],
            "fixed low stiffness (4b)": d4["x_klow"], "fixed high stiffness (4b)": d4["x_khigh"],
            "rotational NESS, x (3b)": d3["x"]}
    R["H12c"] = {k: single_history_NT(v) for k, v in sets.items()}
    R["H12c_pass"] = all(v["NT_corrected"] <= 1.01 for v in R["H12c"].values())
    log(json.dumps(R["H12c"], indent=0))
    # H12d
    free = [gauss_count(lambda t: 2 * t, T) for T in (10.0, 1000.0)]
    trap = [gauss_count(lambda t: 1 - np.exp(-2 * t), T) for T in (0.3, 3.0, 30.0, 300.0)]
    R["H12d"] = dict(free_diffusion=free, trap_T_over_tau=[0.3, 3, 30, 300], trap=trap)
    R["H12d_pass"] = all(abs(f - 1.14218) < 0.003 for f in free) and trap[-1] < trap[1] and trap[-1] < 1.142
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "TT12_nulls.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    log(json.dumps({k: R[k] for k in R if k.endswith("pass")}), R["H12d"])
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_out")
    ap.add_argument("--data", default="tt_data")
    a = ap.parse_args()
    run(a.out, a.data)
