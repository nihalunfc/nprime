"""Study IC: does inertia let a clock beat the counting ceiling, and by how much?

Overdamped counters obey J^2/D <= sigma (TUR), i.e. N_T -> sqrt(R Sigma/4pi) with R = J^2/(D sigma) <= 1.
A resonator beats this by 2Q (row C2''). Here the standard inertial clock, a Brownian particle with mass m
in a tilted washboard V(x) = -V0 cos x - F x (friction gamma = 1, k_B T = 1), is simulated across mass and
tilt. sigma = F J (all work is dissipated in the steady state). Output: the TUR ratio R(m, F), where
inertia pushes R above 1, and which inertial number controls the excess: Q0 = sqrt(m V0)/gamma (quality
of the well oscillation) or Qrun = m J / gamma (ballistic memory of the running state).
Run: python -m nprime.inertial_ceiling --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np


def run(args):
    m, F, V0, seed, Tsim, npart = args
    rng = np.random.default_rng(seed)
    dt = 0.002 if m < 0.05 else 0.005
    nsteps = int(Tsim / dt)
    x = np.zeros(npart); v = np.zeros(npart)
    burn = nsteps // 5
    x0 = None
    if m == 0:
        s = math.sqrt(2 * dt)
        for k in range(nsteps):
            x += (-V0 * np.sin(x) + F) * dt + s * rng.standard_normal(npart)
            if k == burn: x0 = x.copy()
    else:
        s = math.sqrt(2 * dt) / m
        for k in range(nsteps):
            v += ((-V0 * np.sin(x) + F) / m - v / m) * dt + s * rng.standard_normal(npart)
            x += v * dt
            if k == burn: x0 = x.copy()
    T = (nsteps - burn) * dt
    d = x - x0
    J = d.mean() / T; D = d.var() / (2 * T)
    sigma = F * J
    R = J * J / (D * sigma) if D > 0 and sigma > 0 else float("nan")
    # standard error of R from block bootstrap over particles
    bs = []
    for b in range(40):
        i = rng.integers(0, npart, npart); dd = d[i]
        Jb = dd.mean() / T; Db = dd.var() / (2 * T)
        bs.append(Jb * Jb / (Db * F * Jb))
    return dict(m=m, F=F, V0=V0, J=J, D=D, sigma=sigma, R=R, R_se=float(np.std(bs)),
                Q0=math.sqrt(m * V0), Qrun=m * J, T=T, particles=npart)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    V0 = 3.0
    ms = [0.0, 0.25, 1.0, 4.0] if a.quick else [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    Fs = [1.0, 2.0, 3.0, 4.5] if a.quick else [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5, 6.0, 9.0]
    Tsim = 200 if a.quick else 400
    jobs = [(m, F, V0, 1000 + i, Tsim, 2000) for i, (m, F) in enumerate((m, F) for m in ms for F in Fs)]
    t0 = time.time()
    with Pool(int(os.environ.get("IC_PROCS", "4"))) as p:
        rows = p.map(run, jobs)
    over = [r for r in rows if r["R"] - 2 * r["R_se"] > 1]
    best = max(rows, key=lambda r: r["R"])
    out = dict(study="IC", V0=V0, rows=rows, seconds=round(time.time() - t0, 1),
               overdamped_max_R=max(r["R"] for r in rows if r["m"] == 0),
               cases_above_ceiling=len(over), max_R=best["R"], max_R_at=dict(m=best["m"], F=best["F"]))
    # which inertial number orders the excess? rank correlations over the inertial cases
    from scipy.stats import spearmanr
    inn = [r for r in rows if r["m"] > 0]
    out["spearman_R_vs_Q0"] = float(spearmanr([r["Q0"] for r in inn], [r["R"] for r in inn])[0])
    out["spearman_R_vs_Qrun"] = float(spearmanr([r["Qrun"] for r in inn], [r["R"] for r in inn])[0])
    json.dump(out, open(os.path.join(a.out, "IC_inertial_ceiling.json"), "w"), indent=1, default=float)
    for r in rows:
        print("m %.2f F %.1f J %.3f D %.3f R %.3f +- %.3f Q0 %.2f Qrun %.2f" % (r["m"], r["F"], r["J"], r["D"], r["R"], r["R_se"], r["Q0"], r["Qrun"]))
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
