"""Shapes study, follow-up runs: larger Ising chains for the E8 golden ratio, and a larger,
longer Lennard-Jones liquid for icosahedral order.

python -m nprime.shapes_more ising OUT   -> OUT/ising_big.json (chains to L = 24, k = 0 sector)
python -m nprime.shapes_more liquid OUT  -> OUT/liquid_big.json (N = 500, 4x the sweeps, 2 seeds)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

GOLD = (1 + 5 ** 0.5) / 2


def ising(out, Ls=(18, 20, 22, 24), hzs=(0.1, 0.15, 0.2, 0.3, 0.4)):
    from nprime.shapes_e8 import ising_k0_levels, _BASIS
    rows = []
    t0 = time.time()
    for L in Ls:
        for hz in hzs:
            w = ising_k0_levels(L, hz, k=5)
            g = (w - w[0])[1:]
            rows.append(dict(L=L, hz=hz, gaps=g.tolist(), m2_over_m1=float(g[1] / g[0])))
            print(f"L={L} hz={hz} m2/m1={g[1] / g[0]:.4f} ({time.time() - t0:.0f}s)", flush=True)
        _BASIS.clear()
        json.dump(dict(golden=GOLD, rows=rows), open(os.path.join(out, "ising_big.json"), "w"), indent=1)
    # converged estimate: change between the two largest L
    best = {}
    for hz in hzs:
        r = [x for x in rows if x["hz"] == hz]
        best[str(hz)] = dict(ratio=r[-1]["m2_over_m1"], L=r[-1]["L"],
                             change_from_previous_L=abs(r[-1]["m2_over_m1"] - r[-2]["m2_over_m1"]),
                             off_golden_pct=100 * (r[-1]["m2_over_m1"] / GOLD - 1))
    json.dump(dict(golden=GOLD, rows=rows, best=best), open(os.path.join(out, "ising_big.json"), "w"), indent=1)


def liquid(out, N=500, seeds=(0, 100000), eq=6000, prod=10000):
    from nprime import shapes_poly as sp
    Ts = [2.0, 1.5, 1.2, 1.0, 0.8, 0.7, 0.6, 0.5]
    runs = []
    for s in seeds:
        res, _ = sp.lj_liquid(N, Ts, eq, prod, lambda m: print(f"seed {s}:", m, flush=True), seed0=s)
        runs.append(dict(seed=s, rows=res))
        json.dump(dict(N=N, rho=0.95, sweeps_eq=eq, sweeps_prod=prod, runs=runs),
                  open(os.path.join(out, "liquid_big.json"), "w"), indent=1)


if __name__ == "__main__":
    what, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    (ising if what == "ising" else liquid)(out)
