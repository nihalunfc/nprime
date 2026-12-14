"""Study TT, test TT1: search for a violation of the sharp counting ceiling
N_T <= F0 + sqrt(Sigma / 4 pi) (conjecture C2' of TIME_THEORY.md).

(a) grid: 3-state rings (= complete 3-state graphs) with all six rates on {0.1, 0.3, 1, 3, 10},
    current on every edge ("all") or on edge 0 -> 1 only ("one"); 4-state rings on {0.1, 1, 10}
    (amendment 1); lengths T in {0.5, 1, 2, 5, 10, 20, 50}; readouts K and (state, K).
    Screening at M = 120 time points; every case with margin < 0.005 is recomputed at M = 480 with
    a doubled K window.
(b) adversarial Nelder-Mead climbs on random 3-5 state graphs, two objectives.
(c) boundary probe: non-steady starts with Sigma counted in full.

Run: python -m nprime.tt1_ceiling --out DIR [--quick] [--procs 3]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from .tt_common import F0, ceiling, counter_NT, stationary

TS = [0.5, 1, 2, 5, 10, 20, 50]
FULL = [False]


def ring_W(d, fw, bw):
    W = np.zeros((d, d))
    for i in range(d):
        j = (i + 1) % d
        W[i, j] = fw[i]
        W[j, i] = bw[i]
    return W


def ring_C(d, mode):
    C = np.zeros((d, d), int)
    edges = range(d) if mode == "all" else [0]
    for i in edges:
        j = (i + 1) % d
        C[i, j] = 1
        C[j, i] = -1
    return C


def canonical(rates, d):
    """Rotation class representative of a ring's (fw, bw) tuple (for mode 'all')."""
    fw, bw = rates[:d], rates[d:]
    best = None
    for r in range(d):
        key = tuple(fw[r:] + fw[:r]) + tuple(bw[r:] + bw[:r])
        best = key if best is None or key < best else best
    return best


def eval_case(args):
    d, rates, mode, T, ro, M, Kpad = args
    W = ring_W(d, rates[:d], rates[d:])
    C = ring_C(d, mode)
    NT, S = counter_NT(W, C, T, M=M, readout=ro, Kpad=Kpad)
    return dict(d=d, rates=list(rates), mode=mode, T=T, readout=ro, NT=NT, Sigma=S,
                margin=ceiling(S) - NT,
                share=(4 * math.pi * (NT - F0) ** 2 / S) if (NT > F0 and S > 1e-12) else 0.0)


def grid_cases(quick=False):
    cases = []
    vals3 = [0.1, 0.3, 1, 3, 10] if not quick else [0.1, 1, 10]
    vals4 = [0.1, 1, 10] if not quick else [1, 10]
    Ts = TS if not quick else [1, 10]
    for d, vals in ((3, vals3), (4, vals4)):
        seen = set()
        for rates in itertools.product(vals, repeat=2 * d):
            for mode in ("all", "one"):
                key = (canonical(list(rates), d) if mode == "all" else tuple(rates), mode)
                if key in seen:
                    continue
                seen.add(key)
                for T in Ts:
                    if max(rates) * T > 100:  # N_T depends on W*T only; covered by slower rates
                        continue
                    for ro in ("K", "xK"):
                        cases.append((d, tuple(rates), mode, T, ro, 120, 1.0))
    return cases


def rand_graph(rng, d):
    W = np.zeros((d, d)); C = np.zeros((d, d), int)
    for i in range(d):
        for j in range(i + 1, d):
            if j == i + 1 or rng.random() < 0.6:
                W[i, j] = math.exp(rng.normal(0, 1)); W[j, i] = math.exp(rng.normal(0, 1))
                c = int(rng.integers(-1, 2)) if j != i + 1 else 1
                C[i, j] = c; C[j, i] = -c
    return W, C


def climb(args):
    seed, objective, quick = args
    rng = np.random.default_rng(seed)
    d = int(rng.integers(3, 6))
    W0, C = rand_graph(rng, d)
    mask = W0 > 0
    T = float(rng.choice([0.5, 2, 8, 32]))
    ro = "xK" if seed % 2 else "K"

    def unpack(x):
        W = np.zeros_like(W0)
        W[mask] = np.exp(np.clip(x, -4, 3))
        return W

    def f(x):
        W = unpack(x)
        Tm = min(T, 500 / W.sum(1).max())
        NT, S = counter_NT(W, C, Tm, M=100, readout=ro)
        if objective == "margin":
            return ceiling(S) - NT
        return -(4 * math.pi * (NT - F0) ** 2 / S if NT > F0 and S > 1e-9 else 0.0)

    x0 = np.log(W0[mask])
    res = minimize(f, x0, method="Nelder-Mead",
                   options=dict(maxfev=40 if quick else (400 if FULL[0] else 150), xatol=1e-3, fatol=1e-6))
    W = unpack(res.x)
    Tm = min(T, 500 / W.sum(1).max())
    NT, S = counter_NT(W, C, Tm, M=400, readout=ro, Kpad=2.0)
    return dict(seed=seed, objective=objective, d=d, T=Tm, readout=ro, NT=NT, Sigma=S,
                margin=ceiling(S) - NT,
                share=(4 * math.pi * (NT - F0) ** 2 / S) if NT > F0 and S > 1e-12 else 0.0,
                rates=W.round(5).tolist(), currents=C.tolist())


def nonsteady(args):
    seed, quick = args
    rng = np.random.default_rng(seed)
    d = int(rng.integers(3, 6))
    W, C = rand_graph(rng, d)
    p0 = rng.dirichlet(np.full(d, 0.3))
    T = float(rng.choice([0.5, 2, 8, 32]))
    T = min(T, 500 / W.sum(1).max())
    ro = "xK" if seed % 2 else "K"
    NT, S = counter_NT(W, C, T, M=200, readout=ro, p0=p0)
    return dict(seed=seed, d=d, T=T, readout=ro, NT=NT, Sigma=S, margin=ceiling(S) - NT)


def run(out, quick=False, procs=3, log=print, full=False):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {"test": "TT1 sharp counting ceiling", "F0": F0}
    cases = grid_cases(quick)
    full_grid = full
    full = len(cases)
    rs = np.random.default_rng(2026)
    pick = rs.choice(full, size=min(full, 400 if quick else 20000), replace=False) if not full_grid else np.arange(full)  # amendments 4, 5
    cases = [cases[i] for i in sorted(pick)]
    log(f"TT1 grid: {len(cases)} of {full} cases (seeded sample)")
    with Pool(procs) as pool:
        res = []
        for i, r in enumerate(pool.imap(eval_case, cases, chunksize=16)):
            res.append(r)
            if (i + 1) % 2000 == 0:
                log(f"  {i + 1} screened ({time.time()-t0:.0f}s)")
        log(f"  screened in {time.time()-t0:.0f}s")
        close = [c for c, r in zip(cases, res) if r["margin"] < 0.005]
        log(f"  {len(close)} cases with margin < 0.005 to recheck")
        rech = pool.map(eval_case, [c[:5] + (480, 2.0) for c in close], chunksize=4)
        log(f"  rechecked {len(rech)} close cases")
        seeds = range(8 if quick else (200 if full_grid else 60))
        climbs = pool.map(climb, [(s, "margin" if s % 2 == 0 else "share", quick) for s in seeds])
        log(f"  climbs done {time.time()-t0:.0f}s")
        ns = pool.map(nonsteady, [(1000 + s, quick) for s in range(30 if quick else (400 if full_grid else 300))])
    grid_min = min(res, key=lambda r: r["margin"])
    R["grid"] = dict(n=len(res), n_registered_grid=full, min_margin=grid_min["margin"], worst=grid_min,
                     max_share=max(r["share"] for r in res),
                     max_share_case=max(res, key=lambda r: r["share"]),
                     violations_screen=int(sum(r["margin"] < 0 for r in res)),
                     rechecked=len(rech),
                     violations_confirmed=int(sum(r["margin"] < -1e-6 for r in rech)),
                     recheck_min_margin=min((r["margin"] for r in rech), default=None))
    # margins by Sigma band (how tight the ceiling is away from Sigma -> 0)
    bands = {}
    for lo in (0, 1, 5, 20, 100):
        sel = [r for r in res if r["Sigma"] >= lo]
        if sel:
            bands[f"Sigma>={lo}"] = min(r["margin"] for r in sel)
    R["grid"]["min_margin_by_Sigma"] = bands
    R["climbs"] = climbs
    R["climbs_min_margin"] = min(c["margin"] for c in climbs)
    R["climbs_max_share"] = max(c["share"] for c in climbs)
    R["climbs_violations"] = int(sum(c["margin"] < -1e-6 for c in climbs))
    R["nonsteady"] = dict(n=len(ns), violations=int(sum(r["margin"] < -1e-6 for r in ns)),
                          min_margin=min(r["margin"] for r in ns),
                          worst=min(ns, key=lambda r: r["margin"]))
    R["H1a_pass"] = R["grid"]["violations_confirmed"] == 0 and R["climbs_violations"] == 0
    R["H1b_pass"] = max(R["grid"]["max_share"], R["climbs_max_share"]) < 1
    R["H1c_pass"] = R["nonsteady"]["violations"] == 0
    R["seconds"] = time.time() - t0
    with open(os.path.join(out, "TT1_ceiling.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    log(json.dumps({k: R[k] for k in ("H1a_pass", "H1b_pass", "H1c_pass", "climbs_min_margin",
                                       "climbs_max_share")}, default=float))
    log(json.dumps(R["grid"]["min_margin_by_Sigma"]))
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--full", action="store_true", help="whole registered grid, 200 climbs (amendment 5)")
    a = ap.parse_args()
    FULL[0] = a.full
    run(a.out, a.quick, a.procs, full=a.full)
