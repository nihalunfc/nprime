"""Lehmer's totient problem study: runs every part and writes lehmer.json.

Parts
  bounds   rigorous lower bounds on omega(n) from cyclicity + the Euler index
           (three.run, numba) with an exact integer cross-check (exact.py)
  carm     every Carmichael number <= X (carmichael.py), checked against Pinch
  near     near-miss statistics of phi(n) | n-1 over them (nearmiss.py)
  model    heuristic models M and M' for the events D | c, calibrated on data
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from . import three, exact
from .carmichael import carmichael_upto, PINCH_COUNTS
from .nearmiss import stats
from ..sieve import primes_between


def log10_product_smallest(K: int, with3: bool, chunk: int = int(2e8)) -> float:
    """log10 of 3 * (K-1 smallest primes = 2 mod 3) if with3, else of the K
    smallest primes >= 5.  A lower bound for log10 n when omega(n) >= K
    (n odd, squarefree, cyclic; 3 | n forces the other primes = 2 mod 3)."""
    need = K - 1 if with3 else K
    tot = math.log10(3.0) if with3 else 0.0
    lo = 5
    while need > 0:
        ps = primes_between(lo, lo + chunk).astype(np.int64)
        ps = ps[ps % 3 == 2] if with3 else ps[ps % 3 != 0]
        take = ps[:need]
        tot += float(np.log10(take.astype(np.float64)).sum()) * (1 - 1e-12)
        need -= take.shape[0]
        lo += chunk
    return tot


def model_tables(S, cs=(1, 2, 3, 4, 6, 8, 12, 16, 24, 48, 96, 720, 5040)):
    rows = []
    for c in cs:
        obs = sum(1 for s in S if c % s["D"] == 0)
        pm = sum(math.gcd(s["phi_over_lam"], c) / s["phi_over_lam"] for s in S)
        pmp = 0.0
        for s in S:
            M = s["phi_over_lam"]
            E = s["E"]
            Mp = M // math.gcd(M, c)
            cnt = math.floor((E * M - 1e-9) / Mp) - M // Mp
            pmp += cnt / ((E - 1) * M)
        rows.append({"c": c, "observed": obs, "model_M": pm, "model_Mprime": pmp,
                     "z_Mprime": (obs - pmp) / math.sqrt(max(pmp, 1e-9))})
    return rows


def near_miss(X: int, carm=None):
    c = carm if carm is not None else carmichael_upto(X)
    S = [stats(int(n)) for n in c]
    counts = {k: int((c <= 10 ** k).sum()) for k in range(3, int(round(math.log10(X))) + 1)}
    pinch_ok = all(counts[k] == PINCH_COUNTS[k] for k in counts)
    dec = []
    for k in range(3, int(round(math.log10(X))) + 1):
        sub = [s for s in S if 10 ** (k - 1) < s["n"] <= 10 ** k]
        if not sub:
            continue
        x = np.array([s["log_D_over_log_n"] for s in sub])
        dec.append({
            "decade": k, "count": len(sub),
            "max_E": max(s["E"] for s in sub),
            "argmax_E": max(sub, key=lambda s: s["E"])["n"],
            "min_D": min(s["D"] for s in sub),
            "argmin_D": min(sub, key=lambda s: s["D"])["n"],
            "logD_logn_median": float(np.median(x)), "logD_logn_min": float(x.min()),
            "share_D2_gt1": float(np.mean([s["D2"] > 1 for s in sub])),
            "share_Dodd_gt1": float(np.mean([s["Dodd"] > 1 for s in sub])),
            "sum_inv_M": float(sum(1 / s["phi_over_lam"] for s in sub)),
            "mean_r": float(np.mean([s["r"] for s in sub])),
        })
    top_E = sorted(S, key=lambda s: -s["E"])[:12]
    low_D = sorted(S, key=lambda s: (s["D"], s["n"]))[:15]
    slim = lambda s: {k: s[k] for k in ("n", "primes", "E", "u", "D", "phi_over_lam", "sum_a", "v2_n1")}
    return {
        "X": X, "count": len(c), "counts_by_power": counts, "pinch_counts_match": pinch_ok,
        "lehmer_numbers_found": [s["n"] for s in S if s["D"] == 1],
        "decades": dec, "top_E": [slim(s) for s in top_E], "lowest_D": [slim(s) for s in low_D],
        "model": model_tables(S),
        "sum_inv_M_total": float(sum(1 / s["phi_over_lam"] for s in S)),
        "share_D2_gt1": float(np.mean([s["D2"] > 1 for s in S])),
        "scatter": [(s["n"], s["E"], s["log_D_over_log_n"]) for s in S[:: max(1, len(S) // 4000)]],
    }, S


def bounds(quick=False, three_y=None):
    out = {}
    sm53 = three.SMALL_NO3
    out["k2_no3_exact"] = exact.exact_bound(sm53, False, 2, 10 ** 4)
    out["k3_no3_exact_small53"] = exact.exact_bound(sm53, False, 3, 10 ** 5)
    r = three.run(y_max=int(1e6), chunk=int(1e6), small=sm53, with3=False, k_min=3, log=lambda s: None)
    out["k3_no3_numba_small53"] = {k: r[k] for k in ("omega_lower_bound", "complete", "best_T")}
    if not quick:
        from sympy import primerange
        S89 = tuple(primerange(5, 90))
        r = three.run(y_max=int(2e6), chunk=int(2e6), small=S89, with3=False, k_min=3, log=lambda s: None)
        out["k3_no3_small89"] = {k: r[k] for k in ("omega_lower_bound", "complete", "best_T", "last_prime", "n_subsets")}
        out["k3_no3_small89"]["log10_n_lower_bound"] = log10_product_smallest(r["omega_lower_bound"], False)
        r = three.run(y_max=int(1e9), chunk=int(2e8), small=sm53, with3=False, k_min=4, log=lambda s: None)
        out["k4_no3_small53"] = {k: r[k] for k in ("omega_lower_bound", "complete", "best_T", "last_prime", "n_subsets")}
        out["k4_no3_small53"]["log10_n_lower_bound"] = log10_product_smallest(r["omega_lower_bound"], False)
    y = three_y or (int(1e8) if quick else int(1e10))
    r = three.run(y_max=y, chunk=int(2e8) if not quick else int(5e7), log=lambda s: None)
    out["three_divides"] = {k: r[k] for k in ("omega_lower_bound", "complete", "best_T", "y_reached", "n_subsets")}
    out["three_divides"]["burcsi_reproduction"] = None
    return out


def run(out_dir: str, quick: bool = False, X: int | None = None, carm=None, extended=None):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    X = X or (10 ** 9 if quick else 10 ** 12)
    R = {"bounds": bounds(quick)}
    nm, S = near_miss(X, carm)
    if extended is not None:
        R["extended"] = extended
    R["near_miss"] = nm
    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, "lehmer.json"), "w") as f:
        json.dump(R, f, indent=1, default=int)
    return R
