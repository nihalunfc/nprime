"""Driver for the P-vs-NP-through-phase-transitions study (C1-C5).

`nprime satphase --out DIR` runs everything and writes raw.json + results.json.
`--quick` shrinks every grid for CI (about one minute).  Nothing large is stored.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from . import satphase as S
from . import satfactor as F


def _fit_loglin(x, y):
    """Fit y = a + b x by least squares; return (b, a, r2)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    yh = a + b * x
    ss = 1 - np.sum((y - yh) ** 2) / max(1e-30, np.sum((y - y.mean()) ** 2))
    return float(b), float(a), float(ss)


def _crossing(alphas, psat, level=0.5):
    """Interpolate the alpha where P(sat) crosses `level` (descending)."""
    a = np.asarray(alphas, float)
    p = np.asarray(psat, float)
    for i in range(len(a) - 1):
        if p[i] >= level >= p[i + 1]:
            t = (p[i] - level) / max(1e-12, p[i] - p[i + 1])
            return float(a[i] + t * (a[i + 1] - a[i]))
    return float("nan")


def compute_all(quick=False, workers=4):
    t0 = time.time()
    out = {"quick": quick}

    # ---- C1 exact enumeration -----------------------------------------
    ns1 = [14, 16, 18] if quick else [14, 16, 18]
    tr1 = 20 if quick else 40
    sat_al = [3.0, 3.4, 3.8, 4.0, 4.2, 4.4, 4.6, 5.0, 5.5, 6.0]
    xor_al = [0.5, 0.65, 0.75, 0.82, 0.88, 0.918, 0.95, 1.05]
    tasks = []
    for n in ns1:
        for a in sat_al:
            tasks.append(("3sat", n, a, 10 * n + int(a * 7), tr1))
        for a in xor_al:
            tasks.append(("3xor", n, a, 70 * n + int(a * 97), tr1))
    out["c1"] = S.pool_map(S.c1_task, tasks, workers)

    # ---- C2 finite-size scaling of poly-time families -----------------
    # Alpha grids must be FINE relative to the scaling window, or W(N) saturates at the grid step
    # and the fitted exponent is wrong (both windows are genuine power laws of different exponent).
    two_al = [round(0.80 + 0.02 * i, 3) for i in range(21)] if quick else \
             [round(0.80 + 0.01 * i, 3) for i in range(41)]            # 0.80..1.20
    xo_al = [round(0.84 + 0.01 * i, 3) for i in range(14)] if quick else \
            [round(0.85 + 0.005 * i, 3) for i in range(25)]            # 0.85..0.97
    two_ns = [2000, 8000, 32000] if quick else [2000, 8000, 32000, 128000]
    xo_ns = [300, 1000, 3000] if quick else [250, 500, 1000, 2000, 4000]
    tr2 = 200 if quick else 500
    tasks = []
    for n in two_ns:
        for a in two_al:
            tasks.append(("2sat", n, a, 11 * n + int(a * 131), max(40, tr2 * 2000 // n)))
    for n in xo_ns:
        for a in xo_al:
            tasks.append(("3xor", n, a, 13 * n + int(a * 211), max(40, tr2 * 500 // n)))
    out["c2"] = S.pool_map(S.poly_task, tasks, workers)

    # ---- C3 CDCL cost: easy-hard-easy and crossing for 3-SAT ----------
    c3_al = [3.0, 3.6, 4.0, 4.1, 4.2, 4.267, 4.35, 4.45, 4.6, 5.0, 6.0]
    c3_ns = [60, 100] if quick else [60, 100, 140, 180]
    tasks = [(3, n, a, 3 * n + int(a * 37), max(14, 2400 // n)) for n in c3_ns for a in c3_al]
    out["c3"] = S.pool_map(S.cdcl_task, tasks, workers)

    # ---- C4 local search vs exact ------------------------------------
    # Focused walk flips/variable diverge as alpha nears the SAT threshold; cap below it so the
    # budget is never fully burned on 3-SAT.  Small N: this is the right scale for the divergence.
    ls_al = [3.0, 3.4, 3.7, 3.9] if quick else [3.0, 3.3, 3.6, 3.8, 3.9]
    tr4 = 6 if quick else 10
    budget = 2500
    tasks = [("3sat", 2000, a, 17 + int(a * 53), tr4, budget) for a in ls_al]
    # planted 3-XORSAT: local search stalls above the clustering threshold alpha_d=0.818 even
    # though Gaussian elimination (the P-time method) solves the same instance in milliseconds.
    # Budget capped so a stalled run returns quickly (it is recorded as unsolved either way).
    xls_al = [0.4, 0.6, 0.75, 0.85, 0.918] if quick else [0.4, 0.6, 0.7, 0.8, 0.85, 0.918]
    tasks += [("3xor", 2000, a, 19 + int(a * 71), tr4, 1200) for a in xls_al]
    out["c4"] = S.pool_map(S.ls_task, tasks, workers)

    # ---- C5 factoring as SAT -----------------------------------------
    bits = [16, 20, 24, 28, 32] if quick else [16, 20, 24, 28, 32, 36, 40]
    trf = 5 if quick else 7
    fbudget = 300_000 if quick else 600_000
    tasks = [(b, 23 * b + 5, trf, fbudget) for b in bits]
    out["c5"] = S.pool_map(F.factor_task, tasks, workers)
    out["c5_trial"] = [F.trial_division_ops(b, 29 * b + 1, trf) for b in bits]

    out["seconds"] = round(time.time() - t0, 1)
    return out


def analyze(res):
    a = {"quick": res.get("quick", False)}

    # C1: thresholds by P(sat) crossing, and geometry vs alpha at the largest N
    c1 = res["c1"]
    ns = sorted({r["n"] for r in c1})
    a["c1_threshold"] = {}
    for fam in ("3sat", "3xor"):
        a["c1_threshold"][fam] = {}
        for n in ns:
            rows = sorted([r for r in c1 if r["fam"] == fam and r["n"] == n], key=lambda r: r["alpha"])
            al = [r["alpha"] for r in rows]
            ps = [r["p_sat"] for r in rows]
            a["c1_threshold"][fam][n] = _crossing(al, ps)
    # clustering onset: multi-cluster fraction crossing 0.5 at largest N
    big = max(ns)
    a["c1_clustering"] = {}
    for fam in ("3sat", "3xor"):
        rows = sorted([r for r in c1 if r["fam"] == fam and r["n"] == big and r.get("multi") is not None],
                      key=lambda r: r["alpha"])
        al = [r["alpha"] for r in rows]
        mu = [r["multi"] for r in rows]
        a["c1_clustering"][fam] = _crossing(al, mu, 0.5)

    # C2: scaling window W(N) = alpha(P=0.25) - alpha(P=0.75); fit log W ~ -(1/nu) log N
    c2 = res["c2"]
    a["c2_nu"] = {}
    a["c2_window"] = {}
    for fam, acrit in (("2sat", 1.0), ("3xor", S.XOR_S[3])):
        pts = []
        for n in sorted({r["n"] for r in c2 if r["fam"] == fam}):
            rows = sorted([r for r in c2 if r["fam"] == fam and r["n"] == n], key=lambda r: r["alpha"])
            al = [r["alpha"] for r in rows]
            ps = [r["p_sat"] for r in rows]
            hi = _crossing(al, ps, 0.75)
            lo = _crossing(al, ps, 0.25)
            w = lo - hi
            if np.isfinite(w) and w > 0:
                pts.append((n, w))
        a["c2_window"][fam] = pts
        if len(pts) >= 2:
            b, c, r2 = _fit_loglin([math.log(n) for n, _ in pts], [math.log(w) for _, w in pts])
            a["c2_nu"][fam] = {"inv_nu": -b, "nu": (-1.0 / b) if b < 0 else None, "r2": r2}

    # C3: hard peak location and exponential growth rate of conflicts at the peak
    c3 = res["c3"]
    a["c3_peak"] = {}
    peak_pts = []
    for n in sorted({r["n"] for r in c3}):
        rows = sorted([r for r in c3 if r["n"] == n], key=lambda r: r["alpha"])
        amax = max(rows, key=lambda r: r["conf_med"])
        a["c3_peak"][n] = {"alpha": amax["alpha"], "conf_med": amax["conf_med"]}
        peak_pts.append((n, amax["conf_med"]))
    if len(peak_pts) >= 2:
        b, c, r2 = _fit_loglin([n for n, _ in peak_pts], [math.log2(max(1, v)) for _, v in peak_pts])
        a["c3_rate"] = {"omega_bits_per_var": b, "r2": r2, "points": peak_pts}

    # C4: largest alpha where local search still solves >= 0.95, by N
    c4 = res["c4"]
    a["c4"] = {}
    for fam in ("3sat", "3xor"):
        a["c4"][fam] = {}
        for n in sorted({r["n"] for r in c4 if r["fam"] == fam}):
            rows = sorted([r for r in c4 if r["fam"] == fam and r["n"] == n], key=lambda r: r["alpha"])
            a["c4"][fam][n] = [{"alpha": r["alpha"], "solved": r["solved"],
                                "flips_per_n": r.get("flips_per_n_med"),
                                "gauss_sec": r.get("gauss_sec_med")} for r in rows]

    # C5: exponential rate of CDCL conflicts vs bit length, vs trial division exponent
    c5 = res["c5"]
    b, c, r2 = _fit_loglin([r["bits"] for r in c5], [math.log2(max(1, r["conf_med"])) for r in c5])
    a["c5_rate"] = {"conf_bits_per_bit": b, "r2": r2,
                    "as_power_of_N": b,   # conf ~ 2^(b*bits) = N^b
                    "trial_division_power": 0.5,
                    "note": "conf ~ N^b; trial division ~ N^0.5"}
    a["c5"] = [{"bits": r["bits"], "conf_med": r["conf_med"], "sec_med": r["sec_med"],
                "clauses": r["clauses"]} for r in c5]
    return a


def summary_lines(a):
    L = []
    t = a["c1_threshold"]
    big = max(t["3sat"], key=int)
    L.append(f"3-SAT P(sat)=1/2 crossing at N={big}: alpha={t['3sat'][big]:.3f} "
             f"(cavity {S.ALPHA_S[3]:.3f}).")
    L.append(f"3-XORSAT crossing at N={big}: alpha={t['3xor'][big]:.3f} "
             f"(proven {S.XOR_S[3]:.3f}).")
    L.append(f"multi-cluster onset (exact): 3-SAT alpha~{a['c1_clustering']['3sat']:.2f}, "
             f"3-XORSAT alpha~{a['c1_clustering']['3xor']:.2f}.")
    if "2sat" in a["c2_nu"]:
        L.append(f"2-SAT window W~N^(-1/nu): 1/nu={a['c2_nu']['2sat']['inv_nu']:.3f} "
                 f"(theory 1/3), r2={a['c2_nu']['2sat']['r2']:.3f}.")
    if "3xor" in a["c2_nu"]:
        L.append(f"3-XORSAT window: 1/nu={a['c2_nu']['3xor']['inv_nu']:.3f} "
                 f"(proven 1/2), r2={a['c2_nu']['3xor']['r2']:.3f}.")
    if "c3_rate" in a:
        L.append(f"3-SAT CDCL cost at the peak grows as 2^(omega N), omega="
                 f"{a['c3_rate']['omega_bits_per_var']:.4f}/var (Cocco-Monasson ~0.09).")
    r = a["c5_rate"]
    L.append(f"factoring-as-SAT: CDCL conflicts ~ N^{r['conf_bits_per_bit']:.2f} "
             f"(trial division ~ N^0.5), r2={r['r2']:.3f}.")
    return L
