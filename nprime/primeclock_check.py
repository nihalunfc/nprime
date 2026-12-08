"""Study Q1e: the prime-clock forecast checked at 10^12 and pushed to 10^13.

The flagship paper "How much time is there?" counts the instants the primes can tell apart,
N_T = exp I(t; X_t) with t uniform on [2, N] and X_t = pi(t). Its companion note registered a
forecast (P9) for N_T/pi(N) at 2026-12-08 05:23 UTC from exact values up to 4e9 only. This module

  * runs (or loads) the exact whole-history sieve pass (`primeclock.whole_history`) to 10^13;
  * checks P9 at 10^10, 10^11, 10^12 and the two forecasts registered for 10^13 in
    docs/research/PRIMECLOCK_1E13_PREREG.md before the run reached that height;
  * tests the predicted rate toward e^(gamma-1): the first-order Hardy-Littlewood law
        E[S ln S] = 1 - gamma - (ln 2 pi L - 1) / (2L)
    and the order-3 law (study Q1b), both integrated over the whole history, against the exact values;
  * measures the local rate in each shell (N_i, N_{i+1}] from differences of the exact gap histograms.

    python -m nprime.cli primeclock-check --upto 1e13 --out DIR      (~2 h on 4 cores)
    python -m nprime.cli primeclock-check --whole whole.json --out DIR
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .primeclock import GAMMA, first_order, whole_prediction, whole_history

LIMIT = math.exp(GAMMA - 1)  # 0.65522...
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results")

# P9, registered 2026-12-08 05:23 UTC (docs/results/Q1b_predictions.json, prime_forecast)
P9 = {1e10: (0.7191005607706193, 0.00043727737654732904),
      1e11: (0.7139678016016302, 0.000647281552707679),
      1e12: (0.7096482712760468, 0.0008568059386886649),
      1e15: (0.6999981410753523, 0.0014282264865581817),
      1e18: (0.6934391897156368, 0.0018935579549868796)}
# registered 2026-12-08 19:41 UTC (commit 7c52e97), run then at 2e11
PREREG_1E13 = {"A_frozen_P9_code": (0.70596, 0.00106), "B_HL3_plus_offset": (0.70659, 0.00010)}
PI_KNOWN = {10 ** 12: 37607912018, 10 ** 13: 346065536839}  # published values, checked by the run


def hl3_curve(rate_json=None):
    """Order-3 Hardy-Littlewood local law E[S ln S](L) from study Q1b (model_grid, 3 <= L <= 140)."""
    d = json.load(open(rate_json or os.path.join(ROOT, "Q1b_prime_clock_rate.json")))
    g = np.array(d["model_grid"]["L"], float)
    h = np.array(d["model_grid"]["HL3"], float)
    return (lambda L: float(np.interp(L, g, h))), d["model_grid"]


def shell_stats(h_lo: dict, h_hi: dict, x0: float, x1: float, hl3) -> dict:
    """E[S ln S] of the gaps that end in (x0, x1], S = gap / shell mean, from two cumulative histograms."""
    keys = sorted(set(map(int, h_hi)) | set(map(int, h_lo)))
    g = np.array(keys, float)
    c = np.array([h_hi.get(str(k), h_hi.get(k, 0)) - h_lo.get(str(k), h_lo.get(k, 0)) for k in keys], float)
    m = c > 0
    g, c = g[m], c[m]
    mu = (g * c).sum() / c.sum()
    S = g / mu
    e = float((c * S * np.log(S)).sum() / c.sum())
    # the shell mixes heights; compare with the local laws averaged over the shell with weight 1/ln t (prime density)
    ts = np.exp(np.linspace(math.log(x0), math.log(x1), 400))
    w = ts / np.log(ts)  # dt = t du, density 1/ln t
    L = np.log(ts)
    f1 = float((w * first_order(L)).sum() / w.sum())
    f3 = float((w * np.array([hl3(v) for v in L])).sum() / w.sum())
    return dict(x0=x0, x1=x1, gaps=int(c.sum()), mean_gap=float(mu), L_mid=math.log(math.sqrt(x0 * x1)),
                ESlnS=e, first=f1, hl3=f3, resid_first=e - f1, resid_hl3=e - f3)


def analyse(whole: dict, rate_json=None) -> dict:
    hl3, grid = hl3_curve(rate_json)
    rows = []
    for r in whole["rows"]:
        N, p = r["N"], r["pi"]
        pf = whole_prediction(N, p)
        p3 = whole_prediction(N, p, hl3)
        rows.append(dict(N=N, pi=p, NT_over_pi=r["NT_over_pi"], ln_ratio=r["ln_ratio"], ESlnS=r["ESlnS"],
                         mean_gap=r["mean_gap"], maxgap=r["maxgap"],
                         deficit=r["ln_ratio"] - (GAMMA - 1),  # ln(N_T/pi) - ln e^(gamma-1) > 0
                         pred_first=math.exp(pf), pred_hl3=math.exp(p3),
                         off_first=r["ln_ratio"] - pf, off_hl3=r["ln_ratio"] - p3,
                         deficit_first=pf - (GAMMA - 1), deficit_hl3=p3 - (GAMMA - 1)))
    by = {int(r["N"]): r for r in rows}
    checks = dict(P9=[], prereg_1e13=[], pi_known=[])
    for N, (m, h) in P9.items():
        if int(N) in by:
            v = by[int(N)]["NT_over_pi"]
            checks["P9"].append(dict(N=N, forecast=m, half_range=h, exact=v, z=(v - m) / h, hit=abs(v - m) <= h))
    if 10 ** 13 in by:
        v = by[10 ** 13]["NT_over_pi"]
        for k, (m, h) in PREREG_1E13.items():
            checks["prereg_1e13"].append(dict(name=k, forecast=m, half_range=h, exact=v, z=(v - m) / h, hit=abs(v - m) <= h))
    for N, p in PI_KNOWN.items():
        if N in by:
            checks["pi_known"].append(dict(N=N, pi=by[N]["pi"], published=p, ok=by[N]["pi"] == p))
    # rate: how fast the offsets from the HL laws shrink, in L = ln N
    big = [r for r in rows if r["N"] >= 1e10]
    L = np.log([r["N"] for r in big])
    rate = {}
    for key in ("off_hl3", "off_first", "deficit"):
        y = np.array([r[key] for r in big])
        if (y > 0).all() and len(y) > 2:
            k, c = np.polyfit(np.log(L), np.log(y), 1)
            rate[key] = dict(exponent_in_L=float(k), fit_from=1e10, fit_to=big[-1]["N"])
    dd = np.array([r["deficit"] for r in big]); df = np.array([r["deficit_first"] for r in big])
    rate["deficit_over_first_order"] = (dd / df).tolist()
    rate["deficit_over_first_order_N"] = [r["N"] for r in big]
    # local rate per shell from the histogram differences
    shells = []
    W = whole["rows"]
    for a, b in zip(W[:-1], W[1:]):
        if "hist" in a and "hist" in b and a["N"] >= 1e8:
            shells.append(shell_stats(a["hist"], b["hist"], a["N"], b["N"], hl3))
    return dict(study="Q1e prime clock forecast check", limit=LIMIT, rows=rows, checks=checks, rate=rate,
                shells=shells, last_hist=W[-1].get("hist"))


def figures(res: dict, out: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out, exist_ok=True)
    R = [r for r in res["rows"] if r["N"] >= 1e8]
    N = np.array([r["N"] for r in R])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    a = ax[0]
    a.semilogx(N, [r["NT_over_pi"] for r in R], "o-", color="#338ced", ms=4, label="exact")
    a.semilogx(N, [r["pred_hl3"] for r in R], "--", color="#2e8b57", label="Hardy–Littlewood order 3")
    a.semilogx(N, [r["pred_first"] for r in R], ":", color="#e76624", label="first-order law")
    for c in res["checks"]["P9"]:
        a.errorbar(c["N"], c["forecast"], yerr=c["half_range"], fmt="s", color="#d9822b", ms=5, capsize=3)
    for c in res["checks"]["prereg_1e13"]:
        a.errorbar(1e13 * (1.12 if c["name"].startswith("B") else 0.89), c["forecast"], yerr=c["half_range"],
                   fmt="D" if c["name"].startswith("B") else "s", color="#7b52ab" if c["name"].startswith("B") else "#d9822b",
                   ms=5, capsize=3)
    a.set_xlabel("N"); a.set_ylabel(r"$N_T/\pi(N)$")
    a.set_title(r"(a) exact vs forecasts (squares: P9 and A; diamond: B)", fontsize=10)
    a.legend(fontsize=8)
    a = ax[1]
    a.loglog(N, [r["deficit"] for r in R], "o-", color="#338ced", ms=4, label="exact")
    a.loglog(N, [r["deficit_hl3"] for r in R], "--", color="#2e8b57", label="order 3")
    a.loglog(N, [r["deficit_first"] for r in R], ":", color="#e76624", label="first order")
    a.set_xlabel("N"); a.set_ylabel(r"$\ln(N_T/\pi) - (\gamma-1)$")
    a.set_title(r"(b) distance from the limit $e^{\gamma-1}$", fontsize=10)
    a.legend(fontsize=8)
    a = ax[2]
    big = [r for r in res["rows"] if r["N"] >= 1e9]
    a.loglog([math.log(r["N"]) for r in big], [r["off_hl3"] for r in big], "o-", color="#2e8b57", ms=4,
             label="exact − order 3 (whole history)")
    sh = res["shells"]
    if sh:
        a.loglog([s["L_mid"] for s in sh], [abs(s["resid_hl3"]) for s in sh], "^", color="#7b52ab", ms=4,
                 label="|shell E[S ln S] − order 3|")
    k = res["rate"].get("off_hl3", {}).get("exponent_in_L")
    a.set_xlabel(r"$L = \ln N$"); a.set_ylabel("offset")
    a.set_title(f"(c) what order 3 misses, slope {k:.2f} in L" if k else "(c) offsets", fontsize=10)
    a.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_primeclock_1e13.{ext}"), dpi=160)
    plt.close(fig)


def run(out="primeclock-check", upto=None, whole_json=None, log=print) -> dict:
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if whole_json:
        whole = json.load(open(whole_json))
    else:
        N = int(float(upto or 1e13))
        cps = [c * 10 ** k for k in range(7, 20) for c in (1, 2, 4, 6, 8) if c * 10 ** k <= N]
        part = os.path.join(out, "whole.json")
        rows = []

        def save(r):
            rows.append(r)
            json.dump(dict(N=N, rows=rows, partial=True), open(part, "w"))

        whole = whole_history(N, checkpoints=cps, on_row=save, log=log)
        json.dump(whole, open(part, "w"))
    res = analyse(whole)
    res["whole_seconds"] = whole.get("seconds")
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    figures(res, out)
    return res
