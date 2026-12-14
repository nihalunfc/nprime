"""Study W1: why one nat? The threshold of the emergence rule, and a benchmark against Psi.

The emergence rule says a new level is present once it carries one nat that the shuffled parts do not
(or once twin systems at +-eps from the threshold differ by one nat). Referees ask: why 1?
  W1  threshold invariance. If the criterion obeys finite-size scaling, D_N(eps) -> F(N eps^(2b+g)),
      then EVERY fixed threshold c gives N* ~ eps^-(2b+g); c only sets the prefactor F^-1(c)^2.
      Checked exactly on Curie-Weiss twins for c = 0.1 ... 4 nats.
  W2  what one nat means for a single look: the best one-snapshot test between the twins, and the
      local growth exponent of D(x) at the threshold (is one nat a natural crossover of the curve?).
  W3  benchmark against Rosas et al.'s Psi (causal emergence by integrated information
      decomposition, Psi = I(V_t; V_t+1) - sum_i I(x_i,t; V_t+1)) on Curie-Weiss Glauber dynamics,
      exact for N up to 256 through the lumped chain on (x_i, M). Where does Psi > 0 switch on,
      compared with the one-nat-beyond-shuffled-parts onset C(N, K) = 1?
Run: python -m nprime.why_one_nat --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, xlogy

from nprime.onset_theorem import cw_limit_D, cw_finite_D, _q_moment
from nprime.emergence_theory import cw_C

CS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]


def onset_N(eps, c, Nmax=2_000_000):
    """Smallest N with exact twin KL D_N(eps) >= c (bisection on N, D increasing in N)."""
    f = lambda N: cw_finite_D(int(N), eps * math.sqrt(int(N))) - c
    lo, hi = 2, 4
    while f(hi) < 0:
        lo, hi = hi, hi * 2
        if hi > Nmax:
            return None
    while hi - lo > max(1, lo // 2000):
        mid = (lo + hi) // 2
        if f(mid) < 0: lo = mid
        else: hi = mid
    return hi


def exp_W1(quick=False):
    eps_list = [0.2, 0.1, 0.05, 0.025] if quick else [0.2, 0.1, 0.05, 0.025, 0.0125]
    rows = {}
    for c in CS:
        xc = brentq(lambda x: cw_limit_D(x) - c, 1e-3, 30)
        Ns = [onset_N(e, c) for e in eps_list]
        sl = np.polyfit(np.log(eps_list[-3:]), np.log(Ns[-3:]), 1)[0]
        rows[str(c)] = {"x_c": xc, "prefactor_x_c_sq": xc * xc, "eps": eps_list, "N_star": Ns,
                        "slope_last3": float(sl), "N_eps2_last": Ns[-1] * eps_list[-1] ** 2}
    return {"theory_exponent": -2.0, "rows": rows}


def limit_Q(x, n=4001, L=12.0):
    y = np.linspace(-L, L, n)
    lw = -y ** 4 / 12 + x * y * y / 2
    w = np.exp(lw - lw.max()); return y, w / w.sum()


def exp_W2():
    out = {}
    xs = np.linspace(0.05, 6, 120)
    D = np.array([cw_limit_D(x) for x in xs])
    s = np.gradient(np.log(D), np.log(xs))            # local exponent d ln D / d ln x
    curv = np.gradient(s, np.log(xs))
    i = int(np.argmin(curv))
    out["local_exponent_small_x"] = float(s[0]); out["local_exponent_large_x"] = float(s[-1])
    out["max_bend_x"] = float(xs[i]); out["D_at_max_bend"] = float(D[i])
    out["local_exponent_at_one_nat"] = float(np.interp(1.0, D, s))
    # one-snapshot test at each threshold: best accuracy (1 + TV)/2 between Q_x and Q_-x
    acc = {}
    for c in CS:
        x = brentq(lambda z: cw_limit_D(z) - c, 1e-3, 30)
        y, p = limit_Q(x); _, q = limit_Q(-x)
        tv = 0.5 * np.abs(p - q).sum()
        acc[str(c)] = {"x": x, "best_single_look_accuracy": float((1 + tv) / 2),
                       "bretagnolle_huber_floor_on_error": float(0.5 * math.exp(-c))}
    out["single_look"] = acc
    return out


# ---------------------------------------------------------------- W3 Psi on Curie-Weiss Glauber
def glauber_joint(N, K):
    """Chain on (s_i, M) for heat-bath single-spin updates (one random spin per step)."""
    Ms = np.arange(-N, N + 1, 2)
    idx = {(s, M): k for k, (s, M) in enumerate((s, M) for s in (-1, 1) for M in Ms)}
    n = len(idx)
    P = np.zeros((n, n))
    for (s, M), a in idx.items():
        nplus_other = (N + M) // 2 - (1 if s == 1 else 0)
        if (s == 1 and (N + M) // 2 < 1) or (s == -1 and (N - M) // 2 < 1):
            continue                                        # impossible state
        nminus_other = N - 1 - nplus_other
        # update spin i with prob 1/N
        h = K * (M - s) / N
        pp = math.exp(h) / (math.exp(h) + math.exp(-h))
        for snew, pr in ((1, pp), (-1, 1 - pp)):
            P[a, idx[(snew, M - s + snew)]] += pr / N
        # update another spin j
        for sj, cnt in ((1, nplus_other), (-1, nminus_other)):
            if cnt == 0: continue
            hj = K * (M - sj) / N
            pj = math.exp(hj) / (math.exp(hj) + math.exp(-hj))
            for snew, pr in ((1, pj), (-1, 1 - pj)):
                P[a, idx[(s, M - sj + snew)]] += cnt / N * pr
    return Ms, idx, P


def mi(J):
    J = J / J.sum()
    a, b = J.sum(1), J.sum(0)
    m = J > 0
    return float((J[m] * np.log(J[m] / np.outer(a, b)[m])).sum())


def psi(N, K, sweeps=1):
    Ms, idx, P = glauber_joint(N, K)
    Pt = np.linalg.matrix_power(P, N * sweeps)
    # stationary law of M: Curie-Weiss weights; joint with s_i by exchangeability
    lw = gammaln(N + 1) - gammaln((N + Ms) // 2 + 1) - gammaln((N - Ms) // 2 + 1) + K * Ms.astype(float) ** 2 / (2 * N)
    pM = np.exp(lw - lw.max()); pM /= pM.sum()
    n = len(idx); p0 = np.zeros(n)
    for (s, M), a in idx.items():
        k = (M + N) // 2
        frac = (N + M) / (2 * N) if s == 1 else (N - M) / (2 * N)
        p0[a] = pM[k] * frac
    joint = p0[:, None] * Pt                               # (s_i, M)_t x (s_i, M)_t+1
    nM = len(Ms)
    # collapse to I(s_i,t ; M_t+1) and I(M_t ; M_t+1)
    Jsm = np.zeros((2, nM)); Jmm = np.zeros((nM, nM))
    for (s, M), a in idx.items():
        row = joint[a]
        colM = np.zeros(nM)
        for (s2, M2), b in idx.items():
            colM[(M2 + N) // 2] += row[b]
        Jsm[(s + 1) // 2] += colM
        Jmm[(M + N) // 2] += colM
    I_mm = mi(Jmm); I_sm = mi(Jsm)
    return I_mm - N * I_sm, I_mm, I_sm


def exp_W3(quick=False):
    Ns = [16, 32, 64] if quick else [16, 32, 64, 128, 256]
    Ks = np.round(np.arange(0.5, 1.81, 0.05), 3)
    rows = []
    for N in Ns:
        trip = [psi(N, float(K)) for K in Ks]
        ps = [t[0] for t in trip]
        psm = [t[1] - t[2] for t in trip]   # MMI-corrected Psi: redundancy of the N symmetric parts added back
        Cs = [cw_C(N, float(K)) for K in Ks]
        def cross(vals, level):
            for i in range(1, len(Ks)):
                if (vals[i - 1] - level) * (vals[i] - level) <= 0 and vals[i] != vals[i - 1]:
                    return float(Ks[i - 1] + (level - vals[i - 1]) * (Ks[i] - Ks[i - 1]) / (vals[i] - vals[i - 1]))
            return None
        rows.append({"N": N, "K": Ks.tolist(), "Psi": ps, "C": Cs,
                     "Psi_MMI": psm,
                     "Psi_max": max(ps), "Psi_MMI_min": min(psm),
                     "K_psi_zero": cross(ps, 0.0), "K_psi_mmi_zero": cross(psm, 0.0), "K_one_nat": cross(Cs, 1.0)})
    return {"rows": rows, "note": "Psi computed with one sweep (N single-spin updates) as the time step"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    R = {"study": "W1", "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
    for name, f in [("W2", exp_W2), ("W1", lambda: exp_W1(a.quick)), ("W3", lambda: exp_W3(a.quick))]:
        t0 = time.time(); R[name] = f(); R[name]["seconds"] = round(time.time() - t0, 1)
        print(name, R[name]["seconds"], flush=True)
    json.dump(R, open(os.path.join(a.out, "W1_why_one_nat.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
