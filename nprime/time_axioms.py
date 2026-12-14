"""Study AX: why the time count is exp I, and the clock accuracy-resolution law as a corollary.

Aim 1 (uniqueness).  A count of instants N for a history (t uniform on T instants, readout X_t)
is built from the confusion a reading leaves, c(x) = exp H(t | X = x) (forced by exact blocks +
grouping, Faddeev), pooled over readings with a weighted mean.  Independent clocks must multiply,
and an independent idle clock multiplies every confusion by its length, so the pooling mean is
homogeneous: a power mean M_r (Hardy-Littlewood-Polya).  Then N_r = T / M_r(c).
  U1  data processing (coarse-graining the readout never raises N) holds for r <= 0, fails for r > 0
  U2  the two-stage (chain) rule  ln N(Y,Z) = ln N(Y) + E_y ln N(Z | y)  holds only for r = 0
  U3  independent clocks multiply for every r (sanity)
  U4  what changes in the laws if r != 0: counter and record laws (exponents vs constants)
r = 0 is N = exp I(t; X).

Aim 3 (accuracy-resolution).  A clockwork driven by memoryless elementary events at total rate
Gamma (Meier, Schwarzhans, Erker, Huber, PRL 131, 220201 (2023)) has t -> (event count) -> state,
so by data processing  N_T <= N_Poi(Gamma T)  at every length.  Every finite Markov jump process
is such a clockwork after uniformisation at its largest escape rate.
  M1  N_Poi(lambda) exactly, and its asymptote sqrt(lambda/2pi) + c_inf
  M2  ladder clocks: tick count and pointer readouts under the ceiling; NR <= Gamma recovered
  M3  random Markov networks: N_T <= N_Poi(Gamma_max T) (theorem) and the activity form
      N_T <= N_Poi(A T) (conjecture) checked
  M4  which ceiling binds: entropy (TUR) or events (KUR / Meier) along the drive

Run: python -m nprime.time_axioms --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from scipy.special import gammaln, gammainc, xlogy

from nprime.time_stress import counter_NT, rand_network, stationary, epr, mi_uniform_rows

RS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]


# ------------------------------------------------------------------ pooled counts
def ent_rows(P):
    return -xlogy(P, P).sum(1)


def count_r(W, r, prior=None):
    """N_r for t with prior (default uniform) over rows of channel W (rows = p(x|t))."""
    W = np.asarray(W, float)
    T = W.shape[0]
    pt = np.full(T, 1.0 / T) if prior is None else np.asarray(prior, float)
    joint = pt[:, None] * W
    px = joint.sum(0)
    m = px > 1e-300
    post = (joint[:, m] / px[m]).T            # rows: p(t | x)
    c = np.exp(ent_rows(post))                # confusion of each reading
    w = px[m]
    Hprior = float(-xlogy(pt, pt).sum())
    if r == 0:
        lnM = float((w * np.log(c)).sum())
    else:
        lnM = math.log(float((w * c ** r).sum())) / r
    return math.exp(Hprior - lnM)


def rand_channel(rng, T, X, sharp=1.0):
    W = rng.gamma(sharp, size=(T, X))
    return W / W.sum(1, keepdims=True)


def exp_U1(rng, n=4000):
    """Coarse-graining (merging two readings, or a random garbling) never raises N_r?"""
    out = {}
    for r in RS:
        viol = 0; worst = 0.0
        for k in range(n):
            T = int(rng.integers(2, 9)); X = int(rng.integers(2, 9))
            W = rand_channel(rng, T, X, sharp=float(rng.choice([0.1, 0.3, 1.0])))
            if k % 2 == 0:
                i, j = rng.choice(X, 2, replace=False)
                V = np.delete(W, j, 1); V[:, i if i < j else i - 1] += W[:, j]
            else:
                G = rand_channel(rng, X, int(rng.integers(1, X + 1)), sharp=0.3)
                V = W @ G
            a, b = count_r(W, r), count_r(V, r)
            if b > a * (1 + 1e-10):
                viol += 1; worst = max(worst, b / a - 1)
        out[str(r)] = {"cases": n, "violations": viol, "worst_rel_rise": worst}
    # explicit counterexample for every r > 0: reading x pins t = 0; reading y is seen w.p. 1/n
    # at each other instant (so p(x) = p(y) = 1/T) and leaves them all confused; every other
    # reading pins its instant.  Merging x and y raises N_r once n is large enough.
    ce = {}
    for n in [16, 256, 4096]:
        T = n + 1
        W = np.zeros((T, T + 1)); W[0, 0] = 1
        for t in range(1, T):
            W[t, 1] = 1 / n; W[t, t + 1] = 1 - 1 / n
        V = W.copy(); V[:, 0] += V[:, 1]; V = np.delete(V, 1, 1)
        ce[str(n)] = {str(r): {"before": count_r(W, r), "after_merge": count_r(V, r)} for r in RS}
    out["counterexample"] = ce
    return out


def exp_U2(rng, n=2000):
    """Two-stage rule: ln N(Y,Z) = ln N(Y) + E_y ln N(Z | y) (conditional history has prior p(t|y))."""
    out = {}
    for r in RS:
        dev = []
        for _ in range(n):
            T = int(rng.integers(2, 7)); Y = int(rng.integers(2, 4)); Z = int(rng.integers(2, 4))
            WY = rand_channel(rng, T, Y, 0.5)
            WZ = rand_channel(rng, T * Y, Z, 0.5).reshape(T, Y, Z)      # Z depends on (t, y)
            WYZ = (WY[:, :, None] * WZ).reshape(T, Y * Z)
            lhs = math.log(count_r(WYZ, r))
            pt = np.full(T, 1 / T)
            py = pt @ WY
            rhs = math.log(count_r(WY, r))
            for y in range(Y):
                post = pt * WY[:, y] / py[y]
                rhs += py[y] * math.log(count_r(WZ[:, y, :], r, prior=post))
            dev.append(abs(lhs - rhs))
        dev = np.array(dev)
        out[str(r)] = {"cases": n, "max_abs_dev_nats": float(dev.max()), "mean_abs_dev_nats": float(dev.mean())}
    # block example: two halves of size b; Z resolves the first half fully, says nothing in the second
    b = 16; T = 2 * b
    WY = np.zeros((T, 2)); WY[:b, 0] = 1; WY[b:, 1] = 1
    WYZ = np.zeros((T, b + 1))
    for t in range(b): WYZ[t, t] = 1
    WYZ[b:, b] = 1
    out["block_example"] = {"b": b, "N(Y,Z)": {str(r): count_r(WYZ, r) for r in RS},
                            "chain_rule_value": 2 * math.sqrt(b)}
    return out


def exp_U3(rng, n=500):
    out = {}
    for r in RS:
        dev = 0.0
        for _ in range(n):
            A = rand_channel(rng, 3, 3, 0.5); B = rand_channel(rng, 4, 3, 0.5)
            AB = np.einsum("ix,jy->ijxy", A, B).reshape(12, 9)
            dev = max(dev, abs(math.log(count_r(AB, r)) - math.log(count_r(A, r)) - math.log(count_r(B, r))))
        out[str(r)] = {"max_abs_dev_nats": dev}
    return out


def walk_channel(T):
    """Unbiased lazy walk (+1, 0, -1 w.p. 1/4, 1/2, 1/4; no parity clue), t = 1..T, readout K_t.
    K_t = (number of heads in 2t fair coins) - t."""
    W = np.zeros((T, 2 * T + 1))
    for t in range(1, T + 1):
        j = np.arange(0, 2 * t + 1)
        lp = gammaln(2 * t + 1) - gammaln(j + 1) - gammaln(2 * t - j + 1) - 2 * t * math.log(2)
        W[t - 1, j - t + T] = np.exp(lp)
    return W


def biased_walk_channel(T, p):
    """+1 w.p. p else 0 (a pure counter), t = 1..T."""
    W = np.zeros((T, T + 1))
    for t in range(1, T + 1):
        k = np.arange(0, t + 1)
        lp = gammaln(t + 1) - gammaln(k + 1) - gammaln(t - k + 1) + xlogy(k, p) + xlogy(t - k, 1 - p)
        W[t - 1, : t + 1] = np.exp(lp)
    return W


def record_channel(N, p):
    """t = 0..N; at each tick s <= t a stamped record is written w.p. p; readout = last stamp m (-1 none)."""
    W = np.zeros((N + 1, N + 2))
    for t in range(N + 1):
        m = np.arange(0, t + 1)
        W[t, m] = p * (1 - p) ** (t - m)
        W[t, N + 1] = (1 - p) ** (t + 1)
    return W


def exp_U4(quick=False):
    out = {"counter_unbiased": {}, "counter_rate_half": {}, "records_p_half": {}}
    Ts = [50, 100, 200, 400] if quick else [50, 100, 200, 400, 800, 1600]
    for r in RS:
        rowc = []; rowb = []
        for T in Ts:
            rowc.append(count_r(walk_channel(T), r))
            rowb.append(count_r(biased_walk_channel(T, 0.5), r))
        sl = np.polyfit(np.log(Ts[-3:]), np.log(rowc[-3:]), 1)[0]
        slb = np.polyfit(np.log(Ts[-3:]), np.log(rowb[-3:]), 1)[0]
        out["counter_unbiased"][str(r)] = {"T": Ts, "N": rowc, "slope_last3": float(sl)}
        out["counter_rate_half"][str(r)] = {"T": Ts, "N": rowb, "slope_last3": float(slb),
                                            "N_over_sqrtT_last": rowb[-1] / math.sqrt(Ts[-1])}
        Ns = [100, 400, 1600] if quick else [100, 400, 1600, 3200]
        rec = [count_r(record_channel(N, 0.5), r) / (N + 1) for N in Ns]
        out["records_p_half"][str(r)] = {"N": Ns, "N_T_over_N1": rec}
    out["records_limit_r0_theory"] = 0.25   # e^{-h(1/2)/(1/2)} = 1/4
    out["counter_rate_half_theory_r0_coef"] = math.sqrt(0.25 / (4 * math.pi * 0.125))  # sqrt(J^2/(4 pi D)), J=1/2, D=1/8
    out["unbiased_theory_r0"] = 1.14218
    return out


# ------------------------------------------------------------------ aim 3: Poisson ceiling
def pois_ent(s):
    """Shannon entropy of Poisson(s) (vectorised over s)."""
    s = np.atleast_1d(np.asarray(s, float))
    kmax = int(s.max() + 12 * math.sqrt(s.max() + 1) + 30)
    k = np.arange(kmax + 1)
    lp = xlogy(k[None, :], s[:, None]) - s[:, None] - gammaln(k + 1)[None, :]
    p = np.exp(lp)
    return -(p * np.where(p > 0, lp, 0)).sum(1)


def N_poi(lam, M=4000):
    """N_T of a Poisson counter read at t uniform on [0, T], lam = Gamma T (continuous t)."""
    if lam <= 0:
        return 1.0
    kmax = int(lam + 12 * math.sqrt(lam + 1) + 30)
    k = np.arange(kmax + 1)
    pk = gammainc(k + 1, lam) / lam * 1.0
    # p(k) = (1/lam) * int_0^lam e^-s s^k/k! ds = P(Gamma(k+1) <= lam)/lam
    pk = pk / pk.sum()
    HK = float(-xlogy(pk, pk).sum())
    # E_s H(Pois(s)), s uniform on [0, lam]: Gauss-Legendre on sqrt-spaced grid
    x, w = np.polynomial.legendre.leggauss(M)
    u = (x + 1) / 2                           # u in (0,1), s = lam u^2 (dense near 0)
    s = lam * u ** 2
    Hs = pois_ent(s)
    EH = float((w / 2 * Hs * 2 * u).sum())
    return math.exp(HK - EH)


def exp_M1(quick=False):
    lams = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000] + ([] if quick else [3000, 10000])
    rows = []
    for l in lams:
        n = N_poi(l)
        rows.append({"lambda": l, "N_poi": n, "sqrt_lam_2pi": math.sqrt(l / (2 * math.pi)),
                     "excess": n - math.sqrt(l / (2 * math.pi))})
    return {"rows": rows, "law": "N_poi(lambda) = sqrt(lambda/2pi) + c_inf + o(1)",
            "c_inf_estimate": rows[-1]["excess"]}


def ladder_channel_ticks(T, d, Gamma, M=600, pointer=False):
    """Irreversible ladder: Poisson(Gamma) events, tick every d events. Readout tick count (or full count mod-d pointer + ticks = full count)."""
    lam = Gamma * T
    kmax = int(lam + 12 * math.sqrt(lam + 1) + 30)
    k = np.arange(kmax + 1)
    ts = (np.arange(M) + 0.5) / M * T
    lp = xlogy(k[None, :], Gamma * ts[:, None]) - Gamma * ts[:, None] - gammaln(k + 1)[None, :]
    P = np.exp(lp)
    P /= P.sum(1, keepdims=True)
    if pointer:
        return P
    nt = kmax // d + 1
    Q = np.zeros((M, nt))
    np.add.at(Q.T, k // d, P.T)
    return Q


def exp_M2(quick=False):
    """Ladder clocks: tick count with d events per tick; accuracy N = d, resolution R = Gamma/d."""
    Gamma = 1.0
    rows = []
    for T in ([100, 400] if quick else [100, 400, 1600, 6400]):
        Nfull = math.exp(mi_uniform_rows(ladder_channel_ticks(T, 1, Gamma, pointer=True)))
        ceiling = N_poi(Gamma * T)
        exc = ceiling - math.sqrt(Gamma * T / (2 * math.pi))
        for d in [1, 2, 4, 8, 16, 32]:
            NT = math.exp(mi_uniform_rows(ladder_channel_ticks(T, d, Gamma)))
            # asymptotic counter law for ticks: sqrt(N R T / 2pi), N = d, R = Gamma/d
            rows.append({"T": T, "d": d, "N_T_ticks": NT, "N_T_full_count": Nfull,
                         "ceiling_N_poi": ceiling, "NR_over_Gamma": 1.0,
                         "implied_NR_over_Gamma": 2 * math.pi * max(NT - exc, 0) ** 2 / (Gamma * T),
                         "under_ceiling": NT <= ceiling * (1 + 1e-9)})
    return {"rows": rows, "note": "implied NR/Gamma = 2 pi N_T^2/(Gamma T) -> NR/Gamma <= 1 asymptotically (Meier et al.)"}


def _m3_case(seed):
    rng = np.random.default_rng(seed)
    d = int(rng.integers(2, 5))
    W, C = rand_network(rng, d)
    T = float(rng.choice([2.0, 8.0, 32.0]))
    out = W.sum(1)
    if out.max() * T > 400:            # keep each exact evolution small; recorded as skipped
        return None
    NT, SigT, J, D = counter_NT(W, C, T, M=160, readout="state_K")
    pi = stationary(W)
    gmax = float(out.max()); A = float(pi @ out)
    cth = N_poi(gmax * T); cact = N_poi(A * T)
    ctur = 1.14218 + math.sqrt(SigT / (4 * math.pi))
    return {"seed": seed, "d": d, "T": T, "N_T": NT, "Sigma_T": SigT, "A_T": A * T, "Gmax_T": gmax * T,
            "ceil_events_max": cth, "ceil_events_activity": cact, "ceil_entropy": ctur,
            "binding": "events" if cact < ctur else "entropy"}


def exp_M3(rng, n=120, quick=False):
    """Random Markov networks, readout (state, K): theorem N_T <= N_poi(Gamma_max T); activity
    conjecture N_T <= N_poi(A T), A = steady activity (mean jumps per unit time)."""
    from multiprocessing import Pool
    seeds = [int(x) for x in rng.integers(0, 2**31, size=(20 if quick else n))]
    with Pool(int(os.environ.get("AX_PROCS", "4"))) as pool:
        res = [r for r in pool.map(_m3_case, seeds) if r is not None]
    viol_thm = sum(r["N_T"] > r["ceil_events_max"] * (1 + 1e-6) for r in res)
    va = [r["N_T"] / r["ceil_events_activity"] - 1 for r in res]
    return {"cases": len(res), "skipped_large": len(seeds) - len(res),
            "violations_theorem": int(viol_thm),
            "violations_activity_form": int(sum(v > 1e-6 for v in va)),
            "max_share_activity_ceiling": float(max(r["N_T"] / r["ceil_events_activity"] for r in res)),
            "max_share_theorem_ceiling": float(max(r["N_T"] / r["ceil_events_max"] for r in res)),
            "share_binding_events": sum(r["binding"] == "events" for r in res) / len(res),
            "rows": res}


def exp_M4():
    """Uniform ring, forward rate a, back b, affinity F = ln(a/b) per step: per unit time
    entropy (a-b)F, events a+b. Ceilings sqrt(Sigma T/4pi) vs sqrt(A T/2pi): events bind when
    (a-b)F/2 > a+b, i.e. F tanh(F/2) > 2."""
    from scipy.optimize import brentq
    Fc = brentq(lambda F: F * math.tanh(F / 2) - 2, 0.5, 10)
    return {"crossover_affinity_nats": Fc,
            "statement": "entropy ceiling binds for F < F_c, event ceiling for F > F_c (uniform ring)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(20261214)
    R = {"study": "AX", "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
    for name, f in [("U1", lambda: exp_U1(rng, 800 if a.quick else 4000)),
                    ("U2", lambda: exp_U2(rng, 300 if a.quick else 2000)),
                    ("U3", lambda: exp_U3(rng)),
                    ("U4", lambda: exp_U4(a.quick)),
                    ("M1", lambda: exp_M1(a.quick)),
                    ("M2", lambda: exp_M2(a.quick)),
                    ("M3", lambda: exp_M3(rng, quick=a.quick)),
                    ("M4", exp_M4)]:
        t0 = time.time(); R[name] = f(); R[name]["seconds"] = round(time.time() - t0, 1)
        print(name, "done", R[name]["seconds"], "s", flush=True)
    with open(os.path.join(a.out, "AX_time_axioms.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
