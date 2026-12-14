"""Checker for the time-count ceiling challenge (https://nihalsulaiman.com/n-prime/ceiling-challenge/).

Self-contained: needs only numpy and scipy. Copy this one file and run

    python ceiling_check.py submission.json            # verdict + numbers
    python ceiling_check.py submission.json --json     # machine-readable report
    python ceiling_check.py --example counter          # print a template submission

Two kinds of submission are accepted.

1. "counter": the time-count ceiling. A continuous-time Markov jump process on d states with
   rates W[i][j] (i -> j, per unit time), local detailed balance (W[i][j] > 0 exactly when
   W[j][i] > 0), started in its stationary law, read through an integer current K_t that adds
   C[i][j] on every jump i -> j (C antisymmetric, K_0 = 0). The readout is K ("K") or the pair
   (state, K) ("xK"). With t uniform on [0, T],

       N_T = exp I(t; readout),   Sigma = T * sigma_ss   (Schnakenberg, full state, nats).

   The sharp form N_T <= F0 + sqrt(Sigma / 4 pi), F0 = 1.14218 (conjecture C2'), is FALSE for
   both readouts: equilibrium 4-state counterexamples were found on 14 Dec 2026. The open
   question is whether some universal constant F* gives N_T <= F* + sqrt(Sigma / 4 pi). The
   checker reports the excess E = N_T - sqrt(Sigma / 4 pi); the challenge is to push E above the
   current record for the readout (RECORDS below), or to show that E is unbounded.

   The law of (state, K) is computed exactly by two independent routes: (a) Fourier inversion of
   the tilted generator and (b) direct integration of the truncated (state, K) chain with
   scipy's expm_multiply. The uniform moment t is sampled at M midpoints, and the result is
   recomputed at 2M and 4M and with a doubled K window. A new record is reported only when every
   route and every resolution put E above the record by more than 1e-4.

2. "relaxation": the relaxation price C1 (a theorem, machine-checked in Lean,
   lean/NPrimeProofs/EntropyTime.lean). A discrete-time chain with row-stochastic matrix P,
   start law p0, read at steps s, ..., s+m-1 (uniform), state readout:

       ln N_T <= mean_t D(p_t || pi) <= D(p0 || pi).

   This cannot be beaten under its conditions; the checker reports where a submission sits and
   which condition fails if the numbers seem to beat it.

Exit status: 0 = no new record, 1 = invalid submission, 2 = confirmed new record (or a violation
of the relaxation price).
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
from scipy.linalg import expm
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import expm_multiply

F0 = 1.14218  # unbiased-counter constant: N_T of a symmetric random walk counter as T -> infinity
TOL = 1e-4  # a record must exceed numerical error by this much (in N_T units)
# Largest excess E = N_T - sqrt(Sigma/4pi) found so far, per readout (update when a record is confirmed).
RECORDS = {"K": 1.18315, "xK": 1.20000}
MAX_STATES = 12
MAX_JUMPS = 8000  # largest total rate x T accepted (keeps the K window manageable)

EXAMPLES = {
    "counter": {
        "kind": "counter",
        "name": "3-state driven ring, T = 10 (largest share of the ceiling for the counter readout)",
        "author": "N Prime study TT",
        "rates": [[0, 10, 3], [3, 0, 10], [10, 3, 0]],
        "currents": [[0, 1, -1], [-1, 0, 1], [1, -1, 0]],
        "T": 10,
        "readout": "K",
    },
    "relaxation": {
        "kind": "relaxation",
        "name": "deterministic 4-cycle (meets the relaxation price with equality)",
        "author": "N Prime",
        "transition": [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]],
        "p0": [1, 0, 0, 0],
        "steps": 4,
        "start": 0,
    },
}


# ------------------------------------------------------------------ information helpers
def _xlogx(p):
    p = np.asarray(p, float)
    out = np.zeros_like(p)
    m = p > 0
    out[m] = p[m] * np.log(p[m])
    return out


def mutual_info_rows(P):
    """I(t; X) in nats, t uniform over the rows of P (each row a probability vector)."""
    P = np.clip(np.asarray(P, float), 0, None)
    P = P / P.sum(1, keepdims=True)
    return float(-_xlogx(P.mean(0)).sum() + _xlogx(P).sum(1).mean())


def kl(p, q):
    p = np.asarray(p, float); q = np.asarray(q, float)
    m = p > 0
    if np.any(q[m] <= 0):
        return math.inf
    return float((p[m] * np.log(p[m] / q[m])).sum())


# ------------------------------------------------------------------ Markov jump processes
def generator(W):
    L = W.T.copy()
    np.fill_diagonal(L, 0.0)
    L -= np.diag(W.sum(1) - np.diag(W))
    return L


def _kernel_vector(A, what):
    """The unique (up to scale) null vector of A, made a probability vector."""
    _, s, vh = np.linalg.svd(A)
    scale = max(float(s[0]), 1e-300)
    if s[-1] > 1e-9 * scale or (len(s) > 1 and s[-2] < 1e-9 * scale):
        raise ValueError(f"the {what} is not irreducible (stationary law not unique)")
    v = np.abs(vh[-1])
    return v / v.sum()


def stationary_ct(W):
    return _kernel_vector(generator(W), "rate matrix")


def entropy_production_rate(p, W):
    """Schnakenberg entropy production rate in nats per unit time."""
    a = p[:, None] * W
    b = a.T
    m = (a > 0) & (b > 0)
    np.fill_diagonal(m, False)
    return float(0.5 * ((a - b)[m] * np.log(a[m] / b[m])).sum())


def _kmax(W, T, pad):
    jumps = float(W.sum(1).max()) * T
    return int(pad * (jumps + 9 * math.sqrt(jumps + 1) + 12))


def rows_fourier(W, C, T, M, readout, pad=1.0):
    """Exact law of the readout at the M midpoints of [0, T] (tilted generator + inverse DFT)."""
    d = len(W)
    pi = stationary_ct(W)
    out = W.sum(1)
    Kmax = _kmax(W, T, pad)
    nK = 2 * Kmax + 1
    theta = 2 * np.pi * np.arange(nK) / nK
    Lt = np.zeros((nK, d, d), complex)
    for i in range(d):
        for j in range(d):
            if i != j and W[i, j] > 0:
                Lt[:, j, i] = W[i, j] * np.exp(1j * theta * C[i, j])
    for i in range(d):
        Lt[:, i, i] = -out[i]
    dt = T / M
    E = expm(Lt * dt)
    G = np.einsum("tji,i->tj", expm(Lt * (dt / 2)), pi.astype(complex))
    rows = []
    for _ in range(M):
        pk = np.roll(np.clip(np.fft.ifft(G, axis=0).real, 0, None), Kmax, axis=0)
        rows.append(pk.sum(1) if readout == "K" else pk.T.ravel())
        G = np.einsum("tji,ti->tj", E, G)
    return np.array(rows), 0.0


def rows_direct(W, C, T, M, readout, pad=1.0):
    """Same law by integrating the truncated (state, K) chain directly (no Fourier step).
    Returns the rows and the probability mass that left the K window (should be ~0)."""
    d = len(W)
    pi = stationary_ct(W)
    Kmax = _kmax(W, T, pad)
    nK = 2 * Kmax + 1
    n = d * nK
    A = lil_matrix((n, n))
    idx = lambda x, k: x * nK + (k + Kmax)
    out = W.sum(1)
    for x in range(d):
        for k in range(-Kmax, Kmax + 1):
            s = idx(x, k)
            A[s, s] = -out[x]
            for y in range(d):
                if y != x and W[x, y] > 0:
                    k2 = k + int(C[x, y])
                    if -Kmax <= k2 <= Kmax:
                        A[idx(y, k2), s] += W[x, y]
    A = A.tocsc()
    v0 = np.zeros(n)
    for x in range(d):
        v0[idx(x, 0)] = pi[x]
    dt = T / M
    V = expm_multiply(A, v0, start=dt / 2, stop=T - dt / 2, num=M, endpoint=True)
    V = np.clip(np.atleast_2d(V), 0, None)
    lost = float(1 - V[-1].sum())
    P = V.reshape(M, d, nK)
    rows = P.sum(1) if readout == "K" else P.reshape(M, n)
    return rows, lost


def check_counter(sub, M=200, quick=False):
    W = np.array(sub["rates"], float)
    C = np.array(sub["currents"], float)
    T = float(sub["T"])
    ro = sub.get("readout", "K")
    d = len(W)
    problems = []
    if W.shape != (d, d) or C.shape != (d, d):
        problems.append("rates and currents must be square d x d matrices of the same size")
    elif d < 2 or d > MAX_STATES:
        problems.append(f"number of states must be 2..{MAX_STATES}")
    else:
        if np.any(W < 0) or not np.all(np.isfinite(W)):
            problems.append("rates must be finite and non-negative")
        off = ~np.eye(d, dtype=bool)
        if np.any((W > 0)[off] != (W.T > 0)[off]):
            problems.append("local detailed balance needs every allowed jump to have a reverse jump "
                            "(W[i][j] > 0 exactly when W[j][i] > 0); otherwise Sigma is infinite")
        if np.any(C != np.round(C)) or np.any(C != -C.T):
            problems.append("currents must be integers with C[j][i] = -C[i][j]")
        if np.any((C != 0) & (W == 0) & off):
            problems.append("a current is set on an edge that has no jump")
        if not np.any(C[off] != 0):
            problems.append("the current must count at least one edge")
    if ro not in ("K", "xK"):
        problems.append('readout must be "K" or "xK"')
    if not (T > 0):
        problems.append("T must be positive")
    if not problems and float(W.sum(1).max()) * T > MAX_JUMPS:
        problems.append(f"largest exit rate x T must be at most {MAX_JUMPS} (rescale time; N_T depends on rates x T only)")
    if not problems:
        try:
            stationary_ct(W)
        except ValueError as e:
            problems.append(str(e))
    if problems:
        return {"valid": False, "problems": problems}

    pi = stationary_ct(W)
    Sigma = entropy_production_rate(pi, W) * T
    ceil = F0 + math.sqrt(max(Sigma, 0.0) / (4 * math.pi))
    runs = []
    plan = [("fourier", M, 1.0)] if quick else [
        ("fourier", M, 1.0), ("fourier", 2 * M, 1.0), ("fourier", 4 * M, 1.0), ("fourier", 2 * M, 2.0),
        ("direct", M, 1.0), ("direct", 2 * M, 1.0)]
    for route, m, pad in plan:
        if route == "direct" and d * (2 * _kmax(W, T, pad) + 1) > 60000:
            runs.append({"route": route, "M": m, "pad": pad, "skipped": "state space too large"})
            continue
        f = rows_fourier if route == "fourier" else rows_direct
        rows, lost = f(W, C, T, m, ro, pad)
        NT = math.exp(mutual_info_rows(rows))
        runs.append({"route": route, "M": m, "pad": pad, "NT": NT, "margin": ceil - NT, "lost_mass": lost})
    done = [r for r in runs if "NT" in r]
    NT = done[-1]["NT"] if quick else max(r["NT"] for r in done if r["route"] == "fourier" and r["M"] == 4 * M)
    spread = max(r["NT"] for r in done) - min(r["NT"] for r in done)
    margin = ceil - NT
    share = 4 * math.pi * (NT - F0) ** 2 / Sigma if (NT > F0 and Sigma > 1e-12) else 0.0
    root = math.sqrt(max(Sigma, 0.0) / (4 * math.pi))
    excess = NT - root
    rec = RECORDS[ro]
    beats_F0 = all(r["margin"] < -TOL for r in done)
    confirmed = (not quick) and all(r["NT"] - root > rec + TOL for r in done)
    candidate = any(r["NT"] - root > rec + TOL for r in done)
    tag = "counter readout K" if ro == "K" else "readout (state, K)"
    if confirmed:
        verdict = f"NEW RECORD for {tag}: excess {excess:.6f} > record {rec}. Please submit it."
    elif candidate:
        verdict = (f"CANDIDATE record for {tag}: some runs beat {rec} but not all. "
                   "Run without --quick, or raise M; submit if it persists.")
    else:
        verdict = (f"excess {excess:.6f}, below the record {rec} for {tag}"
                   + ("; it does beat the refuted F0 ceiling" if beats_F0 else ""))
    return {"valid": True, "kind": "counter", "d": d, "T": T, "readout": ro,
            "stationary": pi.tolist(), "Sigma": Sigma, "NT": NT, "ceiling": ceil, "margin": margin,
            "excess": excess, "record": rec, "share_of_ceiling": share, "route_spread": spread, "runs": runs,
            "new_record": bool(confirmed), "candidate": bool(candidate and not confirmed),
            "beats_F0_ceiling": beats_F0, "violation": bool(confirmed), "verdict": verdict}


# ------------------------------------------------------------------ relaxation price
def check_relaxation(sub):
    P = np.array(sub["transition"], float)
    p0 = np.array(sub["p0"], float)
    m = int(sub.get("steps", 1))
    s = int(sub.get("start", 0))
    d = len(P)
    problems = []
    if P.shape != (d, d) or p0.shape != (d,):
        problems.append("transition must be d x d and p0 must have d entries")
    elif d > 500:
        problems.append("at most 500 states")
    else:
        if np.any(P < 0) or np.any(np.abs(P.sum(1) - 1) > 1e-9):
            problems.append("transition rows must be non-negative and sum to 1")
        if np.any(p0 < 0) or abs(p0.sum() - 1) > 1e-9:
            problems.append("p0 must be a probability vector")
    if m < 1 or s < 0 or m > 10 ** 6:
        problems.append("steps must be 1..1e6 and start >= 0")
    if problems:
        return {"valid": False, "problems": problems}
    if "stationary" in sub:
        pi = np.array(sub["stationary"], float)
    else:
        try:
            pi = _kernel_vector(P.T - np.eye(d), "transition matrix")
        except ValueError:
            return {"valid": False, "problems": ["stationary law not unique: give it as \"stationary\""]}
    if np.any(pi <= 0) or np.abs(pi @ P - pi).max() > 1e-9:
        return {"valid": False, "problems": ["the stationary law must have full support and satisfy pi P = pi"]}
    p = p0.copy()
    for _ in range(s):
        p = p @ P
    laws = []
    for _ in range(m):
        laws.append(p.copy())
        p = p @ P
    laws = np.array(laws)
    lnNT = mutual_info_rows(laws)
    meanD = float(np.mean([kl(q, pi) for q in laws]))
    D0 = kl(p0, pi)
    viol = lnNT > meanD + 1e-9 or meanD > D0 + 1e-9
    return {"valid": True, "kind": "relaxation", "d": d, "steps": m, "start": s, "NT": math.exp(lnNT),
            "lnNT": lnNT, "mean_D": meanD, "D0": D0, "share": lnNT / D0 if D0 > 0 else None,
            "violation": bool(viol),
            "verdict": ("VIOLATION of a machine-checked theorem: please submit; most likely a condition "
                        "fails (bounded readout, Markov, full state)" if viol else
                        "no violation: ln N_T <= mean D(p_t||pi) <= D(p0||pi)")}


def check(sub, M=200, quick=False):
    kind = sub.get("kind")
    try:
        if kind == "counter":
            return check_counter(sub, M=M, quick=quick)
        if kind == "relaxation":
            return check_relaxation(sub)
    except (KeyError, TypeError, ValueError) as e:
        return {"valid": False, "problems": [f"could not read submission: {e!r}"]}
    return {"valid": False, "problems": ['"kind" must be "counter" or "relaxation"']}


def _print(rep, sub):
    print(f"submission: {sub.get('name', '(unnamed)')}")
    if not rep["valid"]:
        print("INVALID:")
        for p in rep["problems"]:
            print("  -", p)
        return
    if rep["kind"] == "counter":
        print(f"  states {rep['d']}, T = {rep['T']}, readout {rep['readout']}")
        print(f"  Sigma (full-state entropy production) = {rep['Sigma']:.6g} nats")
        print(f"  N_T = {rep['NT']:.6f}   excess E = N_T - sqrt(Sigma/4pi) = {rep['excess']:.6f}   record {rep['record']}")
        print(f"  refuted sharp ceiling F0 + sqrt(Sigma/4pi) = {rep['ceiling']:.6f}")
        print(f"  margin = {rep['margin']:.6f}   share of ceiling 4pi(N_T-F0)^2/Sigma = {rep['share_of_ceiling']:.4f}")
        print(f"  agreement across routes/resolutions: spread {rep['route_spread']:.2e}")
    else:
        print(f"  states {rep['d']}, steps {rep['steps']} from step {rep['start']}")
        print(f"  ln N_T = {rep['lnNT']:.6f} <= mean D = {rep['mean_D']:.6f} <= D(p0||pi) = {rep['D0']:.6f}")
    print("verdict:", rep["verdict"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("submission", nargs="?")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    ap.add_argument("--quick", action="store_true", help="one Fourier run only (screening)")
    ap.add_argument("--M", type=int, default=200, help="time points in the base run")
    ap.add_argument("--example", choices=sorted(EXAMPLES), help="print a template submission")
    a = ap.parse_args(argv)
    if a.example:
        print(json.dumps(EXAMPLES[a.example], indent=1))
        return 0
    if not a.submission:
        ap.error("give a submission file (or --example counter)")
    with open(a.submission) as fh:
        sub = json.load(fh)
    rep = check(sub, M=a.M, quick=a.quick)
    if a.json:
        print(json.dumps(rep, indent=1))
    else:
        _print(rep, sub)
    if not rep["valid"]:
        return 1
    return 2 if rep.get("violation") else 0


if __name__ == "__main__":
    sys.exit(main())
