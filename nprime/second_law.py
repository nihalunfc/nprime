"""Study Q1b: a second law for the quantity of time.

The quantity of time of a history is N_T = exp I(t; X_t), t uniform over the history (study Q1).
This module checks, exactly or to machine precision, the theorems of the Q1 paper's section
"A second law for time" and the counterexamples that mark where each one stops:

  A  accumulation     K_N = (N+1) ln N_T never decreases as the history grows: by the chain rule
                      K_N - K_{N-1} = (N+1) I([t = N]; X_t), the information that tells the
                      newest moment from the whole past;
                      N_T itself grows only when the newest moment is more novel than the mean.
                      A forgetting system has finite K_inf = sum_t D(p_t || pi), so ln N_T ~ K_inf / N.
  B  sliding window   for time-homogeneous Markov dynamics the count of a window of fixed length
                      never increases as the window moves later (loss = I(tau; X | X')).
  C  entropy price    -d/ds ln N_T(window) = <sigma(p_t)> - sigma(pbar) in [0, <sigma>]:
                      forgetting moments is paid for in entropy production (mismatch cost).
  D  coarse-graining  observer and time coarse-graining lower N_T; invertible dynamics conserves
                      the fine-grained count; the coarse-grained count need not decay (it recurs).
  E  composition      max_i N_T(X_i) <= N_T(X_1..X_n) <= prod_i N_T(X_i) when the parts are
                      independent given t; identical counters give sqrt(n), not a power;
                      without conditional independence the whole can keep time that no part shows.

`run()` writes results.json and figures; `--quick` is the CI version.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from scipy.linalg import expm
from scipy.special import xlogy
from scipy.stats import poisson


# ----------------------------------------------------------------------------- helpers
def H(p):
    p = np.asarray(p, float)
    return float(-xlogy(p, p).sum())


def KL(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum())


def mi_rows(P, w=None):
    """I(t; X) for t over the rows of P (row = pmf of X at that moment), weights w (uniform)."""
    P = np.asarray(P, float)
    if w is None:
        w = np.full(len(P), 1.0 / len(P))
    m = w @ P
    return H(m) - float(w @ (-xlogy(P, P).sum(1)))


def cond_mi_step(P, T):
    """I(tau; X | X') where X ~ P[tau] and X' = X pushed through the channel T (rows sum to 1)."""
    n = len(P)
    J = P[:, :, None] * T[None, :, :]          # tau, x, x'
    J = J / n
    pxx = J.sum(0)                              # x, x'
    ptx2 = J.sum(1)                             # tau, x'
    px2 = pxx.sum(0)
    # I(tau;X|X') = H(tau,X') + H(X,X') - H(X') - H(tau,X,X')
    return H(ptx2) + H(pxx) - H(px2) - H(J)


def rand_stochastic(rng, d, sparse=0.0):
    T = rng.random((d, d)) ** 3
    if sparse:
        T[rng.random((d, d)) < sparse] = 0
        T[np.arange(d), rng.integers(0, d, d)] += 0.05
    return T / T.sum(1, keepdims=True)


def rand_pmf(rng, d):
    p = rng.random(d) ** 4
    return p / p.sum()


# ----------------------------------------------------------------------------- A: accumulation
def accumulation_identity(P):
    """For moments 0..N (rows of P) return ln N_T(n), K_n and the identity residual."""
    N = len(P) - 1
    lnNT = np.empty(N + 1)
    K = np.empty(N + 1)
    res = 0.0
    csum = np.zeros(P.shape[1])
    pbar_prev = None
    for n in range(N + 1):
        csum += P[n]
        pbar = csum / (n + 1)
        lnNT[n] = mi_rows(P[: n + 1])
        K[n] = (n + 1) * lnNT[n]
        if n:
            pred = KL(P[n], pbar) + n * KL(pbar_prev, pbar)
            # chain rule: the same step is (n+1) I([t = n]; X_t)
            B = np.stack([P[n], pbar_prev])
            pred2 = (n + 1) * mi_rows(B, np.array([1 / (n + 1), n / (n + 1)]))
            res = max(res, abs(pred - pred2))
            res = max(res, abs((K[n] - K[n - 1]) - pred))
        pbar_prev = pbar
    return lnNT, K, res


def exp_accumulation(quick=False, seed=11):
    rng = np.random.default_rng(seed)
    trials = 200 if quick else 2000
    worst_drop, worst_res, nt_drops = 0.0, 0.0, 0
    for _ in range(trials):
        d = int(rng.integers(2, 9))
        T = rand_stochastic(rng, d, sparse=rng.choice([0.0, 0.5]))
        p = rand_pmf(rng, d)
        P = [p]
        for _ in range(int(rng.integers(5, 40))):
            P.append(P[-1] @ T)
        P = np.array(P)
        lnNT, K, res = accumulation_identity(P)
        worst_drop = min(worst_drop, float(np.min(np.diff(K))))
        worst_res = max(worst_res, res)
        nt_drops += int(np.any(np.diff(lnNT) < -1e-12))
    out = {"random_chains": trials, "min_step_of_K": worst_drop, "max_identity_residual": worst_res,
           "chains_where_NT_falls_somewhere": nt_drops}

    # the cavity of entropic time read from the position (x + 1 places), exact by lumping
    x, n = 26, (2000 if quick else 20000)
    k = np.arange(n + 1)
    a = 1 / (x + 1) + x / (x + 1) * (-1.0 / x) ** k       # P(at start after k changes)
    P2 = np.stack([a, 1 - a], 1)                          # lumping start / elsewhere is sufficient
    u = np.array([1 / (x + 1), x / (x + 1)])
    Kinf = float(sum(KL(r, u) for r in P2))
    csum = np.cumsum(P2, 0)
    pbar = csum / (k + 1)[:, None]
    ent = -xlogy(P2, P2).sum(1)
    lnNT = (-xlogy(pbar, pbar).sum(1)) - np.cumsum(ent) / (k + 1)
    Kc = (k + 1) * lnNT
    out["cavity"] = {"x": x, "n": n, "K_inf_exact": Kinf, "K_at_n": float(Kc[-1]),
                     "NT_at_n": float(math.exp(lnNT[-1])), "exp_Kinf_over_n": math.exp(Kinf / (n + 1)),
                     "K_monotone": bool(np.all(np.diff(Kc) >= -1e-12)),
                     "NT": {str(m): float(math.exp(lnNT[m])) for m in (1, 2, 10, 100, 1000) if m <= n},
                     "curve_n": k[1:: max(1, n // 400)].tolist(),
                     "curve_lnNT": lnNT[1:: max(1, n // 400)].tolist(),
                     "curve_K": Kc[1:: max(1, n // 400)].tolist()}

    # one-shot record: written at tick 1, never again
    out["one_shot_record"] = {"NT_N1": 2.0, "NT_N2": float(math.exp(math.log(3) - (2 / 3) * math.log(2)))}

    # the primes as a deterministic record clock: saw-tooth N_T, monotone K
    M = 20000 if quick else 200000
    s = np.ones(M + 1, bool)
    s[:2] = False
    for i in range(2, int(M ** 0.5) + 1):
        if s[i]:
            s[i * i:: i] = False
    Ns = np.arange(3, M + 1)
    pr = np.flatnonzero(s)
    # moments 2..N (N-1 of them); cells [p_k, p_{k+1}) plus the open last cell
    idx = np.searchsorted(pr, Ns, side="right") - 1          # last prime <= N
    g = np.diff(pr)
    glg = np.concatenate([[0.0], np.cumsum(g * np.log(g))])   # sum over completed cells
    last = Ns - pr[idx] + 1
    S = glg[idx] + last * np.log(last)
    m = Ns - 1
    lnP = np.log(m) - S / m
    Kp = m * lnP
    falls = int(np.sum(np.diff(lnP) < 0))
    out["primes"] = {"N_max": int(M), "steps": int(len(Ns) - 1), "steps_where_NT_falls": falls,
                     "fraction_falls": falls / (len(Ns) - 1),
                     "K_min_step": float(np.min(np.diff(Kp))),
                     "NT_over_pi_at_max": float(math.exp(lnP[-1]) / len(pr)),
                     "saw_N": Ns[(Ns >= 1300) & (Ns <= 1400)].tolist(),
                     "saw_NT": np.exp(lnP[(Ns >= 1300) & (Ns <= 1400)]).tolist(),
                     "saw_primes": pr[(pr >= 1300) & (pr <= 1400)].tolist()}
    return out


# ----------------------------------------------------------------------------- B: sliding windows
def window_counts(p0, T, W, S):
    """ln N_T of the windows {s..s+W} for s = 0..S under the homogeneous channel T."""
    P = [p0]
    for _ in range(S + W):
        P.append(P[-1] @ T)
    P = np.array(P)
    return np.array([mi_rows(P[s: s + W + 1]) for s in range(S + 1)]), P


def exp_sliding(quick=False, seed=12):
    rng = np.random.default_rng(seed)
    trials = 200 if quick else 2000
    worst_rise, worst_res = -np.inf, 0.0
    for _ in range(trials):
        d = int(rng.integers(2, 9))
        T = rand_stochastic(rng, d, sparse=rng.choice([0.0, 0.5]))
        p0 = rand_pmf(rng, d)
        W = int(rng.integers(1, 12))
        I, P = window_counts(p0, T, W, 30)
        worst_rise = max(worst_rise, float(np.max(np.diff(I))))
        for s in (0, 3):
            loss = I[s] - I[s + 1]
            worst_res = max(worst_res, abs(loss - cond_mi_step(P[s: s + W + 1], T)))
    out = {"random_chains": trials, "max_rise_of_lnNT": worst_rise, "max_loss_identity_residual": worst_res}

    # invertible dynamics: a pointer that steps forward (records with a counter) conserves the count
    d, W = 64, 10
    T = np.roll(np.eye(d), 1, 1)
    p0 = np.zeros(d)
    p0[0] = 1
    I, _ = window_counts(p0, T, W, 20)
    out["pointer"] = {"W": W, "NT": float(np.exp(I[0])), "spread": float(np.ptp(I))}

    # counterexample 1: a drive switched on at s0 (time-inhomogeneous): the window count rises
    d, W, s0 = 40, 8, 15
    P = []
    p = np.zeros(d)
    p[0] = 1
    shift = np.roll(np.eye(d), 1, 1)
    for t in range(60):
        P.append(p)
        p = p @ (shift if t >= s0 else np.eye(d))
    P = np.array(P)
    Id = [mi_rows(P[s: s + W + 1]) for s in range(40)]
    out["driven"] = {"W": W, "switch_on": s0, "NT_before": float(np.exp(Id[0])), "NT_after": float(np.exp(Id[-1])),
                     "lnNT": Id}

    # the driven ring counter: whole-history N_T grows like sqrt(T), fixed windows lose instants
    a, b, W, G = 0.75, 0.25, 50.0, 200
    ss = [0.0, 50, 100, 200, 400, 800, 1600, 3200, 6400]
    rows = []
    for s in ss:
        ts = s + W * (np.arange(G) + 0.5) / G
        kmax = int(a * ts[-1] + 10 * math.sqrt(ts[-1] + 1) + 20)
        kmin = -int(b * ts[-1] + 10 * math.sqrt(ts[-1] + 1) + 20)
        P = np.array([_skellam(a, b, t, kmin, kmax) for t in ts])
        rows.append(float(math.exp(mi_rows(P))))
    out["ring_windows"] = {"a": a, "b": b, "W": W, "starts": ss, "NT": rows}
    return out


def _skellam(a, b, t, kmin, kmax):
    L = kmax - kmin + 1
    n = 1 << int(math.ceil(math.log2(2 * L + 8)))
    th = 2 * np.pi * np.arange(n) / n
    phi = np.exp(a * t * (np.exp(1j * th) - 1) + b * t * (np.exp(-1j * th) - 1))
    p = np.fft.fft(phi).real / n
    k = np.arange(kmin, kmax + 1)
    p = np.clip(p[k % n], 0, None)
    return p / p.sum()


# ----------------------------------------------------------------------------- C: entropy price
def rand_generator(rng, d, drive):
    """Rates W[i,j] (i -> j) with local detailed balance: energies E, symmetric barriers B,
    and a force `drive` around the cycle 0 -> 1 -> ... -> d-1 -> 0."""
    E = rng.normal(0, 1, d)
    B = rng.normal(0, 0.7, (d, d))
    B = (B + B.T) / 2
    A = (rng.random((d, d)) < 0.6).astype(float)
    A = np.triu(A, 1)
    A = A + A.T
    for i in range(d):                         # the ring is always connected
        j = (i + 1) % d
        A[i, j] = A[j, i] = 1
    Wr = A * np.exp(-(B - E[:, None]))
    for i in range(d):
        j = (i + 1) % d
        Wr[i, j] *= math.exp(drive / 2)
        Wr[j, i] *= math.exp(-drive / 2)
    np.fill_diagonal(Wr, 0)
    return Wr


def sigma(p, Wr):
    """Total entropy production rate (Schnakenberg, units of k_B)."""
    F = p[:, None] * Wr
    R = F.T
    m = (F > 0) & (R > 0)
    return float(0.5 * ((F - R)[m] * np.log(F[m] / R[m])).sum())


def exp_price(quick=False, seed=13):
    rng = np.random.default_rng(seed)
    trials = 60 if quick else 400
    worst_rel, worst_gap = 0.0, np.inf
    fractions = []
    for k in range(trials):
        d = int(rng.integers(3, 8))
        Wr = rand_generator(rng, d, drive=float(rng.choice([0.0, 2.0, 6.0])))
        L = Wr - np.diag(Wr.sum(1))
        p0 = rand_pmf(rng, d)
        M, h, s = 12, 0.1, float(rng.uniform(0, 1))
        ts = s + h * np.arange(M + 1)
        P = np.array([p0 @ expm(L * t) for t in ts])
        ds = 1e-5
        Pp = P @ expm(L * ds)
        Pm = np.array([p0 @ expm(L * (t - ds)) for t in ts])
        dI = (mi_rows(Pp) - mi_rows(Pm)) / (2 * ds)
        pred = -(np.mean([sigma(p, Wr) for p in P]) - sigma(P.mean(0), Wr))
        scale = max(abs(pred), 1e-9)
        if abs(pred) > 1e-6:
            worst_rel = max(worst_rel, abs(dI - pred) / scale)
        mean_sig = np.mean([sigma(p, Wr) for p in P])
        worst_gap = min(worst_gap, mean_sig + pred)       # = sigma(pbar) >= 0
        if mean_sig > 1e-9:
            fractions.append(-pred / mean_sig)
    out = {"random_generators": trials, "max_relative_error_identity": worst_rel,
           "min_sigma_of_mixture": float(worst_gap),
           "fraction_of_dissipation_spent_forgetting": {"median": float(np.median(fractions)),
                                                       "max": float(np.max(fractions))}}

    # integrated over a long slide: relaxation to equilibrium vs a driven steady state
    rows = []
    for drive in (0.0, 4.0):
        rng2 = np.random.default_rng(5)
        d = 6
        Wr = rand_generator(rng2, d, drive)
        L = Wr - np.diag(Wr.sum(1))
        p0 = np.zeros(d)
        p0[0] = 1
        M, h = 10, 0.05
        ss = np.linspace(0, 6, 121)
        lnN, cost = [], []
        for s in ss:
            P = np.array([p0 @ expm(L * (s + h * j)) for j in range(M + 1)])
            lnN.append(mi_rows(P))
            cost.append(np.mean([sigma(p, Wr) for p in P]))
        cost = np.array(cost)
        integ = float(np.sum((cost[1:] + cost[:-1]) / 2 * np.diff(ss)))
        rows.append({"drive": drive, "s": ss.tolist(), "lnNT": lnN, "mean_sigma": cost.tolist(),
                     "loss": float(lnN[0] - lnN[-1]), "integrated_sigma": integ})
    out["slides"] = rows
    return out


# ----------------------------------------------------------------------------- D: coarse-graining
def cat_period(L):
    A = np.array([[2, 1], [1, 1]], dtype=np.int64)
    M = A.copy() % L
    for k in range(1, 10 * L):
        if np.array_equal(M, np.eye(2, dtype=np.int64)):
            return k
        M = (M @ A) % L
    return None


def exp_coarse(quick=False):
    L, c, W = 101, 4, 7
    per = cat_period(L)
    S = 2 * per + 5
    X, Y = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    start = (pts[:, 0] < 12) & (pts[:, 1] < 12)          # a 12 x 12 drop of ink
    cur = pts[start].copy()
    cells = c * c
    coarse_of = lambda q: (q[:, 0] * c // L) * c + (q[:, 1] * c // L)
    traj_coarse = []
    traj_fine = []
    for t in range(S + W + 1):
        pc = np.bincount(coarse_of(cur), minlength=cells) / len(cur)
        traj_coarse.append(pc)
        traj_fine.append(cur[:, 0] * L + cur[:, 1])
        cur = np.stack([(2 * cur[:, 0] + cur[:, 1]) % L, (cur[:, 0] + cur[:, 1]) % L], 1)
    traj_coarse = np.array(traj_coarse)
    ln_coarse = [mi_rows(traj_coarse[s: s + W + 1]) for s in range(S + 1)]
    ln_fine = []
    n0 = int(start.sum())
    for s in range(S + 1):
        allp = np.concatenate(traj_fine[s: s + W + 1])
        cnt = np.bincount(allp, minlength=L * L) / ((W + 1) * n0)
        ln_fine.append(H(cnt) - math.log(n0))
    # time coarse-graining: bins of 2 moments within each window
    ln_tbin = []
    for s in range(S + 1):
        blk = traj_coarse[s: s + W + 1]
        if (W + 1) % 2 == 0:
            P2 = blk.reshape((W + 1) // 2, 2, cells).mean(1)
            ln_tbin.append(mi_rows(P2))
    return {"L": L, "coarse_cells": cells, "W": W, "period": per,
            "lnNT_fine": ln_fine, "lnNT_coarse": ln_coarse, "lnNT_coarse_timebins": ln_tbin,
            "fine_spread": float(np.ptp(ln_fine)),
            "coarse_first": float(ln_coarse[0]), "coarse_min": float(min(ln_coarse)),
            "coarse_at_period": float(ln_coarse[per]),
            "max_coarse_minus_fine": float(np.max(np.array(ln_coarse) - np.array(ln_fine))),
            "max_timebin_minus_coarse": float(np.max(np.array(ln_tbin) - np.array(ln_coarse[: len(ln_tbin)]))) if ln_tbin else None}


# ----------------------------------------------------------------------------- E: composition
def poisson_counter_NT(rate, T, G=1500):
    ts = T * (np.arange(G) + 0.5) / G
    kmax = int(rate * T + 12 * math.sqrt(rate * T + 1) + 20)
    k = np.arange(kmax + 1)
    P = poisson.pmf(k[None, :], rate * ts[:, None])
    P = P / P.sum(1, keepdims=True)
    return float(math.exp(mi_rows(P)))


def exp_composition(quick=False):
    T = 400.0
    ns = [1, 2, 4, 8, 16, 32, 64]
    one = poisson_counter_NT(1.0, T)
    rows = []
    for n in ns:
        g = poisson_counter_NT(float(n), T)         # the sum of n counters is sufficient for t
        rows.append({"n": n, "NT_global": g, "NT_one": one, "ratio_to_sqrt_n": g / (one * math.sqrt(n)),
                     "L1_law": math.sqrt(n * T / (2 * math.pi)),
                     "log_product": n * math.log(one)})
    # synergy: two fair bits, independent of t, whose parity is the parity of t
    syn = {"I_t_X": 0.0, "I_t_Y": 0.0, "I_t_XY": math.log(2)}
    # check by brute force
    P = np.zeros((2, 4))
    for t in range(2):
        for xb in range(2):
            yb = xb ^ t
            P[t, 2 * xb + yb] = 0.5
    syn["I_t_XY_check"] = mi_rows(P)
    syn["I_t_X_check"] = mi_rows(P.reshape(2, 2, 2).sum(2))
    syn["I_t_Y_check"] = mi_rows(P.reshape(2, 2, 2).sum(1))
    return {"T": T, "rate": 1.0, "rows": rows, "synergy": syn}


# ----------------------------------------------------------------------------- figures
def figures(R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, green, red, grey = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    cav = R["A"]["cavity"]
    n = np.array(cav["curve_n"])
    ax[0].loglog(n, np.exp(cav["curve_lnNT"]) - 1, color=blue, label=r"$N_T-1$ (state clock)")
    ax[0].loglog(n, np.expm1(cav["K_inf_exact"] / (n + 1)), "--", color=grey, label=r"$e^{K_\infty/(n+1)}-1$")
    ax[0].set_xlabel("changes $n$")
    ax[0].set_title("(a) forgetting: $K$ saturates", fontsize=10)
    ax[0].legend(fontsize=8)
    pr = R["A"]["primes"]
    ax[1].plot(pr["saw_N"], pr["saw_NT"], color=blue, lw=1)
    for p in pr["saw_primes"]:
        ax[1].axvline(p, color=orange, lw=0.5, alpha=0.6)
    ax[1].set_xlabel("$N$")
    ax[1].set_ylabel("$N_T$")
    ax[1].set_title("(b) primes: $N_T$ is a saw-tooth", fontsize=10)
    co = R["D"]
    s = np.arange(len(co["lnNT_coarse"]))
    ax[2].plot(s, np.exp(co["lnNT_fine"]), color=green, label="fine-grained")
    ax[2].plot(s, np.exp(co["lnNT_coarse"]), color=red, label=f"coarse ({co['coarse_cells']} cells)")
    ax[2].axvline(co["period"], color=grey, ls=":", lw=1)
    ax[2].set_xlabel("window start $s$")
    ax[2].set_ylabel(f"$N_T$ of a window of {co['W'] + 1} moments")
    ax[2].set_title("(c) cat map: conserved vs recurring", fontsize=10)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_second_law.pdf"))
    fig.savefig(os.path.join(out, "fig5_second_law.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for row, col in zip(R["C"]["slides"], (blue, orange)):
        ss = np.array(row["s"])
        lab = "relaxation" if row["drive"] == 0 else f"driven (force {row['drive']:g})"
        lnN = np.array(row["lnNT"])
        cost = np.array(row["mean_sigma"])
        cum = np.concatenate([[0], np.cumsum((cost[1:] + cost[:-1]) / 2 * np.diff(ss))])
        ax[0].plot(ss, lnN[0] - lnN, color=col, label=f"{lab}: lost $\\ln N_T$")
        ax[0].plot(ss, cum, color=col, ls="--", label=f"{lab}: $\\int\\langle\\sigma\\rangle$")
    ax[0].set_xlabel("window start $s$")
    ax[0].set_ylabel("nats")
    ax[0].set_yscale("symlog", linthresh=0.1)
    ax[0].set_title("(a) lost instants never exceed entropy produced", fontsize=10)
    ax[0].legend(fontsize=7)
    ro = R["E"]["rows"]
    nn = np.array([r["n"] for r in ro])
    ax[1].loglog(nn, [r["NT_global"] for r in ro], "o-", color=blue, label="$n$ counters together")
    ax[1].loglog(nn, ro[0]["NT_one"] * np.sqrt(nn), "--", color=grey, label=r"$\sqrt{n}\,N_T(1)$")
    ax[1].loglog(nn, np.exp([r["log_product"] for r in ro]), ":", color=red, label="product bound")
    ax[1].set_ylim(1, 1e3)
    ax[1].set_xlabel("$n$")
    ax[1].set_title("(b) local clocks sharpen, they do not multiply", fontsize=10)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig6_price.pdf"))
    fig.savefig(os.path.join(out, "fig6_price.png"), dpi=150)
    plt.close(fig)


def tex(R, out):
    """numbers_second_law.tex: macros for the paper."""
    A, B, C, D, E = (R[k] for k in "ABCDE")
    cav, pr = A["cavity"], A["primes"]
    m = {
        "SLchains": f"{A['random_chains']:,}",
        "SLKmin": f"{abs(min(A['min_step_of_K'], 0.0)):.0e}",
        "SLKres": f"{A['max_identity_residual']:.0e}",
        "SLNTfalls": f"{A['chains_where_NT_falls_somewhere']:,}",
        "SLKinf": f"{cav['K_inf_exact']:.4f}",
        "SLKcav": f"{cav['K_at_n']:.4f}",
        "SLcavn": f"{cav['n']:,}",
        "SLcavNT": f"{cav['NT']['1000']:.5f}",
        "SLprimeN": f"{pr['N_max']:,}",
        "SLprimefall": f"{100 * pr['fraction_falls']:.1f}",
        "SLprimeKmin": f"{pr['K_min_step']:.3f}",
        "SLwinchains": f"{B['random_chains']:,}",
        "SLwinrise": f"{max(B['max_rise_of_lnNT'], 1e-16):.0e}",
        "SLwinres": f"{B['max_loss_identity_residual']:.0e}",
        "SLringA": f"{B['ring_windows']['NT'][0]:.3f}",
        "SLringB": f"{B['ring_windows']['NT'][-1]:.4f}",
        "SLgens": f"{C['random_generators']:,}",
        "SLpriceerr": f"{C['max_relative_error_identity']:.0e}",
        "SLfracmed": f"{100 * C['fraction_of_dissipation_spent_forgetting']['median']:.1f}",
        "SLfracmax": f"{100 * C['fraction_of_dissipation_spent_forgetting']['max']:.0f}",
        "SLrelaxloss": f"{C['slides'][0]['loss']:.3f}",
        "SLrelaxsig": f"{C['slides'][0]['integrated_sigma']:.3f}",
        "SLdrivloss": f"{C['slides'][1]['loss']:.3f}",
        "SLdrivsig": f"{C['slides'][1]['integrated_sigma']:.0f}",
        "SLcatP": f"{D['period']}",
        "SLcatfirst": f"{math.exp(D['coarse_first']):.3f}",
        "SLcatmin": f"{math.exp(D['coarse_min']):.4f}",
        "SLcatfine": f"{math.exp(D['lnNT_fine'][0]):.3f}",
        "SLcompN": f"{E['rows'][-1]['n']}",
        "SLcompG": f"{E['rows'][-1]['NT_global']:.2f}",
        "SLcompL": f"{E['rows'][-1]['L1_law']:.2f}",
        "SLcompOne": f"{E['rows'][0]['NT_one']:.3f}",
        "SLcompProd": f"{E['rows'][-1]['log_product'] / math.log(10):.0f}",
    }
    with open(os.path.join(out, "numbers_second_law.tex"), "w") as f:
        f.write("% generated by nprime.second_law.tex -- do not edit\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return m


def run(out="second_law", quick=False, log=print, paper=None):
    os.makedirs(out, exist_ok=True)
    R = {}
    for key, f in (("A", exp_accumulation), ("B", exp_sliding), ("C", exp_price),
                   ("D", exp_coarse), ("E", exp_composition)):
        log(f"[Q1b] {key} ...")
        R[key] = f(quick=quick)
    R["quick"] = quick
    json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
    figures(R, out)
    tex(R, out)
    if paper:
        import shutil
        os.makedirs(os.path.join(paper, "figs"), exist_ok=True)
        for f in ("fig5_second_law.pdf", "fig6_price.pdf"):
            shutil.copy(os.path.join(out, f), os.path.join(paper, "figs", f))
        shutil.copy(os.path.join(out, "numbers_second_law.tex"), paper)
    return R


if __name__ == "__main__":
    import sys
    run(sys.argv[1] if len(sys.argv) > 1 else "second_law", quick="--quick" in sys.argv)
