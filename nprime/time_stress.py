"""Study TS: stress tests of the entropy-time laws (quantity of time, paper Q1).

Each experiment states a law in its sharpest form and then tries to break it, by random search
and by adversarial hill-climbing, on exact (not sampled) distributions. Failures are kept.

  S1  counting ceiling   For a current K_t of a Markov jump process started in its steady state,
                         is N_T <= F0 + sqrt(Sigma / 4 pi k_B) at EVERY length T (F0 = 1.14218, the
                         zero-drive constant)? Readouts: K alone, and (state, K).
  S2  arrow floor        Theorem: telling forward from reversed film with accuracy a needs
                         Sigma >= (2a-1) ln(a/(1-a)) for ANY process (data processing on the
                         binary decision; the reversed path law has the same KL). 90 % -> 1.758
                         nats. The weak-drive Gaussian value 3.285 is a regime value, not a floor.
                         Checked by exact path enumeration on random chains, then pushed to the
                         floor by hill-climbing.
  S3  relaxation price   Theorem: for a bounded Markov readout started from p0, ln N_T <= mean_t
                         D(p_t || pi) <= D(p0 || pi) = total non-adiabatic entropy production
                         (Hatano-Sasa / Esposito-Van den Broeck). Housekeeping entropy production
                         (cycles, rhythms) buys no instants. Random NESS ensembles: N_T against total
                         Sigma, housekeeping and non-adiabatic parts.
  S4  records that fade  L2 needs permanent ordered records. Records erased at rate mu: N_T
                         saturates; where, and how fast.
  S5  window law needs Markov  Theorem B (fixed-length window count never rises) on hidden-Markov
                         readouts: find the largest rise.

Run: python -m nprime.time_stress --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time

import numpy as np
from scipy.linalg import expm, null_space
from scipy.special import xlogy

F0 = 1.14218  # unbiased-counter constant (continuum), paper Q1 Sec. 3 (L0)


# ------------------------------------------------------------------ information helpers
def ent(p):
    p = np.asarray(p, float)
    return float(-xlogy(p, p).sum())


def kl(p, q):
    p = np.asarray(p, float); q = np.asarray(q, float)
    m = p > 1e-300
    return float((p[m] * np.log(p[m] / q[m])).sum())


def mi_uniform_rows(P):
    """I(t; X) with t uniform over rows of P (each row a pmf)."""
    P = np.asarray(P, float)
    return ent(P.mean(0)) - float(np.mean(-xlogy(P, P).sum(1)))


# ------------------------------------------------------------------ Markov helpers
def stationary(W):
    """W[i,j] = rate i->j (i != j). Return steady state pi."""
    L = W.T - np.diag(W.sum(1))
    v = null_space(L)[:, 0]
    v = np.abs(v)
    return v / v.sum()


def epr(p, W):
    """Total entropy production rate (k_B = 1), Schnakenberg."""
    s = 0.0
    d = len(p)
    for i in range(d):
        for j in range(d):
            if i != j and W[i, j] > 0:
                a, b = p[i] * W[i, j], p[j] * W[j, i]
                if a > 0 and b > 0:
                    s += (a - b) * math.log(a / b) / 2
    return s


def epr_split(p, W, pi):
    """(total, housekeeping, non-adiabatic) entropy production rates (Esposito-Van den Broeck)."""
    tot = hk = 0.0
    d = len(p)
    for i in range(d):
        for j in range(d):
            if i != j and W[i, j] > 0 and W[j, i] > 0:
                a, b = p[i] * W[i, j], p[j] * W[j, i]
                tot += (a - b) * math.log(a / b) / 2 if a > 0 and b > 0 else 0.0
                hk += p[i] * W[i, j] * math.log(pi[i] * W[i, j] / (pi[j] * W[j, i]))
    return tot, hk, tot - hk


# ============================================================== S1 counting ceiling
def counter_NT(W, C, T, M=240, readout="K"):
    """Exact N_T(T) of the current K_t = sum of C[i,j] over jumps i->j, start in steady state.

    Joint law of (x, K) evolved with the generator on a truncated K lattice; t uniform on M
    midpoints of [0, T]. Returns (N_T, Sigma_T, J, D)."""
    d = len(W)
    pi = stationary(W)
    out = W.sum(1)
    rmax = float(out.max())
    Kmax = int(rmax * T + 8 * math.sqrt(rmax * T + 1) + 10)
    nK = 2 * Kmax + 1
    # build generator as dense blocks applied by uniformisation (Poisson mixture) per step
    dt = T / M
    Lam = rmax * 1.05
    # one-step uniformised kernel: with prob W[i,j]/Lam jump i->j shifting K by C[i,j]
    P0 = np.zeros((d, nK)); P0[:, Kmax] = pi
    stay = 1 - out / Lam

    def apply_jump(Q):
        R = Q * stay[:, None]
        for i in range(d):
            for j in range(d):
                if i != j and W[i, j] > 0:
                    s = int(C[i, j])
                    pr = W[i, j] / Lam
                    if s == 0:
                        R[j] += pr * Q[i]
                    elif s > 0:
                        R[j, s:] += pr * Q[i, :-s]
                    else:
                        R[j, :s] += pr * Q[i, -s:]
        return R

    def advance(Q, h):
        # Poisson(Lam h) mixture of jump-kernel powers
        mu = Lam * h
        nmax = int(mu + 10 * math.sqrt(mu) + 20)
        w = math.exp(-mu)
        acc = w * Q
        cur = Q
        for n in range(1, nmax + 1):
            cur = apply_jump(cur)
            w *= mu / n
            acc = acc + w * cur
        return acc

    rows = []
    Q = advance(P0, dt / 2)
    for m in range(M):
        rows.append(Q.sum(0) if readout == "K" else Q.ravel().copy())
        if m < M - 1:
            Q = advance(Q, dt)
    NT = math.exp(mi_uniform_rows(np.array(rows)))
    J = sum(pi[i] * W[i, j] * C[i, j] for i in range(d) for j in range(d) if i != j)
    sig = epr(pi, W)
    # diffusion from last row
    Kv = np.arange(nK) - Kmax
    pk = np.array(rows[-1]) if readout == "K" else np.array(rows[-1]).reshape(d, nK).sum(0)
    tl = (M - 0.5) * dt
    var = float((pk * Kv ** 2).sum() - ((pk * Kv).sum()) ** 2)
    return NT, sig * T, J, var / (2 * tl)


def ring(d, a, b):
    W = np.zeros((d, d)); C = np.zeros((d, d), int)
    for i in range(d):
        j = (i + 1) % d
        W[i, j] += a; W[j, i] += b
        C[i, j] = 1; C[j, i] = -1
    if d == 1:
        pass
    return W, C


def rand_network(rng, d):
    W = np.zeros((d, d)); C = np.zeros((d, d), int)
    for i in range(d):
        for j in range(i + 1, d):
            if d <= 2 or rng.random() < 0.7 or j == i + 1:
                W[i, j] = math.exp(rng.normal(0, 1)); W[j, i] = math.exp(rng.normal(0, 1))
                c = int(rng.integers(-1, 2))
                C[i, j] = c; C[j, i] = -c
    # make sure the chain is connected along i -> i+1 and the current is not identically zero
    if not C.any():
        C[0, 1] = 1; C[1, 0] = -1
    return W, C


def single_state_counter(a, b):
    """d = 1 counter: jumps +1 at rate a, -1 at rate b (a 'ring' of one state)."""
    W = np.array([[0.0, a], [b, 0.0]])
    # two-state trick would change the law; use a 2-state ring with symmetric hopping instead
    return W


def exp_counting(quick=False, seed=21, log=print):
    rng = np.random.default_rng(seed)
    R = {"law": "N_T <= F0 + sqrt(Sigma/4pi) at every T, steady start", "F0": F0}
    # (a) grid of 2-state rings (the standard counter) over drive and length
    grid = []
    Ts = [5, 20, 80, 320] if not quick else [5, 40]
    for T in Ts:
        for aff in ([0.0, 0.25, 0.5, 1.0, 2.0, 4.0] if not quick else [0.0, 1.0]):
            a = math.exp(aff / 2); b = math.exp(-aff / 2)
            W, C = ring(3, a ** (1 / 3), b ** (1 / 3))  # cycle affinity = aff
            for ro in ("K", "xK"):
                NT, S, J, D = counter_NT(W, C, T, M=160 if quick else 240, readout=ro)
                grid.append(dict(T=T, affinity=aff, readout=ro, NT=NT, Sigma=S,
                                 bound=F0 + math.sqrt(S / (4 * math.pi)),
                                 margin=F0 + math.sqrt(S / (4 * math.pi)) - NT))
    R["ring_grid"] = grid
    # (b) random networks
    n = 25 if quick else 160
    rnd = []
    t0 = time.time()
    for k in range(n):
        d = int(rng.integers(3, 6))
        W, C = rand_network(rng, d)
        T = float(rng.choice([3, 10, 30, 100]))
        if W.sum(1).max() * T > 900:
            T = 900 / W.sum(1).max()
        ro = "K" if k % 2 == 0 else "xK"
        NT, S, J, D = counter_NT(W, C, T, M=120 if quick else 200, readout=ro)
        rnd.append(dict(d=d, T=T, readout=ro, NT=NT, Sigma=S, J=J, D=D,
                        margin=F0 + math.sqrt(S / (4 * math.pi)) - NT,
                        tur=(2 * J * J * T / (2 * D) / S) if S > 0 and D > 0 else None))
    R["random"] = rnd
    R["random_min_margin"] = min(r["margin"] for r in rnd)
    log(f"S1 random: {n} networks, min margin {R['random_min_margin']:.4f} ({time.time()-t0:.0f}s)")
    # (c) adversarial: hill-climb log-rates to minimise the margin
    worst = []
    climbs = 3 if quick else 12
    steps = 25 if quick else 80
    for c in range(climbs):
        d = int(rng.integers(3, 6))
        W, C = rand_network(rng, d)
        T = float(rng.choice([16, 64, 128]))
        ro = "xK" if c % 2 else "K"
        for i in range(d):  # bias every edge along its current so that Sigma starts large
            for j in range(d):
                if C[i, j] > 0 and W[i, j] > 0:
                    W[i, j] *= 4.0

        Smin = [0.0, 1.0, 5.0, 20.0][c % 4]

        def margin(W):
            Tm = min(T, 700 / W.sum(1).max())
            NT, S, *_ = counter_NT(W, C, Tm, M=100 if quick else 140, readout=ro)
            m = F0 + math.sqrt(S / (4 * math.pi)) - NT
            return (m if S >= Smin else m + 10.0), NT, S, Tm
        best = margin(W)
        for s in range(steps):
            W2 = W.copy()
            mask = W2 > 0
            W2[mask] *= np.exp(rng.normal(0, 0.3, mask.sum()))
            W2 = np.minimum(W2, 20.0)
            m2 = margin(W2)
            if m2[0] < best[0]:
                W, best = W2, m2
        worst.append(dict(d=d, readout=ro, Sigma_min=Smin, T=best[3], margin=best[0], NT=best[1], Sigma=best[2],
                          rates=W.round(4).tolist(), currents=C.tolist()))
        log(f"S1 climb {c}: d={d} {ro} margin {best[0]:.4f} NT {best[1]:.3f} Sigma {best[2]:.3f}")
    R["adversarial"] = worst
    R["adversarial_min_margin"] = min(w["margin"] for w in worst)
    allm = [g["margin"] for g in grid] + [r["margin"] for r in rnd] + [w["margin"] for w in worst]
    R["min_margin_all"] = min(allm)
    R["violations"] = int(sum(m < -1e-6 for m in allm))
    effs = [4 * math.pi * (r["NT"] - F0) ** 2 / r["Sigma"] for r in grid + rnd + worst
            if r["NT"] > F0 and r["Sigma"] > 1e-9]
    R["max_ceiling_efficiency"] = max(effs) if effs else None  # (N_T - F0)^2 / (Sigma/4pi)
    return R


# ============================================================== S2 arrow floor
def arrow_floor(a):
    return (2 * a - 1) * math.log(a / (1 - a))


def path_tv_sigma(P, L):
    """Stationary discrete-time chain P (d x d), paths of L steps (L+1 states).
    Returns (Sigma = KL(path || reversed path), Bayes accuracy = 1/2 + TV/2)."""
    d = len(P)
    w, v = np.linalg.eig(P.T)
    pi = np.abs(np.real(v[:, np.argmin(abs(w - 1))])); pi /= pi.sum()
    tv = 0.0; S = 0.0
    for path in itertools.product(range(d), repeat=L + 1):
        pf = pi[path[0]]
        for i in range(L):
            pf *= P[path[i], path[i + 1]]
        rp = path[::-1]
        pr = pi[rp[0]]
        for i in range(L):
            pr *= P[rp[i], rp[i + 1]]
        tv += abs(pf - pr) / 2
        if pf > 0:
            S += pf * math.log(pf / pr)
    return S, 0.5 + tv / 2


def rand_chain(rng, d, conc=1.0):
    P = rng.dirichlet(np.full(d, conc), size=d)
    return P


def exp_arrow(quick=False, seed=22, log=print):
    rng = np.random.default_rng(seed)
    R = {"theorem": "Sigma >= (2a-1) ln(a/(1-a)) for Bayes accuracy a of forward-vs-reversed",
         "floor_90": arrow_floor(0.9), "gaussian_90": 2 * 1.2815515655446004 ** 2}
    pts = []
    n = 60 if quick else 400
    for k in range(n):
        d = int(rng.integers(2, 4))
        L = int(rng.integers(1, 7 if d == 3 else 9))
        P = rand_chain(rng, d, conc=float(rng.choice([0.3, 1.0, 3.0])))
        S, a = path_tv_sigma(P, L)
        pts.append(dict(d=d, L=L, Sigma=S, acc=a, floor=arrow_floor(min(a, 1 - 1e-12)) if a > 0.5 else 0.0))
    R["random"] = pts
    R["min_gap"] = min(p["Sigma"] - p["floor"] for p in pts)
    R["violations"] = int(sum(p["Sigma"] < p["floor"] - 1e-9 for p in pts))
    # adversarial: minimise Sigma needed for 90% accuracy: search 2- and 3-state chains, short L
    best = []
    for d in (2, 3):
        for L in (1, 2, 3):
            bestS = math.inf; bestP = None
            for it in range(300 if quick else 3000):
                P = rand_chain(rng, d, conc=0.2)
                S, a = path_tv_sigma(P, L)
                if a >= 0.9 and S < bestS:
                    bestS, bestP = S, P
            if bestP is not None:
                # refine
                P = bestP
                for it in range(200 if quick else 1500):
                    Q = np.abs(P + rng.normal(0, 0.02, P.shape)); Q /= Q.sum(1, keepdims=True)
                    S, a = path_tv_sigma(Q, L)
                    if a >= 0.9 and S < bestS:
                        bestS, P = S, Q
                best.append(dict(d=d, L=L, min_Sigma_at_90=bestS, P=P.round(5).tolist()))
                log(f"S2 d={d} L={L}: least entropy for 90% arrow {bestS:.4f} (floor {arrow_floor(0.9):.4f})")
    R["adversarial"] = best
    # weak-drive ring for comparison: accuracy vs Sigma along length
    ring_pts = []
    for eps in (0.1, 0.2):
        f, b_, st = 1 / 3 + eps, 1 / 3 - eps, 1 / 3
        P = np.array([[st, f, b_], [b_, st, f], [f, b_, st]])
        for L in range(1, 7 if quick else 10):
            S, a = path_tv_sigma(P, L)
            ring_pts.append(dict(eps=eps, L=L, Sigma=S, acc=a))
    R["weak_ring"] = ring_pts
    return R


# ============================================================== S3 relaxation price
def rand_generator(rng, d, force):
    W = np.exp(rng.normal(0, 1, (d, d)))
    np.fill_diagonal(W, 0)
    if force:
        for i in range(d):  # cycle force on ring i -> i+1
            j = (i + 1) % d
            W[i, j] *= math.exp(force / (2 * d)); W[j, i] *= math.exp(-force / (2 * d))
    return W


def exp_relaxation(quick=False, seed=23, log=print):
    rng = np.random.default_rng(seed)
    rows = []
    n = 60 if quick else 600
    for k in range(n):
        d = int(rng.integers(3, 7))
        force = float(rng.choice([0, 0, 2, 8, 30]))
        W = rand_generator(rng, d, force)
        W *= float(rng.choice([0.2, 1, 5]))  # overall speed
        L = W.T - np.diag(W.sum(1))
        pi = stationary(W)
        p0 = rng.dirichlet(np.full(d, 0.3))
        T = float(rng.choice([1, 5, 20]))
        M = 200
        ts = (np.arange(M) + 0.5) * T / M
        E = expm(L * (T / M))
        p = expm(L * (T / (2 * M))) @ p0
        Ps = []; sig = hk = na = 0.0
        for m in range(M):
            Ps.append(p.copy())
            tot, h, n_ = epr_split(p, W, pi)
            sig += tot * T / M; hk += h * T / M; na += n_ * T / M
            p = E @ p
        Ps = np.array(Ps)
        lnNT = mi_uniform_rows(Ps)
        meanD = float(np.mean([kl(q, pi) for q in Ps]))
        D0 = kl(p0, pi)
        rows.append(dict(d=d, force=force, T=T, lnNT=lnNT, meanD=meanD, D0=D0, Sigma=sig,
                         Sigma_hk=hk, Sigma_na=na))
    lnNT = np.array([r["lnNT"] for r in rows])
    from scipy.stats import spearmanr
    R = {"theorem": "ln N_T <= mean_t D(p_t||pi) <= D(p0||pi) = Sigma_na[0,inf)",
         "rows": rows,
         "viol_meanD": int(sum(r["lnNT"] > r["meanD"] + 1e-9 for r in rows)),
         "viol_D0": int(sum(r["lnNT"] > r["D0"] + 1e-9 for r in rows)),
         "max_ratio_meanD": float(max(r["lnNT"] / r["meanD"] for r in rows if r["meanD"] > 1e-12)),
         "spearman_lnNT_Sigma": float(spearmanr(lnNT, [r["Sigma"] for r in rows])[0]),
         "spearman_lnNT_hk": float(spearmanr(lnNT, [r["Sigma_hk"] for r in rows])[0]),
         "spearman_lnNT_na": float(spearmanr(lnNT, [r["Sigma_na"] for r in rows])[0]),
         "spearman_lnNT_meanD": float(spearmanr(lnNT, [r["meanD"] for r in rows])[0])}
    # controlled: same chain and p0, crank up the cycle force (housekeeping) only
    d = 5
    base = rand_generator(np.random.default_rng(5), d, 0)
    p0 = np.random.default_rng(6).dirichlet(np.full(d, 0.3))
    ctrl = []
    for force in [0, 2, 5, 10, 20, 40, 80]:
        W = base.copy()
        for i in range(d):
            j = (i + 1) % d
            W[i, j] *= math.exp(force / (2 * d)); W[j, i] *= math.exp(-force / (2 * d))
        L = W.T - np.diag(W.sum(1)); pi = stationary(W)
        T, M = 5.0, 200
        E = expm(L * (T / M)); p = expm(L * (T / (2 * M))) @ p0
        Ps = []; sig = hk = 0.0
        for m in range(M):
            Ps.append(p.copy()); tot, h, _ = epr_split(p, W, pi)
            sig += tot * T / M; hk += h * T / M
            p = E @ p
        ctrl.append(dict(force=force, NT=math.exp(mi_uniform_rows(np.array(Ps))), Sigma=sig,
                         Sigma_hk=hk, Sigma_na=sig - hk, D0=kl(p0, pi)))
    R["force_sweep"] = ctrl
    log(f"S3: {n} relaxations, violations meanD {R['viol_meanD']} D0 {R['viol_D0']}; "
        f"rho(lnNT, Sigma)={R['spearman_lnNT_Sigma']:.2f} hk={R['spearman_lnNT_hk']:.2f} "
        f"na={R['spearman_lnNT_na']:.2f}")
    return R


# ============================================================== S4 what kind of record
def _poisson_binomial(ps):
    q = np.array([1.0])
    for p in ps:
        q = np.convolve(q, [1 - p, p])
    return q


def records_NT(N, p, mu, kind):
    """Register clock: each tick writes a record with prob p; each record is erased with prob
    mu per tick. kind='stamped': records carry their write time (readout = latest surviving
    stamp); kind='marks': records are identical marks (readout = number surviving).
    t uniform on 0..N, exact."""
    rows = []
    for t in range(N + 1):
        if kind == "stamped":
            q = np.zeros(N + 2); prod = 1.0
            for s in range(t, -1, -1):
                surv = p * (1 - mu) ** (t - s)
                q[s] = surv * prod; prod *= (1 - surv)
            q[N + 1] = prod
        else:
            pb = _poisson_binomial([p * (1 - mu) ** (t - s) for s in range(t + 1)])
            q = np.zeros(N + 2); q[:len(pb)] = pb
        rows.append(q)
    return math.exp(mi_uniform_rows(np.array(rows)))


def exp_fading(quick=False, log=print):
    out = []
    Ns = [10, 30, 100, 300] if quick else [10, 30, 100, 300, 1000]
    for kind in ("stamped", "marks"):
        for mu in [0.0, 0.01, 0.1]:
            for N in Ns:
                out.append(dict(kind=kind, mu=mu, N=N, p=0.5, NT=records_NT(N, 0.5, mu, kind)))
    log("S4: " + ", ".join(f"{r['kind']} mu={r['mu']} NT={r['NT']:.1f}" for r in out if r["N"] == Ns[-1]))
    return {"rows": out, "law": "stamped -> linear (L2) even with erasure; marks -> sqrt (L1); "
                               "marks + erasure -> bounded (L0)"}


# ============================================================== S5 window law beyond Markov
def exp_window_hmm(quick=False, seed=25, log=print):
    rng = np.random.default_rng(seed)
    worst = 0.0; worst_case = None; n = 80 if quick else 600
    rises = 0
    for k in range(n):
        d = int(rng.integers(2, 6)); o = int(rng.integers(2, 4))
        P = rng.dirichlet(np.full(d, 0.4), size=d)
        B = rng.dirichlet(np.full(o, 0.5), size=d)  # emission
        p = rng.dirichlet(np.full(d, 0.3))
        Wn = 6
        hist = []
        for t in range(40):
            hist.append(p @ B); p = p @ P
        hist = np.array(hist)
        cnt = [math.exp(mi_uniform_rows(hist[s:s + Wn + 1])) for s in range(40 - Wn)]
        rise = max(np.diff(cnt))
        if rise > 1e-9:
            rises += 1
        if rise > worst:
            worst = rise; worst_case = dict(d=d, o=o, counts=[round(c, 4) for c in cnt[:12]])
    log(f"S5: window count rose in {rises}/{n} hidden-Markov readouts, largest rise {worst:.4f}")
    return {"n": n, "rises": rises, "largest_rise": worst, "example": worst_case}


def run(out, quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    R = {"study": "TS stress tests of the entropy-time laws", "quick": quick}
    t0 = time.time()
    R["S2_arrow"] = exp_arrow(quick, log=log)
    R["S3_relaxation"] = exp_relaxation(quick, log=log)
    R["S4_fading"] = exp_fading(quick, log=log)
    R["S5_window_hmm"] = exp_window_hmm(quick, log=log)
    R["S1_counting"] = exp_counting(quick, log=log)
    R["seconds"] = time.time() - t0
    with open(os.path.join(out, "TS_time_stress.json"), "w") as f:
        json.dump(R, f, indent=1)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="time_stress")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.quick)
