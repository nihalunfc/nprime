"""Study G5: does the arrow of time emerge in stages?

The emergence theory (study G1) calls a property emergent when it carries at least one nat beyond
the shuffled parts, and the hierarchy theorem (study G3) says that the levels of a hierarchy share
one information budget (per-node budgets sum to the total correlation). The flagship paper (Q1)
found that the arrow of time is a fixed-size event: a 90 % correct verdict on the direction of a
film needs 3.285 nats of relative entropy between the forward and reversed films, whatever the
bias. This study applies those three results to the arrow itself, level by level: molecules,
molecular motors and chemical networks, cells, organisms.

Measures (all in nats, k_B = 1).

* Path arrow of a level: A_k(tau) = KL(P[path of level-k observable over tau] || P[reversed path]).
  For a Markov system observed in full it is the entropy produced (Kawai, Parrondo and Van den
  Broeck 2007). Onset of the arrow at level k: tau_k(1) where A_k = 1 nat (the one-nat point of
  G1) and tau_k* where A_k = 3.285 nats (the 90 % arrow of Q1).
* Rhythm arrow of a cycle: a level whose observable is a cycle counter with mean period T and
  long-run randomness r = Var(sum of n periods) / (n T^2) (n large, correlations included) is
  described at the scale of its cycles by a drift-diffusion; the forward and reversed versions
  of that description differ by a = 2 / r nats per cycle. a is the exact path arrow of the
  drift-diffusion, and the thermodynamic uncertainty relation (Barato and Seifert 2015, Gingrich
  et al. 2016) makes it a lower bound on the entropy produced per cycle. For an n-state cycle
  with affinity A, a <= 2 n tanh(A / 2n) (Pietzonka, Barato and Seifert 2016).

Experiments.

E1 Ledger in an exactly solvable motor (six states: three positions x two chemical states, with a
   futile hydrolysis edge). Exact path relative entropies by enumeration of every observed path
   at four nested levels: reactions (edge-resolved), states, positions, a binary readout.
E2 Parts and whole in linear networks (exact Gaussian spectral formula): a single linear readout
   of a stationary Gaussian process is reversible, so the arrow of a linear chemical oscillator
   lives only in the joint motion of its species (synergy); coupled modules.
E3 Cells into tissue (noisy Kuramoto): coupling does not create arrow, it copies it. Single-cell
   rhythm arrow rises from its own value to N times it at synchronisation (K_c = 2D); with
   frequency spread, synchrony makes the collective phase carry the whole budget.
E4 The cycle bound a <= 2n tanh(A/2n) on 20,000 random rings (check of the cited theorem) and
   what it implies for a measured a: at least a/2 states and a nats of affinity per cycle.
E5 Public data at three levels: kinesin-1 steps (MINFLUX, Wolff et al. 2023, via study Q1),
   E. coli cell cycles in mother-machine lineages (Jun lab: Taheri-Araghi et al. 2015, 7 media;
   Si et al. 2019), human heartbeats (PhysioNet nsr2db, 54 subjects, about 24 h each).
E6 Verdicts on the hypotheses: (H1) the levels share one budget (ledger), (H2) the arrow is
   created level by level, (H3) the arrow of a whole is at most the sum of its parts' arrows
   (pooling, the analogue of the G3 budget), (H4) each level has its own onset.

Reproduce with `nprime arrow-stages --out DIR` (about 2 min; downloads 12 MB from PhysioNet's
open-data bucket and 6 MB from github.com/junlabucsd/mother-machine-data on first use).
"""
from __future__ import annotations

import io
import json
import math
import os
import time
import urllib.request
import zipfile

import warnings

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm, solve_continuous_lyapunov

warnings.filterwarnings("ignore", message=".*roundoff.*")
warnings.filterwarnings("ignore", message=".*does not converge.*")
ARROW90 = 2 * 1.2815515655446004 ** 2  # 2 Phi^-1(0.9)^2 = 3.285 nats (Q1)
KB = 1.380649e-23

JUN_COMMIT = "d51c67d946e9857d3e15b38d00e4cc54650b639d"
JUN_RAW = f"https://raw.githubusercontent.com/junlabucsd/mother-machine-data/{JUN_COMMIT}/"
TAHERI_MEDIA = ["synthetic_rich", "TSB", "glucose_12aa", "glucose_6aa", "glucose", "sorbitol", "glycerol"]
SI2019 = "Si_2019_Curr_Biology/20171225_fs104/mm3_otsu/20171225_fs104_otsu_complete_cells.csv"
NSR2DB_ZIP = "https://physionet-open.s3.amazonaws.com/nsr2db/nsr2db-1.0.0.zip"
NSR2DB_SHA256 = "28c7b81bf118a291dd3553339b0e1ab3996a08785ad397e984e458810ed1fa2f"

# energy budgets per cycle (literature values, order of magnitude)
DMU_ATP = 20.0          # k_B T per ATP in cells (Milo and Phillips, Cell Biology by the Numbers)
ECOLI_ATP = 2.7e10      # ATP to build one E. coli cell of ~1 um^3 (Lynch and Marinov 2017, growth cost)
HUMAN_W = 100.0         # resting human power, W (Milo and Phillips); heart alone ~10 % of it
T_BODY = 310.0


def _onset(ns, A, level):
    """First window where the cumulative arrow A(n) reaches `level` (linear interpolation)."""
    ns = np.asarray(ns, float)
    A = np.asarray(A, float)
    hit = np.nonzero(A >= level)[0]
    if len(hit) == 0:
        return None
    i = hit[0]
    if i == 0:
        return float(ns[0] * level / A[0]) if A[0] > 0 else float(ns[0])
    return float(ns[i - 1] + (level - A[i - 1]) * (ns[i] - ns[i - 1]) / (A[i] - A[i - 1]))


# ----------------------------------------------------------------------------- E1 Markov ledger
def motor_model(dmu=6.0, load=1.0, leak=0.3):
    """Six-state motor: position p in {0,1,2} (mod 3) x chemical state c in {0,1}.

    Edges (rates forward/back):
      chem   (p,0) <-> (p,1)    a+ = 2, a- = 2 e^-2            (ATP binding and hydrolysis)
      step   (p,1) <-> (p+1,0)  s+ = 1, s- = e^-(dmu-load-2)   (mechanical step against load)
      futile (p,1) <-> (p,0)    f+ = leak, f- = leak e^-(dmu-2) (hydrolysis without a step)
    Cycle affinities: productive dmu - load, futile dmu. Returns states, edge list, generator."""
    S = [(p, c) for p in range(3) for c in range(2)]
    idx = {s: i for i, s in enumerate(S)}
    ap, am = 2.0, 2.0 * math.exp(-2.0)
    sp, sm = 1.0, math.exp(-(dmu - load - 2.0))
    fp, fm = leak, leak * math.exp(-(dmu - 2.0))
    edges = []  # (i, j, k_ij, k_ji)
    for p in range(3):
        edges.append((idx[(p, 0)], idx[(p, 1)], ap, am))
        edges.append((idx[(p, 1)], idx[((p + 1) % 3, 0)], sp, sm))
        edges.append((idx[(p, 1)], idx[(p, 0)], fp, fm))
    Q = np.zeros((6, 6))
    for i, j, kf, kb in edges:
        Q[i, j] += kf
        Q[j, i] += kb
    Q -= np.diag(Q.sum(1))
    return S, edges, Q


def _stationary(W):
    w, v = np.linalg.eig(W.T)
    pi = np.real(v[:, np.argmin(abs(w - 1))])
    return pi / pi.sum()


def path_kl(W, pi, labels, nmax, cap=300_000):
    """Exact KL(P[o_1..o_n] || P[o_n..o_1]) for the lumped observable labels[state], n = 1..nmax.

    Enumerates every observed path (k^n of them) with the forward algorithm, stationary start."""
    labels = np.asarray(labels)
    k = labels.max() + 1
    masks = [(labels == s).astype(float) for s in range(k)]
    alpha = np.stack([pi * m for m in masks])          # (k, S): paths of length 1
    out = []
    for n in range(1, nmax + 1):
        if n > 1:
            nxt = alpha @ W                             # (k^(n-1), S)
            alpha = (nxt[:, None, :] * np.stack(masks)[None]).reshape(-1, W.shape[0])
        P = alpha.sum(1)
        # reversed index: digits of base k reversed
        m = P.size
        ids = np.arange(m)
        digits = np.stack([(ids // k ** (n - 1 - t)) % k for t in range(n)], axis=1)
        rev = (digits * (k ** np.arange(n))[None, :]).sum(1)   # reversed sequence's index
        Pr = P[rev]
        good = P > 0
        out.append(float(np.sum(P[good] * (np.log(P[good]) - np.log(Pr[good])))))
        if m * k > cap:
            break
    return out


def e1_ledger(quick=False):
    S, edges, Q = motor_model()
    p0 = _stationary(expm(Q * 50.0))
    # thermodynamic entropy production per unit time (edge resolved: every reaction identified)
    sigma_edges = 0.0
    for i, j, kf, kb in edges:
        J = p0[i] * kf - p0[j] * kb
        sigma_edges += J * math.log(kf / kb)
    # state-resolved continuous-time EP (parallel edges merged)
    sigma_states = 0.0
    for i in range(6):
        for j in range(i + 1, 6):
            if Q[i, j] > 0:
                J = p0[i] * Q[i, j] - p0[j] * Q[j, i]
                sigma_states += J * math.log(Q[i, j] / Q[j, i])
    v = sum(p0[i] * kf - p0[j] * kb for (i, j, kf, kb) in edges[1::3])  # steps per unit time
    dt = 0.5
    W = expm(Q * dt)
    pi = _stationary(W)
    sig_dt = float(sum(pi[i] * W[i, j] * math.log(W[i, j] / W[j, i]) for i in range(6) for j in range(6) if i != j))
    levels = {
        "states (6)": [i for i in range(6)],
        "position mod 3": [s[0] for s in S],
        "binary: at site 0?": [int(s[0] == 0) for s in S],
    }
    nmax = {"states (6)": 6, "position mod 3": 11 if not quick else 8, "binary: at site 0?": 17 if not quick else 12}
    res = {}
    for name, lab in levels.items():
        A = path_kl(W, pi, lab, nmax[name])
        ns = list(range(1, len(A) + 1))
        inc = np.diff([0.0] + A)
        rate = float(inc[-1])  # asymptotic increment per step
        # extend linearly beyond enumeration to read onsets that fall later
        n_ext = ns + list(range(len(A) + 1, 4000))
        A_ext = A + [A[-1] + rate * (m - len(A)) for m in range(len(A) + 1, 4000)]
        res[name] = dict(n=ns, A=A, rate_per_step=rate, rate_per_time=rate / dt,
                         onset_1nat_steps=_onset(n_ext, A_ext, 1.0), onset_90_steps=_onset(n_ext, A_ext, ARROW90),
                         extrapolated=bool(A[-1] < ARROW90))
    names = list(levels)
    chain = [res[names[i]]["rate_per_time"] - res[names[i + 1]]["rate_per_time"] for i in range(len(names) - 1)]
    return dict(
        model=dict(dmu=6.0, load=1.0, leak=0.3, dt=dt, steps_per_time=float(v)),
        budget_edges_per_time=sigma_edges, states_continuous_per_time=sigma_states,
        states_discrete_per_time=sig_dt / dt, levels=res,
        exact_check_states=float(abs(res[names[0]]["A"][-1] - (len(res[names[0]]["A"]) - 1) * sig_dt)),
        hidden_between_levels=chain,
        monotone=bool(sigma_edges >= sigma_states >= sig_dt / dt >= res[names[1]]["rate_per_time"] >= res[names[2]]["rate_per_time"] >= 0),
    )


# ----------------------------------------------------------------------------- E2 Gaussian parts/whole
def ou_sigma(B, D):
    """Entropy production (= path KL rate forward vs reversed) of dx = -B x dt + sqrt(2D) dW."""
    C = solve_continuous_lyapunov(B, 2 * D)
    M = B @ C - D
    return float(np.trace(M.T @ np.linalg.solve(D, M) @ np.linalg.inv(C)))


def ou_projection_rate(B, D, P):
    """Exact KL rate between the stationary Gaussian process y = P x and its time reversal,
    from the spectral formula (1/4pi) int [tr(S_R^-1 S) - d - ln det(S_R^-1 S)] dw, S_R(w) = S(w)^T."""
    n = B.shape[0]
    d = P.shape[0]
    I = np.eye(n)

    def S(w):
        G = np.linalg.inv(B + 1j * w * I)
        return P @ G @ (2 * D) @ G.conj().T @ P.T

    def f(w):
        s = S(w)
        X = np.linalg.solve(s.T, s)
        val = np.trace(X).real - d - np.log(np.linalg.det(X)).real
        return val

    scale = float(np.max(abs(np.linalg.eigvals(B))))
    tot = 0.0
    edges = [0, scale * 0.1, scale, scale * 10, scale * 100, np.inf]
    for a, b in zip(edges[:-1], edges[1:]):
        tot += quad(f, a, b, limit=400, epsabs=1e-12, epsrel=1e-10)[0]
    return tot / (2 * math.pi)  # (1/4pi) * 2 * int_0^inf


def rotation(gamma, w):
    return np.array([[gamma, -w], [w, gamma]])


def e2_parts_whole():
    out = {}
    # single damped rotation: closed form 2 w^2 / gamma, per cycle 4 pi w / gamma
    g, w, d = 0.3, 2 * math.pi, 0.7
    B = rotation(g, w)
    D = d * np.eye(2)
    out["single"] = dict(gamma=g, omega=w, sigma_closed=2 * w * w / g, sigma_ou=ou_sigma(B, D),
                         sigma_spectral=ou_projection_rate(B, D, np.eye(2)),
                         one_coordinate=ou_projection_rate(B, D, np.eye(2)[:1]),
                         per_cycle=4 * math.pi * w / g)
    # onset of a network's arrow in quality factor: per cycle 4 pi w/gamma = 1 nat and 3.285 nats
    out["onset_quality"] = dict(w_over_gamma_1nat=1 / (4 * math.pi), w_over_gamma_90=ARROW90 / (4 * math.pi))
    # three coupled modules, coupling kappa on the x coordinates (diffusive)
    rows = []
    for kappa in [0.0, 0.3, 1.0, 3.0, 10.0]:
        ws = 2 * math.pi * np.array([1.0, 1.15, 0.85])
        B = np.zeros((6, 6))
        for m in range(3):
            B[2 * m:2 * m + 2, 2 * m:2 * m + 2] = rotation(0.3, ws[m])
        L = np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], float) * kappa
        for a in range(3):
            for b in range(3):
                B[2 * a, 2 * b] += L[a, b]
                B[2 * a + 1, 2 * b + 1] += L[a, b]
        D = 0.7 * np.eye(6)
        whole = ou_sigma(B, D)
        whole_spec = ou_projection_rate(B, D, np.eye(6))
        parts = [ou_projection_rate(B, D, np.eye(6)[2 * m:2 * m + 2]) for m in range(3)]
        Pc = np.zeros((2, 6))
        Pc[0, ::2] = 1
        Pc[1, 1::2] = 1
        coll = ou_projection_rate(B, D, Pc)
        scal = ou_projection_rate(B, D, Pc[:1])
        rows.append(dict(kappa=kappa, whole=whole, whole_spectral=whole_spec, parts=parts, sum_parts=float(sum(parts)),
                         collective=coll, scalar=scal, synergy=whole - float(sum(parts))))
    out["modules"] = rows
    return out


# ----------------------------------------------------------------------------- E3 Kuramoto
def kuramoto_run(N, K, Dn, omegas, T, dt, rng, lag):
    phi = rng.uniform(0, 2 * np.pi, N)
    steps = int(T / dt)
    burn = int(min(20.0, T / 5) / dt)
    rec_every = max(1, int(0.05 / dt))
    trace = []
    sq = math.sqrt(2 * Dn * dt)
    for s in range(steps + burn):
        z = np.exp(1j * phi).mean()
        drift = omegas + K * np.imag(z * np.exp(-1j * phi))
        phi = phi + drift * dt + sq * rng.standard_normal(N)
        if s >= burn and (s - burn) % rec_every == 0:
            trace.append(phi.copy())
    tr = np.array(trace)
    h = rec_every * dt
    L = int(round(lag / h))
    inc = tr[L:] - tr[:-L]
    vel = inc.mean(0) / (L * h)
    Di = inc.var(0) / (2 * L * h)
    mbar = tr.mean(1)
    incm = mbar[L:] - mbar[:-L]
    Dm = incm.var() / (2 * L * h)
    vm = incm.mean() / (L * h)
    r = float(np.abs(np.exp(1j * tr).mean(1)).mean())
    return dict(vel=vel, Di=Di, Dm=Dm, vm=vm, r=r)


def e3_kuramoto(quick=False, seed=11):
    rng = np.random.default_rng(seed)
    N = 32 if quick else 64
    w0 = 2 * math.pi
    Dn = w0 * w0 / 2.0  # single-cell rhythm arrow = 2 pi w0 / Dn = 2 nats per cycle (motor-like)
    Kc = 2 * Dn
    T = 120.0 if quick else 400.0
    dt = 0.002
    out = dict(N=N, omega=w0, D=Dn, Kc=Kc, single_cell_arrow_per_cycle=2 * math.pi * w0 / Dn,
               budget_per_cycle=N * 2 * math.pi * w0 / Dn, identical=[], spread=[])
    grid = [0.0, 0.5, 0.9, 1.1, 1.5, 2.0, 3.0] if quick else [0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0]
    for k in grid:
        res = kuramoto_run(N, k * Kc, Dn, np.full(N, w0), T, dt, rng, lag=5.0)
        a_i = 2 * math.pi * res["vel"] ** 2 / (res["Di"] * w0)          # per cycle of the mean period
        out["identical"].append(dict(K_over_Kc=k, r=res["r"], redundancy=float(np.median(Dn / res["Di"])),
                                     single_arrow_per_cycle=float(np.median(a_i)),
                                     collective_arrow_per_cycle_sim=float(2 * math.pi * res["vm"] ** 2 / (res["Dm"] * w0)),
                                     collective_arrow_per_cycle_exact=float(N * 2 * math.pi * w0 / Dn)))
    # exact identity: the coupling terms sum to zero, so the mean unwrapped phase obeys
    # d(phibar) = mean(w) dt + sqrt(2 D / N) dW for every K; its arrow is N mean(w)^2 / D per unit time.
    # With identical cells that equals the joint entropy production N w v / D (v = w): the collective
    # phase always carries the whole budget, and coupling only decides whether single cells carry it too.
    ks = [x["K_over_Kc"] for x in out["identical"]]
    a_i = [x["single_arrow_per_cycle"] for x in out["identical"]]
    out["K_single_decisive"] = _onset(ks, a_i, ARROW90)
    # frequency spread (sd 30 %): joint EP = sum w_i v_i / D; collective = N mean(w)^2 / D exactly
    om = w0 * (1 + 0.3 * rng.standard_normal(N))
    for k in grid:
        res = kuramoto_run(N, k * Kc, Dn, om, T, dt, rng, lag=5.0)
        budget = float(np.sum(om * res["vel"]) / Dn)
        coll = float(N * om.mean() ** 2 / Dn)
        out["spread"].append(dict(K_over_Kc=k, r=res["r"], budget_rate=budget, collective_rate=coll,
                                  collective_rate_sim=float(res["vm"] ** 2 / res["Dm"]),
                                  captured=coll / budget, velocity_spread=float(res["vel"].std() / w0)))
    return out


# ----------------------------------------------------------------------------- E4 cycle bound
def ring_JD(kf, kb):
    """Exact mean J and diffusion D of the cycle counter of a unicyclic ring (rates kf[i]: i -> i+1,
    kb[i]: i+1 -> i), from second-order perturbation of the tilted generator's top eigenvalue:
    lambda1 = 1^T M1 p, lambda2 = 1^T M2 p + 2 1^T M1 x with M0 x = -(M1 - lambda1) p, 1^T x = 0."""
    n = len(kf)
    M0 = np.zeros((n, n))
    M1 = np.zeros((n, n))
    M2 = np.zeros((n, n))
    for i in range(n):
        j = (i + 1) % n
        M0[j, i] += kf[i]
        M0[i, j] += kb[i]
        M0[i, i] -= kf[i]
        M0[j, j] -= kb[i]
        if i == n - 1:  # counting edge n-1 -> 0
            M1[j, i] += kf[i]
            M1[i, j] -= kb[i]
            M2[j, i] += kf[i]
            M2[i, j] += kb[i]
    one = np.ones(n)
    Aug = np.vstack([M0, one])
    p = np.linalg.lstsq(Aug, np.r_[np.zeros(n), 1.0], rcond=None)[0]
    l1 = one @ M1 @ p
    x = np.linalg.lstsq(Aug, np.r_[-(M1 @ p - l1 * p), 0.0], rcond=None)[0]
    l2 = one @ M2 @ p + 2 * one @ M1 @ x
    return float(l1), float(l2 / 2)


def e4_cycle_bound(quick=False, seed=5):
    rng = np.random.default_rng(seed)
    trials = 2000 if quick else 20000
    worst = 0.0
    rows = []
    for t in range(trials):
        n = int(rng.integers(2, 11))
        kf = np.exp(rng.normal(0, 1.5, n))
        kb = np.exp(rng.normal(0, 1.5, n))
        A = float(np.sum(np.log(kf / kb)))
        if A < 0:
            kf, kb = kb, kf
            A = -A
        if A < 1e-6:
            continue
        J, D = ring_JD(kf, kb)
        a = J / D  # rhythm arrow per cycle = (J^2/D)/J
        bound = 2 * n * math.tanh(A / (2 * n))
        worst = max(worst, a / bound)
        if t < 400:
            rows.append(dict(n=n, A=A, a=a, bound=bound))
    # uniform rings saturate: a = 2 n tanh(A/2n)
    uni = []
    for n in [1, 2, 4, 8, 16]:
        for A in [0.5, 2.0, 8.0, 32.0, 128.0]:
            kp = 1.0
            km = math.exp(-A / n)
            J, D = ring_JD(np.full(n, kp), np.full(n, km)) if n > 1 else ((kp - km), (kp + km) / 2)
            uni.append(dict(n=n, A=A, a=J / D, bound=2 * n * math.tanh(A / (2 * n))))
    return dict(trials=trials, max_ratio_to_bound=worst, sample=rows, uniform=uni)


# ----------------------------------------------------------------------------- data
def _get(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "nprime-research-client"})
        with urllib.request.urlopen(req, timeout=180) as r, open(path + ".part", "wb") as f:
            f.write(r.read())
        os.replace(path + ".part", path)
    return path


def randomness_curve(seqs, ns):
    """r(n) = Var(sum of n consecutive periods) / (n <T>^2), pooled over sequences, overlapping windows."""
    allv = np.concatenate([s for s in seqs if len(s)])
    T = allv.mean()
    out = []
    for n in ns:
        sums = []
        for s in seqs:
            if len(s) >= n:
                c = np.concatenate([[0.0], np.cumsum(s)])
                sums.append(c[n:] - c[:-n])
        if not sums:
            out.append(None)
            continue
        x = np.concatenate(sums)
        out.append(float(x.var() / (n * T * T)) if len(x) > 5 else None)
    return T, out


def shuffle_pool(seqs, rng):
    """Shuffle null of G1: pool every period of the system, permute, and cut back into sequences of
    the same lengths. Same parts, order and grouping destroyed (independent, identically distributed)."""
    allv = rng.permutation(np.concatenate(seqs))
    out, i = [], 0
    for x in seqs:
        out.append(allv[i:i + len(x)])
        i += len(x)
    return out


def lineage_randomness(seqs, K=3):
    """Long-run randomness with lineage correlations: (C0 + 2 sum_{k<=K} C_k) / <T>^2."""
    allv = np.concatenate(seqs)
    T = allv.mean()
    C = []
    for k in range(K + 1):
        num, den = 0.0, 0
        for s in seqs:
            x = s - T
            if len(x) > k:
                num += float(np.dot(x[:len(x) - k], x[k:]))
                den += len(x) - k
        C.append(num / den)
    return T, C[0] / T ** 2, (C[0] + 2 * sum(C[1:])) / T ** 2, C


def _bootstrap(seqs, fn, B=300, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    m = len(seqs)
    for _ in range(B):
        pick = [seqs[i] for i in rng.integers(0, m, m)]
        vals.append(fn(pick))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def load_ecoli(cache):
    """Mother-cell lineages: generation times in minutes, one array per channel."""
    sets = {}
    for med in TAHERI_MEDIA:
        p = _get(JUN_RAW + f"Taheri_2015_Curr_Biology/Kymograph_1D_Published_2015/{med}.txt",
                 os.path.join(cache, "jun", f"taheri_{med}.txt"))
        txt = open(p).read().replace("\r", "\n").strip().split("\n")
        head = txt[0].split("\t")
        rows = [r.split("\t") for r in txt[1:]]
        a = np.array([[float(x) for x in r] for r in rows if len(r) == len(head)])
        seqs, cur, key = [], [], None
        for fov, ch, _el, g in a[:, :4]:
            k = (fov, ch)
            if k != key and cur:
                seqs.append(np.array(cur))
                cur = []
            key = k
            cur.append(g)
        if cur:
            seqs.append(np.array(cur))
        sets[f"Taheri 2015, {med.replace('_', ' + ').replace('aa', ' aa')}"] = seqs
    p = _get(JUN_RAW + SI2019, os.path.join(cache, "jun", "si2019_otsu.csv"))
    lines = open(p).read().strip().split("\n")
    head = lines[0].split(",")
    ix = {h: i for i, h in enumerate(head)}
    rec = {}
    for ln in lines[1:]:
        f = ln.split(",")
        if f[ix["birth_label"]] != "1":
            continue
        k = (f[ix["fov"]], f[ix["peak"]])
        rec.setdefault(k, []).append((float(f[ix["birth_time"]]), float(f[ix["division_time"]]), float(f[ix["tau"]])))
    seqs = []
    for k, v in rec.items():
        v.sort()
        cur = [v[0][2]]
        for (b0, d0, _), (b1, d1, t1) in zip(v[:-1], v[1:]):
            if b1 == d0:
                cur.append(t1)
            else:
                seqs.append(np.array(cur))
                cur = [t1]
        seqs.append(np.array(cur))
    sets["Si 2019, MOPS glycerol + 11 aa"] = seqs
    return sets


def e5_ecoli(cache, quick=False):
    sets = load_ecoli(cache)
    rows = []
    for name, seqs in sets.items():
        seqs = [s for s in seqs if len(s) >= 2]
        T, r0, rK, C = lineage_randomness(seqs)
        ns = [1, 2, 4, 8]
        Tn, rn = randomness_curve(seqs, ns)
        # shuffle null (G1): pool and permute generation times -> independent parts
        rng = np.random.default_rng(3)
        sh = []
        for _ in range(40 if quick else 200):
            sh.append(randomness_curve(shuffle_pool(seqs, rng), ns)[1])
        sh = np.array(sh, float)
        A_real = [2 * n / x for n, x in zip(ns, rn)]
        A_null = [2 * n / x for n, x in zip(ns, sh.mean(0))]
        A_null_hi = [float(np.percentile(2 * n / sh[:, i], 99.5)) for i, n in enumerate(ns)]
        collective = [a - b for a, b in zip(A_real, A_null)]
        ci = _bootstrap(seqs, lambda s: 2 / lineage_randomness(s)[2], B=100 if quick else 300)
        a = 2 / rK
        budget = ECOLI_ATP * DMU_ATP
        rows.append(dict(set=name, lineages=len(seqs), cycles=int(sum(len(s) for s in seqs)), T_min=float(T),
                         cv=float(math.sqrt(r0)), r_renewal=float(r0), r_lineage=float(rK),
                         lag_corr=[float(c / C[0]) for c in C[1:]], ns=ns, r_n=rn, r_n_shuffled=[float(x) for x in sh.mean(0)],
                         A_n=A_real, A_n_shuffled=A_null, A_n_shuffled_995=A_null_hi, collective_A_n=collective,
                         collective_significant=[bool(a > h) for a, h in zip(A_real, A_null_hi)],
                         a_per_cycle=float(a), a_ci=ci, a_renewal=float(2 / r0),
                         onset_1nat_cycles=1 / a, onset_90_cycles=ARROW90 / a,
                         onset_90_min=float(ARROW90 / a * T), min_states=a / 2,
                         budget_kT_per_cycle=budget, visible_fraction=a / budget))
    return rows


def _read_ann(b):
    w = np.frombuffer(b, dtype="<u2")
    i, t = 0, 0
    S, T = [], []
    while i < len(w):
        a = int(w[i] >> 10)
        I = int(w[i] & 1023)
        if a == 0 and I == 0:
            break
        if a == 59:
            t += (int(w[i + 1]) << 16) + int(w[i + 2])
            i += 3
            continue
        if a == 63:
            i += 1 + (I + 1) // 2
            continue
        if a in (60, 61, 62):
            i += 1
            continue
        t += I
        S.append(t)
        T.append(a)
        i += 1
    return np.array(S), np.array(T)


def load_nsr2db(cache):
    p = _get(NSR2DB_ZIP, os.path.join(cache, "nsr2db", "nsr2db-1.0.0.zip"))
    import hashlib
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    z = zipfile.ZipFile(p)
    recs = {}
    for nm in sorted(z.namelist()):
        if nm.endswith(".ecg"):
            s, t = _read_ann(z.read(nm))
            beats = s[t != 14] / 128.0          # drop '~' (signal quality) marks; 128 Hz annotations
            rr = np.diff(beats)
            ok = (rr > 0.3) & (rr < 2.0)
            # clean stretches of consecutive accepted intervals
            segs, cur = [], []
            for x, g in zip(rr, ok):
                if g:
                    cur.append(x)
                elif cur:
                    segs.append(np.array(cur))
                    cur = []
            if cur:
                segs.append(np.array(cur))
            recs[os.path.basename(nm)[:-4]] = segs
    return recs, h


def e5_heart(cache, quick=False):
    recs, h = load_nsr2db(cache)
    ns = [1, 3, 10, 30, 100, 300, 1000, 3000]
    rows = []
    for name, segs in recs.items():
        if quick and len(rows) >= 12:
            break
        T, rn = randomness_curve(segs, ns)
        a_n = [2 / x if x else None for x in rn]
        d = np.concatenate([np.diff(x) for x in segs if len(x) > 1])
        a_local = 4 * T * T / float(np.mean(d * d))      # 2 T^2 / (RMSSD^2 / 2): beat-to-beat precision
        rng = np.random.default_rng(4)
        sh = np.array([randomness_curve(shuffle_pool(segs, rng), ns)[1] for _ in range(3 if quick else 10)], float)
        A_null = [2 * n / x for n, x in zip(ns, sh.mean(0))]
        A_cum = [n * a for n, a in zip(ns, a_n)]  # arrow accumulated over n beats (rhythm description at scale n)
        budget = HUMAN_W * T / (KB * T_BODY)
        rows.append(dict(record=name, beats=int(sum(len(s) for s in segs)), T_s=float(T), cv=float(math.sqrt(rn[0])),
                         r_n=rn, a_n=a_n, A_cum=A_cum, A_cum_shuffled=A_null, a_per_beat=a_n[0], a_local=a_local,
                         onset_90_beats=ARROW90 / a_n[0], onset_90_s=float(ARROW90 / a_n[0] * T),
                         min_states=a_n[0] / 2, budget_kT_per_beat=budget, visible_fraction=a_n[0] / budget))
    agg = {}
    for key in ["T_s", "cv", "a_per_beat", "a_local", "onset_90_s", "visible_fraction"]:
        v = np.array([r[key] for r in rows])
        agg[key] = dict(median=float(np.median(v)), q10=float(np.percentile(v, 10)), q90=float(np.percentile(v, 90)))
    agg["a_n_median"] = [float(np.median([r["a_n"][i] for r in rows])) for i in range(len(ns))]
    agg["ns"] = ns
    agg["A_cum_median"] = [float(np.median([r["A_cum"][i] for r in rows])) for i in range(len(ns))]
    agg["A_cum_shuffled_median"] = [float(np.median([r["A_cum_shuffled"][i] for r in rows])) for i in range(len(ns))]
    return dict(sha256=h, subjects=len(rows), rows=rows, summary=agg)


def e5_kinesin(q1_path):
    d = json.load(open(q1_path))
    rows = []
    for c in d["kinesin"]["conditions"]:
        if not c.get("atp", True):
            continue
        a = 2 / c["r"]
        q = c["n_back"] / c["n_steps"]
        p = 1 - q
        direction = (p - q) * math.log(p / q) if q > 0 else None
        rows.append(dict(condition=c["condition"], steps=c["n_steps"], back=c["n_back"], r=c["r"],
                         a_per_step=a, a_ci=[2 / c["r_ci"][1], 2 / c["r_ci"][0]],
                         direction_per_step=direction, onset_90_steps=ARROW90 / a,
                         onset_90_s=ARROW90 / a * c["mean_dwell"], budget_kT_per_step=DMU_ATP,
                         visible_fraction=a / DMU_ATP, min_states=a / 2))
    return rows


# ----------------------------------------------------------------------------- run
def run(out="arrow-stages", quick=False, cache=None, q1="docs/results/Q1_real_clocks.json"):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    cache = cache or os.path.join(out, "cache")
    res = dict(study="G5 arrow of time in stages", quick=quick, arrow90=ARROW90)
    res["E1_ledger"] = e1_ledger(quick)
    print("E1", round(time.time() - t0, 1), "s")
    res["E2_parts_whole"] = e2_parts_whole()
    print("E2", round(time.time() - t0, 1), "s")
    res["E3_kuramoto"] = e3_kuramoto(quick)
    print("E3", round(time.time() - t0, 1), "s")
    res["E4_cycle_bound"] = e4_cycle_bound(quick)
    print("E4", round(time.time() - t0, 1), "s")
    data = {}
    if os.path.exists(q1):
        data["kinesin"] = e5_kinesin(q1)
    try:
        data["ecoli"] = e5_ecoli(cache, quick)
    except Exception as e:  # network
        data["ecoli_error"] = repr(e)
    try:
        data["heart"] = e5_heart(cache, quick)
    except Exception as e:
        data["heart_error"] = repr(e)
    res["E5_data"] = data
    print("E5", round(time.time() - t0, 1), "s")
    res["E6_levels"] = levels_table(res)
    res["provenance"] = dict(
        jun_lab=f"github.com/junlabucsd/mother-machine-data @ {JUN_COMMIT} (BSD-3-Clause)",
        nsr2db=f"{NSR2DB_ZIP} (PhysioNet, ODC-By 1.0), sha256 {NSR2DB_SHA256}",
        kinesin="docs/results/Q1_real_clocks.json (study Q1; Wolff et al. 2023, Zenodo 10.5281/zenodo.7565676, CC BY 4.0)",
        seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


def levels_table(res):
    """One row per level: arrow per cycle, onset, budget per cycle, visible fraction."""
    d = res["E5_data"]
    rows = [dict(level="molecule", system="one ATP hydrolysis (reaction resolved)",
                 a_low=DMU_ATP, a_high=DMU_ATP, budget=DMU_ATP, note="whole budget visible if each reaction and its reverse are seen")]
    if "kinesin" in d and d["kinesin"]:
        a = [r["a_per_step"] for r in d["kinesin"]]
        di = [r["direction_per_step"] for r in d["kinesin"] if r["direction_per_step"]]
        rows.append(dict(level="motor", system=f"kinesin-1 8 nm steps ({len(a)} conditions)", a_low=min(a), a_high=max(a),
                         direction_low=min(di), direction_high=max(di), budget=DMU_ATP,
                         onset90_cycles=[ARROW90 / max(a), ARROW90 / min(a)]))
    rows.append(dict(level="network", system="linear chemical oscillator (model)", a_low=None, a_high=None,
                     note="arrow per cycle 4 pi w/gamma, all of it in correlations between species"))
    if "ecoli" in d:
        a = [r["a_per_cycle"] for r in d["ecoli"]]
        rows.append(dict(level="cell", system=f"E. coli division cycle ({len(a)} conditions)", a_low=min(a), a_high=max(a),
                         budget=ECOLI_ATP * DMU_ATP, onset90_cycles=[ARROW90 / max(a), ARROW90 / min(a)]))
    if "heart" in d:
        s = d["heart"]["summary"]
        rows.append(dict(level="organism", system=f"human heartbeat ({d['heart']['subjects']} subjects, 24 h)",
                         a_low=s["a_per_beat"]["q10"], a_high=s["a_per_beat"]["q90"], a_median=s["a_per_beat"]["median"],
                         a_day_scale=s["a_n_median"][-1], budget=HUMAN_W * s["T_s"]["median"] / (KB * T_BODY),
                         onset90_cycles=[ARROW90 / s["a_per_beat"]["q90"], ARROW90 / s["a_per_beat"]["q10"]]))
    return rows
