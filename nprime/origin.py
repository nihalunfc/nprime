"""Study T3: does motion make time, or time make motion?

Companion to the flagship paper Q1 ("How much time is there?") and the entropic-time model
(S = k n ln x). It splits "time" into three things and asks which of them motion supplies and which
entropy supplies, with no background clock anywhere:

  O1  order     shuffled snapshots of a moving system, re-ordered from the snapshots alone
                (motion gives a line, or a loop if the motion is periodic, but not a direction)
  O2  duration  Jacobi / ephemeris time: Newtonian duration rebuilt from the change of
                configuration alone (zero-energy N-body problem)
  O3  direction the Janus point: a zero-energy N-body system has a unique minimum of its size
                (Lagrange-Jacobi, proven) and shape complexity grows away from it on both sides,
                so there are two arrows pointing away from one point
  O4  the entropic past is finite: if time is counted as entropy (tau = (S - S_min)/k ln x), the
                count of time before any moment is finite and starts at the entropy minimum
  O5  local vs global time counts: subadditive for independent parts, redundant for shared
                records, and a global time with no local time at all (XOR, Bell phase)
  O6  the relativity of entropy: entropy and the time count are invariants (counts), their
                rates are relative exactly as dt is; entropy is relative to the observer's
                resolution (coarse-graining) and, at horizons, to the observer's worldline

Every number in the paper comes from `run()`; `--quick` runs a small version for CI.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import xlogy
from scipy.stats import kendalltau


def _h(p):
    p = np.asarray(p, float)
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p))


# ----------------------------------------------------------------------------- seriation
def seriate(X):
    """Order snapshots (rows of X) from the snapshots alone: start at an end of the cloud and
    walk to the nearest unvisited snapshot. Returns the order and the closure ratio
    (distance last->first divided by the median step), which is ~1 for a loop and >>1 for a line."""
    n = len(X)
    sq = (X * X).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))
    a = int(np.argmax(D[0]))          # farthest from an arbitrary snapshot = an end
    order = [a]
    seen = np.zeros(n, bool)
    seen[a] = True
    cur = a
    for _ in range(n - 1):
        d = D[cur].copy()
        d[seen] = np.inf
        cur = int(np.argmin(d))
        order.append(cur)
        seen[cur] = True
    order = np.array(order)
    steps = D[order[:-1], order[1:]]
    return order, float(D[order[-1], order[0]] / np.median(steps)), float(steps.max() / np.median(steps))


def _tau_abs(order):
    """|Kendall tau| between recovered and true order (true index = snapshot id)."""
    t, _ = kendalltau(np.arange(len(order)), order)
    return float(abs(t)), float(np.sign(t))


def _cyclic_tau(order, n):
    """Best |Kendall tau| over rotations of a recovered loop (a loop has no start)."""
    best = 0.0
    for s in range(0, n, max(1, n // 50)):
        t, _ = kendalltau(np.arange(n), np.roll(order, s))
        best = max(best, abs(t))
    return float(best)


# ----------------------------------------------------------------------------- O1: order
def o1_order(rng, quick=False):
    out = {}
    nsnap = 300 if quick else 600

    # (a) relaxing gas: K Brownian particles released from a corner of a unit box (reflecting walls)
    K, steps = 300, 2 * nsnap
    pos = 0.05 * rng.random((K, 2))
    snaps, ent = [], []
    sig = 0.04
    for s in range(steps):
        pos += sig * rng.standard_normal(pos.shape)
        pos = np.abs(pos)
        pos = 1 - np.abs(1 - pos)
        snaps.append(pos.ravel().copy())
        H, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=8, range=[[0, 1], [0, 1]])
        q = H.ravel() / K
        ent.append(float(-(xlogy(q, q)).sum()))
    X = np.array(snaps)
    perm = rng.permutation(steps)
    order, closure, gap = seriate(X[perm])
    rec = perm[order]
    tau, sgn = _tau_abs(rec)
    ent = np.array(ent)
    e_rec = ent[rec]
    k = max(5, steps // 20)
    arrow_ok = bool((e_rec[:k].mean() < e_rec[-k:].mean()) == (rec[0] < rec[-1]))
    # entropy alone: rank snapshots by coarse entropy
    tau_ent, _ = kendalltau(np.arange(steps), ent)
    teq = int(np.argmax(ent > ent[-50:].mean() - 2 * ent[-50:].std()))
    tau_ent_late, _ = kendalltau(np.arange(teq, steps), ent[teq:])
    out["gas"] = dict(K=K, snapshots=steps, tau_motion=tau, closure=closure, arrow_from_entropy_correct=arrow_ok,
                      tau_entropy_only=float(tau_ent), equilibrium_step=teq,
                      tau_entropy_only_after_equilibrium=float(tau_ent_late),
                      S_start=float(ent[0]), S_end=float(ent[-1]), S_max=float(np.log(64)))
    out["gas_series"] = dict(ent=ent.tolist(), rec=rec.tolist())

    # (b) reversible periodic motion: oscillators with integer frequencies (period 2 pi)
    M = 12
    w = rng.integers(1, 6, M).astype(float)
    ph = rng.random(M) * 2 * np.pi
    tt = np.linspace(0, 2 * np.pi, nsnap, endpoint=False)
    Y = np.concatenate([np.cos(np.outer(tt, w) + ph), np.sin(np.outer(tt, w) + ph) / 1.0], 1)
    perm = rng.permutation(nsnap)
    order, closure_p, _ = seriate(Y[perm])
    rec = perm[order]
    out["periodic"] = dict(oscillators=M, snapshots=nsnap, closure=closure_p,
                           tau_line=_tau_abs(rec)[0], tau_loop=_cyclic_tau(rec, nsnap),
                           distinct_states_per_period=nsnap)
    out["periodic_rec"] = rec.tolist()
    # time count of a periodic motion: N_T saturates at the number of distinguishable phases
    out["periodic"]["note"] = "loop closes: order recovered only up to rotation and reflection"
    return out


# ----------------------------------------------------------------------------- N-body (O2, O3)
def _nbody_rhs(m, eps2):
    n = len(m)

    def f(t, y):
        q = y[:3 * n].reshape(n, 3)
        v = y[3 * n:]
        d = q[None, :, :] - q[:, None, :]
        r2 = (d * d).sum(2) + eps2
        np.fill_diagonal(r2, np.inf)
        a = (m[None, :, None] * d / r2[:, :, None] ** 1.5).sum(1)
        return np.concatenate([v, a.ravel()])
    return f


def _V(q, m, eps2):
    d = q[:, None, :] - q[None, :, :]
    r = np.sqrt((d * d).sum(2) + eps2)
    iu = np.triu_indices(len(m), 1)
    return -float((m[:, None] * m[None, :])[iu] @ (1 / r[iu]))


def _complexity(q, m):
    """Barbour-Koslowski-Mercati shape complexity C_S = l_rms / l_mhl (scale invariant)."""
    M = m.sum()
    d = q[:, None, :] - q[None, :, :]
    r = np.sqrt((d * d).sum(2))
    iu = np.triu_indices(len(m), 1)
    mm = (m[:, None] * m[None, :])[iu]
    l_rms = math.sqrt(float(mm @ (r[iu] ** 2))) / M
    l_mhl = M ** 2 / float(mm @ (1 / r[iu]))
    return l_rms / l_mhl


def _bound_pairs(q, v, m, eps2):
    n = len(m)
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            mu = m[i] * m[j] / (m[i] + m[j])
            dv = v[i] - v[j]
            r = math.sqrt(float(((q[i] - q[j]) ** 2).sum()) + eps2)
            if 0.5 * mu * float(dv @ dv) - m[i] * m[j] / r < 0:
                c += 1
    return c


def nbody_janus(rng, n=8, T=12.0, quick=False, eps=1e-3):
    m = rng.uniform(0.5, 1.5, n)
    q = rng.standard_normal((n, 3))
    v = rng.standard_normal((n, 3)) * 0.3
    M = m.sum()
    q -= (m[:, None] * q).sum(0) / M
    v -= (m[:, None] * v).sum(0) / M
    # remove angular momentum: subtract rigid rotation omega x q with L = I omega
    L = (m[:, None] * np.cross(q, v)).sum(0)
    Itens = sum(mi * (float(qi @ qi) * np.eye(3) - np.outer(qi, qi)) for mi, qi in zip(m, q))
    om = np.linalg.solve(Itens, L)
    v -= np.cross(om, q)
    eps2 = eps * eps
    Vq = _V(q, m, eps2)
    Tk = 0.5 * float((m[:, None] * v * v).sum())
    v *= math.sqrt(-Vq / Tk)                     # E = T + V = 0 exactly
    y0 = np.concatenate([q.ravel(), v.ravel()])
    f = _nbody_rhs(m, eps2)
    npts = 1500 if quick else 4000
    res = {}
    for sgn in (+1, -1):
        te = np.linspace(0, sgn * T, npts)
        sol = solve_ivp(f, (0, sgn * T), y0, method="DOP853", t_eval=te, rtol=1e-10, atol=1e-12)
        res[sgn] = sol
    t = np.concatenate([res[-1].t[::-1], res[1].t[1:]])
    Y = np.concatenate([res[-1].y[:, ::-1], res[1].y[:, 1:]], 1).T
    Q = Y[:, :3 * n].reshape(-1, n, 3)
    Vv = Y[:, 3 * n:].reshape(-1, n, 3)
    Imom = (m[None, :, None] * Q * Q).sum((1, 2))
    E = np.array([0.5 * float((m[:, None] * vv * vv).sum()) + _V(qq, m, eps2) for qq, vv in zip(Q, Vv)])
    Vt = np.array([_V(qq, m, eps2) for qq in Q])
    CS = np.array([_complexity(qq, m) for qq in Q])
    return dict(m=m, t=t, Q=Q, Vv=Vv, I=Imom, E=E, V=Vt, CS=CS, eps2=eps2)


def o2_duration(sim):
    """Ephemeris (Jacobi) time from the configurations alone: dt = sqrt(sum m |dq|^2 / 2(E - V))."""
    m, Q, t = sim["m"], sim["Q"], sim["t"]
    dq2 = (m[None, :, None] * np.diff(Q, axis=0) ** 2).sum((1, 2))
    Qm = 0.5 * (Q[1:] + Q[:-1])
    Vm = np.array([_V(qq, m, sim["eps2"]) for qq in Qm])
    dt = np.sqrt(dq2 / (2 * (0.0 - Vm)))
    tj = np.concatenate([[0], np.cumsum(dt)])
    true = t - t[0]
    err = np.abs(tj - true) / true[-1]
    return dict(max_rel_error=float(err.max()), final_rel_error=float(abs(tj[-1] - true[-1]) / true[-1]),
                energy_drift=float(np.abs(sim["E"]).max()), samples=int(len(t)), tj=tj, true=true)


def o3_janus(sim, rng):
    t, I, CS = sim["t"], sim["I"], sim["CS"]
    j = int(np.argmin(I))
    tJ = float(t[j])
    d2I = np.gradient(np.gradient(I, t), t)
    # Lagrange-Jacobi check: I'' = 4E - 2V (pure Newtonian, eps -> 0)
    lj = 4 * sim["E"] - 2 * sim["V"]
    lj_err = float(np.median(np.abs(d2I[5:-5] - lj[5:-5]) / np.abs(lj[5:-5])))
    # complexity trend away from the Janus point on each side
    left, right = CS[:j + 1][::-1], CS[j:]
    def growth(x):
        k = max(5, len(x) // 10)
        return float(x[-k:].mean() / x[:k].mean())
    pairs = [_bound_pairs(sim["Q"][i], sim["Vv"][i], sim["m"], sim["eps2"]) for i in (0, j, len(t) - 1)]
    # seriation of shuffled configurations (positions only)
    n = len(t)
    idx = np.linspace(0, n - 1, min(n, 800)).astype(int)
    X = sim["Q"][idx].reshape(len(idx), -1)
    perm = rng.permutation(len(idx))
    order, closure, _ = seriate(X[perm])
    rec = perm[order]
    tau, _ = _tau_abs(rec)
    jr = int(np.argmin(sim["I"][idx][rec]))
    janus_found = float(abs(t[idx][rec][jr] - tJ))
    return dict(t_janus=tJ, I_min=float(I[j]), I_ends=[float(I[0]), float(I[-1])],
                convex_fraction=float((d2I[5:-5] > 0).mean()), lagrange_jacobi_median_rel_err=lj_err,
                CS_janus=float(CS[j]), CS_ends=[float(CS[0]), float(CS[-1])],
                CS_growth_past_side=growth(left), CS_growth_future_side=growth(right),
                bound_pairs_start_janus_end=pairs, seriation_tau=tau, seriation_closure=closure,
                janus_located_from_shuffled_error=janus_found)


# ----------------------------------------------------------------------------- O4: finite entropic past
COSMIC = dict(  # entropy budget, units of k_B
    S_obs=3.1e104,         # observable universe today, Egan & Lineweaver 2010 (dominated by SMBHs)
    S_CMB=2.03e89,         # CMB photons, Egan & Lineweaver 2010 table
    S_CEH=2.6e122,         # cosmic event horizon, Egan & Lineweaver 2010
    S_BB_upper=1e90,       # order of the radiation entropy at the start of the hot Big Bang (Penrose)
    t0_s=4.35e17,          # age of the universe in s
    tP_s=5.391e-44,
)


def o4_finite_past(rng, quick=False):
    """Toy universes with S(t) monotone and bounded below: entropic time before t is
    (S(t) - inf S) / k ln x, finite even when the parameter past is infinite."""
    rows = []
    lam = np.logspace(-3, 0, 4)
    for name, S in [("exp approach", lambda t: 1 + np.exp(t)),          # S -> 1 as t -> -inf
                    ("power approach", lambda t: 1 + np.where(t < 0, 1 / (1 + t * t), 1 + t)),
                    ("Janus (two-sided)", lambda t: 1 + np.abs(t))]:
        tt = np.linspace(-200, 5, 200001)
        s = S(tt)
        tau_before_0 = float(s[np.searchsorted(tt, 0)] - s.min())
        rows.append(dict(model=name, tau_before_t0_in_units_of_kln_x=tau_before_0,
                         param_time_before=float("inf") if name != "Janus (two-sided)" else "two branches"))
    c = COSMIC
    ratio_now = c["S_obs"] / c["S_CEH"]
    ticks_planck = c["t0_s"] / c["tP_s"]
    return dict(toys=rows, cosmic=c, S_now_over_S_max=ratio_now,
                entropic_ticks_now_lnx1=c["S_obs"] - c["S_BB_upper"],
                planck_times_since_BB=ticks_planck,
                log10_penrose_odds=-c["S_CEH"] / math.log(10),
                note="Entropic time since the hot Big Bang ~ 3e104 / ln x ticks; Planck ticks ~ 8e60.")


# ----------------------------------------------------------------------------- O5: local vs global
def _NT_records(N, p):
    """Classical record clock (Q1 law L2, finite N exact): t uniform on 0..N, register k<=t
    written w.p. p; I(t;X) computed exactly from the last-written-register statistic."""
    # posterior of t given last written index L=l (or none): t in [l, N], P(t|...) ∝ (1-p)^(t-l)
    # I = H(t) - E H(t | L)
    q = 1 - p
    t = np.arange(N + 1)
    Ht = math.log(N + 1)
    # P(L = l, t) = 1/(N+1) * p q^(t-l) for 0<=l<=t ; P(L none, t) = q^(t+1)/(N+1)
    HtL = 0.0
    for l in range(-1, N + 1):
        ts = t[t >= max(l, 0)] if l >= 0 else t
        w = (p * q ** (ts - l)) if l >= 0 else q ** (ts + 1)
        Z = w.sum()
        if Z <= 0:
            continue
        pp = w / Z
        HtL += (Z / (N + 1)) * float(-(xlogy(pp, pp)).sum())
    return math.exp(Ht - HtL)


def o5_local_global(rng, quick=False):
    N = 200 if quick else 1000
    p = 0.05
    rows = []
    for M in (1, 2, 4, 8, 16, 64):
        peff = 1 - (1 - p) ** M
        g = _NT_records(N, peff)
        loc = _NT_records(N, p)
        rows.append(dict(M=M, NT_local=loc, NT_global=g, NT_product=loc ** M, NT_max=N + 1,
                         record_entropy_nats=M * N * float(_h(p)), global_over_local=g / loc))
    # Monte Carlo check of the union equivalence at M = 4
    M, Nmc, reps = 4, 60, (40000 if quick else 200000)
    tt = rng.integers(0, Nmc + 1, reps)
    W = rng.random((reps, M, Nmc + 1)) < p
    mask = np.arange(Nmc + 1)[None, :] <= tt[:, None]
    union = (W.any(1) & mask)
    last = np.where(union.any(1), Nmc - np.argmax(union[:, ::-1], 1), -1)
    joint = np.zeros((Nmc + 1, Nmc + 2))
    np.add.at(joint, (tt, last + 1), 1)
    joint /= joint.sum()
    pt, pl = joint.sum(1), joint.sum(0)
    nz = joint > 0
    I_mc = float((joint[nz] * np.log(joint[nz] / (pt[:, None] * pl[None, :])[nz])).sum())
    mc = dict(M=M, N=Nmc, NT_mc=math.exp(I_mc), NT_exact=_NT_records(Nmc, 1 - (1 - p) ** M))
    # global time with no local time
    xor = dict(NT_A=1.0, NT_B=1.0, NT_AB=2.0, note="A, B fair bits; A xor B = parity of the tick")
    # Bell phase |00> + e^{i phi t}|11>: reduced states constant (I/2); global ensemble over t has
    # Holevo chi = S(avg) = ln 2  ->  e^chi = 2
    phis = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    rho = np.zeros((4, 4), complex)
    redA_var = 0.0
    for ph in phis:
        psi = np.array([1, 0, 0, np.exp(1j * ph)]) / math.sqrt(2)
        r = np.outer(psi, psi.conj())
        rho += r / len(phis)
        rA = np.array([[r[0, 0] + r[1, 1], r[0, 2] + r[1, 3]], [r[2, 0] + r[3, 1], r[2, 2] + r[3, 3]]])
        redA_var = max(redA_var, float(np.abs(rA - np.eye(2) / 2).max()))
    ev = np.linalg.eigvalsh(rho).real
    ev = ev[ev > 1e-12]
    bell = dict(holevo_global=float(-(ev * np.log(ev)).sum()), NT_global_bound=float(np.exp(-(ev * np.log(ev)).sum())),
                max_change_local_state=redA_var, NT_local=1.0)
    # coarse-graining lowers the count (data processing): read every k-th register only
    cg = []
    for kstep in (1, 2, 5, 10):
        # reading every k-th register of a p clock is a clock on N/k ticks... exact: posterior on t
        # given last written read register; equals a record clock of N/k blocks with resolution k
        Nb = N // kstep
        Ib = math.log(_NT_records(Nb, p))           # which block
        cg.append(dict(read_every=kstep, NT=math.exp(Ib)))
    return dict(N=N, p=p, rows=rows, mc_check=mc, xor=xor, bell=bell, coarse=cg)


# ----------------------------------------------------------------------------- O6: relativity of entropy
def o6_relativity(rng, quick=False):
    out = {}
    # (a) twins: a record clock writes with probability p per proper tick; the count of instants
    # each twin can tell apart is set by proper time, the record entropy too (both are counts).
    p = 0.1
    T = 1000
    rows = []
    for gamma in (1.0, 1.25, 2.0, 7.0):
        Np = int(round(T / gamma))
        rows.append(dict(gamma=gamma, proper_ticks=Np, NT=(Np + 1) * math.exp(-float(_h(p)) / p),
                         record_entropy_nats=Np * float(_h(p))))
    out["twins"] = rows
    # (b) gravity: Tolman-Ehrenfest T sqrt(g00) = const; entropy production rate per coordinate time
    # scales with the redshift factor exactly like ticks. Example: 1 m height on Earth, and the
    # Bothwell et al. 2022 mm-scale measurement.
    g, c = 9.80665, 299792458.0
    out["gravity"] = dict(frac_rate_per_m=g / c ** 2, frac_rate_per_mm=g * 1e-3 / c ** 2,
                          GPS_us_per_day=38.6, note="rates of ticks and of entropy production shift together")
    # (c) observer resolution: the same relaxing gas, two observers with different coarse-graining
    K, steps = 400, 400 if quick else 800
    pos = 0.05 * rng.random((K, 2))
    res = {b: [] for b in (2, 4, 16)}
    for s in range(steps):
        pos += 0.03 * rng.standard_normal(pos.shape)
        pos = np.abs(pos)
        pos = 1 - np.abs(1 - pos)
        for b in res:
            H, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=b, range=[[0, 1], [0, 1]])
            qq = H.ravel() / K
            res[b].append(float(-(xlogy(qq, qq)).sum()))
    obs = {}
    for b, s in res.items():
        s = np.array(s)
        hit = np.argmax(s >= s[-100:].mean() - 0.02 * math.log(b * b))
        obs[str(b)] = dict(cells=b * b, S_start=float(s[0]), S_end=float(s[-1]), S_max=float(2 * math.log(b)),
                           steps_to_equilibrium=int(hit), dS=float(s[-1] - s[0]))
    out["observers"] = obs
    out["observer_series"] = {str(b): v for b, v in res.items()}
    out["statements"] = {
        "entropy_lorentz_scalar": "Established (Planck 1908): S = k ln W counts states; invariant.",
        "temperature_transformation": "Open: Planck-Einstein T/gamma, Ott gamma T, Landsberg invariant.",
        "horizon_entropy": "Established: Rindler/Unruh and de Sitter entropy depend on the observer's horizon.",
        "NT_invariant": "Model (this work): N_T is a count, invariant; dN_T/dtau is relative like dtau.",
    }
    return out


# ----------------------------------------------------------------------------- run
def run(out: str = "origin", quick: bool = False) -> dict:
    import os
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20261208)
    t0 = time.time()
    R = {"study": "T3 origin of time", "quick": quick}
    R["O1"] = o1_order(rng, quick)
    sim = nbody_janus(np.random.default_rng(7), n=6 if quick else 8, T=6.0 if quick else 12.0, quick=quick)
    d = o2_duration(sim)
    R["O2"] = {k: v for k, v in d.items() if k not in ("tj", "true")}
    R["O3"] = o3_janus(sim, rng)
    # ensemble: many zero-energy, zero-momentum N-body solutions
    ens = []
    for seed in range(4 if quick else 24):
        s2 = nbody_janus(np.random.default_rng(1000 + seed), n=6 if quick else 8, T=6.0 if quick else 12.0, quick=True)
        j = int(np.argmin(s2["I"]))
        cs = s2["CS"]
        k = 40
        interior = 0 < j < len(cs) - 1
        gp = float(cs[:k].mean() / cs[max(0, j - k // 2):j + k // 2 + 1].mean())
        gf = float(cs[-k:].mean() / cs[max(0, j - k // 2):j + k // 2 + 1].mean())
        bp = [_bound_pairs(s2["Q"][i], s2["Vv"][i], s2["m"], s2["eps2"]) for i in (0, j, len(cs) - 1)]
        ens.append(dict(seed=1000 + seed, interior_minimum=interior, t_janus=float(s2["t"][j]),
                        CS_growth_past=gp, CS_growth_future=gf, bound_pairs=bp,
                        convex=bool((np.gradient(np.gradient(s2["I"], s2["t"]), s2["t"])[5:-5] > 0).all())))
    R["O3"]["ensemble"] = dict(runs=len(ens), all_convex=all(e["convex"] for e in ens),
                               interior_minimum=sum(e["interior_minimum"] for e in ens),
                               both_sides_grow=sum((e["CS_growth_past"] > 1) and (e["CS_growth_future"] > 1) for e in ens),
                               median_growth_past=float(np.median([e["CS_growth_past"] for e in ens])),
                               median_growth_future=float(np.median([e["CS_growth_future"] for e in ens])),
                               bound_pairs_janus_median=float(np.median([e["bound_pairs"][1] for e in ens])),
                               bound_pairs_ends_median=float(np.median([e["bound_pairs"][0] + e["bound_pairs"][2] for e in ens]) / 2),
                               runs_detail=ens)
    R["O4"] = o4_finite_past(rng, quick)
    R["O5"] = o5_local_global(rng, quick)
    R["O6"] = o6_relativity(rng, quick)
    R["seconds"] = time.time() - t0
    np.savez_compressed(os.path.join(out, "series.npz"), t=sim["t"], I=sim["I"], CS=sim["CS"],
                        tj=d["tj"], true=d["true"], gas_ent=np.array(R["O1"]["gas_series"]["ent"]),
                        gas_rec=np.array(R["O1"]["gas_series"]["rec"]), per_rec=np.array(R["O1"]["periodic_rec"]),
                        **{f"obs{b}": np.array(v) for b, v in R["O6"]["observer_series"].items()})
    R["O1"].pop("gas_series")
    R["O1"].pop("periodic_rec")
    R["O6"].pop("observer_series")
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    return R


if __name__ == "__main__":
    import sys
    r = run("/tmp/origin", quick="--quick" in sys.argv)
    print(json.dumps(r, indent=1, default=float)[:6000])
