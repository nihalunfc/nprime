"""Study R1: is there a relativity of entropy, and how does the time count N_T transform?

nihal's question (2026-12-08): time is relative; is entropy relative too? How do local entropy changes and
the global increase of entropy come together in one time? Does motion make time, or entropy?

The quantity of time of the flagship paper is N_T = exp I(t; X_t), the number of instants a system's state
can tell apart (quantum: the Holevo count). This module checks the transformation laws of N_T and of
entropy between observers. Units: hbar = c = k_B = 1 unless a function says otherwise.

Experiments
  R1  reparametrisation: event-indexed counts are invariant; a clock read at uniformly random coordinate time
      versus proper time (hyperbolic motion) differs, but within the density-ratio sandwich
      ln N_T^p <= (sup p/q) ln N_T^q; the capacity (best weighting) is invariant; affine maps (inertial
      observers) give exact equality.
  R2  free-energy price of an instant: ln N_T <= <D(rho_t || rho_beta)> = beta <F(rho_t) - F_eq>; with beta=0,
      ln N_T <= ln d - <S(rho_t)> ("time is bounded by entropy not yet produced"). Random classical
      relaxations + a quantum qubit with coherences; stationary (KMS) states give N_T = 1 exactly.
  R3  gravity wells: exact counter clocks (Skellam law) at sqrt(g00) = 1 ... 0.05 in three settings:
      A local lab (same local physics), B Tolman ambient with energy supplied from infinity (thermal-time
      rates), C Tolman ambient with fixed local drive.
  R4  Unruh detector: a two-level detector in its Unruh bath; started in the inertial ground state it
      relaxes and counts a few instants, bounded by beta_U <Delta F>; in equilibrium N_T = 1. Price tables
      for N instants at T_U (Landauer floor, counter frontier) and Jacobson horizon-area cost.
  R5  horizon entropy on a lattice: entanglement Hamiltonian of an interval of a free-fermion chain
      (exact, high precision) vs the Bisognano-Wichmann / Hislop-Longo profile beta(x) = 2 pi x(l-x)/l:
      the local temperature an observer confined to the interval assigns obeys Tolman-Unruh, and the
      state has entropy (1/3) ln l but no time.
  R6  accelerated quantum memory: Alice's qubit clock entangled with a Dirac mode that Rob reads while
      uniformly accelerated (Alsing et al. 2006); the memory bonus ln N_T^{A|B} falls with acceleration,
      and returns to ln 2 when the mode behind Rob's horizon is included.
  R7  local entropy production to a global arrow: diffusion with an exact entropy current; total entropy
      on tilted (boosted) slices is monotone for every tilt, but differs between observers; crossing
      slices are not ordered.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from scipy.linalg import expm
from scipy.special import xlogy

from .quantity import _mi_rows, skellam_fft

# SI constants (CODATA 2018 exact / recommended)
HBAR = 1.054571817e-34
C = 299792458.0
KB = 1.380649e-23
G_N = 6.67430e-11
L_P2 = HBAR * G_N / C ** 3          # Planck length squared, m^2


# ----------------------------------------------------------------------------- small helpers
def H(p):
    p = np.asarray(p, float)
    return float(-(xlogy(p, p)).sum())


def KL(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum())


def vn(rho):
    w = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    w = w[w > 1e-15]
    return float(-(w * np.log(w)).sum())


def qrel(rho, sigma):
    """Quantum relative entropy D(rho || sigma) (sigma full rank)."""
    w, V = np.linalg.eigh((sigma + sigma.conj().T) / 2)
    logs = V @ np.diag(np.log(w)) @ V.conj().T
    return float(np.real(-vn(rho) - np.trace(rho @ logs)))


def mi_weighted(P, w):
    """I(t; X) with t distributed by weights w over the rows of P."""
    w = np.asarray(w, float) / np.sum(w)
    P = P / P.sum(1, keepdims=True)
    m = w @ P
    return float(H(m) - (w * (-(xlogy(P, P)).sum(1))).sum())


def blahut_arimoto(P, iters=3000, tol=1e-12):
    """Capacity max_w I(t; X) of the channel t -> X with rows P (nats)."""
    P = P / P.sum(1, keepdims=True)
    n = P.shape[0]
    w = np.full(n, 1.0 / n)
    lo = 0.0
    for _ in range(iters):
        m = w @ P
        with np.errstate(divide="ignore", invalid="ignore"):
            D = np.where(P > 0, P * np.log(P / m), 0).sum(1)
        lo = float(w @ D)
        hi = float(D.max())
        w = w * np.exp(D)
        w /= w.sum()
        if hi - lo < tol:
            break
    return lo, hi


def poisson_rows(mu, kmax):
    from scipy.stats import poisson
    k = np.arange(kmax + 1)
    return np.array([poisson.pmf(k, m) for m in mu])


# ----------------------------------------------------------------------------- R1 reparametrisation
def r1_reparam(quick=False):
    G = 300 if quick else 800
    lam_tau = 60.0                       # expected ticks over the whole proper-time window
    out = {"lambda_tau_total": lam_tau, "cases": []}
    for aT in ([0.5, 2.0] if quick else [0.25, 0.5, 1.0, 2.0, 3.0]):
        # proper-time grid on [0, tau_max], tau_max chosen so that the coordinate window is [0, T]
        tau_max = math.asinh(aT) / 1.0          # units: a = 1, T = aT
        tau = (np.arange(G) + 0.5) / G * tau_max
        lam = lam_tau / tau_max
        P = poisson_rows(lam * tau, int(lam_tau + 12 * math.sqrt(lam_tau) + 20))
        q = np.ones(G)                          # uniform in proper time
        p = np.cosh(tau)                        # uniform in coordinate time: dt/dtau = cosh(a tau)
        Iq, Ip = mi_weighted(P, q), mi_weighted(P, p)
        pn, qn = p / p.sum(), q / q.sum()
        c_pq, c_qp = float((pn / qn).max()), float((qn / pn).max())
        cap_lo, cap_hi = blahut_arimoto(P, iters=1500 if quick else 4000)
        out["cases"].append({"aT": aT, "gamma_max": math.sqrt(1 + aT * aT), "lnNT_proper": Iq, "lnNT_coord": Ip,
                             "NT_proper": math.exp(Iq), "NT_coord": math.exp(Ip),
                             "sup_p_over_q": c_pq, "sup_q_over_p": c_qp,
                             "sandwich_ok": bool(Ip <= c_pq * Iq + 1e-12 and Iq <= c_qp * Ip + 1e-12),
                             "capacity_lo": cap_lo, "capacity_hi": cap_hi,
                             "below_capacity": bool(max(Iq, Ip) <= cap_hi + 1e-9)})
    # inertial twin: coordinate time is affine in proper time -> identical weights, identical counts
    tau = (np.arange(G) + 0.5) / G
    P = poisson_rows(lam_tau * tau, int(lam_tau + 12 * math.sqrt(lam_tau) + 20))
    gamma = 2.0
    out["inertial"] = {"gamma": gamma, "lnNT_proper": mi_weighted(P, np.ones(G)),
                       "lnNT_coord": mi_weighted(P, np.full(G, gamma)),
                       "abs_diff": abs(mi_weighted(P, np.ones(G)) - mi_weighted(P, np.full(G, gamma)))}
    return out


# ----------------------------------------------------------------------------- R2 free-energy price
def detailed_balance_generator(E, beta, rng, sparse=False):
    d = len(E)
    K = rng.exponential(1.0, (d, d))
    K = (K + K.T) / 2
    if sparse:
        K *= rng.random((d, d)) < 0.6
        K = np.maximum(K, K.T)
    W = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            if i != j:
                W[i, j] = K[i, j] * math.exp(-beta * (E[i] - E[j]) / 2)   # rate j -> i
    W -= np.diag(W.sum(0))
    return W


def classical_relaxation(E, beta, W, p0, T, G):
    ts = (np.arange(G) + 0.5) / G * T
    # exact via eigen-decomposition of the symmetrised generator
    P = np.array([expm(W * t) @ p0 for t in ts])
    P = np.clip(P, 0, None)
    P /= P.sum(1, keepdims=True)
    pi = np.exp(-beta * np.asarray(E))
    pi /= pi.sum()
    lnNT = _mi_rows(P)
    bound = float(np.mean([KL(p, pi) for p in P]))
    headroom = math.log(len(E)) - float(np.mean([H(p) for p in P]))
    return lnNT, bound, headroom, P, pi


def qubit_thermal(omega, beta, gamma0, rho0, ts):
    """Exact Bloch solution: qubit H = omega |1><1|, thermal Lindblad with rates G_down = g0 (1+n),
    G_up = g0 n, n = 1/(e^{beta omega} - 1) (Bose; beta = 0 handled as n -> large not used)."""
    n = 1.0 / math.expm1(beta * omega)
    gd, gu = gamma0 * (1 + n), gamma0 * n
    Gam = gd + gu
    p1_eq = gu / Gam
    p1_0 = float(np.real(rho0[1, 1]))
    c0 = rho0[0, 1]
    out = []
    for t in ts:
        p1 = p1_eq + (p1_0 - p1_eq) * math.exp(-Gam * t)
        c = c0 * np.exp(1j * omega * t - Gam * t / 2)        # <0|rho|1> rotates at the gap frequency
        out.append(np.array([[1 - p1, c], [np.conj(c), p1]], complex))
    rho_b = np.diag([1 - p1_eq, p1_eq]).astype(complex)
    return out, rho_b


def r2_free_energy(quick=False, seed=11):
    rng = np.random.default_rng(seed)
    n = 60 if quick else 400
    G = 120 if quick else 300
    worst_gap, worst_head, ratios = 1e9, 1e9, []
    for _ in range(n):
        d = int(rng.integers(2, 9))
        E = np.sort(rng.exponential(1.0, d))
        beta = float(rng.uniform(0.2, 4))
        W = detailed_balance_generator(E, beta, rng, sparse=bool(rng.random() < 0.5))
        p0 = rng.dirichlet(np.full(d, 0.3))
        T = float(rng.uniform(0.2, 20))
        lnNT, bound, head, _, _ = classical_relaxation(E, beta, W, p0, T, G)
        worst_gap = min(worst_gap, bound - lnNT)
        # headroom bound uses the uniform state as reference (beta = 0 equilibrium)
        worst_head = min(worst_head, head - lnNT)
        if lnNT > 1e-6:
            ratios.append(lnNT / bound)
    # stationary start: exactly no time
    d = 5
    E = np.linspace(0, 2, d)
    beta = 1.3
    W = detailed_balance_generator(E, beta, np.random.default_rng(1))
    pi = np.exp(-beta * E)
    pi /= pi.sum()
    lnNT_eq, bound_eq, _, _, _ = classical_relaxation(E, beta, W, pi, 10.0, 100)
    # a ladder clock released from the top: count and bound vs window length
    d = 6
    E = np.arange(d, dtype=float)
    beta = 1.0
    W = detailed_balance_generator(E, beta, np.random.default_rng(3))
    p0 = np.eye(d)[-1]
    series = []
    for T in ([0.5, 2, 8, 32] if quick else [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128]):
        lnNT, bound, head, _, _ = classical_relaxation(E, beta, W, p0, T, G)
        series.append({"T": T, "lnNT": lnNT, "bound": bound, "headroom": head})
    # quantum: qubit started in |+> (coherences carry time) in a thermal bath
    omega, g0 = 1.0, 0.05
    qrows = []
    for betaq in [0.5, 1.0, 2.0, 5.0]:
        plus = np.full((2, 2), 0.5, complex)
        ts = (np.arange(400) + 0.5) / 400 * 60.0
        rhos, rb = qubit_thermal(omega, betaq, g0, plus, ts)
        avg = sum(rhos) / len(rhos)
        chi = vn(avg) - float(np.mean([vn(r) for r in rhos]))
        bnd = float(np.mean([qrel(r, rb) for r in rhos]))
        rhos_eq, _ = qubit_thermal(omega, betaq, g0, rb, ts)
        chi_eq = vn(sum(rhos_eq) / len(rhos_eq)) - float(np.mean([vn(r) for r in rhos_eq]))
        qrows.append({"beta": betaq, "lnNT": chi, "bound": bnd, "lnNT_equilibrium_start": chi_eq})
    return {"n_random": n, "min_gap_free_energy_bound": worst_gap, "min_gap_headroom_bound": worst_head,
            "median_tightness": float(np.median(ratios)), "max_tightness": float(np.max(ratios)),
            "stationary": {"lnNT": lnNT_eq, "bound": bound_eq}, "ladder": series, "qubit": qrows}


# ----------------------------------------------------------------------------- R3 gravity wells
def counter_rows(kp, km, taus):
    A = (kp + km) * taus[-1]
    s = math.sqrt(A) + 1
    kmin, kmax = int(-(9 * s) - 15), int((kp - km) * taus[-1] + 9 * s + 15)
    return np.array([skellam_fft(kp, km, t, kmin, kmax) for t in taus])


def r3_gravity(quick=False):
    """Counter clock: forward/back rates k0 e^{+-A/2} per proper time, A = drive affinity (nats per step).
    Window: Killing time t in [0, T]; proper time tau = sqrt(g00) t."""
    G = 300 if quick else 600
    T = 40.0
    k0, A_inf = 1.0, 2.0
    lapses = [1.0, 0.9, 0.81, 0.5, 0.2, 0.05]
    rows = []
    t = (np.arange(G) + 0.5) / G * T
    for N in lapses:
        res = {"lapse": N}
        for name, (k_scale, A) in {
            "A_local_lab": (1.0, A_inf),                     # same local rates and affinity (equivalence)
            "B_tolman_from_infinity": (1.0 / N, A_inf),      # rates ~ T_loc, energy/T_loc invariant
            "C_tolman_local_drive": (1.0 / N, A_inf * N),    # rates ~ T_loc, fixed local energy / hotter bath
        }.items():
            kp, km = k0 * k_scale * math.exp(A / 2), k0 * k_scale * math.exp(-A / 2)
            P = counter_rows(kp, km, N * t)
            lnNT = _mi_rows(P)
            Sigma = (kp - km) * N * T * A                   # entropy produced over the window (nats)
            res[name] = {"NT": math.exp(lnNT), "Sigma": Sigma, "per_proper_time_Sigma": Sigma / (N * T)}
        rows.append(res)
    # real lapses: weak field sqrt(g00) ~ 1 - GM/(r c^2)
    GM_E, R_E = 3.986004418e14, 6.371e6
    real = {
        "lab_1m_fractional_rate": 9.80665 / C ** 2,
        "gps_vs_ground_fractional": GM_E / C ** 2 * (1 / R_E - 1 / 26.56e6),
        "neutron_star_lapse_1.4Msun_12km": math.sqrt(1 - 2 * 6.674e-11 * 1.4 * 1.989e30 / (C ** 2 * 12e3)),
    }
    # scenario A: a counter clock's count per Killing window scales ~ lapse^{1/2}; a record clock ~ lapse
    return {"k0": k0, "affinity": A_inf, "T_killing": T, "rows": rows, "real": real}


# ----------------------------------------------------------------------------- R4 Unruh detector
def unruh_temperature(a):
    return HBAR * a / (2 * math.pi * C * KB)


def r4_unruh(quick=False):
    from .instant_price import F_inv
    omega, g0 = 1.0, 0.1
    rows = []
    for a_over_w in [0.5, 1.0, 2 * math.pi, 20.0]:      # T_U = a / 2 pi (units hbar = c = k = 1)
        TU = a_over_w * omega / (2 * math.pi)
        beta = 1 / TU
        ts = (np.arange(400) + 0.5) / 400 * (8 / (g0 * (1 + 2 / math.expm1(beta * omega))))
        ground = np.diag([1.0, 0.0]).astype(complex)
        rhos, rb = qubit_thermal(omega, beta, g0, ground, ts)
        chi = vn(sum(rhos) / len(rhos)) - float(np.mean([vn(r) for r in rhos]))
        bnd = float(np.mean([qrel(r, rb) for r in rhos]))
        rhos_eq, _ = qubit_thermal(omega, beta, g0, rb, ts)
        chi_eq = vn(sum(rhos_eq) / len(rhos_eq)) - float(np.mean([vn(r) for r in rhos_eq]))
        extra = {}
        for nm, r0 in [("excited", np.diag([0.0, 1.0]).astype(complex)), ("plus", np.full((2, 2), 0.5, complex))]:
            rr, _ = qubit_thermal(omega, beta, g0, r0, ts)
            extra["lnNT_from_" + nm] = vn(sum(rr) / len(rr)) - float(np.mean([vn(r) for r in rr]))
            extra["bound_from_" + nm] = float(np.mean([qrel(r, rb) for r in rr]))
        rows.append({"a_over_omega": a_over_w, "T_U_over_omega": TU, "lnNT_from_ground": chi,
                     "NT_from_ground": math.exp(chi), "free_energy_bound": bnd, "lnNT_in_equilibrium": chi_eq,
                     **extra})
    prices = []
    for N in [2, 3, 10]:
        sig = 2 * F_inv(N) ** 2
        prices.append({"N": N, "landauer_nats": math.log(N), "counter_frontier_nats": sig,
                       "area_landauer_LP2": 4 * math.log(N), "area_counter_LP2": 4 * sig})
    accs = {"earth_g": 9.80665, "1e20_m_s2": 1e20, "electron_in_LHC_1e21?": None}
    acc_rows = []
    for name, a in [("g = 9.81 m/s^2", 9.80665), ("1e20 m/s^2", 1e20), ("2.5e25 m/s^2 (T_U = 1 K)", 2.47e20 * 4.0)]:
        TU = unruh_temperature(a)
        acc_rows.append({"a": a, "name": name, "T_U_K": TU,
                         "energy_per_nat_J": KB * TU, "energy_for_N2_counter_J": KB * TU * prices[0]["counter_frontier_nats"]})
    H0 = 67.4e3 / 3.0857e22
    T_dS = HBAR * H0 / (2 * math.pi * KB)
    S_dS = math.pi * (C / H0) ** 2 / L_P2
    return {"detector": rows, "prices": prices, "accelerations": acc_rows,
            "de_sitter": {"H0_s": H0, "T_dS_K": T_dS, "S_dS": S_dS,
                          "counter_cap_sqrt_S_over_4pi": math.sqrt(S_dS / (4 * math.pi)),
                          "hubble_over_planck_time": (1 / H0) / math.sqrt(HBAR * G_N / C ** 5)}}


# ----------------------------------------------------------------------------- R5 lattice horizon
def r5_lattice(quick=False):
    import mpmath as mp
    mp.mp.dps = 60 if quick else 110
    ells = [16, 32] if quick else [20, 40, 64]
    out = []
    for ell in ells:
        Cm = mp.matrix(ell, ell)
        for i in range(ell):
            for j in range(ell):
                Cm[i, j] = mp.mpf(1) / 2 if i == j else mp.sin(mp.pi * (i - j) / 2) / (mp.pi * (i - j))
        w, V = mp.eigsy(Cm)
        lam = [w[k] for k in range(ell)]
        S = float(sum(-(l * mp.log(l) + (1 - l) * mp.log(1 - l)) for l in lam if 0 < l < 1))
        eps = [mp.log((1 - l) / l) for l in lam]
        h = V * mp.diag(eps) * V.T
        hop = [float(-2 * h[i, i + 1]) for i in range(ell - 1)]     # effective local beta at bond i+1/2
        x = np.arange(1, ell)                                         # bond distance from the left edge
        bw = 2 * math.pi * x * (ell - x) / ell                         # Hislop-Longo / Casini-Huerta profile
        hop = np.array(hop)
        # local inverse temperature including all odd-range hoppings: beta(X) v_F = -2 sum_r r sin(pi r/2) h
        beff = []
        for X in range(1, ell):
            tot = mp.mpf(0)
            for r in range(1, ell, 2):
                i, j = X - (r + 1) // 2, X + (r - 1) // 2
                if 0 <= i and j < ell:
                    tot += r * mp.sin(mp.pi * r / 2) * h[i, j]
            beff.append(float(-2 * tot))
        beff = np.array(beff)
        mid = slice(ell // 4, 3 * ell // 4)
        rel = np.abs(hop[mid] - bw[mid]) / bw[mid]
        rel_eff = np.abs(beff[mid] - bw[mid]) / bw[mid]
        # near-edge slope: beta(x) ~ 2 pi x, i.e. local T = 1/(2 pi x) = Unruh with a = 1/x (Tolman)
        slope = float(beff[0] / bw[0])
        out.append({"ell": ell, "S": S, "S_cft": math.log(ell) / 3, "max_rel_dev_middle": float(rel.max()),
                    "mean_rel_dev_middle": float(rel.mean()), "edge_ratio_allrange": slope,
                    "max_rel_dev_middle_allrange": float(rel_eff.max()), "mean_rel_dev_middle_allrange": float(rel_eff.mean()),
                    "beta_lattice_allrange": beff.tolist(),
                    "x": x.tolist(), "beta_lattice": hop.tolist(), "beta_bw": bw.tolist(),
                    "longer_range_max": float(max(abs(float(h[i, j])) for i in range(ell) for j in range(i + 3, ell)))})
    # entropy grows like (1/3) ln ell: fit slope between sizes
    Ss = [o["S"] for o in out]
    ls = [o["ell"] for o in out]
    slope = float(np.polyfit(np.log(ls), Ss, 1)[0])
    return {"intervals": out, "S_log_slope": slope}


# ----------------------------------------------------------------------------- R6 accelerated memory
def _ket(bits):
    v = np.zeros(2 ** len(bits))
    v[int("".join(map(str, bits)), 2)] = 1
    return v


def ptrace_qubits(rho, n, keep):
    rho = rho.reshape([2] * (2 * n))
    drop = [k for k in range(n) if k not in keep]
    for k in sorted(drop, reverse=True):
        rho = np.trace(rho, axis1=k, axis2=k + rho.ndim // 2)
    d = 2 ** len(keep)
    return rho.reshape(d, d)


def lnNT_mem(rho, n_total):
    """Asymptotic Holevo count of clock qubit 0 (levels 0, 1) with the other qubits as memory:
    S(dephase_0 rho) - S(rho)."""
    d = rho.shape[0]
    lab = np.array([(i >> (n_total - 1)) & 1 for i in range(d)])
    mask = lab[:, None] == lab[None, :]
    return vn(rho * mask) - vn(rho)


def r6_memory(quick=False):
    rows = []
    for x in np.concatenate([[0.0], np.geomspace(0.02, 50, 20 if quick else 60)]):   # x = a / (omega c)
        r = 0.0 if x == 0 else math.acos((math.exp(-2 * math.pi / x) + 1) ** -0.5)
        # qubits: A, Rob region I, anti-Rob region II;  |0>_M = cos r |00> + sin r |11>,  |1>_M = |10>
        psi = (math.cos(r) * _ket([0, 0, 0]) + math.sin(r) * _ket([0, 1, 1]) + _ket([1, 1, 0])) / math.sqrt(2)
        rho3 = np.outer(psi, psi)
        rho_AI = ptrace_qubits(rho3, 3, [0, 1])
        rho_A = ptrace_qubits(rho3, 3, [0])
        rows.append({"a_over_omega": float(x), "r": r,
                     "lnNT_with_Rob": lnNT_mem(rho_AI, 2), "lnNT_alone": lnNT_mem(rho_A, 1),
                     "lnNT_with_both_wedges": lnNT_mem(rho3, 3),
                     "minus_S_A_given_I": vn(ptrace_qubits(rho3, 3, [1])) - vn(rho_AI)})
    inf = rows[-1]
    return {"rows": rows, "limit_infinite_acc_lnNT": float(lnNT_mem(_r6_state_inf(), 2)),
            "ln2": math.log(2), "last": inf}


def _r6_state_inf():
    r = math.pi / 4
    psi = (math.cos(r) * _ket([0, 0, 0]) + math.sin(r) * _ket([0, 1, 1]) + _ket([1, 1, 0])) / math.sqrt(2)
    return ptrace_qubits(np.outer(psi, psi), 3, [0, 1])


# ----------------------------------------------------------------------------- R7 covariant second law
def r7_slices(quick=False):
    """1D diffusion c_t = D c_xx on [0, L] with no-flux walls. Entropy density s = c - c ln c, entropy
    flux J_s = -ln(c) J with J = -D c_x; production sigma = D c_x^2 / c >= 0. The entropy through the
    slice t = t0 + v x is S_v(t0) = int (s - v J_s) dx. Gauss: nested slices -> nondecreasing."""
    L, D = 1.0, 0.02
    nx = 200 if quick else 400
    dx = L / nx
    x = (np.arange(nx) + 0.5) * dx
    c0 = 0.05 + np.exp(-((x - 0.25) / 0.05) ** 2) + 0.6 * np.exp(-((x - 0.7) / 0.03) ** 2)
    dt = 0.2 * dx * dx / D
    Tend = 3.0
    nt = int(Tend / dt)
    keep = max(1, nt // 1500)
    cs, ts = [], []
    c = c0.copy()
    for k in range(nt + 1):
        if k % keep == 0:
            cs.append(c.copy())
            ts.append(k * dt)
        lap = np.empty_like(c)
        lap[1:-1] = c[2:] - 2 * c[1:-1] + c[:-2]
        lap[0] = c[1] - c[0]
        lap[-1] = c[-2] - c[-1]
        c = c + D * dt / dx ** 2 * lap
    cs, ts = np.array(cs), np.array(ts)
    cx = np.gradient(cs, dx, axis=1)
    cx[:, 0] = cx[:, -1] = 0.0
    s = cs - cs * np.log(cs)
    J = -D * cx
    Js = -np.log(cs) * J

    def slice_S(t0, v):
        tt = t0 + v * x
        idx = np.clip(np.searchsorted(ts, tt) - 1, 0, len(ts) - 2)
        f = np.clip((tt - ts[idx]) / (ts[idx + 1] - ts[idx]), 0, 1)
        sv = (1 - f) * s[idx, np.arange(nx)] + f * s[idx + 1, np.arange(nx)]
        jv = (1 - f) * Js[idx, np.arange(nx)] + f * Js[idx + 1, np.arange(nx)]
        return float(((sv - v * jv) * dx).sum())

    vs = [0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9]
    res = {}
    for v in vs:
        t0s = np.linspace(max(0, -v * L) + 0.002, Tend - max(0, v * L) - 0.002, 120)
        Sv = np.array([slice_S(t, v) for t in t0s])
        res[str(v)] = {"t0": t0s.tolist(), "S": Sv.tolist(), "min_step": float(np.diff(Sv).min()),
                       "monotone": bool(np.diff(Sv).min() > -1e-6)}
    # two observers through the same event (x = 0.5, t = 0.6): their "entropy now" differs
    ev_t = 0.6
    now = {str(v): slice_S(ev_t - v * 0.5, v) for v in [0.0, 0.9, -0.9]}
    # crossing slices: v = +0.9 through (0.5, 0.6) and v = 0 at t = 0.6 cross at x = 0.5 -> order undefined
    return {"D": D, "L": L, "slices": res, "entropy_now_same_event": now,
            "all_monotone": all(r["monotone"] for r in res.values())}


# ----------------------------------------------------------------------------- driver
def run(out="relativity", quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    R = {"study": "R1 relativity of entropy and the time count", "quick": quick}
    for key, fn in [("R1_reparam", r1_reparam), ("R2_free_energy", r2_free_energy), ("R3_gravity", r3_gravity),
                    ("R4_unruh", r4_unruh), ("R5_lattice", r5_lattice), ("R6_memory", r6_memory),
                    ("R7_slices", r7_slices)]:
        t0 = time.time()
        R[key] = fn(quick=quick)
        R[key]["seconds"] = round(time.time() - t0, 2)
        log(f"{key}: {R[key]['seconds']} s")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    log(summary(R))
    return R


def summary(R):
    a = R["R1_reparam"]
    b = R["R2_free_energy"]
    g = R["R3_gravity"]
    u = R["R4_unruh"]
    l5 = R["R5_lattice"]
    m = R["R6_memory"]
    s = R["R7_slices"]
    lines = ["R1 sandwich ok: " + str(all(c["sandwich_ok"] for c in a["cases"])) +
             f", inertial diff {a['inertial']['abs_diff']:.1e}",
             f"R2 min gap {b['min_gap_free_energy_bound']:.2e}, headroom gap {b['min_gap_headroom_bound']:.2e}, "
             f"median tightness {b['median_tightness']:.3f}, stationary lnNT {b['stationary']['lnNT']:.1e}",
             "R3 NT (A, B, C) by lapse: " + "; ".join(
                 f"{r['lapse']}: {r['A_local_lab']['NT']:.2f}, {r['B_tolman_from_infinity']['NT']:.2f}, "
                 f"{r['C_tolman_local_drive']['NT']:.2f}" for r in g["rows"]),
             "R4 detector NT from ground: " + ", ".join(f"{r['a_over_omega']:.2f}: {r['NT_from_ground']:.3f}"
                                                         f" (<= e^{r['free_energy_bound']:.3f})" for r in u["detector"]),
             "R5 BW mean dev middle: " + ", ".join(f"l={o['ell']}: {o['mean_rel_dev_middle']:.3f}/{o['mean_rel_dev_middle_allrange']:.4f}" for o in l5["intervals"])
             + f", S slope {l5['S_log_slope']:.3f}",
             f"R6 memory lnNT at a=inf {m['limit_infinite_acc_lnNT']:.4f} (ln2 {m['ln2']:.4f})",
             f"R7 all monotone {s['all_monotone']}, entropy now {s['entropy_now_same_event']}"]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    run(out=sys.argv[1] if len(sys.argv) > 1 else "relativity", quick="--quick" in sys.argv)
