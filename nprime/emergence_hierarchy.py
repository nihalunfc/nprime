"""Study G3: the hierarchy theorem of emergence (extends study G1, docs/paper/emergence-theory).

G1 found a rule for sequential emergence: the effective coupling of level 2 is the bare coupling
between groups times the squared order inside a group. This module checks the general form of that
rule and three consequences.

  H1  hierarchy theorem (exact, K -> infinity): blocks with ANY internal law g interacting through
      their summed macro variables are a Curie-Weiss model of soft spins with single-spin law g.
      Level-2 order appears at  G_c = n * inf_h h^2 / (2 Lambda(h))  <=  G_lin = n / Var(M_b),
      with equality iff the block macro is strictly sub-Gaussian (GHS => true for every
      ferromagnetic Ising block). Checked on Curie-Weiss, short-range lattice, random-network,
      antiferromagnetic and dilute (Blume-Capel) blocks; finite-K curves by the exact
      Hubbard-Stratonovich integral.
  H2  oscillator exception (Ott-Antonsen, exact linear stability): clusters of Lorentzian
      oscillators (width D1, coupling K1, order r) with Lorentzian centres (width D2) and global
      coupling K2 lock globally at
          1 = (K2/4) [ (1 + r^2)/D2 + (1 - r^2)/(K1 r^2 + D2) ].
      The rigid rule K2 r^2 = 2 D2 and the phase-only reduction K2 (1+r^2) = 4 D2
      (Skardal & Restrepo 2012, Eq. 30) are limits. Checked by OA simulations.
  H3  how many levels: exact nested (Dyson-type) hierarchical Ising model; per-node budget
      b_v (TC between children's micro-blocks; sum_v b_v = TC exactly), C_v <= b_v, the full-hierarchy
      bound k >= 1 + 1/tau (tau = TC/N), the ordered cap C_v <= (k-1) ln 2.
  H4  real hierarchy: neurons -> brain areas -> brain (Steinmetz et al. 2019, DANDI:000017,
      spontaneous activity). One-mode (macro) reduction of the fitted precision matrix predicts
      the inter-area correlations and the brain-level collective information from bare couplings
      times area susceptibilities.
"""
from __future__ import annotations

import collections
import json
import math
import os
import time
import urllib.request

import numpy as np
from scipy.special import gammaln, logsumexp

LN2 = math.log(2)


# ----------------------------------------------------------------------------- H1 block laws
def _ising_enum(n):
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.int8) * 2 - 1


def lattice_edges(L):
    e = []
    for i in range(L):
        for j in range(L):
            a = i * L + j
            e += [(a, i * L + (j + 1) % L), (a, ((i + 1) % L) * L + j)]
    return e


def er_edges(n, p, seed=3):
    rng = np.random.default_rng(seed)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]


def ising_block_law(n, edges, beta):
    """Exact law of the block magnetisation M of n Ising spins with couplings beta on `edges`
    (beta < 0: antiferromagnetic). Returns (M values, log pmf)."""
    s = _ising_enum(n)
    E = np.zeros(len(s))
    for a, b in edges:
        E += s[:, a] * s[:, b]
    M = s.sum(1).astype(int)
    vals = np.arange(-n, n + 1, 2)
    lw = beta * E
    lg = np.array([logsumexp(lw[M == v]) if (M == v).any() else -np.inf for v in vals])
    return vals.astype(float), lg - logsumexp(lg)


def cw_block_law(n, J):
    m = np.arange(-n, n + 1, 2)
    lw = gammaln(n + 1) - gammaln((n + m) // 2 + 1) - gammaln((n - m) // 2 + 1) + J * m.astype(float) ** 2 / (2 * n)
    return m.astype(float), lw - logsumexp(lw)


def bc_block_law(n, J, D):
    """Blume-Capel block: n spin-1 parts (s in -1,0,1), weight exp(-D s^2) each, mean-field intra
    coupling J M^2/(2n). M = sum s (step 1)."""
    vals = np.arange(-n, n + 1)
    lg = np.full(len(vals), -np.inf)
    for a in range(n + 1):              # number of +1
        for b in range(n + 1 - a):      # number of -1
            z = n - a - b
            lw = gammaln(n + 1) - gammaln(a + 1) - gammaln(b + 1) - gammaln(z + 1) - D * (a + b)
            lg[a - b + n] = np.logaddexp(lg[a - b + n], lw)
    lg = lg + J * vals.astype(float) ** 2 / (2 * n)
    return vals.astype(float), lg - logsumexp(lg)


def _Lam(m, lg, h):
    return logsumexp(lg + h * m)


def theorem_threshold(m, lg, n):
    """K -> infinity level-2 threshold for blocks with symmetric macro law exp(lg) on m:
    G_lin = n / Var(M) (renormalised-coupling rule) and the exact G_c = n inf_h h^2 / (2 Lambda(h))."""
    p = np.exp(lg)
    s2 = float((p * m * m).sum())
    s4 = float((p * m ** 4).sum())
    lam = -(s4 - 3 * s2 * s2) / s2 ** 2
    sd = math.sqrt(s2)
    hs = np.concatenate([np.logspace(-3, 1.6, 700)]) / sd
    r = np.array([s2 * h * h / (2 * _Lam(m, lg, h)) for h in hs])
    i = int(np.argmin(r))
    ratio = float(min(1.0, r[i]))
    return dict(var=s2, lam=float(lam), G_lin=n / s2, G_c=n / s2 * ratio, ratio=ratio,
                h_star=float(hs[i] * sd) if r[i] < 1 - 1e-6 else 0.0,
                strict_subgaussian=bool(r.min() > 1 - 1e-6))


def finite_K_order(m, lg, n, K, Gs, nh=4001):
    """Exact rms level-2 order sqrt(E S^2)/(K n) for K blocks with coupling G S^2/(2 K n), from the
    Hubbard-Stratonovich identity: given h, S is a sum of K blocks tilted by exp(h M)."""
    hmax = max(8.0 / math.sqrt(float((np.exp(lg) * m * m).sum())), 6.0)   # wide enough for ordered tilts
    hs = np.linspace(-hmax, hmax, nh)
    L0, L1, L2 = [], [], []
    for h in hs:
        lt = lg + h * m
        lz = logsumexp(lt)
        q = np.exp(lt - lz)
        mu = float((q * m).sum())
        L0.append(lz)
        L1.append(mu)
        L2.append(float((q * (m - mu) ** 2).sum()))
    L0, L1, L2 = map(np.array, (L0, L1, L2))
    out = []
    for G in Gs:
        lw = K * (L0 - n * hs ** 2 / (2 * G))
        w = np.exp(lw - lw.max())
        w /= w.sum()
        ES2 = float((w * (K * L2 + (K * L1) ** 2)).sum())
        out.append(math.sqrt(ES2) / (K * n))
    return out


def blocks_catalogue(quick=False):
    """Named block laws used in H1."""
    cat = []
    cat.append(("Curie-Weiss n=40, J=1.3", "cw", 40) + cw_block_law(40, 1.3))
    cat.append(("Curie-Weiss n=40, J=0.5", "cw", 40) + cw_block_law(40, 0.5))
    L = 3 if quick else 4
    n = L * L
    ed = lattice_edges(L)
    for b in ([0.3, 0.6] if quick else [0.2, 0.3, 0.44, 0.6]):
        cat.append((f"{L}x{L} lattice, beta={b}", "lattice", n) + ising_block_law(n, ed, b))
    ne = 10 if quick else 16
    er = er_edges(ne, 0.3)
    for b in ([0.3] if quick else [0.2, 0.4]):
        cat.append((f"random network n={ne}, beta={b}", "network", ne) + ising_block_law(ne, er, b))
    for b in ([0.3] if quick else [0.15, 0.3, 0.6]):
        cat.append((f"{L}x{L} antiferromagnet, beta={b}", "antiferro", n) + ising_block_law(n, ed, -b))
    return cat


def exp_theorem(quick=False):
    rows = []
    for name, kind, n, m, lg in blocks_catalogue(quick):
        t = theorem_threshold(m, lg, n)
        rows.append(dict(name=name, kind=kind, n=n, **t))
    # Blume-Capel scan: dilution D moves the block kurtosis through 0 (tricritical point)
    nb, Jb = (6, 0.5) if quick else (10, 0.5)
    bc = []
    for D in (np.linspace(-1, 3, 5) if quick else np.linspace(-1.5, 4, 23)):
        m, lg = bc_block_law(nb, Jb, float(D))
        t = theorem_threshold(m, lg, nb)
        bc.append(dict(D=float(D), **t))
    # finite-K curves (exact HS integral) for a ferro lattice block and an antiferro block
    curves = []
    sel = [r for r in blocks_catalogue(quick) if r[0].endswith("lattice, beta=0.3") or r[0].endswith("antiferromagnet, beta=0.3")]
    Ks = [30, 300] if quick else [30, 300, 3000, 30000]
    for name, kind, n, m, lg in sel:
        t = theorem_threshold(m, lg, n)
        x = np.linspace(0.3, 1.6, 14 if quick else 66)
        cur = dict(name=name, kind=kind, G_lin=t["G_lin"], G_c=t["G_c"], x=x.tolist(), K={})
        for K in Ks:
            cur["K"][str(K)] = finite_K_order(m, lg, n, K, x * t["G_lin"], nh=1201 if quick else 4001)
        curves.append(cur)
    return dict(rows=rows, blume_capel=dict(n=nb, J=Jb, rows=bc), curves=curves)


# ----------------------------------------------------------------------------- H2 oscillators
def kuramoto_thresholds(K1, D1=1.0, D2=0.1):
    """Level-2 (inter-cluster) locking threshold for modular Kuramoto with Lorentzian frequencies:
    rigid rule, phase-only Ott-Antonsen reduction (Skardal-Restrepo), and the full OA linear
    stability including the amplitude channel."""
    r2 = 1 - 2 * D1 / K1
    rigid = 2 * D2 / r2
    phase = 4 * D2 / (1 + r2)
    full = 4 / ((1 + r2) / D2 + (1 - r2) / (K1 * r2 + D2))
    return dict(K1=K1, r=math.sqrt(r2), rigid=rigid, phase_only=phase, full=full)


def growth_rate(K1, K2, D1=1.0, D2=0.1):
    """Growth rate s of the global order from the dispersion relation
    1 = (K2/4)[(1+r^2)/(s+D2) + (1-r^2)/(K1 r^2 + s + D2)] (largest real root)."""
    r2 = 1 - 2 * D1 / K1
    a, b = 1 + r2, 1 - r2
    g = K1 * r2
    # (s+D2)(s+D2+g) = (K2/4)[a (s+D2+g) + b (s+D2)] ; x = s + D2
    A, B, C = 1.0, g - K2 / 4 * (a + b), -K2 / 4 * a * g
    x = (-B + math.sqrt(B * B - 4 * A * C)) / 2
    return x - D2


def _lorentz_q(k, w):
    u = (np.arange(k) + 0.5) / k
    return w * np.tan(np.pi * (u - 0.5))


def oa_modular(K1, K2, D1=1.0, D2=0.1, C=3000, T=300.0, dt=0.025, seed=0):
    """Ott-Antonsen equations for C clusters (exact for n -> infinity Lorentzian clusters):
    dz/dt = (i w_b - D1) z + (F - F* z^2)/2, F = K1 z + K2 Z, Z = mean z. Integrated in the
    rotating frame of each cluster (RK4). Returns the time-averaged |Z| over the second half."""
    rng = np.random.default_rng(seed)
    Om = _lorentz_q(C, D2)
    r1 = math.sqrt(max(1 - 2 * D1 / K1, 1e-6))
    y = r1 * np.exp(1j * rng.uniform(0, 2 * np.pi, C))

    def f(y, t):
        e = np.exp(1j * Om * t)
        z = y * e
        Z = z.mean()
        F = K1 * z + K2 * Z
        return (-D1 * z + 0.5 * (F - np.conj(F) * z * z)) / e

    n = int(T / dt)
    R = []
    for i in range(n):
        t = i * dt
        k1 = f(y, t)
        k2 = f(y + 0.5 * dt * k1, t + dt / 2)
        k3 = f(y + 0.5 * dt * k2, t + dt / 2)
        k4 = f(y + dt * k3, t + dt)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i > n // 2 and i % 8 == 0:
            R.append(abs((y * np.exp(1j * Om * (t + dt))).mean()))
    return float(np.mean(R))


def oa_growth(K1, K2, D1=1.0, D2=0.1, C=8000, T=300.0, dt=0.025, eps=1e-7, seed=0):
    """Growth rate of the global order from the incoherent-cluster state, OA equations. Each centre
    frequency carries m = 4 clusters at phases 90 degrees apart, so Z = 0 exactly until the
    perturbation eps cos(phase) of the amplitudes seeds it; ln|Z| is fitted for t > 30, |Z| < 1e-3."""
    rng = np.random.default_rng(seed)
    m = 4
    Om = np.repeat(_lorentz_q(C // m, D2), m)
    r1 = math.sqrt(1 - 2 * D1 / K1)
    ph = np.tile(2 * np.pi * np.arange(m) / m, C // m) + np.repeat(rng.uniform(0, 2 * np.pi, C // m), m)
    y = r1 * np.exp(1j * ph) * (1 + eps * np.cos(ph))

    def f(y, t):
        e = np.exp(1j * Om * t)
        z = y * e
        Z = z.mean()
        F = K1 * z + K2 * Z
        return (-D1 * z + 0.5 * (F - np.conj(F) * z * z)) / e

    ts, Rs = [], []
    for i in range(int(T / dt)):
        t = i * dt
        k1 = f(y, t)
        k2 = f(y + 0.5 * dt * k1, t + dt / 2)
        k3 = f(y + 0.5 * dt * k2, t + dt / 2)
        k4 = f(y + dt * k3, t + dt)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i % 4 == 0:
            R = abs((y * np.exp(1j * Om * (t + dt))).mean())
            ts.append(t + dt)
            Rs.append(R)
            if R > 1e-3:
                break
    ts, Rs = np.array(ts), np.array(Rs)
    sel = (ts > 30) & (Rs < 1e-3) & (Rs > 0)
    if sel.sum() < 10:
        return None
    return float(np.polyfit(ts[sel], np.log(Rs[sel]), 1)[0])


def exp_oscillators(quick=False):
    D1, D2 = 1.0, 0.1
    K1s = [2.5, 4.0] if quick else [2.2, 2.5, 3.0, 4.0, 8.0]
    C, T = (600, 120.0) if quick else (3000, 300.0)
    rows = []
    for K1 in K1s:
        th = kuramoto_thresholds(K1, D1, D2)
        grid = th["full"] * (np.array([0.8, 1.1, 1.3, 1.5]) if quick else np.array([0.8, 0.9, 0.95, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7]))
        pts = []
        for K2 in grid:
            pts.append(dict(K2=float(K2), R=oa_modular(K1, float(K2), D1, D2, C=C, T=T)))
        # threshold estimate: R^2 is linear in K2 just above onset; fit the four lowest points with
        # R above three times the finite-C floor
        floor = 1.0 / math.sqrt(C)
        up = [p for p in pts if p["R"] > 3 * floor][:4]
        est = None
        if len(up) >= 2:
            A = np.vstack([[p["K2"] for p in up], np.ones(len(up))]).T
            c = np.linalg.lstsq(A, [p["R"] ** 2 for p in up], rcond=None)[0]
            est = float(-c[1] / c[0]) if c[0] > 0 else None
        # growth rates from the incoherent state (linear regime) against the dispersion relation
        gr = []
        r2 = th["r"] ** 2
        for fac in ([1.3, 1.6] if quick else [1.1, 1.3, 1.6]):
            K2 = th["full"] * fac
            s_sim = oa_growth(K1, K2, D1, D2, C=1200 if quick else 8000, T=150.0 if quick else 300.0)
            gr.append(dict(K2=K2, s_sim=s_sim, s_full=growth_rate(K1, K2, D1, D2), s_phase=K2 * (1 + r2) / 4 - D2))
        okg = [g for g in gr if g["s_sim"] is not None]
        K2c_growth = None
        if len(okg) >= 2:
            cg = np.polyfit([g["K2"] for g in okg], [g["s_sim"] for g in okg], 1)
            K2c_growth = float(-cg[1] / cg[0])
        rows.append(dict(**th, pts=pts, growth=gr, K2c_growth=K2c_growth,
                         growth_err_full=(K2c_growth / th["full"] - 1) if K2c_growth else None,
                         growth_err_phase=(K2c_growth / th["phase_only"] - 1) if K2c_growth else None,
                         K2c_sim=est,
                         err_full=(est / th["full"] - 1) if est else None,
                         err_phase=(est / th["phase_only"] - 1) if est else None,
                         err_rigid=(est / th["rigid"] - 1) if est else None))
    return dict(D1=D1, D2=D2, C=C, T=T, rows=rows)


# ----------------------------------------------------------------------------- H3 levels
def _lconv(a, b):
    out = np.full(len(a) + len(b) - 1, -np.inf)
    for i in range(len(a)):
        if a[i] > -np.inf:
            out[i:i + len(b)] = np.logaddexp(out[i:i + len(b)], a[i] + b)
    return out


def _lconvpow(a, k):
    r = a
    for _ in range(k - 1):
        r = _lconv(r, a)
    return r


def nested_model(k, L, J, rho):
    """Exact nested (Dyson-type) hierarchical Ising model: N = k^L spins, every block B at level l
    (size n_l = k^l) carries weight exp(J_l M_B^2 / (2 n_l)), J_l = J rho^(l-1).
    Returns per level: collective information C_l of a node over its shuffled children (true
    marginals), per-node budget b_l = TC(node block) - sum TC(child blocks), rms order, and TC."""
    n = [k ** l for l in range(L + 1)]
    Js = [0.0] + [J * rho ** (l - 1) for l in range(1, L + 1)]
    Ms = [np.arange(-n[l], n[l] + 1, 2).astype(float) for l in range(L + 1)]
    u = [np.zeros(2)]
    for l in range(1, L + 1):
        u.append(_lconvpow(u[l - 1], k) + Js[l] * Ms[l] ** 2 / (2 * n[l]))
    d = [None] * (L + 1)
    d[L] = np.zeros(n[L] + 1)
    for l in range(L - 1, -1, -1):
        c = _lconvpow(u[l], k - 1)
        a = Js[l + 1] * Ms[l + 1] ** 2 / (2 * n[l + 1]) + d[l + 1]
        nc = len(c)
        d[l] = np.array([logsumexp(c + a[i:i + nc]) for i in range(n[l] + 1)])
    lnZ = float(logsumexp(u[L]))
    P = [(u[l] + d[l]) - logsumexp(u[l] + d[l]) for l in range(L + 1)]
    EM2 = [float((np.exp(P[l]) * Ms[l] ** 2).sum()) for l in range(L + 1)]
    nodes = [k ** (L - l) for l in range(L + 1)]
    H = lnZ - sum(nodes[l] * Js[l] * EM2[l] / (2 * n[l]) for l in range(1, L + 1))
    TC = n[L] * LN2 - H
    C, TCB = [], [0.0]
    for l in range(1, L + 1):
        null = _lconvpow(P[l - 1], k)
        null = null - logsumexp(null)
        p = np.exp(P[l])
        C.append(float((p * (P[l] - null)).sum()))
        lZv = float(logsumexp(u[l] + d[l]))
        Ew = sum((k ** (l - j)) * Js[j] * EM2[j] / (2 * n[j]) for j in range(1, l + 1))
        Ed = float((np.exp(P[l]) * d[l]).sum())
        TCB.append(n[l] * LN2 - (lZv - Ew - Ed))
    b = [TCB[l] - k * TCB[l - 1] for l in range(1, L + 1)]
    return dict(k=k, L=L, N=n[L], J=J, rho=rho, TC=TC, tau=TC / n[L], C=C, b=b,
                m=[math.sqrt(EM2[l]) / n[l] for l in range(1, L + 1)], nodes=nodes[1:],
                ledger=float(sum(nodes[l] * C[l - 1] for l in range(1, L + 1))),
                budget_sum=float(sum(nodes[l] * b[l - 1] for l in range(1, L + 1))))


def exp_levels(quick=False):
    cfg = [(2, 6), (3, 4), (4, 3)] if quick else [(2, 12), (3, 7), (4, 6), (8, 4)]
    Jg = np.linspace(0.2, 2.0, 4 if quick else 19)
    rhos = [0.5, 0.9] if quick else [0.5, 0.7, 0.9]
    rows = []
    for k, L in cfg:
        for rho in rhos:
            for J in Jg:
                r = nested_model(k, L, float(J), rho)
                emerg = [c >= 1.0 for c in r["C"]]
                r["n_emergent_levels"] = int(sum(emerg))
                r["full"] = bool(all(emerg))
                r["k_min_budget"] = 1 + 1 / r["tau"] if r["tau"] > 0 else float("inf")
                r["max_C_over_b"] = float(max(c / bb for c, bb in zip(r["C"], r["b"]) if bb > 1e-12))
                rows.append(r)
    viol = [r for r in rows if r["full"] and r["k"] < r["k_min_budget"] - 1e-9]
    return dict(rows=rows, budget_violations=len(viol),
                ledger_ok=bool(all(r["ledger"] <= r["TC"] + 1e-6 for r in rows)),
                chain_ok=bool(all(abs(r["budget_sum"] - r["TC"]) < 1e-6 * max(1, r["TC"]) for r in rows)),
                node_ok=bool(all(r["max_C_over_b"] <= 1 + 1e-6 for r in rows)),
                cap_ok=bool(all(max(r["C"]) <= (r["k"] - 1) * LN2 + 0.02 or min(r["m"]) < 0.9 for r in rows)))


# ----------------------------------------------------------------------------- H4 neurons -> areas -> brain
DANDI = "https://dandiarchive.s3.amazonaws.com/blobs/"
SESSIONS = {   # Steinmetz et al. 2019, DANDI:000017 (open access, NWB)
    "Richards_2017-10-31": "1dd/338/1dd338ee-8cd6-442a-aa4c-352614aba3ed",
    "Lederberg_2017-12-08": "0f9/742/0f97428b-fc20-411b-80c5-56bd953dc156",
    "Lederberg_2017-12-10": "4ce/199/4ce199c1-e642-47b1-bd2a-61fbafb51af9",
}


def _fetch(cache, key, log=print):
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, key.split("/")[-1] + ".nwb")
    if not os.path.exists(path):
        log(f"[G3] downloading {key} ...")
        urllib.request.urlretrieve(DANDI + key, path + ".part")
        os.replace(path + ".part", path)
    return path


def load_session(path, binsize=0.05, minq=2, minunits=20, epoch="spont"):
    import h5py
    f = h5py.File(path, "r")
    dec = lambda x: x.decode() if isinstance(x, bytes) else str(x)
    loc = np.array([dec(x) for x in f["general/extracellular_ephys/electrodes/location"][:]])
    eid = f["general/extracellular_ephys/electrodes/id"][:]
    idx = {e: i for i, e in enumerate(eid)}
    pc = f["units/peak_channel"][:, 0]
    q = f["units/phy_annotations"][:]
    ua = np.array([loc[idx[p]] if p in idx else "?" for p in pc])
    st = f["units/spike_times"][:]
    si = f["units/spike_times_index"][:]
    starts = np.r_[0, si[:-1]]
    if epoch == "spont":
        iv = list(zip(f["intervals/spontaneous/start_time"][:], f["intervals/spontaneous/stop_time"][:]))
    else:
        iv = [(float(st.min()), float(st.max()))]
    good = [i for i in range(len(pc)) if q[i] >= minq and ua[i] not in ("root", "?")]
    cnt = collections.Counter(ua[good])
    areas = sorted([a for a, c in cnt.items() if c >= minunits], key=lambda a: -cnt[a])
    units = [i for i in good if ua[i] in areas]
    X = np.array([np.concatenate([np.histogram(st[starts[i]:si[i]], np.arange(a, b + 1e-9, binsize))[0] for a, b in iv])
                  for i in units])
    return X, ua[units], areas


def _kl_counts(a, b, K):
    pa = np.bincount(a, minlength=K) + 0.5
    pb = np.bincount(b, minlength=K) + 0.5
    pa /= pa.sum()
    pb /= pb.sum()
    return float((pa * np.log(pa / pb)).sum())


def _subg_ratio(x):
    x = x - x.mean()
    s2 = x.var()
    hs = np.logspace(-3, 1.5, 300) / math.sqrt(s2)
    best = 1.0
    for h in np.r_[-hs, hs]:
        Lh = logsumexp(h * x) - math.log(len(x))
        best = min(best, s2 * h * h / (2 * Lh))
    return float(best)


def gauss_C(R):
    return 0.5 * (R - 1 - math.log(R))


def analyse_hierarchy(B, lab, areas, rng, nshift=20):
    """Level 1: binary units -> area activity M_b (number of active units). Level 2: areas -> brain
    S = sum M_b. Theorem test: one-mode reduction of the fitted precision matrix."""
    B = B.astype(float)
    n, T = B.shape
    S = np.cov(B)
    S += 1e-3 * np.mean(np.diag(S)) * np.eye(n)
    Th = np.linalg.inv(S)
    blk = [np.where(lab == a)[0] for a in areas]
    K = len(areas)
    A = np.zeros((K, n))
    for b, ix in enumerate(blk):
        A[b, ix] = 1
    Ctrue = A @ S @ A.T
    chi = np.array([np.ones(len(ix)) @ np.linalg.solve(Th[np.ix_(ix, ix)], np.ones(len(ix))) for ix in blk])
    chi0 = np.array([np.sum(1 / np.diag(Th)[ix]) for ix in blk])
    W = [np.linalg.solve(Th[np.ix_(ix, ix)], np.ones(len(ix))) / chi[b] for b, ix in enumerate(blk)]
    Gam = np.zeros((K, K))
    for b in range(K):
        for c in range(K):
            if b != c:
                Gam[b, c] = -W[b] @ Th[np.ix_(blk[b], blk[c])] @ W[c]
    Cpred = np.linalg.inv(np.diag(1 / chi) - Gam)

    def corr(C):
        s = np.sqrt(np.diag(C))
        return C / np.outer(s, s)

    iu = np.triu_indices(K, 1)
    rt, rp = corr(Ctrue)[iu], corr(Cpred)[iu]
    Dh = np.diag(np.sqrt(chi))
    g2 = float(np.linalg.eigvalsh(Dh @ Gam @ Dh).max())
    Dh0 = np.diag(np.sqrt(chi0))
    g2b = float(np.linalg.eigvalsh(Dh0 @ Gam @ Dh0).max())
    # brain-level variance ratio: measured, predicted by the reduction, none (blocks shuffled)
    R_meas = float(Ctrue.sum() / np.trace(Ctrue))
    R_pred = float(Cpred.sum() / np.trace(Cpred))
    # collective information per level (plug-in KL on counts, circular-shift nulls)
    Bi = B.astype(np.int32)
    Ca, Cf, lam, sg = [], [], [], []
    for ix in blk:
        M = Bi[ix].sum(0)
        Kc = len(ix) + 1
        nulls = [np.array([np.roll(r, rng.integers(T)) for r in Bi[ix]]).sum(0) for _ in range(nshift)]
        Ca.append(_kl_counts(M, np.concatenate(nulls), Kc))
        Cf.append(float(np.mean([_kl_counts(nulls[i], np.concatenate(nulls[:i] + nulls[i + 1:]), Kc) for i in range(5)])))
        x = M.astype(float)
        xc = x - x.mean()
        lam.append(float(-(np.mean(xc ** 4) - 3 * x.var() ** 2) / x.var() ** 2))
        sg.append(_subg_ratio(x))
    Mb = np.array([Bi[ix].sum(0) for ix in blk])
    Stot = Mb.sum(0)
    Kc = n + 1
    nulls = [np.array([np.roll(m, rng.integers(T)) for m in Mb]).sum(0) for _ in range(nshift)]
    C2 = _kl_counts(Stot, np.concatenate(nulls), Kc)
    f2 = float(np.mean([_kl_counts(nulls[i], np.concatenate(nulls[:i] + nulls[i + 1:]), Kc) for i in range(5)]))
    slope = float((rt @ rp) / (rt @ rt))
    return dict(areas=list(areas), n=[len(ix) for ix in blk], T=T,
                corr_true=rt.tolist(), corr_pred=rp.tolist(), r=float(np.corrcoef(rt, rp)[0, 1]),
                slope=slope, mae=float(np.abs(rt - rp).mean()), mae_none=float(np.abs(rt).mean()),
                g2=g2, g2_bare=g2b, amplification=g2 / g2b if g2b > 0 else None,
                R_meas=R_meas, R_pred=R_pred, C2_gauss_meas=gauss_C(R_meas), C2_gauss_pred=gauss_C(R_pred),
                C2_gauss_eig=gauss_C(1 / (1 - g2)) if g2 < 1 else None,
                C_area=Ca, C_area_floor=Cf, C_brain=C2, C_brain_floor=f2,
                lam=lam, subg=sg, frac_active=float(B.mean()))


def exp_neural(cache, quick=False, log=print):
    if quick or not cache:
        return None
    rng = np.random.default_rng(7)
    out = []
    for name, key in SESSIONS.items():
        try:
            path = _fetch(cache, key, log)
        except Exception as e:      # network refused: skip, keep the rest
            log(f"[G3] {name}: download failed ({e})")
            continue
        for binsize in (0.02, 0.05, 0.1):
            X, lab, areas = load_session(path, binsize=binsize)
            B = (X > 0).astype(np.int8)
            r = analyse_hierarchy(B, lab, areas, rng)
            r.update(session=name, bin=binsize, epoch="spontaneous")
            out.append(r)
            log(f"[G3] {name} bin {binsize}: r={r['r']:.2f} slope={r['slope']:.2f} g2={r['g2']:.2f} "
                f"C2 meas {r['C_brain'] - r['C_brain_floor']:.3f} gauss {r['C2_gauss_meas']:.3f} pred {r['C2_gauss_pred']:.3f}")
    return dict(source="Steinmetz et al. 2019, DANDI:000017", rows=out)


# ----------------------------------------------------------------------------- run
def run(out="emergence_hierarchy", quick=False, cache=None, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = dict(study="G3 hierarchy theorem of emergence", quick=quick)
    for name, fn in (("theorem", exp_theorem), ("oscillators", exp_oscillators), ("levels", exp_levels)):
        t = time.time()
        res[name] = fn(quick)
        log(f"[G3] {name} done in {time.time() - t:.1f} s")
    t = time.time()
    res["neural"] = exp_neural(cache, quick, log)
    log(f"[G3] neural done in {time.time() - t:.1f} s")
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    import sys
    run(quick="--quick" in sys.argv)
