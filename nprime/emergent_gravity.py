"""Study G2: does gravity pass the emergence test? (one nat beyond the parts, applied to geometry).

Companion to study G1 (nprime/emergence_theory.py, page /n-prime/emergence-theory/), which left
gravity and spacetime "open". Here the one-nat test runs inside concrete models where geometry or
gravity is built from microscopic degrees of freedom.

  R1  random tensor networks (RTN), exact check of the annealed Renyi-2 -> Ising mapping
      (Hayden et al. 2016; Vasseur, Potter, You, Ludwig 2019): average purity of sampled complex
      Gaussian networks = ratio of Ising partition functions with domain-wall cost ln D per bond.
  R2  RTN on a square lattice, exact transfer matrix: the Ryu-Takayanagi "area" coefficient is the
      Onsager interface tension  tau(D) = ln[D (D-1)/(D+1)],  zero for D <= D_c = 1 + sqrt 2
      (ln D_c = 0.8814 nat per bond). Emergent Newton constant G_eff = a/(4 tau). One-nat onset
      of boundary-to-boundary information (I_2 = 2 S_2 >= 1 nat) and its scaling near D_c.
  R3  quenched check (average of the log) on small strips: the physical network is more
      connected than the annealed model, so D_c(quenched) < 1 + sqrt 2.
  R4  SYK (q = 4) at large N: Schwinger-Dyson solution -> ground entropy s0, Schwarzian slope c;
      the gravitational (Schwarzian) sector carries c N T/J nats: >= 1 nat iff beta J <= c N.
  R5  SYK exact diagonalisation N = 8..22(24): the finite-N entropy deficit against large N and
      its log-beta slope (one-loop Schwarzian predicts -3/2 for 1 << beta J << N).
  R6  causal sets: sprinkled diamonds in d = 2, 3, 4; dimension twin test (ordering fraction) and
      manifoldlikeness against a shuffled null (transitive percolation at matched ordering
      fraction, statistic = link fraction); N* for one nat.
  R7  dimensionless constants as RG outputs: Standard Model one-loop flow from M_Pl to m_t;
      nats of UV information the flow forgets, F = -E ln|d ln x_IR / d ln x_UV| over a
      log-uniform UV prior; quasi-fixed points (Pendleton-Ross top Yukawa; Higgs quartic with
      lambda(M_Pl) = 0, Shaposhnikov-Wetterich 2010); QCD transmutation amplifies UV memory.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time

import numpy as np
from scipy.special import logsumexp

DC = 1.0 + math.sqrt(2.0)      # square-lattice annealed Renyi-2 threshold (Q=2 Potts at e^J = 1+sqrt Q)


def tau_onsager(D):
    """Interface tension of the RTN Ising model (domain-wall cost ln D per bond), square lattice."""
    D = float(D)
    return math.log(D * (D - 1.0) / (D + 1.0)) if D > DC else 0.0


# ============================================================ R1  annealed mapping, exact check
def _rtn_strip(W, L, D, db, rng, normalise=True):
    """Random complex-Gaussian tensor network on a W x L strip, legs (dim db) on the left and right
    columns. Returns the state as a matrix (left legs) x (right legs)."""
    psi = None
    for c in range(L):
        dl = db if c == 0 else D
        dr = db if c == L - 1 else D
        cur = None
        for r in range(W):
            du = 1 if r == 0 else D
            dd = 1 if r == W - 1 else D
            T = (rng.normal(size=(dl, dr, du, dd)) + 1j * rng.normal(size=(dl, dr, du, dd))) / math.sqrt(2)
            cur = T[:, :, 0, :] if cur is None else np.einsum("...u,lrud->...lrd", cur, T)
        cur = cur[..., 0]
        nd = cur.ndim
        cur = cur.transpose(list(range(0, nd, 2)) + list(range(1, nd, 2)))
        M = cur.reshape(dl ** W, dr ** W)
        psi = M if psi is None else psi @ M
        if normalise:
            psi = psi / np.linalg.norm(psi)
    return psi


def _ising_S2(W, L, D, db):
    """-ln (Z_swap / Z_id) by brute-force enumeration of the W x L Ising model."""
    lD, lb = math.log(D), math.log(db)
    num = []
    den = []
    for bits in itertools.product((0, 1), repeat=W * L):
        s = np.array(bits).reshape(W, L)
        base = (lD * ((s[:, 1:] == s[:, :-1]).sum() + (s[1:, :] == s[:-1, :]).sum())
                + lb * (s[:, L - 1] == 1).sum())
        num.append(base + lb * (s[:, 0] == 0).sum())
        den.append(base + lb * (s[:, 0] == 1).sum())
    return float(logsumexp(den) - logsumexp(num))


def r1_mapping(quick=False, seed=1):
    rng = np.random.default_rng(seed)
    cases = [(2, 2, 2, 2), (2, 3, 2, 4), (3, 3, 3, 3), (2, 3, 3, 9)]
    ns = 400 if quick else 20000
    rows = []
    for W, L, D, db in cases:
        num = np.empty(ns)
        den = np.empty(ns)
        for i in range(ns):
            psi = _rtn_strip(W, L, D, db, rng, normalise=False)
            n = np.vdot(psi, psi).real
            rho = psi @ psi.conj().T
            num[i] = np.vdot(rho, rho).real
            den[i] = n * n
        ann = -math.log(num.mean() / den.mean())
        err = float(np.std(num) / math.sqrt(ns) / num.mean())
        que = float(np.mean(-np.log(num / den)))
        rows.append(dict(W=W, L=L, D=D, db=db, samples=ns, S2_annealed_MC=ann, rel_err=err,
                         S2_ising_exact=_ising_S2(W, L, D, db), S2_quenched_MC=que))
    return dict(rows=rows, max_abs_diff=max(abs(r["S2_annealed_MC"] - r["S2_ising_exact"]) for r in rows))


# ============================================================ R2  transfer matrix, tension, onset
def S2_strip(W, L, D):
    """Annealed Renyi-2 entropy of the left legs of a W x L square-lattice RTN, legs of dimension D on
    both ends (equivalently: pinned columns), exact transfer matrix over 2^W column states."""
    x = 1.0 / D
    st = np.arange(2 ** W)
    bits = (st[:, None] >> np.arange(W)) & 1
    diag = x ** (bits[:, 1:] != bits[:, :-1]).sum(1)

    def hop(v):
        v = v.reshape([2] * W)
        for a in range(W):
            v = np.moveaxis(v, a, 0)
            v = np.stack([v[0] + x * v[1], x * v[0] + v[1]])
            v = np.moveaxis(v, 0, a)
        return v.reshape(-1)

    def logZ(left):
        v = np.zeros(2 ** W)
        v[left] = 1.0
        ls = 0.0
        for _ in range(L):
            v = hop(v) * diag
            s = v.sum()
            v /= s
            ls += math.log(s)
        v = hop(v)
        return ls + math.log(v[2 ** W - 1])

    return logZ(2 ** W - 1) - logZ(0)


def r2_tension(quick=False):
    Ds = [2.0, 2.2, 2.6, 3.0, 3.5, 4.0, 6.0, 10.0]
    Ws = np.arange(6, 13 if quick else 17, 2)
    fits = []
    curves = {}
    for D in Ds:
        S = np.array([S2_strip(int(W), 3 * int(W), D) for W in Ws])
        curves[str(D)] = dict(W=Ws.tolist(), S2=S.tolist())
        A = np.vstack([Ws, np.log(Ws), np.ones(len(Ws)), 1.0 / Ws]).T
        c = np.linalg.lstsq(A, S, rcond=None)[0]
        fits.append(dict(D=D, tau_fit=float(c[0]), lnW_coef=float(c[1]), tau_onsager=tau_onsager(D),
                         G_eff_over_a=(1 / (4 * tau_onsager(D)) if tau_onsager(D) > 0 else None)))
    # one-nat onset of boundary-to-boundary information, patch of aspect L = 3W:
    # ordered phase S2 ~ tau W - ln W + b, so W* ~ ln(1/tau)/tau and N* = 3 W*^2 ~ eps^-2 ln^2 (Ising nu = 1, d = 2)
    onset = []
    Wmax = 12 if quick else 18
    for D in ([2.8, 3.0, 3.5, 4.0, 6.0] if quick else [2.5, 2.55, 2.6, 2.7, 2.8, 3.0, 3.3, 3.6, 4.0, 5.0, 6.0, 8.0]):
        Wstar = None
        for W in range(2, Wmax + 1):
            if 2 * S2_strip(W, 3 * W, D) >= 1.0:
                Wstar = W
                break
        onset.append(dict(D=D, eps=math.log(D / DC), tau=tau_onsager(D), Wstar=Wstar,
                          Nstar=(3 * Wstar * Wstar if Wstar else None),
                          Wstar_tau=(Wstar * tau_onsager(D) if Wstar else None)))
    ok = [o for o in onset if o["Wstar"] and o["Wstar"] >= 3]
    expo = None
    if len(ok) >= 3:
        expo = float(-np.polyfit(np.log([o["tau"] for o in ok]), np.log([o["Wstar"] for o in ok]), 1)[0])
    below = [dict(D=D, S2=[S2_strip(8, L, D) for L in (4, 8, 16, 32)]) for D in (2.0, 2.414, 3.0)]
    return dict(Dc=DC, lnDc=math.log(DC), fits=fits, curves=curves, onset=onset, onset_exponent_W=expo,
                strip_vs_length=below,
                slope_at_Dc=4.0 * 0.5)   # d tau / d ln D at D_c = 2 (Onsager: d tau/dK = 4 at K_c, K = ln D / 2)


# ============================================================ R3  quenched vs annealed
def r3_quenched(quick=False, seed=2):
    rng = np.random.default_rng(seed)
    ns = 10 if quick else 30
    rows = []
    for D, W in ([(2, 4), (3, 4)] if quick else [(2, 4), (2, 6), (3, 4), (3, 5)]):
        for L in ((4, 8) if quick else (4, 8, 16, 32)):
            v = []
            for _ in range(ns):
                psi = _rtn_strip(W, L, D, D, rng)
                s = np.linalg.svd(psi, compute_uv=False) ** 2
                s /= s.sum()
                v.append(-math.log((s ** 2).sum()))
            rows.append(dict(D=D, W=W, L=L, S2_quenched=float(np.mean(v)), se=float(np.std(v) / math.sqrt(ns)),
                             S2_annealed=S2_strip(W, L, D)))
    return dict(rows=rows)


# ============================================================ R4  SYK large N (Schwinger-Dyson)
def _sd_make(beta, Nt):
    m = np.arange(Nt)
    w = np.pi * (2 * (m - Nt // 2) + 1) / beta
    k = np.arange(Nt)
    ph_k = np.exp(1j * np.pi * (k + 0.5) * (1 - 1 / Nt))
    ph_m = np.exp(-1j * np.pi * m / Nt)

    def to_tau(Gw):
        return (ph_k * np.fft.fft(Gw * ph_m)).real / beta

    def to_w(St):
        return (beta / Nt) * np.conj(ph_m) * np.fft.ifft(St * np.conj(ph_k)) * Nt
    return w, to_tau, to_w


def sd_energy(beta, J=1.0, Nt=2 ** 15, q=4, G0=None, tol=1e-9):
    """Large-N SYK: E/N = -(J^2/q) int_0^beta G(tau)^q dtau from the Schwinger-Dyson equations."""
    w, to_tau, to_w = _sd_make(beta, Nt)
    Gt = np.full(Nt, 0.5) if G0 is None else G0.copy()
    x, dold = 0.5, 1e9
    for _ in range(20000):
        Gw = 1 / (-1j * w - to_w(J ** 2 * Gt ** (q - 1)))
        Gn = to_tau(Gw - 1 / (-1j * w)) + 0.5
        d = np.abs(Gn - Gt).max()
        if d > dold:
            x *= 0.7
        dold = d
        Gt = (1 - x) * Gt + x * Gn
        if d < tol:
            break
    return float(-(J ** 2 / q) * (beta / Nt) * np.sum(Gt ** q)), Gt


def r4_syk_largeN(quick=False):
    if quick:
        bs = np.concatenate([np.linspace(0.05, 2, 12), np.linspace(2.5, 20, 20), np.linspace(22, 40, 10)])
        Nt = 2 ** 12
    else:
        bs = np.concatenate([np.linspace(0.05, 2, 40), np.linspace(2.2, 20, 90), np.linspace(20.5, 100, 160)])
        Nt = 2 ** 15
    Es, G = [], None
    for b in bs:
        E, G = sd_energy(b, Nt=Nt, G0=G)
        Es.append(E)
    Es = np.array(Es)
    bb = np.concatenate([[0.0], bs])
    EE = np.concatenate([[0.0], Es])
    S = math.log(2) / 2 + np.cumsum(0.5 * (bb[1:] + bb[:-1]) * np.diff(EE))
    m = bs > (15 if quick else 30)
    A = np.vstack([np.ones(m.sum()), 1 / bs[m], 1 / bs[m] ** 2]).T
    s0, c, _ = np.linalg.lstsq(A, S[m], rcond=None)[0]
    A = np.vstack([np.ones(m.sum()), 1 / bs[m] ** 2, 1 / bs[m] ** 3]).T
    E0 = np.linalg.lstsq(A, Es[m], rcond=None)[0][0]
    return dict(beta=bs.tolist(), E=Es.tolist(), S=S.tolist(), s0=float(s0), c=float(c), E0=float(E0),
                s0_exact=0.2324, note="S/N = s0 + c/(beta J) + ...; Schwarzian sector carries c N T/J nats")


# ============================================================ R5  SYK exact diagonalisation
def _majoranas(N):
    import scipy.sparse as sp
    X = sp.csr_matrix(np.array([[0, 1], [1, 0]], complex))
    Y = sp.csr_matrix(np.array([[0, -1j], [1j, 0]]))
    Z = sp.csr_matrix(np.array([[1, 0], [0, -1]], complex))
    I = sp.identity(2, dtype=complex, format="csr")
    out = []
    n = N // 2
    for k in range(n):
        for P in (X, Y):
            ops = [Z] * k + [P] + [I] * (n - k - 1)
            m = ops[0]
            for o in ops[1:]:
                m = sp.kron(m, o, format="csr")
            out.append(m / math.sqrt(2))
    return out


def syk_spectrum(N, J=1.0, seed=0):
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    psi = _majoranas(N)
    dim = 2 ** (N // 2)
    sig = math.sqrt(6 * J ** 2 / N ** 3)
    pairs = {(i, j): psi[i] @ psi[j] for i, j in itertools.combinations(range(N), 2)}
    H = sp.csr_matrix((dim, dim), dtype=complex)
    for i, j, k, l in itertools.combinations(range(N), 4):
        H = H + rng.normal() * sig * (pairs[(i, j)] @ pairs[(k, l)])
    return np.linalg.eigvalsh(H.toarray())


def r5_syk_ed(large, quick=False, cache=None):
    plan = [(8, 50), (10, 40), (12, 20)] if quick else [(8, 200), (10, 200), (12, 100), (14, 60), (16, 30),
                                                        (18, 16), (20, 8), (22, 4)]
    bs = np.array(large["beta"])
    Ssd = np.array(large["S"])
    rows = []
    for N, ns in plan:
        path = os.path.join(cache, f"syk_ev{N}.npy") if cache else None
        if path and os.path.exists(path):
            ev = np.load(path)
        else:
            ev = np.array([syk_spectrum(N, seed=s) for s in range(ns)])
            if path:
                np.save(path, ev)
        S = []
        for b in bs:
            vals = []
            for e in ev:
                lw = -b * e
                lz = logsumexp(lw)
                p = np.exp(lw - lz)
                vals.append(lz + b * (p * e).sum())
            S.append(np.mean(vals))
        dev = np.array(S) - N * Ssd
        sel = bs >= 2
        sl = np.gradient(dev[sel], np.log(bs[sel]))
        i = int(np.argmin(sl))
        rows.append(dict(N=N, samples=int(len(ev)), E0_per_N=float(np.mean(ev[:, 0]) / N),
                         beta=bs.tolist(), S_ED=[float(x) for x in S], deficit=dev.tolist(),
                         min_log_slope=float(sl[i]), beta_at_min=float(bs[sel][i]),
                         beta_gravity_one_nat=float(large["c"] * N)))
    return dict(rows=rows, predicted_one_loop_slope=-1.5)


# ============================================================ R6  causal sets
def _sprinkle(N, d, rng):
    pts = []
    while len(pts) < N:
        t = rng.uniform(-1, 1, 4 * N)
        x = rng.uniform(-1, 1, (4 * N, d - 1))
        ok = np.linalg.norm(x, axis=1) <= 1 - np.abs(t)
        pts += list(np.c_[t[ok], x[ok]])
    P = np.array(pts[:N])
    dt = P[None, :, 0] - P[:, None, 0]
    dx = np.linalg.norm(P[None, :, 1:] - P[:, None, 1:], axis=2)
    return dt > dx


def _cs_stats(R):
    N = len(R)
    Ri = R.astype(np.int32)
    rel = R.sum()
    links = (R & ~((Ri @ Ri) > 0)).sum()
    return rel / (N * (N - 1) / 2), links / max(rel, 1)


def _percolation(N, p, rng):
    R = np.triu(rng.random((N, N)) < p, 1)
    for _ in range(int(math.log2(N)) + 2):
        R = R | ((R.astype(np.int32) @ R.astype(np.int32)) > 0)
    return R


def _gkl(a, b):
    m1, s1 = np.mean(a), np.std(a) + 1e-12
    m2, s2 = np.mean(b), np.std(b) + 1e-12
    return float(math.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5)


def r6_causal_sets(quick=False, seed=3):
    rng = np.random.default_rng(seed)
    reps = 60 if quick else 300
    dims = []
    for N in ([4, 8, 16, 32] if quick else [4, 6, 8, 12, 16, 32, 64, 128]):
        r = {d: np.array([_cs_stats(_sprinkle(N, d, rng))[0] for _ in range(reps)]) for d in (2, 3, 4)}
        dims.append(dict(N=N, r2=float(r[2].mean()), r3=float(r[3].mean()), r4=float(r[4].mean()),
                         KL_2v3=_gkl(r[2], r[3]), KL_3v4=_gkl(r[3], r[4])))
    mm = {d: math.gamma(d + 1) * math.gamma(d / 2) / (2 * math.gamma(1.5 * d)) for d in (2, 3, 4)}
    man = []
    reps2 = 40 if quick else 150
    for d in (2, 4):
        for N in ([16, 32, 64] if quick else [16, 24, 32, 48, 64, 128, 256]):
            a = np.array([_cs_stats(_sprinkle(N, d, rng)) for _ in range(reps2)])
            target = a[:, 0].mean()
            lo, hi = 1e-4, 0.9
            for _ in range(12 if quick else 14):
                mid = math.sqrt(lo * hi)
                if np.mean([_cs_stats(_percolation(N, mid, rng))[0] for _ in range(10 if quick else 20)]) < target:
                    lo = mid
                else:
                    hi = mid
            p = math.sqrt(lo * hi)
            b = np.array([_cs_stats(_percolation(N, p, rng)) for _ in range(reps2)])
            man.append(dict(d=d, N=N, p=p, r_sprinkle=float(target), r_null=float(b[:, 0].mean()),
                            links_sprinkle=float(a[:, 1].mean()), links_null=float(b[:, 1].mean()),
                            KL=_gkl(a[:, 1], b[:, 1])))

    def first(rows, key, **cond):
        for x in rows:
            if all(x[k] == v for k, v in cond.items()) and x[key] >= 1.0:
                return x["N"]
        return None
    return dict(dimension=dims, myrheim_meyer=mm, manifold=man,
                Nstar_dim_2v3=first(dims, "KL_2v3"), Nstar_dim_3v4=first(dims, "KL_3v4"),
                Nstar_manifold_d2=first(man, "KL", d=2), Nstar_manifold_d4=first(man, "KL", d=4))


# ============================================================ R7  constants under the RG
_K = 1 / (16 * math.pi ** 2)
MT, MPL, VEV = 173.0, 1.22e19, 246.22
SM_IR = [math.sqrt(5 / 3) * 0.3583, 0.6478, 1.1666, 0.9369, 0.1259]   # g1 (GUT norm), g2, g3, y_t, lambda at m_t
NAMES = ["g1", "g2", "g3", "yt", "lambda"]


def _beta(t, y):
    g1, g2, g3, yt, lam = y
    return [_K * 41 / 10 * g1 ** 3, -_K * 19 / 6 * g2 ** 3, -_K * 7 * g3 ** 3,
            _K * yt * (4.5 * yt ** 2 - 17 / 20 * g1 ** 2 - 9 / 4 * g2 ** 2 - 8 * g3 ** 2),
            _K * (24 * lam ** 2 - 6 * yt ** 4 + 12 * lam * yt ** 2 - 3 * lam * (3 * g2 ** 2 + 0.6 * g1 ** 2)
                  + 3 / 8 * (2 * g2 ** 4 + (g2 ** 2 + 0.6 * g1 ** 2) ** 2))]


def _blow(t, y):
    return 6 - np.max(np.abs(y))


_blow.terminal = True


def _run(y0, t0, t1):
    from scipy.integrate import solve_ivp
    with np.errstate(all="ignore"):
        s = solve_ivp(_beta, (t0, t1), y0, rtol=1e-9, atol=1e-12, method="LSODA", events=_blow)
    return s.y[:, -1] if (s.success and s.status == 0) else np.full(5, np.nan)


def r7_constants(quick=False):
    T = math.log(MPL / MT)
    UV = _run(SM_IR, 0, T)
    ranges = [(0.2, 3.0), (0.3, 0.7), (0.42, 0.56), (0.1, 5.0), (0.003, 1.0)]
    n = 40 if quick else 200
    rows = []
    for i, (lo, hi) in enumerate(ranges):
        xs = np.exp(np.linspace(math.log(lo), math.log(hi), n))
        out = []
        for x in xs:
            y = UV.copy()
            y[i] = x
            out.append(_run(y, T, 0)[i])
        out = np.array(out)
        ok = np.isfinite(out) & (out > 0)
        lx, ly = np.log(xs[ok]), np.log(out[ok])
        der = np.gradient(ly, lx)
        rows.append(dict(name=NAMES[i], uv_lo=float(xs[ok].min()), uv_hi=float(xs[ok].max()),
                         ir_lo=float(out[ok].min()), ir_hi=float(out[ok].max()), observed=SM_IR[i],
                         uv_actual=float(UV[i]), forgotten_nats=float(-np.mean(np.log(np.abs(der)))),
                         uv_curve=xs[ok].tolist(), ir_curve=out[ok].tolist()))
    y = UV.copy()
    y[4] = 0.0
    lam0 = _run(y, T, 0)[4]
    y = UV.copy()
    y[3] = 5.0
    ytq = _run(y, T, 0)[3]
    # QCD transmutation: Lambda ~ mu exp(-2 pi / (b0 alpha_s(mu))) -> d ln Lambda / d ln alpha_s(M_Pl)
    a3 = UV[2] ** 2 / (4 * math.pi)
    amp = 2 * math.pi / (7 * a3)
    return dict(uv_values=dict(zip(NAMES, map(float, UV))), rows=rows,
                higgs_from_lambda_uv_zero=dict(lambda_ir=float(lam0), mH=float(math.sqrt(2 * lam0) * VEV),
                                               note="one loop; two-loop value 126 GeV (Shaposhnikov-Wetterich 2010)"),
                top_quasi_fixed_point=dict(yt_ir=float(ytq), mt=float(ytq * VEV / math.sqrt(2))),
                qcd_transmutation=dict(alpha3_MPl=float(a3), dlnLambda_dlnalpha=float(amp),
                                       nats_amplified=float(math.log(amp))))


# ============================================================ driver
def run(out="emergent_gravity", quick=False, cache=None):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = dict(study="G2 emergent gravity", quick=quick)
    steps = [("rtn_mapping", lambda: r1_mapping(quick)), ("rtn_tension", lambda: r2_tension(quick)),
             ("rtn_quenched", lambda: r3_quenched(quick)), ("syk_largeN", lambda: r4_syk_largeN(quick))]
    for k, f in steps:
        t = time.time()
        res[k] = f()
        print(f"{k}: {time.time() - t:.1f} s", flush=True)
    t = time.time()
    res["syk_ed"] = r5_syk_ed(res["syk_largeN"], quick, cache)
    print(f"syk_ed: {time.time() - t:.1f} s", flush=True)
    for k, f in [("causal_sets", lambda: r6_causal_sets(quick)), ("constants", lambda: r7_constants(quick))]:
        t = time.time()
        res[k] = f()
        print(f"{k}: {time.time() - t:.1f} s", flush=True)
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res
