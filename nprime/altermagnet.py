"""Study AM1: altermagnets as emergent clocks.

Minimal d-wave altermagnet on the square lattice (checkerboard Neel order, sublattices A and B):

    H = J1 sum_<ij> S_i.S_j                         nearest neighbours, A-B (antiferromagnetic, J1 > 0)
      + sum_{i in A} [Ja S_i.S_{i+d1} + Jb S_i.S_{i+d2}]
      + sum_{i in B} [Jb S_i.S_{i+d1} + Ja S_i.S_{i+d2}]     diagonals d1 = (1,1), d2 = (1,-1)
      - K sum_i (S_i^z)^2                           easy axis (gives finite-T order in 2D)

    Ja = J2 (1 + delta), Jb = J2 (1 - delta).  delta = 0 is a plain two-sublattice antiferromagnet; delta != 0
    breaks the translation that maps A onto B and leaves the 90-degree rotation (plus spin flip): the
    symmetry of a d-wave altermagnet (Smejkal, Sinova, Jungwirth, PRX 12, 031042 and 040501, 2022).
    This is the usual minimal spin model of chiral magnon splitting (cf. Smejkal et al., PRL 131, 256703,
    2023, for RuO2 from first principles).

What this module computes (every number in the page and the note comes from `run()`; `--quick` for CI):

  A  linear spin waves: closed form omega_pm(k) = (1/2)[sqrt((A+B)^2 - 4C^2) +- (A-B)], chiral splitting
     A-B = -8 S J2 delta sin kx sin ky (d_xy wave), checked against an independent real-space
     linearisation of the Landau-Lifshitz equation on a finite lattice. A+B and C do not depend on delta,
     so the harmonic free energy does not either.
  B  Monte Carlo (classical Heisenberg + easy axis, Metropolis, exact global flip): the one-nat test of
     study G1 for the staggered magnetisation m_s (collective information C = KL(P || P_shuffle)), the
     onset size N*(T), and the same for delta = 0: does altermagnetism change when the order emerges?
  C  level 2: itinerant electrons (s-d model with sublattice-anisotropic diagonal hopping) on the Monte
     Carlo spin configurations; the d-wave spin-split order of the Fermi sea Phi2 = <sum sigma.n (d1 bond
     - d2 bond)>/N. One-nat test of Phi2 under the same shuffle null, and the twin test: how many nats a
     uniform (q = 0) band readout carries about the sign of the Neel vector (exactly 0 for delta = 0).
  D  clocks: the quantity of time N_T = exp I(t; X_t) (study Q1) of a snapshot of two chiral magnon modes
     omega_pm = wbar +- Delta/2 with thermal phase diffusion D (linewidth 2D). Delta = 0 (antiferromagnet):
     the snapshot cannot unwrap cycles; Delta > 0 (altermagnet): the beat is a second, slow hand
     (a vernier) that unwraps them, up to the beat period or the unwrap time, whichever is first.

`nprime altermagnet --out DIR [--quick]` writes results.json and figures am1_*.png/pdf.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from numba import njit

ONE_NAT = 1.0


# ============================================================================= A. linear spin waves
def lswt(kx, ky, J1=1.0, J2=-0.1, delta=0.5, K=0.2, S=1.0, quantum=False):
    """omega_+ and omega_- (energy units of J) of the two chiral magnon branches; classical spins by
    default (anisotropy 2KS), quantum Holstein-Primakoff with K(2S-1) if quantum=True."""
    Ja, Jb = J2 * (1 + delta), J2 * (1 - delta)
    c1, c2 = np.cos(kx + ky), np.cos(kx - ky)
    kan = K * (2 * S - 1) if quantum else 2 * K * S
    A = S * 4 * J1 + kan + 2 * S * (Ja * (c1 - 1) + Jb * (c2 - 1))
    B = S * 4 * J1 + kan + 2 * S * (Jb * (c1 - 1) + Ja * (c2 - 1))
    C = S * 4 * J1 * 0.5 * (np.cos(kx) + np.cos(ky))
    root = np.sqrt(np.maximum((A + B) ** 2 - 4 * C ** 2, 0.0))
    return 0.5 * (root + (A - B)), 0.5 * (root - (A - B))


def splitting(kx, ky, J2=-0.1, delta=0.5, S=1.0):
    """omega_+ - omega_- = A - B = -8 S J2 delta sin kx sin ky."""
    return -8 * S * J2 * delta * np.sin(kx) * np.sin(ky)


def _couplings(L, J1, J2, delta):
    """Neighbour table (N x 8) and couplings (N x 8): 4 nearest, 2 along +-d1, 2 along +-d2."""
    N = L * L
    nb = np.zeros((N, 8), np.int64)
    J = np.zeros((N, 8))
    eps = np.zeros(N)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            e = 1 if (x + y) % 2 == 0 else -1
            eps[i] = e
            Ja, Jb = (J2 * (1 + delta), J2 * (1 - delta)) if e > 0 else (J2 * (1 - delta), J2 * (1 + delta))
            dirs = [(1, 0, J1), (-1, 0, J1), (0, 1, J1), (0, -1, J1),
                    (1, 1, Ja), (-1, -1, Ja), (1, -1, Jb), (-1, 1, Jb)]
            for c, (dx, dy, jj) in enumerate(dirs):
                nb[i, c] = ((x + dx) % L) * L + (y + dy) % L
                J[i, c] = jj
    return nb, J, eps


def lsw_realspace(L=8, J1=1.0, J2=-0.1, delta=0.5, K=0.2):
    """Independent check: linearise dS/dt = -S x h (h = -dE/dS) about the Neel state on an L x L torus.
    psi_i = dSx + i dSy obeys dpsi/dt = i M psi with M_ij = eps_i J_ij + delta_ij h0_i,
    h0_i = -sum_j J_ij eps_j + 2 K eps_i. Returns the sorted |eigenvalues| (classical, S = 1)."""
    nb, J, eps = _couplings(L, J1, J2, delta)
    N = L * L
    M = np.zeros((N, N))
    for i in range(N):
        h0 = -sum(J[i, c] * eps[nb[i, c]] for c in range(8)) + 2 * K * eps[i]
        M[i, i] += h0
        for c in range(8):
            M[i, nb[i, c]] += eps[i] * J[i, c]
    w = np.linalg.eigvals(M)
    return np.sort(np.abs(w.real)), float(np.abs(w.imag).max())


def lsw_check(L=8, **kw):
    """Compare the closed form at the L x L torus momenta with the real-space eigenvalues."""
    wr, im = lsw_realspace(L, **kw)
    # magnetic cell vectors a1 = (1,1), a2 = (1,-1); allowed k: k.(L,0) and k.(0,L) in 2 pi Z, reduced BZ
    ks = []
    for m in range(L):
        for n in range(L):
            kx, ky = 2 * np.pi * m / L, 2 * np.pi * n / L
            ks.append((kx, ky))
    # each k and k + (pi, pi) are the same magnetic momentum: keep half
    seen, keep = set(), []
    for kx, ky in ks:
        key = (round((kx % np.pi) * 1e6), round(((ky - (kx - kx % np.pi)) % (2 * np.pi)) * 1e6))
        q = (round(kx / np.pi * L) % (2 * L), round(ky / np.pi * L) % (2 * L))
        q2 = ((q[0] + L) % (2 * L), (q[1] + L) % (2 * L))
        if q2 in seen:
            continue
        seen.add(q)
        keep.append((kx, ky))
    kx = np.array([k[0] for k in keep])
    ky = np.array([k[1] for k in keep])
    wp, wm = lswt(kx, ky, **{k: v for k, v in kw.items() if k in ("J1", "J2", "delta", "K")})
    wa = np.sort(np.concatenate([wp, wm]))
    return {"L": L, "n_modes": int(len(wr)), "max_abs_diff": float(np.abs(wa - wr).max()),
            "max_imag": im}


# ============================================================================= B. Monte Carlo
@njit(cache=True)
def _sweep(S, nb, J, K, beta, step, rng_state):
    N = S.shape[0]
    acc = 0
    for _ in range(N):
        i = np.random.randint(N)
        hx = 0.0
        hy = 0.0
        hz = 0.0
        for c in range(8):
            j = nb[i, c]
            hx += J[i, c] * S[j, 0]
            hy += J[i, c] * S[j, 1]
            hz += J[i, c] * S[j, 2]
        nx = S[i, 0] + step * np.random.normal()
        ny = S[i, 1] + step * np.random.normal()
        nz = S[i, 2] + step * np.random.normal()
        r = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx /= r
        ny /= r
        nz /= r
        dE = (nx - S[i, 0]) * hx + (ny - S[i, 1]) * hy + (nz - S[i, 2]) * hz - K * (nz * nz - S[i, 2] * S[i, 2])
        if dE <= 0 or np.random.random() < math.exp(-beta * dE):
            S[i, 0] = nx
            S[i, 1] = ny
            S[i, 2] = nz
            acc += 1
    return acc / N


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


def monte_carlo(L, T, J1=1.0, J2=-0.1, delta=0.5, K=0.2, n_samples=2000, thin=4, n_eq=2000, seed=0):
    """Return samples (n, N, 3) float32 of an L x L torus at temperature T, each with a random exact global
    spin flip (H is even in S), so the sampled law has the symmetry of the true Gibbs law."""
    nb, J, eps = _couplings(L, J1, J2, delta)
    N = L * L
    _seed(seed)
    rng = np.random.default_rng(seed)
    S = np.zeros((N, 3))
    S[:, 2] = eps                      # start ordered (equilibration does the rest)
    beta = 1.0 / T
    step = 0.6
    for s in range(n_eq):
        a = _sweep(S, nb, J, K, beta, step, 0)
        if s % 50 == 49:              # tune the step size during equilibration only
            step *= 1.15 if a > 0.5 else 0.87
            step = min(max(step, 0.05), 2.0)
    out = np.empty((n_samples, N, 3), np.float32)
    for n in range(n_samples):
        for _ in range(thin):
            _sweep(S, nb, J, K, beta, step, 0)
        out[n] = S if rng.random() < 0.5 else -S
    return out, eps


def stag(samples, eps):
    return (samples[:, :, 2] * eps[None, :]).mean(1)


def shuffle(samples, seed=1):
    """The G1 shuffle null: permute every site's spin independently across samples (keeps each site's
    marginal, destroys all correlations)."""
    rng = np.random.default_rng(seed)
    n, N, _ = samples.shape
    out = np.empty_like(samples)
    for i in range(N):
        out[:, i] = samples[rng.permutation(n), i]
    return out


def vasicek_entropy(x, m=None):
    """Spacing estimator of differential entropy (nats) of a 1-D sample."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    m = m or max(1, int(round(math.sqrt(n) / 2)))
    lo = np.clip(np.arange(n) - m, 0, n - 1)
    hi = np.clip(np.arange(n) + m, 0, n - 1)
    d = np.maximum(x[hi] - x[lo], 1e-12)
    # Ebrahimi correction for the edges
    c = np.where(np.arange(n) < m, 1 + np.arange(n) / m,
                 np.where(np.arange(n) >= n - m, 1 + (n - 1 - np.arange(n)) / m, 2.0))
    return float(np.mean(np.log(n * d / (c * m))))


def saddle_logpdf(m, x, N, n_h=3001):
    """log density of the mean of N iid draws from the empirical law of x (shuffle null of the
    staggered magnetisation), by the saddle-point (Daniels) approximation, exact to O(1/N).
    The tilt h is tabulated once and inverted by interpolation (mu(h) is increasing)."""
    x = np.asarray(x, float)
    xm = np.abs(x).max()
    hs = np.sinh(np.linspace(-np.arcsinh(600.0), np.arcsinh(600.0), n_h)) / max(xm, 1e-9)
    lam = np.empty(n_h)
    mu = np.empty(n_h)
    var = np.empty(n_h)
    for a, h in enumerate(hs):
        z = h * x
        c = z.max()
        w = np.exp(z - c)
        s = w.sum()
        lam[a] = c + math.log(s / len(x))
        mu[a] = (w * x).sum() / s
        var[a] = max((w * (x - mu[a]) ** 2).sum() / s, 1e-300)
    mu = np.maximum.accumulate(mu)
    m = np.clip(np.asarray(m, float), mu[0], mu[-1])
    h = np.interp(m, mu, hs)
    L = np.interp(h, hs, lam)
    v = np.interp(h, hs, var)
    return -N * (h * m - L) + 0.5 * np.log(N / (2 * math.pi * v))


def collective_info_ms(samples, eps):
    """C(m_s) = KL(P || P_shuffle) = -H(P) - E_P ln p_shuffle(m): Vasicek entropy + saddle point."""
    N = samples.shape[1]
    m = stag(samples, eps)
    x = (samples[:, :, 2] * eps[None, :]).ravel()
    if len(x) > 400000:
        x = np.random.default_rng(0).choice(x, 400000, replace=False)
    return float(-vasicek_entropy(m) - saddle_logpdf(m, x, N).mean())


def knn_kl(p, q, k=5):
    """1-D k-nearest-neighbour KL(P || Q) estimate (Wang, Kulkarni, Verdu 2009) from samples.
    Underestimates when P has mass where Q has no samples (deep in an ordered phase)."""
    from scipy.spatial import cKDTree
    p = np.asarray(p, float)[:, None]
    q = np.asarray(q, float)[:, None]
    n, mq = len(p), len(q)
    rho = np.maximum(cKDTree(p).query(p, k + 1)[0][:, k], 1e-12)
    nu = np.maximum(cKDTree(q).query(p, k)[0][:, k - 1], 1e-12)
    return float(np.mean(np.log(nu / rho)) + math.log(mq / (n - 1)))


def gauss_null_C(v, v_null):
    """C = KL(P || Q) with Q the Gaussian fitted to null samples (shuffle null of a sum of many weakly
    dependent site terms is Gaussian to O(1/N)); P by the Vasicek entropy. Used for Phi2, where the null
    has no closed form; checked against the saddle-point estimate on m_s."""
    mu, s2 = float(np.mean(v_null)), float(np.var(v_null))
    v = np.asarray(v, float)
    return float(-vasicek_entropy(v) + 0.5 * math.log(2 * math.pi * s2) + np.mean((v - mu) ** 2) / (2 * s2))


def gauss_twin(a, b):
    """Symmetrised Gaussian twin information (nats): KL between the readout laws of the two Neel domains."""
    va, vb = float(np.var(a)), float(np.var(b))
    d = float(np.mean(a) - np.mean(b))
    k1 = 0.5 * (va / vb + d * d / vb - 1 + math.log(vb / va))
    k2 = 0.5 * (vb / va + d * d / va - 1 + math.log(va / vb))
    return 0.5 * (k1 + k2)


def binder(m):
    return float(1 - np.mean(m ** 4) / (3 * np.mean(m ** 2) ** 2))


def onset_size(Ls, Cs, level=ONE_NAT):
    """N* = L*^2 where C crosses `level` (log-log interpolation); None if it does not."""
    Ls, Cs = np.asarray(Ls, float), np.asarray(Cs, float)
    for a in range(len(Ls) - 1):
        if Cs[a] < level <= Cs[a + 1]:
            la, lb = math.log(Ls[a] ** 2), math.log(Ls[a + 1] ** 2)
            ca, cb = math.log(max(Cs[a], 1e-6)), math.log(Cs[a + 1])
            return float(math.exp(la + (math.log(level) - ca) * (lb - la) / (cb - ca)))
    return float(Ls[0] ** 2) if Cs[0] >= level else None


# ============================================================================= C. electrons (level 2)
def electron_hamiltonian(spins, L, t=1.0, tp=0.3, eta=0.5, Jsd=1.0):
    """s-d Hamiltonian, basis (site, spin); diagonal hopping tp(1 +- eta) anisotropic by sublattice
    (the electronic face of the same d-wave altermagnet), exchange -Jsd S_i . sigma."""
    nb, Jn, eps = _couplings(L, 1.0, 1.0, eta)   # J slots: nn = 1, diagonals = 1 +- eta
    N = L * L
    H = np.zeros((2 * N, 2 * N), complex)
    for i in range(N):
        for c in range(8):
            j = nb[i, c]
            amp = -t if c < 4 else -tp * Jn[i, c]
            H[2 * i, 2 * j] += amp
            H[2 * i + 1, 2 * j + 1] += amp
        sx, sy, sz = spins[i]
        H[2 * i, 2 * i] += -Jsd * sz
        H[2 * i + 1, 2 * i + 1] += Jsd * sz
        H[2 * i, 2 * i + 1] += -Jsd * (sx - 1j * sy)
        H[2 * i + 1, 2 * i] += -Jsd * (sx + 1j * sy)
    return H


def dwave_spin_operator(L):
    """O = (1/N) sum_i sigma^z (bond d1 - bond d2): the q = 0, d-wave spin-split order of the bands."""
    nb, _, _ = _couplings(L, 1.0, 1.0, 0.0)
    N = L * L
    O = np.zeros((2 * N, 2 * N))
    for i in range(N):
        for c, sgn in ((4, 1.0), (5, 1.0), (6, -1.0), (7, -1.0)):
            j = nb[i, c]
            O[2 * i, 2 * j] += 0.5 * sgn
            O[2 * i + 1, 2 * j + 1] -= 0.5 * sgn
    return O / N


def phi2(samples, L, filling=0.25, T_el=0.25, **kw):
    """Phi2 for each spin configuration: Fermi sea at electron temperature T_el (smooths the closed-shell
    effects of small lattices), chemical potential fixed per configuration by the electron count
    filling * 2N."""
    from scipy.optimize import brentq
    O = dwave_spin_operator(L)
    N = L * L
    ne = filling * 2 * N
    out = np.empty(len(samples))
    for n, s in enumerate(samples):
        H = electron_hamiltonian(s.astype(float), L, **kw)
        w, V = np.linalg.eigh(H)
        occ = lambda mu: float(np.sum(0.5 * (1 - np.tanh((w - mu) / (2 * T_el))))) - ne
        mu = brentq(occ, w[0] - 20 * T_el - 1, w[-1] + 20 * T_el + 1)
        f = 0.5 * (1 - np.tanh((w - mu) / (2 * T_el)))
        diag = np.real(np.sum(V.conj() * (O @ V), 0))
        out[n] = float(f @ diag)
    return out


# ============================================================================= D. clocks
def _wrapped_normal(theta, mu, var, wind=4):
    out = np.zeros(np.broadcast(theta, mu).shape)
    s = math.sqrt(var)
    for w in range(-wind, wind + 1):
        out += np.exp(-0.5 * ((theta - mu + 2 * np.pi * w) / s) ** 2)
    return out / (s * math.sqrt(2 * np.pi))


def _wn_entropy(var, M=4096):
    th = (np.arange(M) + 0.5) * 2 * np.pi / M
    p = _wrapped_normal(th, np.pi, var, wind=4 + int(3 * math.sqrt(var)))
    p /= p.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() + math.log(2 * np.pi / M))


def snapshot_NT(wbar, Delta, D, T, M=None, G=None, hands=2):
    """N_T = exp I(t; theta_+, theta_-) for t uniform on [0, T]; theta_pm = omega_pm t + sqrt(2D) W_pm(t)
    mod 2 pi, independent noises (hands=1: theta_+ only). I = H(theta) - E_t H(theta | t); the conditional
    entropies are wrapped-normal entropies, the mixture is accumulated on an M x M torus grid as A^T B
    (A, B: G x M tables), so memory is M^2. M and G adapt to the narrowest phase spread."""
    sig_min = math.sqrt(2 * D * T / (2 * math.e))            # spread at a typical early time
    M = M or int(min(2048, max(128, 10 * 2 * np.pi / max(sig_min, 1e-9))))
    G = G or int(min(40000, max(400, 6 * wbar * T / max(sig_min, 1e-9))))
    th = (np.arange(M) + 0.5) * 2 * np.pi / M
    ts = (np.arange(G) + 0.5) / G * T
    wp, wm = wbar + Delta / 2, wbar - Delta / 2
    Pm = np.zeros((M, M)) if hands == 2 else np.zeros(M)
    Hc = 0.0
    chunk = max(1, int(4e6 // M))
    ent_cache = {}
    for s in range(0, G, chunk):
        tt = ts[s:s + chunk]
        var = np.maximum(2 * D * tt, 1e-12)
        wind = 4 + int(3 * math.sqrt(var.max()))
        A = np.zeros((len(tt), M))
        B = np.zeros((len(tt), M))
        for w in range(-wind, wind + 1):
            A += np.exp(-0.5 * (th[None, :] - ((wp * tt) % (2 * np.pi))[:, None] + 2 * np.pi * w) ** 2 / var[:, None])
            if hands == 2:
                B += np.exp(-0.5 * (th[None, :] - ((wm * tt) % (2 * np.pi))[:, None] + 2 * np.pi * w) ** 2 / var[:, None])
        A /= A.sum(1, keepdims=True)
        if hands == 2:
            B /= B.sum(1, keepdims=True)
            Pm += A.T @ B
        else:
            Pm += A.sum(0)
        for v in var:
            key = round(math.log(v), 2)
            if key not in ent_cache:
                ent_cache[key] = _wn_entropy(v)
            Hc += hands * ent_cache[key]
    Pm /= G
    p = Pm[Pm > 0]
    cell = (2 * np.pi / M) ** hands
    H = float(-(p * np.log(p)).sum() + math.log(cell))
    return float(math.exp(H - Hc / G))


def counter_law(wbar, D, T, modes=1):
    """Unwrapped phase read continuously (L1 counter law of study Q1): N_T = w sqrt(modes T / (4 pi D))."""
    return wbar * math.sqrt(modes * T / (4 * math.pi * D))


def vernier_prediction(wbar, Delta, D):
    """Two hands. The beat unwraps the fast cycles while its error sqrt(4 D t)/Delta stays under half a
    fast period, i.e. for n_u = pi Q r^2 / 4 fast cycles (r = Delta / wbar, Q = wbar / 2D), and only within
    one beat period, n_b = 1 / r cycles. Over n = min(n_u, n_b) cycles the snapshot is as good as the
    two-mode counter law: N_T ~ sqrt(2 Q n). One hand (antiferromagnet): n = 1, N_T ~ sqrt(Q).
    Best splitting r* = (4 / (pi Q))^(1/3), where N_T ~ sqrt(2 Q / r*) ~ Q^(2/3)."""
    Q = wbar / (2 * D)
    r = Delta / wbar
    n_u = math.pi * Q * r * r / 4
    n_b = 1 / r if r > 0 else float("inf")
    n = max(1.0, min(n_u, n_b))
    return {"n_unwrap": n_u, "n_beat": n_b, "n_cycles": n, "N_pred": math.sqrt(2 * Q * n),
            "r_opt": (4 / (math.pi * Q)) ** (1 / 3)}


def best_count(wbar, Delta, D, T_lo, T_hi, n_T=10, refine=4):
    """max over T of the snapshot count: log grid, then golden-section refinement in log T."""
    Tg = np.geomspace(T_lo, T_hi, n_T)
    NT = [snapshot_NT(wbar, Delta, D, T) for T in Tg]
    i = int(np.argmax(NT))
    a, b = math.log(Tg[max(i - 1, 0)]), math.log(Tg[min(i + 1, n_T - 1)])
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = snapshot_NT(wbar, Delta, D, math.exp(c)), snapshot_NT(wbar, Delta, D, math.exp(d))
    for _ in range(refine):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = snapshot_NT(wbar, Delta, D, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = snapshot_NT(wbar, Delta, D, math.exp(d))
    best = max((NT[i], Tg[i]), (fc, math.exp(c)), (fd, math.exp(d)))
    return Tg, NT, best


def _clock_task(args):
    _one_thread()
    Q, r, n_T = args
    wbar = 1.0
    D = wbar / (2 * Q)
    P = 2 * np.pi / wbar
    Tg, NT, (Nmax, Tmax) = best_count(wbar, r * wbar, D, 0.25 * P, min(4 * Q, 2000) * P, n_T=n_T)
    return {"Q": Q, "Delta_over_w": r, "T_periods": (Tg / P).tolist(), "N_T": NT, "N_max": Nmax,
            "T_at_max_periods": Tmax / P, "pred": vernier_prediction(wbar, r * wbar, D),
            "one_hand_short_time_law_sqrtQ": math.sqrt(Q)}


def clock_scan(Qs=(30, 100, 300, 1000), ratios=(0.0, 1 / 32, 2 / 33, 1 / 8, 1 / 4), n_T=10, procs=4):
    tasks = [(Q, r, n_T) for Q in sorted(Qs, reverse=True) for r in ratios]
    res = _pool_map(_clock_task, tasks, procs)
    return sorted(res, key=lambda d: (d["Q"], d["Delta_over_w"]))


def one_hand_vs_two(Q=300, T_periods=4.0, n=6):
    """Control: an antiferromagnet read with BOTH degenerate modes (two noisy copies of one hand) versus
    one mode: the second copy halves the noise but cannot unwrap cycles."""
    D = 1 / (2 * Q)
    T = T_periods * 2 * np.pi
    return {"Q": Q, "T_periods": T_periods, "one_mode": snapshot_NT(1.0, 0.0, D, T, hands=1),
            "two_degenerate_modes": snapshot_NT(1.0, 0.0, D, T, hands=2)}


# ============================================================================= experiments
def exp_lsw(quick=False):
    out = {"checks": [lsw_check(L, J1=1.0, J2=-0.1, delta=d, K=0.2) for L in ((4, 6) if quick else (4, 6, 8, 10))
                      for d in (0.0, 0.5)]}
    # harmonic thermodynamics independent of delta: classical free energy ~ sum ln omega
    k = np.linspace(-np.pi, np.pi, 201)[:-1]
    kx, ky = np.meshgrid(k, k)
    F = {}
    for d in (0.0, 0.25, 0.5, 0.9):
        wp, wm = lswt(kx, ky, delta=d)
        F[str(d)] = float(np.mean(np.log(wp) + np.log(wm)))
    out["harmonic_free_energy_sum_ln_omega"] = F
    # MnTe-type numbers (quantum S = 5/2 not used for fitting; published values quoted)
    out["mnte_published"] = {"source": "Liu et al., arXiv:2408.16490 (INS, 2024)", "splitting_meV": 2.0,
                             "energy_meV": 33.0, "T_N_K": 307, "S": 2.5, "J1_meV": 3.99, "J2_meV": -0.120,
                             "J3_meV": 0.472, "ratio": 2.0 / 33.0}
    wp, wm = lswt(kx, ky, delta=0.5)
    out["model_max_splitting_over_bandwidth"] = float(np.abs(wp - wm).max() / wp.max())
    return out


def _one_thread():
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def _mc_task(args):
    _one_thread()
    delta, T, L, ns, n_eq, thin = args
    smp, eps = monte_carlo(L, T, delta=delta, n_samples=ns, n_eq=n_eq, thin=thin, seed=int(1000 * T) + L)
    m = stag(smp, eps)
    x = (smp[:, :, 2] * eps[None, :]).ravel()
    chi = L * L * float(m.var()) / float(np.mean(x ** 2))
    return {"delta": delta, "T": T, "L": L, "C": collective_info_ms(smp, eps),
            "C_gauss_null": gauss_null_C(m, stag(shuffle(smp), eps)),
            "C_gaussian": 0.5 * (chi - 1 - math.log(chi)), "m_abs": float(np.abs(m).mean()),
            "binder": binder(m)}


def _pool_map(f, tasks, procs):
    if procs <= 1:
        return [f(t) for t in tasks]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procs) as pool:
        return pool.map(f, tasks, chunksize=1)


def exp_mc(quick=False, log=print, procs=4):
    Ls = (4, 6, 8) if quick else (4, 6, 8, 12, 16)
    Ts = (0.9, 1.6) if quick else (0.8, 0.9, 0.95, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0)
    ns, n_eq, thin = (500, 600, 2) if quick else (3000, 4000, 6)
    tasks = [(d, T, L, ns, n_eq, thin) for d in (0.0, 0.5) for T in Ts for L in sorted(Ls, reverse=True)]
    flat = _pool_map(_mc_task, tasks, procs)
    out = []
    for d in (0.0, 0.5):
        for T in Ts:
            rs = sorted([r for r in flat if r["delta"] == d and r["T"] == T], key=lambda r: r["L"])
            row = {"delta": d, "T": T, "L": [r["L"] for r in rs]}
            for key in ("C", "C_gauss_null", "C_gaussian", "m_abs", "binder"):
                row[key] = [r[key] for r in rs]
            row["N_star"] = onset_size(row["L"], row["C"])
            log(f"  MC delta={d} T={T}: C={np.round(row['C'], 2).tolist()} U={np.round(row['binder'], 2).tolist()}")
            out.append(row)
    return out, mc_summary(out)


def mc_summary(out):
    """One-nat temperature (C at the largest L crosses 1 nat) and T_c from the Binder crossing of the
    largest L with the third-largest (wider pair, less noise)."""
    summ = {}
    for d in sorted({r["delta"] for r in out}):
        rows = sorted([r for r in out if r["delta"] == d], key=lambda r: r["T"])
        Ts_ = np.array([r["T"] for r in rows])
        Cl = np.array([r["C"][-1] for r in rows])
        T1 = None
        for i in range(len(Ts_) - 1):
            if Cl[i] >= 1 > Cl[i + 1]:
                T1 = float(Ts_[i] + math.log(Cl[i]) / (math.log(Cl[i]) - math.log(Cl[i + 1])) * (Ts_[i + 1] - Ts_[i]))
        U = np.array([r["binder"] for r in rows])
        Tc = None
        j = -3 if U.shape[1] >= 3 else 0
        diff = U[:, -1] - U[:, j]
        for i in range(len(Ts_) - 1):
            if diff[i] > 0 >= diff[i + 1]:
                Tc = float(Ts_[i] + diff[i] / (diff[i] - diff[i + 1]) * (Ts_[i + 1] - Ts_[i]))
                break
        summ[str(d)] = {"T_one_nat_at_Lmax": T1, "T_c_binder": Tc, "L_max": int(rows[0]["L"][-1]),
                        "L_pair": [int(rows[0]["L"][j]), int(rows[0]["L"][-1])],
                        "C_at_Lmax": dict(zip([str(t) for t in Ts_], Cl.tolist()))}
    return summ


def _l2_task(args):
    _one_thread()
    delta, eta, T, L, ns, n_eq, thin = args
    smp, eps = monte_carlo(L, T, delta=delta, n_samples=ns, n_eq=n_eq, thin=thin, seed=7 + L + int(100 * T))
    m = stag(smp, eps)
    sh = shuffle(smp)
    p2 = phi2(smp, L, eta=eta)
    p2s = phi2(sh, L, eta=eta)
    plus, minus = p2[m > 0], p2[m < 0]
    r = {"delta": delta, "eta": eta, "T": T, "L": L,
         "C_ms": collective_info_ms(smp, eps), "C_ms_gauss_null": gauss_null_C(m, stag(sh, eps)),
         "C_phi2": gauss_null_C(p2, p2s),
         "twin_phi2": gauss_twin(plus, minus) if min(len(plus), len(minus)) > 20 else None,
         "twin_ms": gauss_twin(m[m > 0], m[m < 0]) if min(len(plus), len(minus)) > 20 else None,
         "corr": float(np.corrcoef(m, p2)[0, 1]) if p2.std() > 0 else 0.0,
         "phi2_mean_abs": float(np.abs(p2).mean()), "phi2_sd": float(p2.std()),
         "slope_phi2_per_ms": float(np.polyfit(m, p2, 1)[0])}
    return r


def exp_level2(quick=False, log=print, procs=4):
    Ls = (4, 6) if quick else (4, 6, 8, 10)
    Ts = (0.9,) if quick else (0.9, 1.1, 1.6)
    ns, n_eq, thin = (200, 600, 2) if quick else (1500, 3000, 6)
    tasks = [(d, e, T, L, ns, n_eq, thin) for d, e in ((0.5, 0.5), (0.0, 0.0)) for T in Ts
             for L in sorted(Ls, reverse=True)]
    flat = _pool_map(_l2_task, tasks, procs)
    out = []
    for d, e in ((0.5, 0.5), (0.0, 0.0)):
        for T in Ts:
            rs = sorted([r for r in flat if r["delta"] == d and r["T"] == T], key=lambda r: r["L"])
            row = {"delta": d, "eta": e, "T": T, "L": [r["L"] for r in rs]}
            for key in ("C_ms", "C_ms_gauss_null", "C_phi2", "twin_phi2", "twin_ms", "corr", "phi2_mean_abs",
                        "phi2_sd", "slope_phi2_per_ms"):
                row[key] = [r[key] for r in rs]
            row["N_star_ms"] = onset_size(row["L"], row["C_ms"])
            row["N_star_phi2"] = onset_size(row["L"], row["C_phi2"])
            log(f"  level2 delta={d} T={T}: C_ms={np.round(row['C_ms'], 2).tolist()} "
                f"C_phi2={np.round(row['C_phi2'], 2).tolist()} twin={[None if v is None else round(v, 2) for v in row['twin_phi2']]}")
            out.append(row)
    return out


def run(out="altermagnet", quick=False, log=print, procs=4):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {"study": "AM1 altermagnets as emergent clocks", "quick": quick}
    log("A linear spin waves")
    R["lsw"] = exp_lsw(quick)
    log("D clocks")
    R["clocks"] = clock_scan(Qs=(30, 100) if quick else (30, 100, 300, 1000, 3000),
                             ratios=(0.0, 2 / 33, 1 / 8) if quick else (0.0, 1 / 32, 2 / 33, 1 / 8, 1 / 4),
                             n_T=6 if quick else 10, procs=procs)
    R["clock_control"] = one_hand_vs_two(Q=100 if quick else 300)
    for c in R["clocks"]:
        log(f"  Q={c['Q']} r={c['Delta_over_w']:.4f}: N_max={c['N_max']:.2f} at T={c['T_at_max_periods']:.2f} periods; "
            f"predicted {c['pred']['N_pred']:.2f}")
    log("B Monte Carlo one-nat test")
    R["mc"], R["mc_summary"] = exp_mc(quick, log, procs)
    log("C level 2 (electrons)")
    R["level2"] = exp_level2(quick, log, procs)
    R["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(R, f, indent=1)
    try:
        from .altermagnet_figs import figures
        figures(R, out)
    except Exception as e:  # figures are optional in CI
        log(f"figures skipped: {e}")
    log(f"done in {R['seconds']:.0f} s")
    return R
