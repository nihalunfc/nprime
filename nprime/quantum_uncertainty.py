"""Study QU: entropy below the uncertainty border, and how many instants a quantum observer can count.

nihal's question (2026-12-08): the uncertainty principle is our limit; below it, can entropy be defined
more precisely, and can entropy plus time take us past the observation barrier? Follow-up: does
entanglement defy entropy, and is there any way around the light-speed limit on communication?

Everything here is exact linear algebra on small systems (no sampling except the random test states).
The quantity of time is the Holevo count of the flagship paper, ln N_T = chi({t, rho_t}) with t uniform
on [0, T]; for T -> infinity and non-degenerate energy differences the time average is the pinching
Delta(rho) onto energy eigenspaces (Theorem "Ceiling" in the quantum-clocks section, which this study cites).

Experiments
  U1  entropic uncertainty: Robertson, Maassen-Uffink and Berta et al. (quantum memory) on qubits; the
      memory bound reaches 0 for a maximally entangled pair (the "mean king" retrodiction).
  U2  Bialynicki-Birula-Mycielski for Fock states: h(x)+h(p) >= ln(pi e) is strictly stronger than
      Heisenberg; the gap measures non-Gaussianity.
  U3  memory theorem: ln N_T^{A|B} = H(E|B) - S(A|B) <= H(E); clock alone = H(E) - S(A); separable memory
      gives ln N_T <= H(E|B); entanglement adds -S(A|B) <= ln d. Random states + two families.
  U4  N-qubit clocks: product (sqrt N, SQL), GHZ (2), uniform Dicke (N+1, Heisenberg), spin-squeezed;
      product-state bound ln N_T <= 1/2 ln(2 pi e (N/4 + 1/12)); finite-T curves.
  U5  no-signalling and the causal cone: a clock phase written at site 0 of an XXZ chain; Holevo count at
      distance d vs t, the trace-distance (Lieb-Robinson) envelope and the Fannes-Audenaert bound.
  U6  entanglement hides time: a qubit in a chaotic Ising chain; global count vs local count vs
      entanglement entropy (Popescu-Short-Winter equilibration).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

LN2 = math.log(2.0)


# ----------------------------------------------------------------------------- basic quantum information
def vn(rho: np.ndarray) -> float:
    """von Neumann entropy in nats."""
    w = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    w = w[w > 1e-14]
    return float(-(w * np.log(w)).sum())


def shannon(p) -> float:
    p = np.asarray(p, float)
    p = p[p > 1e-300]
    return float(-(p * np.log(p)).sum())


def ptrace(rho: np.ndarray, dims, keep) -> np.ndarray:
    """Partial trace keeping the subsystems in `keep` (sorted list of indices)."""
    n = len(dims)
    keep = sorted(keep)
    r = rho.reshape(list(dims) * 2)
    tr = [i for i in range(n) if i not in keep]
    # trace out from the highest index down so axis numbers stay valid
    cur_n = n
    for i in sorted(tr, reverse=True):
        r = np.trace(r, axis1=i, axis2=i + cur_n)
        cur_n -= 1
    dk = int(np.prod([dims[i] for i in keep])) if keep else 1
    return r.reshape(dk, dk)


def ket_to_rho(psi):
    psi = np.asarray(psi, complex).ravel()
    return np.outer(psi, psi.conj())


def rand_state(d, rank, rng):
    g = rng.normal(size=(d, rank)) + 1j * rng.normal(size=(d, rank))
    r = g @ g.conj().T
    return r / np.trace(r).real


def rand_unitary(d, rng):
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / math.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def holevo(states, weights=None) -> float:
    k = len(states)
    w = np.full(k, 1.0 / k) if weights is None else np.asarray(weights, float)
    avg = sum(wi * s for wi, s in zip(w, states))
    return vn(avg) - float(sum(wi * vn(s) for wi, s in zip(w, states)))


def pinch(rho, levels_A, dA, dB=1):
    """Dephase subsystem A (first factor, dimension dA) in the eigenspaces given by integer labels levels_A."""
    lab = np.asarray(levels_A)
    if dB > 1:
        lab = np.repeat(lab, dB)
    mask = lab[:, None] == lab[None, :]
    return rho * mask


def chi_window(rho, energies, T):
    """Exact Holevo count ln N_T for t uniform on [0, T]: chi = S(rho_bar_T) - S(rho), with
    (rho_bar_T)_jk = rho_jk * (1 - e^{-i w T})/(i w T), w = E_j - E_k (energies = diagonal of H)."""
    E = np.asarray(energies, float)
    w = E[:, None] - E[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(np.abs(w * T) < 1e-12, 1.0, (1 - np.exp(-1j * w * T)) / (1j * w * T))
    return vn(rho * f) - vn(rho)


# ----------------------------------------------------------------------------- U1: entropic uncertainty
PAULI = {"x": np.array([[0, 1], [1, 0]], complex), "y": np.array([[0, -1j], [1j, 0]], complex),
         "z": np.array([[1, 0], [0, -1]], complex)}
HAD = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)


def cond_meas_entropy(rhoAB, U, dA, dB):
    """H(X|B) for a projective measurement of A in the basis given by the columns of U (cq state)."""
    blocks = []
    for k in range(dA):
        v = U[:, k]
        P = np.kron(np.outer(v, v.conj()), np.eye(dB))
        blocks.append(ptrace(P @ rhoAB @ P, [dA, dB], [1]))
    ps = [np.trace(b).real for b in blocks]
    H_XB = shannon(ps) + sum(p * vn(b / p) for p, b in zip(ps, blocks) if p > 1e-14)
    return H_XB - vn(ptrace(rhoAB, [dA, dB], [1]))


def u1_eur(n_random=400, seed=1):
    rng = np.random.default_rng(seed)
    I2 = np.eye(2)
    rows = {"MU_min_gap": 1e9, "BCCRR_min_gap": 1e9, "Robertson_min_gap": 1e9, "BBM_implies": True}
    for _ in range(n_random):
        r = rand_state(4, int(rng.integers(1, 5)), rng)
        rA = ptrace(r, [2, 2], [0])
        hz = shannon(np.diag(rA).real)
        hx = shannon(np.diag(HAD.conj().T @ rA @ HAD).real)
        rows["MU_min_gap"] = min(rows["MU_min_gap"], hx + hz - LN2)
        lhs = cond_meas_entropy(r, HAD, 2, 2) + cond_meas_entropy(r, I2, 2, 2)
        SAB = vn(r) - vn(ptrace(r, [2, 2], [1]))
        rows["BCCRR_min_gap"] = min(rows["BCCRR_min_gap"], lhs - (LN2 + SAB))
        # Robertson for sigma_x, sigma_z: Var X Var Z >= |<Y>|^2
        ex = np.trace(rA @ PAULI["x"]).real
        ez = np.trace(rA @ PAULI["z"]).real
        ey = np.trace(rA @ PAULI["y"]).real
        rows["Robertson_min_gap"] = min(rows["Robertson_min_gap"], (1 - ex ** 2) * (1 - ez ** 2) - ey ** 2)
    # Werner family: lambda |Phi+><Phi+| + (1-lambda) I/4
    phi = np.array([1, 0, 0, 1], complex) / math.sqrt(2)
    fam = []
    for lam in np.linspace(0, 1, 41):
        r = lam * ket_to_rho(phi) + (1 - lam) * np.eye(4) / 4
        lhs = cond_meas_entropy(r, HAD, 2, 2) + cond_meas_entropy(r, I2, 2, 2)
        SAB = vn(r) - vn(ptrace(r, [2, 2], [1]))
        rA = ptrace(r, [2, 2], [0])
        fam.append({"lambda": float(lam), "no_memory": float(shannon(np.diag(rA).real) +
                                                             shannon(np.diag(HAD.conj().T @ rA @ HAD).real)),
                    "with_memory": float(lhs), "bound": float(LN2 + SAB)})
    rows["werner"] = fam
    rows["n_random"] = n_random
    return rows


# ----------------------------------------------------------------------------- U2: BBM for Fock states
def u2_bbm(nmax=12, L=14.0, npts=8001):
    from scipy.special import eval_hermite, gammaln
    x = np.linspace(-L, L, npts)
    dx = x[1] - x[0]
    rows = []
    for n in range(nmax + 1):
        # log of normalisation to avoid overflow
        lognorm = -0.5 * (n * LN2 + gammaln(n + 1) + 0.5 * math.log(math.pi))
        psi = np.exp(lognorm - x ** 2 / 2) * eval_hermite(n, x)
        rho = psi ** 2
        rho /= rho.sum() * dx
        m = rho > 1e-300
        h = float(-(rho[m] * np.log(rho[m])).sum() * dx)   # |psi_n(p)|^2 has the same form (hbar = 1)
        var = float((x ** 2 * rho).sum() * dx)
        rows.append({"n": n, "h_x_plus_h_p": 2 * h, "bbm_gap": 2 * h - math.log(math.pi * math.e),
                     "heisenberg_product": var, "heisenberg_entropy_form": math.log(2 * math.pi * math.e * var),
                     "gaussian_check": 2 * h <= math.log(2 * math.pi * math.e * var) + 1e-9})
    # squeezed Gaussian: equality for every squeezing r
    sq = []
    for r in [0.0, 0.5, 1.0, 1.5]:
        sx, sp = math.exp(-2 * r) / 2, math.exp(2 * r) / 2
        hx = 0.5 * math.log(2 * math.pi * math.e * sx)
        hp = 0.5 * math.log(2 * math.pi * math.e * sp)
        sq.append({"r": r, "sum": hx + hp, "ln_pi_e": math.log(math.pi * math.e)})
    return {"fock": rows, "squeezed": sq}


# ----------------------------------------------------------------------------- U3: memory theorem
def lnNT_memory(rhoAB, levels, dA, dB):
    """Asymptotic (T -> infinity) Holevo count with memory: S(Delta_A rho_AB) - S(rho_AB)."""
    return vn(pinch(rhoAB, levels, dA, dB)) - vn(rhoAB)


def HE_given_B(rhoAB, levels, dA, dB):
    """H(E|B) for an energy measurement on A (levels = integer labels; projectors onto eigenspaces)."""
    lab = np.asarray(levels)
    blocks = []
    for e in np.unique(lab):
        P = np.kron(np.diag((lab == e).astype(float)), np.eye(dB))
        blocks.append(ptrace(P @ rhoAB @ P, [dA, dB], [1]))
    ps = [np.trace(b).real for b in blocks]
    H_EB = shannon(ps) + sum(p * vn(b / p) for p, b in zip(ps, blocks) if p > 1e-14)
    return H_EB - vn(ptrace(rhoAB, [dA, dB], [1])), shannon(ps)


def u3_memory(n_random=300, seed=2):
    rng = np.random.default_rng(seed)
    out = {"identity_max_err": 0.0, "upper_HE_min_gap": 1e9, "lower_clock_alone_min_gap": 1e9,
           "separable_bound_min_gap": 1e9, "finiteT_monotone_violations": 0, "purifier_err": 0.0}
    for _ in range(n_random):
        dA = int(rng.integers(2, 5))
        dB = int(rng.integers(2, 5))
        levels = list(range(dA))
        r = rand_state(dA * dB, int(rng.integers(1, dA * dB + 1)), rng)
        lnN = lnNT_memory(r, levels, dA, dB)
        HEB, HE = HE_given_B(r, levels, dA, dB)
        SAB = vn(r) - vn(ptrace(r, [dA, dB], [1]))
        rA = ptrace(r, [dA, dB], [0])
        alone = vn(pinch(rA, levels, dA)) - vn(rA)
        out["identity_max_err"] = max(out["identity_max_err"], abs(lnN - (HEB - SAB)))
        out["upper_HE_min_gap"] = min(out["upper_HE_min_gap"], HE - lnN)
        out["lower_clock_alone_min_gap"] = min(out["lower_clock_alone_min_gap"], lnN - alone)
        # separable state: mixture of products -> ln N_T <= H(E|B)
        k = int(rng.integers(1, 5))
        sep = sum(np.kron(rand_state(dA, 1, rng), rand_state(dB, 1, rng)) * wi
                  for wi in rng.dirichlet(np.ones(k)))
        HEBs, _ = HE_given_B(sep, levels, dA, dB)
        out["separable_bound_min_gap"] = min(out["separable_bound_min_gap"], HEBs - lnNT_memory(sep, levels, dA, dB))
        # finite-T counts with memory never exceed the asymptotic value, and grow with memory
        E = np.repeat(np.array(levels, float) + rng.normal(0, 0.05, dA), dB)
        for T in [0.5, 2.0, 10.0]:
            cAB = chi_window(r, E, T)
            cA = chi_window(rA, E[::dB], T)
            if cAB > lnN + 1e-9 or cA > cAB + 1e-9:
                out["finiteT_monotone_violations"] += 1
        # purifying memory restores the full energy entropy
        w, V = np.linalg.eigh(rA)
        psi = sum(math.sqrt(max(wi, 0)) * np.kron(V[:, i], np.eye(dA)[i]) for i, wi in enumerate(w))
        rp = ket_to_rho(psi)
        out["purifier_err"] = max(out["purifier_err"],
                                  abs(lnNT_memory(rp, levels, dA, dA) - shannon(np.diag(rA).real)))
    out["n_random"] = n_random
    # family 1: decohered qudit clock, |psi> = sum_j |j>|e_j>/sqrt d with <e_j|e_k> = c (j != k)
    d = 4
    fam = []
    for c in np.linspace(0, 1, 21):
        G = np.full((d, d), c) + (1 - c) * np.eye(d)
        L = np.linalg.cholesky(G + 1e-15 * np.eye(d)).T          # columns are the e_j
        psi = sum(np.kron(np.eye(d)[j], L[:, j]) for j in range(d)) / math.sqrt(d)
        r = ket_to_rho(psi)
        rA = ptrace(r, [d, d], [0])
        fam.append({"c": float(c), "lnNT_alone": vn(pinch(rA, range(d), d)) - vn(rA),
                    "lnNT_memory": lnNT_memory(r, list(range(d)), d, d), "S_A": vn(rA), "H_E": math.log(d)})
    out["decohered"] = fam
    # family 2: isotropic states lambda Phi + (1-lambda) I/d^2: clock alone is stationary (N_T = 1)
    iso = []
    phi = sum(np.kron(np.eye(d)[j], np.eye(d)[j]) for j in range(d)) / math.sqrt(d)
    for lam in np.linspace(0, 1, 21):
        r = lam * ket_to_rho(phi) + (1 - lam) * np.eye(d * d) / d ** 2
        HEB, HE = HE_given_B(r, list(range(d)), d, d)
        SAB = vn(r) - vn(ptrace(r, [d, d], [1]))
        rA = ptrace(r, [d, d], [0])
        iso.append({"lambda": float(lam), "lnNT_alone": vn(pinch(rA, range(d), d)) - vn(rA),
                    "lnNT_memory": lnNT_memory(r, list(range(d)), d, d), "H_E_given_B": HEB,
                    "minus_S_A_given_B": -SAB})
    out["isotropic"] = iso
    return out


# ----------------------------------------------------------------------------- U4: N-qubit clocks
def dicke_amplitudes(kind, N, mu=None):
    """Amplitudes over Dicke states |N, k> (k excitations) of a symmetric N-qubit clock, H = J_z + N/2."""
    from scipy.special import gammaln
    k = np.arange(N + 1)
    if kind == "product":
        return np.exp(0.5 * (gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1) - N * LN2)).astype(complex)
    if kind == "ghz":
        a = np.zeros(N + 1, complex)
        a[0] = a[-1] = 1 / math.sqrt(2)
        return a
    if kind == "uniform":
        return np.full(N + 1, 1 / math.sqrt(N + 1), complex)
    if kind == "sine":                     # Berry-Wiseman / Summy-Pegg optimal phase state
        a = np.sin(math.pi * (k + 1) / (N + 2)).astype(complex)
        return a / np.linalg.norm(a)
    if kind == "squeezed":                 # one-axis twisting of |+x>, then turn anti-squeezed axis onto z
        J = N / 2
        m = k - J
        jp = np.sqrt(J * (J + 1) - m[:-1] * (m[:-1] + 1))      # J_+ |m> = jp |m+1>
        Jx = np.zeros((N + 1, N + 1))
        Jx[np.arange(1, N + 1), np.arange(N)] = jp / 2
        Jx += Jx.T
        from scipy.linalg import expm, eigh
        w, V = eigh(Jx)
        a = V[:, -1].astype(complex)                            # |+x>
        a = np.exp(-1j * mu / 2 * m ** 2) * a                  # exp(-i mu Jz^2/2)
        # choose rotation about x that maximises Var(Jz) (anti-squeezed axis -> energy axis)
        best, besta = -1, a
        for th in np.linspace(0, math.pi, 181):
            b = (V * np.exp(-1j * th * w)) @ (V.conj().T @ a)
            var = float((np.abs(b) ** 2 * m ** 2).sum() - ((np.abs(b) ** 2) * m).sum() ** 2)
            if var > best:
                best, besta = var, b
        return besta
    raise ValueError(kind)


def u4_qubits(Ns=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512), mu_frac=1.0):
    rows = []
    for N in Ns:
        k = np.arange(N + 1)
        row = {"N": N, "product_bound": 0.5 * math.log(2 * math.pi * math.e * (N / 4 + 1 / 12))}
        kinds = ["product", "ghz", "uniform", "sine"] + (["squeezed"] if N >= 2 else [])
        for kind in kinds:
            mu = mu_frac * N ** (-2 / 3) if kind == "squeezed" else None
            a = dicke_amplitudes(kind, N, mu)
            p = np.abs(a) ** 2
            p /= p.sum()
            var = float((p * k ** 2).sum() - (p * k).sum() ** 2)
            row[kind] = {"lnNT": shannon(p), "NT": math.exp(shannon(p)), "QFI": 4 * var}
        rows.append(row)
    # finite-T curves for N = 32 (full period 2 pi)
    N = 32
    curves = {}
    Ts = np.linspace(0.0, 2 * math.pi, 121)[1:]
    for kind in ["product", "ghz", "uniform", "squeezed"]:
        a = dicke_amplitudes(kind, N, N ** (-2 / 3))
        rho = ket_to_rho(a)
        curves[kind] = [chi_window(rho, np.arange(N + 1), float(T)) for T in Ts]
    return {"rows": rows, "finiteT": {"N": N, "T": Ts.tolist(), "lnNT": curves}}


# ----------------------------------------------------------------------------- spin chains
def _op_site(op, i, L):
    m = np.array([[1.0]], complex)
    for j in range(L):
        m = np.kron(m, op if j == i else np.eye(2))
    return m


def xxz_hamiltonian(L, Delta=0.5, J=1.0):
    sx, sy, sz = PAULI["x"] / 2, PAULI["y"] / 2, PAULI["z"] / 2
    H = np.zeros((2 ** L, 2 ** L), complex)
    for i in range(L - 1):
        for s, c in ((sx, J), (sy, J), (sz, J * Delta)):
            H += c * _op_site(s, i, L) @ _op_site(s, i + 1, L)
    return H


def reduced_site(psi, L, sites):
    t = psi.reshape([2] * L)
    keep = list(sites)
    rest = [i for i in range(L) if i not in keep]
    m = np.transpose(t, keep + rest).reshape(2 ** len(keep), -1)
    return m @ m.conj().T


def u5_lightcone(L=10, K=12, n_t=61, tmax=12.0, Delta=0.5):
    """Clock phase theta_k written at site 0 at t=0; Holevo count about theta in single sites at distance d."""
    H = xxz_hamiltonian(L, Delta)
    w, V = np.linalg.eigh(H)
    up, dn = np.array([1, 0], complex), np.array([0, 1], complex)
    rest = [dn if (i % 2) else up for i in range(1, L)]          # Neel background
    def prod(first):
        v = first
        for r in rest:
            v = np.kron(v, r)
        return v
    a, b = prod(up), prod(dn)
    ca, cb = V.conj().T @ a, V.conj().T @ b
    thetas = 2 * math.pi * np.arange(K) / K
    ts = np.linspace(0, tmax, n_t)
    chi = np.zeros((L, n_t))
    tdist = np.zeros((L, n_t))
    bound = np.zeros((L, n_t))
    for it, t in enumerate(ts):
        ph = np.exp(-1j * w * t)
        at, bt = V @ (ph * ca), V @ (ph * cb)
        for d in range(L):
            states = [reduced_site((at + np.exp(1j * th) * bt) / math.sqrt(2), L, [d]) for th in thetas]
            chi[d, it] = holevo(states)
            eps = max(0.5 * np.abs(np.linalg.eigvalsh(s - states[0])).sum() for s in states)  # trace distance
            tdist[d, it] = eps
            e = min(eps, 1.0)
            h = 0.0 if e <= 0 or e >= 1 else -e * math.log(e) - (1 - e) * math.log(1 - e)
            # Fannes-Audenaert for a qubit (d_B = 2): |dS| <= e ln(d_B - 1) + h(e) = h(e) for e <= 1/2; else ln 2
            bound[d, it] = h if e <= 0.5 else math.log(2)
    # front: first time chi exceeds 1e-3 at each distance
    front = []
    for d in range(1, L):
        idx = np.nonzero(chi[d] > 1e-3)[0]
        front.append({"d": d, "t_front": float(ts[idx[0]]) if len(idx) else None})
    fit = [(f["d"], f["t_front"]) for f in front if f["t_front"] is not None and f["d"] >= 2]
    v = None
    if len(fit) >= 3:
        dd, tt = np.array(fit, float).T
        v = float(np.polyfit(tt, dd, 1)[0])
    return {"L": L, "K": K, "Delta": Delta, "t": ts.tolist(), "chi": chi.tolist(), "trace_distance": tdist.tolist(),
            "fannes_bound": bound.tolist(), "bound_violations": int((chi > bound + 1e-9).sum()),
            "front": front, "front_velocity": v, "max_group_velocity_XX": 1.0,
            "chi_t0_offsite_max": float(chi[1:, 0].max())}


def u5_nosignal(n=200, seed=3):
    """Any channel on A leaves rho_B unchanged, for any (entangled) rho_AB."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        dA, dB = int(rng.integers(2, 5)), int(rng.integers(2, 5))
        r = rand_state(dA * dB, int(rng.integers(1, dA * dB + 1)), rng)
        # random channel on A via Stinespring: isometry A -> A x E, then trace E
        dE = int(rng.integers(1, 4))
        U = rand_unitary(dA * dE, rng)[:, :dA]
        Kraus = [U.reshape(dA, dE, dA)[:, e, :] for e in range(dE)]
        out = sum(np.kron(Kk, np.eye(dB)) @ r @ np.kron(Kk, np.eye(dB)).conj().T for Kk in Kraus)
        worst = max(worst, float(np.abs(ptrace(out, [dA, dB], [1]) - ptrace(r, [dA, dB], [1])).max()))
    return {"n": n, "max_change_in_rho_B": worst}


def u6_equilibration(L=10, n_t=400, seed=4):
    """Qubit 0 of a chaotic Ising chain (h_x = 0.9045, h_z = 0.809): local vs global time count."""
    X, Z = PAULI["x"], PAULI["z"]
    H = np.zeros((2 ** L, 2 ** L), complex)
    for i in range(L - 1):
        H += _op_site(Z, i, L) @ _op_site(Z, i + 1, L)
    for i in range(L):
        H += 0.9045 * _op_site(X, i, L) + 0.809 * _op_site(Z, i, L)
    w, V = np.linalg.eigh(H)
    # initial product state: every spin along +y-ish tilted, a generic pure product state
    th, ph = 0.6 * math.pi, 0.3 * math.pi
    s = np.array([math.cos(th / 2), np.exp(1j * ph) * math.sin(th / 2)])
    psi = s
    for _ in range(L - 1):
        psi = np.kron(psi, s)
    c = V.conj().T @ psi
    p = np.abs(c) ** 2
    H_E = shannon(p)
    Tmax = 200.0
    ts = np.linspace(0, Tmax, n_t + 1)[1:]
    S_loc, rho_t = [], []
    for t in ts:
        v = V @ (np.exp(-1j * w * t) * c)
        r = reduced_site(v, L, [0])
        rho_t.append(r)
        S_loc.append(vn(r))
    Ts = [0.5, 1, 2, 5, 10, 20, 50, 100, 200]
    local, glob = [], []
    for T in Ts:
        # local count: t uniform on [0, T], midpoint grid of 160 points (converged to ~1e-3)
        grid = (np.arange(160) + 0.5) * T / 160
        sel = [reduced_site(V @ (np.exp(-1j * w * t) * c), L, [0]) for t in grid]
        local.append(holevo(sel))
        glob.append(chi_window(np.outer(c, c.conj()), w, T))
    return {"L": L, "H_E_global": H_E, "Ts": Ts, "lnNT_local": local, "lnNT_global": glob,
            "t": ts.tolist(), "S_local": S_loc, "S_local_late_mean": float(np.mean(S_loc[n_t // 2:])),
            "ln2": LN2}


# ----------------------------------------------------------------------------- driver
def run(out: str, quick: bool = False) -> dict:
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {"study": "QU entropy below the uncertainty border", "quick": quick}
    R["U1_eur"] = u1_eur(80 if quick else 400)
    R["U2_bbm"] = u2_bbm(6 if quick else 12)
    R["U3_memory"] = u3_memory(60 if quick else 300)
    R["U4_qubits"] = u4_qubits((1, 2, 4, 8, 16, 32) if quick else (1, 2, 4, 8, 16, 32, 64, 128, 256, 512))
    R["U5_nosignal"] = u5_nosignal(40 if quick else 200)
    R["U5_lightcone"] = u5_lightcone(L=8 if quick else 10, n_t=31 if quick else 61)
    R["U6_equilibration"] = u6_equilibration(L=8 if quick else 10, n_t=200 if quick else 400)
    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(R, f, indent=1)
    _summary(R)
    return R


def _summary(R):
    u = R["U1_eur"]
    print(f"U1 min gaps: MU {u['MU_min_gap']:.2e}  BCCRR {u['BCCRR_min_gap']:.2e}  Robertson {u['Robertson_min_gap']:.2e}")
    print(f"U2 BBM gaps (Fock n): {[round(r['bbm_gap'], 4) for r in R['U2_bbm']['fock']]}")
    m = R["U3_memory"]
    print(f"U3 identity err {m['identity_max_err']:.1e}, H(E) gap {m['upper_HE_min_gap']:.2e}, alone gap "
          f"{m['lower_clock_alone_min_gap']:.2e}, separable gap {m['separable_bound_min_gap']:.2e}, "
          f"finite-T violations {m['finiteT_monotone_violations']}, purifier err {m['purifier_err']:.1e}")
    for r in R["U4_qubits"]["rows"]:
        print("U4 N=%4d product %.3f (bound %.3f) ghz %.3f uniform %.3f sine %.3f squeezed %s" % (
            r["N"], r["product"]["lnNT"], r["product_bound"], r["ghz"]["lnNT"], r["uniform"]["lnNT"], r["sine"]["lnNT"],
            "%.3f" % r["squeezed"]["lnNT"] if "squeezed" in r else "-"))
    print(f"U5 no-signal max change {R['U5_nosignal']['max_change_in_rho_B']:.1e}; light cone v = "
          f"{R['U5_lightcone']['front_velocity']}, bound violations {R['U5_lightcone']['bound_violations']}")
    e = R["U6_equilibration"]
    print(f"U6 H(E) global {e['H_E_global']:.3f}; local {[round(x, 4) for x in e['lnNT_local']]}; global "
          f"{[round(x, 3) for x in e['lnNT_global']]}; S_loc late {e['S_local_late_mean']:.4f}")
    print(f"{R['seconds']} s")
