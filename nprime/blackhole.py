"""Study BH1: counting the instants in black-hole evaporation.

Exact (state-vector) Page-curve models. The time count is N_T = exp(chi) with
chi = S(mean_t rho_t) - mean_t S(rho_t), t uniform over the history.

Models (see docs/research/BLACKHOLE_PREREG.md):
  U  unitary evaporation: Haar scramble of the interior, then one qubit leaves
  H  Hawking control: each emitted qubit maximally mixed, never purified
  L  local observer: product of single-slot marginals of U
  G  global pure state of hole + radiation
  S  SYK q=4 scrambler exp(-i H tau) instead of Haar
  B  infall timing: Pauli X thrown in at step t_d in {1..K}; chi(t_d; R_k)
  HP Hayden-Preskill diary entangled with a reference
Qubit 0 is emitted first; qubit index 0 is the most significant bit of a state index.
"""
from __future__ import annotations

import json
import math
import os
import time
from itertools import combinations

import numpy as np
import scipy.sparse as sp

LN2 = math.log(2.0)


# ---------------------------------------------------------------- basics
def entropy_eigs(w: np.ndarray) -> float:
    w = np.clip(np.real(w), 0.0, None)
    w = w[w > 1e-14]
    s = w.sum()
    if s <= 0:
        return 0.0
    w = w / s
    return float(-(w * np.log(w)).sum())


def entropy(rho: np.ndarray) -> float:
    return entropy_eigs(np.linalg.eigvalsh(rho))


def haar_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    ph = np.diagonal(r) / np.abs(np.diagonal(r))
    return q * ph


def rho_first(psi: np.ndarray, k: int) -> np.ndarray:
    """Reduced state of the first k qubits."""
    M = psi.reshape(2 ** k, -1)
    return M @ M.conj().T


def ent_first(psi: np.ndarray, k: int) -> float:
    if k == 0:
        return 0.0
    M = psi.reshape(2 ** k, -1)
    s = np.linalg.svd(M, compute_uv=False)
    return entropy_eigs(s ** 2)


# ---------------------------------------------------------------- evaporation runs
def evaporate(n: int, rng: np.random.Generator, scrambler=None, psi0=None, kick_step=None):
    """Run n steps; return list of states psi_k (k=0..n) after k emissions.

    scrambler(m, rng) -> unitary on the m interior qubits (default Haar).
    kick_step: apply Pauli X to the last qubit just before the scramble of that step.
    """
    if psi0 is None:
        psi = np.zeros(2 ** n, complex)
        psi[0] = 1.0
    else:
        psi = psi0.copy()
    states = [psi.copy()]
    for k in range(1, n + 1):
        m = n - k + 1  # interior qubits k-1 .. n-1
        if kick_step is not None and k == kick_step:
            psi = psi.reshape(-1, 2)[:, ::-1].reshape(-1).copy()
        U = scrambler(m, k)
        psi = (psi.reshape(-1, 2 ** m) @ U.T).reshape(-1)
        states.append(psi.copy())
    return states


def holevo_register(n: int, rhos: list, idx: list) -> float:
    """chi for register states rho_k (on first k slots) (x) vacuum on the rest, k in idx."""
    D = 2 ** n
    rbar = np.zeros((D, D), complex)
    Ss = []
    for k in idx:
        r = rhos[k]
        step = 2 ** (n - k)
        rbar[::step, ::step] += r
        Ss.append(entropy(r) if k > 0 else 0.0)
    rbar /= len(idx)
    return entropy(rbar) - float(np.mean(Ss))


def hawking_chi_exact(n: int, idx=None) -> float:
    """Exact classical chi for the Hawking register: slot j (1..k) uniform bit, rest 0."""
    if idx is None:
        idx = list(range(n + 1))
    idx = np.array(idx)
    T = len(idx)
    # strings grouped by j = position of last 1 (0 = all zero); multiplicity 2^(j-1)
    HX = 0.0
    for j in range(0, n + 1):
        mult = 1 if j == 0 else 2 ** (j - 1)
        p = float(np.sum([2.0 ** (-k) for k in idx if k >= j])) / T
        if p > 0:
            HX -= mult * p * math.log(p)
    HXt = float(np.mean(idx)) * LN2
    return HX - HXt


def hawking_rhos(n: int) -> list:
    return [np.eye(2 ** k) / 2 ** k for k in range(n + 1)]


def local_rhos(rhos: list) -> list:
    out = [rhos[0]]
    for k in range(1, len(rhos)):
        r = rhos[k]
        R = r.reshape([2] * (2 * k))
        prod = np.array([[1.0 + 0j]])
        for q in range(k):
            rows = list(range(k))
            cols = [i + k if i == q else i for i in range(k)]
            tr = np.einsum(R, rows + cols, [q, q + k])
            prod = np.kron(prod, tr)
        out.append(prod)
    return out


def global_chi(states: list, idx=None) -> float:
    if idx is None:
        idx = list(range(len(states)))
    V = np.array([states[i] for i in idx])
    G = V.conj() @ V.T / len(idx)
    return entropy_eigs(np.linalg.eigvalsh(G))


# ---------------------------------------------------------------- SYK
_MAJ_CACHE: dict = {}


def majoranas(m: int):
    if m in _MAJ_CACHE:
        return _MAJ_CACHE[m]
    X = sp.csr_matrix(np.array([[0, 1], [1, 0]], complex))
    Y = sp.csr_matrix(np.array([[0, -1j], [1j, 0]], complex))
    Z = sp.csr_matrix(np.array([[1, 0], [0, -1]], complex))
    I = sp.identity(2, dtype=complex, format="csr")
    chis = []
    for j in range(m):
        for P in (X, Y):
            ops = [Z] * j + [P] + [I] * (m - j - 1)
            o = ops[0]
            for a in ops[1:]:
                o = sp.kron(o, a, format="csr")
            chis.append(o / math.sqrt(2.0))
    _MAJ_CACHE[m] = chis
    return chis


def syk_hamiltonian(m: int, rng: np.random.Generator, J: float = 1.0) -> np.ndarray:
    N = 2 * m
    chis = majoranas(m)
    sigma = math.sqrt(6.0 * J ** 2 / N ** 3)
    H = sp.csr_matrix((2 ** m, 2 ** m), dtype=complex)
    for (i, j, k, l) in combinations(range(N), 4):
        H = H + rng.standard_normal() * sigma * (chis[i] @ chis[j] @ chis[k] @ chis[l])
    H = H.toarray()
    return (H + H.conj().T) / 2.0


def random_product_state(n: int, rng: np.random.Generator) -> np.ndarray:
    psi = np.array([1.0 + 0j])
    for _ in range(n):
        v = rng.standard_normal(2) + 1j * rng.standard_normal(2)
        psi = np.kron(psi, v / np.linalg.norm(v))
    return psi


# ---------------------------------------------------------------- parts
def part_counts(ns, seeds):
    rows = []
    for n in ns:
        half1 = list(range(0, n // 2 + 1))
        half2 = list(range((n + 1) // 2, n + 1))
        allk = list(range(n + 1))
        rhH = hawking_rhos(n)
        cH = holevo_register(n, rhH, allk)
        cH_exact = hawking_chi_exact(n)
        cH1, cH2 = hawking_chi_exact(n, half1), hawking_chi_exact(n, half2)
        for s in range(seeds):
            rng = np.random.default_rng(1000 * n + s)
            st = evaporate(n, rng, scrambler=lambda m, k: haar_unitary(2 ** m, rng))
            rhos = [rho_first(st[k], k) if k > 0 else np.array([[1.0 + 0j]]) for k in range(n + 1)]
            cU = holevo_register(n, rhos, allk)
            cU1 = holevo_register(n, rhos, half1)
            cU2 = holevo_register(n, rhos, half2)
            rl = local_rhos(rhos)
            cL = holevo_register(n, rl, allk)
            cG = global_chi(st)
            # interior count: interior state on qubits k..n-1, emitted slots read vacuum
            rhoB = []
            for k in range(n + 1):
                M = st[k].reshape(2 ** k, 2 ** (n - k))
                rB = M.T @ M.conj()
                rhoB.append(rB)
            # embed interior on last slots: reuse register with reversed role (vacuum first)
            D = 2 ** n
            rbar = np.zeros((D, D), complex)
            SB = []
            for k in range(n + 1):
                d = 2 ** (n - k)
                rbar[:d, :d] += rhoB[k]
                SB.append(entropy(rhoB[k]) if d > 1 else 0.0)
            cB = entropy(rbar / (n + 1)) - float(np.mean(SB))
            page = [ent_first(st[k], k) for k in range(n + 1)]
            rows.append(dict(n=n, seed=s, chi_U=cU, chi_H=cH, chi_H_exact=cH_exact, chi_L=cL,
                             chi_G=cG, chi_BH=cB, chi_U_half1=cU1, chi_U_half2=cU2,
                             chi_H_half1=cH1, chi_H_half2=cH2, page=page,
                             NT_U=math.exp(cU), NT_H=math.exp(cH), NT_L=math.exp(cL),
                             NT_G=math.exp(cG), NT_BH=math.exp(cB)))
            print(f"  n={n} seed={s}: N_U={math.exp(cU):.3f} N_H={math.exp(cH):.3f} N_L={math.exp(cL):.3f} "
                  f"N_G={math.exp(cG):.3f} N_BH={math.exp(cB):.3f}", flush=True)
    return rows


def timing_curve(n, K, rng_seed, scrambler_factory, psi0=None):
    """chi(t_d; R_k) for k = 0..n with the same scramblers in every branch."""
    branches = []
    for td in range(1, K + 1):
        rng = np.random.default_rng(rng_seed)
        scr = scrambler_factory(rng)
        p0 = psi0(np.random.default_rng(rng_seed + 7)) if psi0 is not None else None
        branches.append(evaporate(n, rng, scrambler=scr, psi0=p0, kick_step=td))
    chis = []
    for k in range(n + 1):
        if k == 0:
            chis.append(0.0)
            continue
        rs = [rho_first(b[k], k) for b in branches]
        rbar = sum(rs) / K
        chis.append(entropy(rbar) - float(np.mean([entropy(r) for r in rs])))
    page = [ent_first(branches[0][k], k) for k in range(n + 1)]
    return chis, page


def part_timing(n=10, K=4, seeds=3):
    out = []
    for s in range(seeds):
        fac = lambda rng: (lambda m, k: haar_unitary(2 ** m, rng))
        chis, page = timing_curve(n, K, 5000 + s, fac)
        out.append(dict(seed=s, chi=chis, page=page))
        print(f"  timing seed {s}: " + " ".join(f"{c:.3f}" for c in chis), flush=True)
    return out


def part_hp(n=10, tds=(2, 4, 6, 8), seeds=3):
    """Diary = qubit n-1 (Bell pair with Ref = qubit n); it joins the interior at step t_d."""
    out = []
    for td in tds:
        for s in range(seeds):
            rng = np.random.default_rng(7000 + 10 * td + s)
            N = n + 1
            psi = np.zeros(2 ** N, complex)
            psi[0] = 1 / math.sqrt(2)
            psi[3] = 1 / math.sqrt(2)  # qubits n-1 and n (Ref) in Bell state, others |0>
            curve = [0.0]
            for k in range(1, n + 1):
                m = n - k + 1  # interior incl. diary slot n-1
                if k < td:
                    # diary not yet in: scramble qubits k-1..n-2 only (m-1 qubits), diary+ref idle
                    U = haar_unitary(2 ** (m - 1), rng)
                    M = psi.reshape(2 ** (k - 1), 2 ** (m - 1), 4)
                    psi = np.einsum("ab,xbc->xac", U, M).reshape(-1)
                else:
                    U = haar_unitary(2 ** m, rng)
                    M = psi.reshape(2 ** (k - 1), 2 ** m, 2)
                    psi = np.einsum("ab,xbc->xac", U, M).reshape(-1)
                # I(Ref; R_k): R = first k qubits, Ref = last qubit
                T = psi.reshape(2 ** k, 2 ** (N - k - 1), 2)
                rRRef = np.einsum("abr,cbs->arcs", T, T.conj()).reshape(2 ** (k + 1), 2 ** (k + 1))
                rR = np.einsum("abr,cbr->ac", T, T.conj())
                rRef = np.einsum("abr,abs->rs", T, T.conj())
                curve.append(entropy(rR) + entropy(rRef) - entropy(rRRef))
            out.append(dict(td=td, seed=s, I=curve))
            print(f"  HP td={td} seed={s}: " + " ".join(f"{c:.2f}" for c in curve), flush=True)
    return out


def part_syk(ns=(8, 10), taus=(0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10), K=4, seeds=3):
    out = []
    for n in ns:
        for s in range(seeds):
            # fresh SYK per (step); eigendecompose once, reuse across taus and branches
            hr = np.random.default_rng(9000 + 100 * n + s)
            eig = {}
            for k in range(1, n + 1):
                m = n - k + 1
                if m >= 2:
                    E, V = np.linalg.eigh(syk_hamiltonian(m, hr))
                    eig[k] = (E, V)
            for tau in taus:
                def fac(rng, tau=tau):
                    def scr(m, k):
                        if k not in eig:
                            return np.eye(2 ** m)
                        E, V = eig[k]
                        return (V * np.exp(-1j * E * tau)) @ V.conj().T
                    return scr
                chis, page = timing_curve(n, K, 11000 + s, fac,
                                          psi0=lambda r, n=n: random_product_state(n, r))
                # time count of the radiation register for the unkicked run
                st = evaporate(n, None, scrambler=fac(None),
                               psi0=random_product_state(n, np.random.default_rng(11000 + s + 7)))
                rhos = [rho_first(st[k], k) if k > 0 else np.array([[1.0 + 0j]]) for k in range(n + 1)]
                cU = holevo_register(n, rhos, list(range(n + 1)))
                pg = [ent_first(st[k], k) for k in range(n + 1)]
                out.append(dict(n=n, seed=s, tau=tau, chi_B=chis, page=pg, chi_U=cU))
                print(f"  SYK n={n} s={s} tau={tau}: chi_B(n)={chis[-1]:.3f} NT_U={math.exp(cU):.3f} "
                      f"Smax={max(pg):.3f}", flush=True)
    return out


def physical_scale():
    """Model numbers for real holes (SI)."""
    G, c, hbar, kB = 6.674e-11, 2.998e8, 1.0546e-34, 1.3807e-23
    lP2 = hbar * G / c ** 3
    out = {}
    for name, M in (("solar", 1.989e30), ("primordial_1e12kg", 1e12)):
        A = 16 * math.pi * G ** 2 * M ** 2 / c ** 4
        S = A / (4 * lP2)  # nats
        cfac = 2.7
        Nq = S / cfac
        out[name] = dict(M_kg=M, S_BH_nats=S, N_quanta=Nq,
                         NT_counter=math.sqrt(Nq / (2 * math.pi)),
                         NT_record_hawking=(Nq + 1) / 4.0,
                         NT_record_max=Nq + 1,
                         area_per_counter_instant_lP2=A / lP2 / math.sqrt(Nq / (2 * math.pi)))
    return out


def run(out: str, quick: bool = False):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = {"study": "BH1", "quick": quick}
    ns = list(range(4, 9)) if quick else list(range(4, 13))
    seeds = 2 if quick else 5
    print("Part A: time counts U/H/L/G", flush=True)
    res["counts"] = part_counts(ns, seeds)
    nB = 8 if quick else 10
    print("Part B: infall timing", flush=True)
    res["timing"] = dict(n=nB, K=4, runs=part_timing(nB, 4, 2 if quick else 3))
    print("Part HP: Hayden-Preskill diary", flush=True)
    res["hp"] = dict(n=nB, runs=part_hp(nB, (2, 4, 6) if quick else (2, 4, 6, 8), 2 if quick else 3))
    print("Part S: SYK scrambler", flush=True)
    res["syk"] = part_syk((6,) if quick else (8, 10),
                          (0.05, 0.5, 5) if quick else (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10),
                          4, 2 if quick else 3)
    # Haar reference for SYK comparison: Page curve from random product start + Haar
    href = {}
    for n in ((6,) if quick else (8, 10)):
        curves = []
        for s in range(3):
            rng = np.random.default_rng(13000 + s)
            st = evaporate(n, rng, scrambler=lambda m, k: haar_unitary(2 ** m, rng),
                           psi0=random_product_state(n, np.random.default_rng(1 + s)))
            curves.append([ent_first(st[k], k) for k in range(n + 1)])
        href[str(n)] = np.mean(curves, axis=0).tolist()
    res["haar_page_ref"] = href
    res["scale"] = physical_scale()
    res["verdicts"] = verdicts(res)
    res["runtime_s"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    for k, v in res["verdicts"].items():
        print(f"{k}: {v['verdict']}  {v['detail']}")
    print(f"done in {res['runtime_s']:.0f} s")
    return res


def verdicts(res):
    V = {}
    rows = res["counts"]
    # H1
    dev = max(abs(r["chi_H"] - r["chi_H_exact"]) for r in rows)
    nmax = max(r["n"] for r in rows)
    ratio = [math.exp(r["chi_H_exact"]) / (r["n"] + 1) for r in rows if r["n"] == nmax][0]
    ok = dev < 1e-9 and 0.25 <= ratio <= 0.40
    V["H1"] = dict(verdict="works" if ok else "fails",
                   detail=f"max |formula - matrix| = {dev:.1e}; N_H/(n+1) at n={nmax} = {ratio:.4f}")
    # H2
    bad = [r for r in rows if not r["chi_U"] > r["chi_H"]]
    V["H2"] = dict(verdict="works" if not bad else "fails",
                   detail=f"{len(rows) - len(bad)}/{len(rows)} runs with N_U > N_H")
    big = [r for r in rows if r["n"] >= 8]
    d1 = max(abs(r["chi_U_half1"] - r["chi_H_half1"]) for r in big)
    d2 = min(r["chi_U_half2"] - r["chi_H_half2"] for r in big)
    ok1, ok2 = d1 < 0.05, d2 > 0.3
    V["H3"] = dict(verdict="works" if ok1 and ok2 else ("partial" if ok1 or ok2 else "fails"),
                   detail=f"first half max|chi_U-chi_H| = {d1:.3f} (<0.05?); second half min(chi_U-chi_H) = {d2:.3f} (>0.3?)")
    d4 = max(abs(r["chi_L"] - r["chi_H"]) for r in big)
    V["H4"] = dict(verdict="works" if d4 < 0.05 else "fails", detail=f"max |chi_L - chi_H| (n>=8) = {d4:.3f}")
    g = [r for r in rows if r["n"] >= 6]
    worst = min(r["NT_G"] / (r["n"] + 1) for r in g)
    V["H5"] = dict(verdict="works" if worst >= 0.95 else "fails", detail=f"min N_G/(n+1) = {worst:.4f}")
    # H6
    tm = res["timing"]
    n, K = tm["n"], tm["K"]
    lnK = math.log(K)
    early = max(max(run["chi"][k] for k in range(0, n // 2)) for run in tm["runs"])
    late = min(min(run["chi"][k] for k in range(n // 2 + 3, n + 1)) for run in tm["runs"])
    full = min(run["chi"][n] for run in tm["runs"])
    ok = early < 0.1 and late >= 0.9 * lnK and full >= 0.95 * lnK
    parts = [early < 0.1, late >= 0.9 * lnK, full >= 0.95 * lnK]
    V["H6"] = dict(verdict="works" if ok else ("partial" if any(parts) else "fails"),
                   detail=f"max chi_B(k<=n/2-1) = {early:.3f} (<0.1?); min chi_B(k>=n/2+3) = {late:.3f} (>= {0.9*lnK:.3f}?); "
                          f"min chi_B(n) = {full:.3f} (>= {0.95*lnK:.3f}?)")
    # H7
    hp = res["hp"]
    n = hp["n"]
    fails = []
    for run in hp["runs"]:
        td, I = run["td"], run["I"]
        target = 2 * LN2 - 0.1
        if td > n // 2:
            if any(I[k] < target for k in range(td + 3, n + 1)):
                fails.append(f"late td={td}")
        else:
            if any(I[k] >= target for k in range(0, n // 2 - 1)):
                fails.append(f"early td={td} too soon")
            if not all(I[k] >= target for k in range(n // 2 + 3, n + 1)):
                fails.append(f"early td={td} too late")
    V["H7"] = dict(verdict="works" if not fails else "fails", detail="; ".join(fails) or "all diaries recovered as registered")
    # H8
    syk = res["syk"]
    href = res["haar_page_ref"]
    msgs, ok_all = [], True
    for n in sorted(set(r["n"] for r in syk)):
        big_tau = [r for r in syk if r["n"] == n and r["tau"] >= 5]
        ref = np.array(href[str(n)])
        pdev = max(float(np.max(np.abs(np.array(r["page"]) - ref))) for r in big_tau)
        cb = min(r["chi_B"][-1] for r in big_tau)
        taus = sorted(set(r["tau"] for r in syk if r["n"] == n))
        mean_cb = [float(np.mean([r["chi_B"][-1] for r in syk if r["n"] == n and r["tau"] == t])) for t in taus]
        tstar = None
        for i in range(1, len(taus)):
            if mean_cb[i - 1] < 1.0 <= mean_cb[i]:
                a, b = math.log(taus[i - 1]), math.log(taus[i])
                f = (1.0 - mean_cb[i - 1]) / (mean_cb[i] - mean_cb[i - 1])
                tstar = math.exp(a + f * (b - a))
                break
        ok = pdev <= 0.15 and cb >= 0.9 * lnK and tstar is not None and 0.1 <= tstar <= 3
        ok_all &= ok
        msgs.append(f"n={n}: Page dev {pdev:.3f}, chi_B(n) min {cb:.3f}, tau* = {tstar if tstar is None else round(tstar, 3)}")
    V["H8"] = dict(verdict="works" if ok_all else "fails", detail="; ".join(msgs))
    return V
