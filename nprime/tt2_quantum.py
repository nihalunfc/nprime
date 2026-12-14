"""Study TT, test TT2: the relaxation price for open quantum systems.

Claim tested: for GKSL dynamics with a unique fixed state sigma and the history ensemble {rho_t}
(t uniform on [0, T]), the Holevo quantity chi = S(mean rho) - mean S(rho_t) obeys
chi <= mean_t D(rho_t || sigma) <= D(rho_0 || sigma).
(Proof: chi = min_omega mean D(rho_t || omega) (Ohya-Petz radius / capacity-redundancy) and
D(rho_t || sigma) is non-increasing under the channel e^{tL}, which fixes sigma.)

H2b compares the best chi / D(rho_0 || sigma) reached by quantum dynamics with classical
detailed-balance and driven rate matrices of the same dimension.

Run: python -m nprime.tt2_quantum --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from scipy.linalg import expm, logm, null_space

from .tt_common import ent, kl, mi_rows


def vn(r):
    w = np.linalg.eigvalsh((r + r.conj().T) / 2)
    w = w[w > 1e-15]
    return float(-(w * np.log(w)).sum())


def qrel(r, s):
    """D(r || s) in nats (s full rank)."""
    w, v = np.linalg.eigh((s + s.conj().T) / 2)
    w = np.clip(w, 1e-300, None)
    logs = (v * np.log(w)) @ v.conj().T
    return float(-vn(r) - np.real(np.trace(r @ logs)))


def lindblad_super(H, Ls):
    d = H.shape[0]
    I = np.eye(d)
    # column-stacking vec: vec(A X B) = (B^T kron A) vec(X)
    S = -1j * (np.kron(I, H) - np.kron(H.T, I))
    for L in Ls:
        LdL = L.conj().T @ L
        S += np.kron(L.conj(), L) - 0.5 * np.kron(I, LdL) - 0.5 * np.kron(LdL.T, I)
    return S


def fixed_point(S, d):
    v = null_space(S)
    if v.shape[1] != 1:
        return None
    r = v[:, 0].reshape(d, d, order="F")
    r = (r + r.conj().T) / 2
    r = r / np.trace(r).real
    return r


def gap(S):
    ev = np.linalg.eigvals(S)
    re = np.sort(-ev.real)
    nz = re[re > 1e-9]
    return float(nz[0]) if len(nz) else None


def rand_herm(rng, d, scale=1.0):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return scale * (A + A.conj().T) / 2


def rand_state(rng, d, pure=False):
    if pure:
        v = rng.normal(size=d) + 1j * rng.normal(size=d)
        v /= np.linalg.norm(v)
        return np.outer(v, v.conj())
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    r = A @ A.conj().T
    return r / np.trace(r).real


def history(S, rho0, T, M=160):
    d = rho0.shape[0]
    E = expm(S * (T / M))
    v = expm(S * (T / M / 2)) @ rho0.reshape(-1, order="F")
    out = []
    for m in range(M):
        r = v.reshape(d, d, order="F")
        out.append((r + r.conj().T) / 2)
        v = E @ v
    return out


def price_terms(rhos, sigma, rho0):
    S_mean = vn(sum(rhos) / len(rhos))
    chi = S_mean - float(np.mean([vn(r) for r in rhos]))
    mD = float(np.mean([qrel(r, sigma) for r in rhos]))
    return chi, mD, qrel(rho0, sigma)


def random_lindblad(rng, d):
    H = rand_herm(rng, d, scale=float(rng.choice([0.1, 1.0, 5.0])))
    k = int(rng.integers(1, 4))
    Ls = [(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) * float(rng.choice([0.2, 0.5, 1.0]))
          for _ in range(k)]
    return lindblad_super(H, Ls)


# ------------------------------------------------------------------ classical controls
def classical_terms(W, p0, T, M=160):
    d = len(W)
    L = W.T.copy(); np.fill_diagonal(L, 0); L -= np.diag(W.sum(1) - np.diag(W))
    pi = np.abs(null_space(L)[:, 0]); pi /= pi.sum()
    E = expm(L * (T / M)); p = expm(L * (T / M / 2)) @ p0
    rows = []
    for m in range(M):
        rows.append(np.clip(p, 0, None)); p = E @ p
    rows = np.array(rows)
    return mi_rows(rows), float(np.mean([kl(r, pi) for r in rows])), kl(p0, pi), L


def rand_classical(rng, d, detailed):
    if detailed:
        pi = rng.dirichlet(np.ones(d))
        Sym = np.exp(rng.normal(0, 1, (d, d))); Sym = (Sym + Sym.T) / 2
        W = Sym * np.sqrt(pi[None, :] / pi[:, None])
    elif rng.random() < 0.5:
        W = np.exp(rng.normal(0, 1.5, (d, d)))
    else:  # strongly driven unicyclic ring: the classical way to make probability rotate
        A = float(rng.choice([2.0, 6.0, 20.0, 60.0]))
        W = np.zeros((d, d))
        for i in range(d):
            W[i, (i + 1) % d] = math.exp(A / (2 * d)) * math.exp(rng.normal(0, 0.2))
            W[(i + 1) % d, i] = math.exp(-A / (2 * d)) * math.exp(rng.normal(0, 0.2))
    np.fill_diagonal(W, 0)
    return W


def spin_chain(n, J=1.0, Delta=0.5, gdeph=0.1, gamp=0.5, hfield=0.3):
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1]).astype(complex)
    sm = np.array([[0, 0], [1, 0]], complex)

    def op(o, k):
        mats = [np.eye(2)] * n; mats = list(mats); mats[k] = o
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out
    H = sum(J * (op(sx, k) @ op(sx, k + 1) + op(sy, k) @ op(sy, k + 1) + Delta * op(sz, k) @ op(sz, k + 1))
            for k in range(n - 1)) + hfield * sum(op(sz, k) for k in range(n))
    Ls = [math.sqrt(gdeph) * op(sz, k) for k in range(n)] + [math.sqrt(gamp) * op(sm, 0),
                                                            math.sqrt(gamp / 3) * op(sm.T, n - 1)]
    return lindblad_super(H, Ls), 2 ** n


def product_state(rng, n):
    r = np.array([[1.0]], complex)
    for _ in range(n):
        r = np.kron(r, rand_state(rng, 2, pure=True))
    return r


def run(out, quick=False, log=print, seed=31):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    R = {"test": "TT2 quantum relaxation price"}
    rows = []
    n = 80 if quick else 1000
    for k in range(n):
        d = int(rng.choice([2, 3]))
        S = random_lindblad(rng, d)
        sig = fixed_point(S, d)
        g = gap(S)
        if sig is None or g is None or np.linalg.eigvalsh(sig).min() < 1e-10:
            continue
        rho0 = rand_state(rng, d, pure=bool(rng.random() < 0.5))
        T = float(rng.choice([0.5, 2.0, 8.0, 32.0])) / g
        rhos = history(S, rho0, T)
        chi, mD, D0 = price_terms(rhos, sig, rho0)
        coh = qrel(rho0, np.diag(np.diag(rho0)))  # coherence in computational basis (info only)
        rows.append(dict(kind="random", d=d, T_gap=T * g, chi=chi, meanD=mD, D0=D0, coherence=coh))
    # spin chains
    chains = []
    for nsp in ([3] if quick else [3, 4, 5]):
        S, d = spin_chain(nsp)
        sig = fixed_point(S, d); g = gap(S)
        for k in range(4 if quick else 12):
            rho0 = product_state(rng, nsp)
            for Tg in (1.0, 5.0, 25.0):
                rhos = history(S, rho0, Tg / g, M=120)
                chi, mD, D0 = price_terms(rhos, sig, rho0)
                r = dict(kind="xxz", n=nsp, d=d, T_gap=Tg, chi=chi, meanD=mD, D0=D0)
                rows.append(r); chains.append(r)
        log(f"  chain n={nsp} done {time.time()-t0:.0f}s")
    viol1 = sum(r["chi"] > r["meanD"] + 1e-9 for r in rows)
    viol2 = sum(r["meanD"] > r["D0"] + 1e-9 for r in rows)
    R["n_cases"] = len(rows)
    R["violations_chi_le_meanD"] = int(viol1)
    R["violations_meanD_le_D0"] = int(viol2)
    R["max_ratio_chi_D0"] = max(r["chi"] / r["D0"] for r in rows if r["D0"] > 1e-9)
    R["chains"] = chains
    R["H2a_pass"] = viol1 == 0 and viol2 == 0
    # H2b: matched classical controls
    cl = []
    for k in range(n * 2):
        d = int(rng.choice([2, 3]))
        det = bool(k % 2)
        W = rand_classical(rng, d, det)
        p0 = rng.dirichlet(np.full(d, 0.3))
        L = W.T.copy(); np.fill_diagonal(L, 0); L -= np.diag(W.sum(1))
        ev = np.sort(-np.linalg.eigvals(L).real); g = ev[ev > 1e-9][0]
        T = float(rng.choice([0.5, 2.0, 8.0, 32.0])) / g
        I, mD, D0, _ = classical_terms(W, p0, T)
        cl.append(dict(d=d, detailed=det, T_gap=T * g, NTlog=I, meanD=mD, D0=D0))
    R["classical_violations"] = int(sum(c["NTlog"] > c["D0"] + 1e-9 for c in cl))
    bins = [0.05, 0.2, 0.5, 1.0, 2.0, 5.0]
    table = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        def best(sel):
            v = [s for s in sel if lo <= s[1] < hi]
            return max((s[0] / s[1] for s in v), default=None), len(v)
        for d in (2, 3):
            q = best([(r["chi"], r["D0"]) for r in rows if r["kind"] == "random" and r["d"] == d])
            cdb = best([(c["NTlog"], c["D0"]) for c in cl if c["detailed"] and c["d"] == d])
            cdr = best([(c["NTlog"], c["D0"]) for c in cl if not c["detailed"] and c["d"] == d])
            table.append(dict(D0_bin=[lo, hi], d=d, quantum=q[0], n_q=q[1], classical_db=cdb[0], n_db=cdb[1],
                              classical_driven=cdr[0], n_dr=cdr[1]))
    R["H2b_table"] = table
    ok_db, ok_dr = [], []
    for t in table:
        if None in (t["quantum"], t["classical_db"], t["classical_driven"]):
            continue
        ok_db.append(t["quantum"] > t["classical_db"])
        ok_dr.append(t["quantum"] <= 1.10 * t["classical_driven"])
    R["H2b_quantum_beats_db_bins"] = f"{sum(ok_db)}/{len(ok_db)}"
    R["H2b_quantum_within_10pct_driven_bins"] = f"{sum(ok_dr)}/{len(ok_dr)}"
    R["H2b_pass"] = all(ok_db) and all(ok_dr) and len(ok_db) > 0
    R["seconds"] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "TT2_quantum.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    log(json.dumps({k: v for k, v in R.items() if k not in ("chains", "H2b_table")}, default=float))
    for t in table:
        log(str(t))
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_out")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.quick)
