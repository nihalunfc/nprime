"""Study TT: independent double checks (different code paths from the main modules).

C1  TT1  the closest cases re-evaluated with a dense (state, K) generator and expm_multiply
         (no Fourier transform), K window doubled.
C2  TT2  chi and the price terms for 200 fresh random qubit/qutrit generators via eigendecomposition of
         the Liouvillian instead of matrix exponentials.
C3  TT13 the prime clock at 4e18 with 40-digit arithmetic (mpmath) from the raw table.
C4  TT12 the trap records with a block-shuffle surrogate (blocks of 2,000 samples) instead of circular shifts.
C5  TT3  H3d at alpha = 3 and alpha = 0.5 with a fresh seed.
C6  TT11 the de Sitter identity checked numerically with CODATA constants.

Run: python -m nprime.tt_check --res DIR --out DIR --data DIR --table FILE
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from scipy.linalg import null_space
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import expm_multiply

from .tt_common import F0, ceiling, mi_rows, stationary, epr


def dense_counter_NT(W, C, T, M=480):
    d = len(W)
    rmax = W.sum(1).max()
    Kmax = int(2 * (rmax * T + 9 * math.sqrt(rmax * T + 1) + 12))
    nK = 2 * Kmax + 1
    n = d * nK
    G = lil_matrix((n, n))
    for i in range(d):
        for j in range(d):
            if i != j and W[i, j] > 0:
                for k in range(nK):
                    k2 = k + int(C[i, j])
                    if 0 <= k2 < nK:
                        G[j * nK + k2, i * nK + k] += W[i, j]
                    G[i * nK + k, i * nK + k] -= W[i, j]
    G = G.tocsr()
    pi = stationary(W)
    p0 = np.zeros(n)
    for i in range(d):
        p0[i * nK + Kmax] = pi[i]
    ts = (np.arange(M) + 0.5) * T / M
    P = expm_multiply(G, p0, start=ts[0], stop=ts[-1], num=M, endpoint=True)
    rows = np.clip(P, 0, None).reshape(M, d, nK).sum(1)
    return math.exp(mi_rows(rows)), epr(pi, W) * T


def c1(res):
    R = json.load(open(os.path.join(res, "TT1_ceiling.json")))
    from .tt1_ceiling import ring_C, ring_W
    out = []
    cands = [R["grid"]["worst"]] + sorted(R["climbs"], key=lambda c: c["margin"])[:3]
    for c in cands:
        if "rates" in c and isinstance(c["rates"][0], list):
            W = np.array(c["rates"]); C = np.array(c["currents"])
        else:
            d = c["d"]; W = ring_W(d, c["rates"][:d], c["rates"][d:]); C = ring_C(d, c["mode"])
        if c.get("readout", "K") != "K":
            continue  # dense check implemented for readout K
        NT, S = dense_counter_NT(W, C, c["T"])
        out.append(dict(T=c["T"], NT_main=c["NT"], NT_dense=NT, margin_dense=ceiling(S) - NT))
    return out


def c2(seed=99, n=200):
    from .tt2_quantum import fixed_point, gap, qrel, rand_state, random_lindblad, vn
    rng = np.random.default_rng(seed)
    worst = -1e9; diffs = []
    for _ in range(n):
        d = int(rng.choice([2, 3]))
        S = random_lindblad(rng, d)
        sig = fixed_point(S, d); g = gap(S)
        if sig is None or g is None or np.linalg.eigvalsh(sig).min() < 1e-10:
            continue
        rho0 = rand_state(rng, d, pure=True)
        T = 4.0 / g
        w, V = np.linalg.eig(S)
        Vi = np.linalg.inv(V)
        c0 = Vi @ rho0.reshape(-1, order="F")
        ts = (np.arange(160) + 0.5) * T / 160
        rhos = []
        for t in ts:
            r = (V @ (np.exp(w * t) * c0)).reshape(d, d, order="F")
            rhos.append((r + r.conj().T) / 2)
        chi = vn(sum(rhos) / len(rhos)) - np.mean([vn(r) for r in rhos])
        D0 = qrel(rho0, sig)
        worst = max(worst, chi - D0)
    return dict(n=n, max_chi_minus_D0=float(worst), violations=int(worst > 1e-9))


def c3(table):
    import mpmath as mp
    from .tt13_primeclock import load, N
    mp.mp.dps = 40
    cnt = load(table)
    S = mp.fsum(mp.mpf(c) * g * mp.log(g) for g, c in cnt.items() if c > 0 and g > 1)
    pi = sum(cnt.values()) + 1
    v = mp.e ** (mp.log(N - 2) - S / (N - 2)) / pi
    return dict(NT_over_pi_40digits=str(mp.nstr(v, 15)))


def c4(data):
    from scipy.io import loadmat
    from .tt12_nulls import block_mi
    rng = np.random.default_rng(5)
    out = {}
    for name, f, key, idx in (("double well trace 2 (2b)", "Data_Example2b.mat", "x", 1),
                              ("double well trace 1 (2b)", "Data_Example2b.mat", "x", 0),
                              ("harmonic trap (1b)", "Data_Example1b.mat", "x", 0)):
        z = np.asarray(loadmat(os.path.join(data, f))[key][idx], float).ravel()
        I = block_mi(z)
        nb = len(z) // 2000
        blocks = [z[i * 2000:(i + 1) * 2000] for i in range(nb)]
        sur = []
        for _ in range(200):
            perm = rng.permutation(nb)
            sur.append(block_mi(np.concatenate([blocks[i] for i in perm])))
        out[name] = dict(NT_corrected=math.exp(I - np.mean(sur)), p=float(np.mean(np.array(sur) >= I)))
    return out


def c5():
    from .tt3_memory import renewal_NT
    out = {}
    for al, pred in ((3.0, 0.5), (0.5, 0.0)):
        v = [renewal_NT(al, T, 100000, seed=777 + int(T)) for T in (1e3, 1e4)]
        out[str(al)] = dict(NT=v, exponent=math.log(v[1] / v[0]) / math.log(10), predicted=pred)
    return out


def c6():
    G, hbar, c = 6.67430e-11, 1.054571817e-34, 299792458.0
    H = 67.7e3 / 3.0857e22
    tP = math.sqrt(hbar * G / c ** 5)
    S = math.pi * c ** 5 / (G * hbar * H ** 2)
    return dict(sqrt_S_over_pi=math.sqrt(S / math.pi), tH_over_tP=1 / (H * tP),
                rel_diff=abs(math.sqrt(S / math.pi) * H * tP - 1))


def run(res, out, data, table, log=print):
    R = {"C1_TT1_dense": c1(res), "C2_TT2_eigen": c2(), "C3_TT13_mp": c3(table), "C4_TT12_blockshuffle": c4(data),
         "C5_TT3_fresh_seed": c5(), "C6_TT11_identity": c6()}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "TT_checks.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    log(json.dumps(R, indent=1, default=float))
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="tt_out")
    ap.add_argument("--out", default="tt_out")
    ap.add_argument("--data", default="tt_data")
    ap.add_argument("--table", default=None)
    a = ap.parse_args()
    run(a.res, a.out, a.data, a.table)
