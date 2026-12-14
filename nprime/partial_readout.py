"""Study PR: a second law for partial readouts (pre-registration docs/research/PARTIAL_READOUT_PREREG.md).

For a time-homogeneous Markov chain X with a fixed readout Y (emission matrix B), tau uniform on
{0..W}, window start s:
    c_Y(s) = I(tau; Y_{s+tau}),  c_X(s) = I(tau; X_{s+tau}),  H(s) = c_X(s) - c_Y(s) = I(tau; X|Y),
    L(s)   = c_X(s) - c_X(s+1) >= 0.
Exact identity:  c_Y(s) - c_Y(s+1) = L(s) + H(s+1) - H(s)  (by construction; the content is L >= 0, H >= 0).
Visible bound (post hoc, not registered): c_Y(s+1) - c_Y(s) <= V(s) = I(tau; Y_{s+tau+1} | Y_{s+tau}).
All quantities are exact (no sampling).

Run: python -m nprime.partial_readout --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from scipy.special import xlogy


def ent(p):
    return float(-xlogy(p, p).sum())


def mi_rows(P):
    P = np.asarray(P, float)
    return ent(P.mean(0)) - float(np.mean(-xlogy(P, P).sum(1)))


def history(P, p0, n):
    out = [p0]
    for _ in range(n - 1):
        out.append(out[-1] @ P)
    return np.array(out)


def window_quantities(Px, B, W):
    """Px: (n, d) state laws; B: (d, o) emission. Returns arrays cX, cY, H over window starts."""
    n = len(Px)
    Py = Px @ B
    cX = np.array([mi_rows(Px[s:s + W + 1]) for s in range(n - W)])
    cY = np.array([mi_rows(Py[s:s + W + 1]) for s in range(n - W)])
    return cX, cY, cX - cY


def visible_memory(Px, P, B, W):
    """V(s) = I(tau; Y_{s+tau+1} | Y_{s+tau}): what the next readout says about the moment beyond the
    current readout. Needs only two-time visible statistics. Zero for a Markov (lumpable) readout."""
    n = len(Px); out = []
    for s in range(n - W - 1):
        J = np.array([B.T @ (Px[s + k][:, None] * P) @ B for k in range(W + 1)])  # (tau, y, y')
        Jm = J.mean(0)
        # I(tau; Y'|Y) = H(Y'|Y) - H(Y'|Y,tau)
        def condent(Jt):
            py = Jt.sum(1, keepdims=True)
            return float(-xlogy(Jt, Jt).sum() + xlogy(py, py).sum())
        out.append(condent(Jm) - float(np.mean([condent(Jt) for Jt in J])))
    return np.array(out)


def analyse(P, B, p0, W=6, n=40):
    Px = history(P, p0, n)
    cX, cY, H = window_quantities(Px, B, W)
    V = visible_memory(Px, P, B, W)
    L = cX[:-1] - cX[1:]
    dY = cY[:-1] - cY[1:]
    resid = float(np.max(np.abs(dY - (L + H[1:] - H[:-1]))))
    rises = -dY  # positive = visible count rose
    # corollary (ii): max_{s'>s} cY(s') - cY(s) <= H(s)
    share = 0.0
    viol_ii = 0
    for s in range(len(cY) - 1):
        gain = float(np.max(cY[s + 1:]) - cY[s])
        if gain > 1e-12:
            if gain > H[s] + 1e-10:
                viol_ii += 1
            share = max(share, gain / H[s] if H[s] > 0 else float("inf"))
    viol_h2 = int(np.sum(rises > (H[:-1] - H[1:]) + 1e-10))
    viol_h2b = int(np.sum(rises > H[:-1] + 1e-10))
    viol_v = int(np.sum(rises > V + 1e-10))
    vshare = float(max((rises[k] / V[k] for k in range(len(V)) if rises[k] > 1e-9), default=0.0))
    return dict(viol_v=viol_v, vshare=vshare, resid=resid, max_rise=float(max(rises.max(), 0.0)), n_rise_steps=int(np.sum(rises > 1e-9)),
                viol_h2=viol_h2, viol_h2b=viol_h2b, viol_ii=viol_ii, share_ii=share,
                Lmin=float(L.min()), cY=cY.tolist(), H=H.tolist())


def s5_case(rng):
    """Same generator as time_stress.exp_window_hmm (seed 25)."""
    d = int(rng.integers(2, 6)); o = int(rng.integers(2, 4))
    P = rng.dirichlet(np.full(d, 0.4), size=d)
    B = rng.dirichlet(np.full(o, 0.5), size=d)
    p = rng.dirichlet(np.full(d, 0.3))
    return P, B, p


def new_case(rng):
    d = int(rng.integers(2, 7)); o = int(rng.integers(2, min(d, 4) + 1))
    P = rng.dirichlet(np.full(d, float(rng.choice([0.2, 0.5, 1.0]))), size=d)
    if rng.random() < 0.5:  # deterministic lumping
        lab = np.concatenate([np.arange(o), rng.integers(0, o, d - o)]); rng.shuffle(lab)
        B = np.eye(o)[lab]
    else:
        B = rng.dirichlet(np.full(o, 0.5), size=d)
    p = rng.dirichlet(np.full(d, 0.3))
    return P, B, p


def lumpable_case(rng):
    """Strongly lumpable chain: for every block pair, sum of P[i, block] equal for all i in a block."""
    o = int(rng.integers(2, 4)); sizes = rng.integers(1, 3, o); d = int(sizes.sum())
    lab = np.repeat(np.arange(o), sizes)
    Q = rng.dirichlet(np.full(o, 0.5), size=o)  # lumped chain
    P = np.zeros((d, d))
    for i in range(d):
        for b in range(o):
            idx = np.where(lab == b)[0]
            P[i, idx] = Q[lab[i], b] * rng.dirichlet(np.ones(len(idx)))
    B = np.eye(o)[lab]
    p = rng.dirichlet(np.full(d, 0.3))
    return P, B, p


def climb(rng, d, steps=400, W=6, n=30):
    """Hill-climb the largest single-step rise of a binary readout."""
    def score(th):
        P = np.exp(th[0]); P /= P.sum(1, keepdims=True)
        p0 = np.exp(th[1]); p0 /= p0.sum()
        B = np.eye(2)[np.arange(d) % 2]
        Px = history(P, p0, n)
        _, cY, _ = window_quantities(Px, B, W)
        return float(np.max(cY[1:] - cY[:-1]))
    th = [rng.normal(0, 2, (d, d)), rng.normal(0, 2, d)]
    best = score(th); scale = 1.0
    for k in range(steps):
        cand = [th[0] + rng.normal(0, scale, (d, d)), th[1] + rng.normal(0, scale, d)]
        sc = score(cand)
        if sc > best:
            th, best = cand, sc
        elif k % 50 == 49:
            scale *= 0.7
    P = np.exp(th[0]); P /= P.sum(1, keepdims=True); p0 = np.exp(th[1]); p0 /= p0.sum()
    r = analyse(P, np.eye(2)[np.arange(d) % 2], p0, W=W, n=n)
    return best, r


def run(out, quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {"study": "PR second law for partial readouts", "quick": quick}
    groups = {}
    rng = np.random.default_rng(25)
    n1 = 60 if quick else 600
    groups["s5_replay"] = [analyse(*s5_case(rng)) for _ in range(n1)]
    rng = np.random.default_rng(20261214)
    groups["new"] = [analyse(*new_case(rng)) for _ in range(n1)]
    groups["lumpable"] = [analyse(*lumpable_case(rng)) for _ in range(30 if quick else 300)]
    for g, rows in groups.items():
        R[g] = dict(n=len(rows), max_resid=max(r["resid"] for r in rows),
                    cases_with_rise=sum(r["n_rise_steps"] > 0 for r in rows),
                    largest_rise=max(r["max_rise"] for r in rows),
                    viol_rise_le_Hdrop=sum(r["viol_h2"] for r in rows),
                    viol_rise_le_H=sum(r["viol_h2b"] for r in rows),
                    viol_net_gain_le_H=sum(r["viol_ii"] for r in rows),
                    max_share_net_gain_of_H=max(r["share_ii"] for r in rows),
                    min_L=min(r["Lmin"] for r in rows),
                viol_rise_le_V=sum(r["viol_v"] for r in rows),
                max_share_rise_of_V=max(r["vshare"] for r in rows))
        log(f"PR {g}: {R[g]}")
    ex = max(groups["s5_replay"], key=lambda r: r["max_rise"])
    R["s5_worst_example"] = {"cY": ex["cY"][:12], "H": ex["H"][:12]}
    # adversarial
    rng = np.random.default_rng(7)
    adv = []
    for d in ([3, 4] if quick else [3, 4, 5]):
        for rep in range(1 if quick else 3):
            best, r = climb(rng, d, steps=120 if quick else 600)
            adv.append(dict(d=d, rep=rep, max_rise=best, resid=r["resid"], viol=r["viol_h2"] + r["viol_h2b"],
                            viol_v=r["viol_v"], vshare=r["vshare"]))
            log(f"PR climb d={d} rep={rep}: max rise {best:.4f} nats (resid {r['resid']:.1e})")
    R["adversarial"] = adv
    R["adversarial_max_rise"] = max(a["max_rise"] for a in adv)
    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "PR_partial_readout.json"), "w") as f:
        json.dump(R, f, indent=1)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.quick)
