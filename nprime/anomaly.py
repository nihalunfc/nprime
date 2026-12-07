"""Pre-registered search for deviations from the best known prime predictions.

See docs/research/ANOMALY_PREREG.md for the registered design. This module
collects exact per-block counts in windows [H, H + W) and builds the
Hardy-Littlewood predictions (Tier 1: k-tuples; Tier 2: consecutive-prime
statistics from the first-cumulant model).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from numba import njit, prange

from .sieve import simple_sieve, _mark_segment

BLOCK = 100_000_000
PAD = 4096
PAIRS = np.arange(2, 101, 2, dtype=np.int64)                 # 50
TUPLES = [(0, 2, 6), (0, 4, 6), (0, 6, 12), (0, 4, 10), (0, 2, 6, 8), (0, 4, 6, 10)]
QS = [3, 4, 5, 7, 8, 10, 12]
GMAX = 2048                                                  # gap histogram length (index g//2)
LAGMAX = 24                                                  # joint gaps g1, g2 <= 24
NLAG = LAGMAX // 2


def _tuple_array():
    t = np.full((len(TUPLES), 4), -1, np.int64)
    for i, h in enumerate(TUPLES):
        t[i, :len(h)] = h
    return t


@njit(cache=True)
def _block(buf, lo, n, pairs, tup, qs, out_pairs, out_tup, out_gap, out_res, out_lag):
    m = buf.shape[0]
    cnt = 0
    for i in range(n):
        if not buf[i]:
            continue
        p = lo + 2 * i + 1
        cnt += 1
        for j in range(pairs.shape[0]):
            k = i + pairs[j] // 2
            if k < m and buf[k]:
                out_pairs[j] += 1
        for t in range(tup.shape[0]):
            ok = True
            for u in range(1, 4):
                h = tup[t, u]
                if h < 0:
                    break
                k = i + h // 2
                if k >= m or not buf[k]:
                    ok = False
                    break
            if ok:
                out_tup[t] += 1
        # next and next-next prime
        j1 = i + 1
        while j1 < m and not buf[j1]:
            j1 += 1
        if j1 >= m:
            continue
        g1 = 2 * (j1 - i)
        out_gap[min(g1 // 2, out_gap.shape[0] - 1)] += 1
        p2 = p + g1
        for qi in range(qs.shape[0]):
            q = qs[qi]
            out_res[qi, p % q, p2 % q] += 1
        j2 = j1 + 1
        while j2 < m and not buf[j2]:
            j2 += 1
        if j2 >= m:
            continue
        g2 = 2 * (j2 - j1)
        if g1 <= 2 * out_lag.shape[0] and g2 <= 2 * out_lag.shape[1]:
            out_lag[g1 // 2 - 1, g2 // 2 - 1] += 1
    return cnt


@njit(parallel=True, cache=True)
def _window(H, nblk, blk, pad, base, pairs, tup, qs,
            cnt, o_pairs, o_tup, o_gap, o_res, o_lag):
    for s in prange(nblk):
        lo = H + s * blk
        buf = np.empty((blk + pad) // 2, dtype=np.uint8)
        _mark_segment(buf, lo, lo + blk + pad, base)
        cnt[s] = _block(buf, lo, blk // 2, pairs, tup, qs,
                        o_pairs[s], o_tup[s], o_gap[s], o_res[s], o_lag[s])


def window_counts(H: int, W: int, blk: int = BLOCK, base=None) -> dict:
    H = int(H); W = int(W)
    assert H % 2 == 0 and W % blk == 0
    nblk = W // blk
    if base is None or base[-1] ** 2 < H + W + PAD:
        base = simple_sieve(math.isqrt(H + W + PAD) + 1)
    qs = np.array(QS, np.int64)
    cnt = np.zeros(nblk, np.int64)
    o_pairs = np.zeros((nblk, len(PAIRS)), np.int64)
    o_tup = np.zeros((nblk, len(TUPLES)), np.int64)
    o_gap = np.zeros((nblk, GMAX), np.int64)
    o_res = np.zeros((nblk, len(QS), 12, 12), np.int64)
    o_lag = np.zeros((nblk, NLAG, NLAG), np.int64)
    t0 = time.time()
    _window(H, nblk, blk, PAD, base, PAIRS, _tuple_array(), qs,
            cnt, o_pairs, o_tup, o_gap, o_res, o_lag)
    return dict(H=H, W=W, blk=blk, seconds=time.time() - t0, count=cnt, pairs=o_pairs,
                tuples=o_tup, gaps=o_gap, res=o_res, lag=o_lag)


# ---------------------------------------------------------------- singular series
_PR = simple_sieve(200_000).astype(np.int64)


def _tail_log(k: int, pmin: int) -> float:
    """log prod_{p > pmin, p <= 2e5} (1 - k/p)(1 - 1/p)^-k, plus an integral tail."""
    p = _PR[_PR > pmin].astype(float)
    s = float(np.sum(np.log1p(-k / p) - k * np.log1p(-1 / p)))
    # beyond 2e5: log factor ~ -C(k,2)/p^2, sum_{p>X} 1/p^2 ~ 1/(X ln X)
    X = 2e5
    return s - k * (k - 1) / 2 / (X * math.log(X))


_TAILCACHE: dict = {}


def tail(k: int, pmin: int) -> float:
    key = (k, pmin)
    if key not in _TAILCACHE:
        _TAILCACHE[key] = _tail_log(k, pmin)
    return _TAILCACHE[key]


def sing(H, cond=None) -> float:
    """Hardy-Littlewood singular series of the shift set H.

    cond=(q, a): density restricted to n = a mod q, with the local factors at
    p | q replaced by the exact indicator; includes the 1/q density factor, so
    summing over the phi(q) admissible a gives S(H)."""
    H = sorted(set(int(h) for h in H))
    k = len(H)
    span = H[-1] - H[0]
    pmax = max(span, cond[0] if cond else 0, k)
    lg = 0.0
    qdiv = set()
    if cond:
        q, a = cond
        lg -= math.log(q)
        for p in _PR[_PR <= q]:
            if q % p == 0:
                qdiv.add(int(p))
                if any((a + h) % p == 0 for h in H):
                    return 0.0
                lg -= k * math.log1p(-1 / p)
    for p in _PR[_PR <= pmax]:
        p = int(p)
        if p in qdiv:
            continue
        nu = len({h % p for h in H})
        if nu == p:
            return 0.0
        lg += math.log1p(-nu / p) - k * math.log1p(-1 / p)
    return math.exp(lg + tail(k, pmax))


# ---------------------------------------------------------------- predictions
def _gl(a, b, f, n=8):
    x, w = np.polynomial.legendre.leggauss(n)
    t = 0.5 * (b - a) * x + 0.5 * (b + a)
    return 0.5 * (b - a) * np.sum(w * f(t))


def ktuple_block(S, k, lo, hi):
    return S * _gl(lo, hi, lambda t: np.log(t) ** (-k))


def consec_block(S2, A, lo, hi):
    """integral of S2 / L^2 exp(-A/L) over [lo, hi)."""
    if S2 == 0:
        return 0.0
    return S2 * _gl(lo, hi, lambda t: np.exp(-A / np.log(t)) / np.log(t) ** 2)


def consec_block3(S3, A, lo, hi):
    if S3 == 0:
        return 0.0
    return S3 * _gl(lo, hi, lambda t: np.exp(-A / np.log(t)) / np.log(t) ** 3)


class Model:
    """Caches the first-cumulant quantities S(0,g), A(g), conditioned or not."""

    def __init__(self, gmax=1600):
        self.gmax = gmax
        self.c2 = {}
        self.c3 = {}

    def pair(self, g, cond=None):
        key = (g, cond)
        if key not in self.c2:
            s2 = sing((0, g), cond)
            if s2 == 0:
                self.c2[key] = (0.0, 0.0)
            else:
                A = sum(sing((0, m, g), cond) for m in range(2, g, 2)) / s2
                self.c2[key] = (s2, A)
        return self.c2[key]

    def triple(self, g1, g2):
        key = (g1, g2)
        if key not in self.c3:
            H = (0, g1, g1 + g2)
            s3 = sing(H)
            if s3 == 0:
                self.c3[key] = (0.0, 0.0)
            else:
                ms = [m for m in range(2, g1 + g2, 2) if m != g1]
                A = sum(sing(H + (m,)) for m in ms) / s3
                self.c3[key] = (s3, A)
        return self.c3[key]


def _A_fast(gmax, cond=None):
    """Vectorised S(0,g) and A(g) for all even g <= gmax (unconditioned or mod q)."""
    gs = np.arange(2, gmax + 1, 2)
    ms = np.arange(2, gmax, 2)
    G, M = np.meshgrid(gs, ms, indexing="ij")
    valid = M < G
    lg3 = np.zeros(G.shape)
    lg2 = np.zeros(gs.shape)
    z3 = np.zeros(G.shape, bool)
    z2 = np.zeros(gs.shape, bool)
    qdiv = set()
    if cond:
        q, a = cond
        for p in _PR[_PR <= q]:
            if q % p == 0:
                p = int(p); qdiv.add(p)
                bad2 = ((a % p) == 0) | (((a + gs) % p) == 0)
                bad3 = ((a % p) == 0) | (((a + G) % p) == 0) | (((a + M) % p) == 0)
                z2 |= bad2; z3 |= bad3
                lg2 -= 2 * math.log1p(-1 / p); lg3 -= 3 * math.log1p(-1 / p)
        lg2 -= math.log(q); lg3 -= math.log(q)
    for p in _PR[_PR <= gmax]:
        p = int(p)
        if p in qdiv:
            continue
        r_g = gs % p
        nu2 = np.where(r_g == 0, 1, 2)
        lg2 += np.log1p(-nu2 / p) - 2 * math.log1p(-1 / p)
        rG = G % p; rM = M % p
        nu3 = 1 + (rG != 0) + ((rM != 0) & (rM != rG))
        with np.errstate(divide="ignore"):
            f = np.log1p(-nu3 / p) - 3 * math.log1p(-1 / p)
        z3 |= (nu3 == p)
        lg3 += np.where(nu3 == p, 0.0, f)
    pm = max(gmax, cond[0] if cond else 0)
    lg2 += tail(2, pm); lg3 += tail(3, pm)
    S2 = np.where(z2, 0.0, np.exp(lg2))
    S3 = np.where(z3 | ~valid, 0.0, np.exp(lg3))
    with np.errstate(invalid="ignore", divide="ignore"):
        A = np.where(S2 > 0, S3.sum(axis=1) / S2, 0.0)
    return gs, S2, A


_CACHE: dict = {}


def _cached_A(gtail, cond=None):
    key = (gtail, cond)
    if key not in _CACHE:
        _CACHE[key] = _A_fast(gtail, cond)
    return _CACHE[key]


_MDL = None


def _block_dens(S2, A, a, b, power=2):
    """Integral over [a, b) of S2 exp(-A/L) / L^power, vectorised over S2, A."""
    x, w = np.polynomial.legendre.leggauss(8)
    t = 0.5 * (b - a) * x + 0.5 * (b + a)
    L = np.log(t)
    dens = np.asarray(S2)[..., None] * np.exp(-np.asarray(A)[..., None] / L) / L ** power
    return 0.5 * (b - a) * (dens * w).sum(axis=-1)


def predictions(obs: dict, gtail=1600) -> dict:
    """Per-block predictions for every registered test (Amendment 1 definitions).

    obs = window_counts(...) result (Tier 2 uses the observed block totals)."""
    global _MDL
    H, W, blk = int(obs["H"]), int(obs["W"]), int(obs["blk"])
    nblk = W // blk
    edges = [(H + s * blk, H + (s + 1) * blk) for s in range(nblk)]
    out = {}
    # Tier 1: absolute Hardy-Littlewood
    Sp = np.array([sing((0, int(h))) for h in PAIRS])
    St = [sing(t) for t in TUPLES]
    out["pairs"] = np.array([[ktuple_block(S, 2, a, b) for S in Sp] for a, b in edges])
    out["tuples"] = np.array([[ktuple_block(S, len(t), a, b) for S, t in zip(St, TUPLES)]
                              for a, b in edges])
    # Tier 2 gaps (shape)
    gs, S2, A = _cached_A(gtail)
    gaps_obs = obs["gaps"]                       # index g//2
    n_b = gaps_obs.sum(axis=1).astype(float)
    gp = np.zeros(gaps_obs.shape)
    unnorm = np.zeros((nblk, len(gs)))
    for s, (a, b) in enumerate(edges):
        f = _block_dens(S2, A, a, b)
        unnorm[s] = f / (b - a)
        gp[s, 1:len(gs) + 1] = n_b[s] * f / f.sum()
    out["gaps"] = gp
    # Tier 2 residues (transition probabilities)
    res_obs = obs["res"]
    res = np.zeros(res_obs.shape)
    for qi, q in enumerate(QS):
        for a0 in range(q):
            if math.gcd(a0, q) != 1:
                continue
            gs_, S2c, Ac = _cached_A(gtail, (q, a0))
            for s, (a, b) in enumerate(edges):
                f = _block_dens(S2c, Ac, a, b)
                row = np.zeros(q)
                np.add.at(row, (a0 + gs_) % q, f)
                res[s, qi, a0, :q] = res_obs[s, qi, a0, :q].sum() * row / row.sum()
    out["res"] = res
    # Tier 2 joint gaps (correlation ratio x observed marginals)
    if _MDL is None:
        _MDL = Model()
    lag = np.zeros(obs["lag"].shape)
    for s, (a, b) in enumerate(edges):
        ng = gaps_obs[s]
        for i in range(NLAG):
            for j in range(NLAG):
                g1, g2 = 2 * (i + 1), 2 * (j + 1)
                S3, A3 = _MDL.triple(g1, g2)
                if S3 == 0:
                    continue
                joint = _block_dens(S3, A3, a, b, 3) / (b - a)
                Lm = math.log(0.5 * (a + b))
                R = joint / (Lm * unnorm[s, g1 // 2 - 1] * unnorm[s, g2 // 2 - 1])
                lag[s, i, j] = ng[g1 // 2] * ng[g2 // 2] / n_b[s] * R
    out["lag"] = lag
    return out


def test_table(obs: dict, pred: dict) -> list:
    """One row per registered test: label, observed, predicted, relative residual, z."""
    rows = []

    def add(label, o, p):
        o = np.asarray(o, float); p = np.asarray(p, float)
        if p.sum() <= 0:
            return
        d = o - p
        sd = d.std(ddof=1)
        z = d.mean() / (sd / math.sqrt(len(d))) if sd > 0 else 0.0
        rows.append(dict(test=label, obs=float(o.sum()), pred=float(p.sum()),
                         rel=float(o.sum() / p.sum() - 1), z=float(z)))

    for j, h in enumerate(PAIRS):
        add(f"T1-pair h={h}", obs["pairs"][:, j], pred["pairs"][:, j])
    for t, tup in enumerate(TUPLES):
        add("T1-tuple " + ",".join(map(str, tup)), obs["tuples"][:, t], pred["tuples"][:, t])
    for g in range(2, 81, 2):
        add(f"T2-gap g={g}", obs["gaps"][:, g // 2], pred["gaps"][:, g // 2])
    for qi, q in enumerate(QS):
        for a in range(q):
            for b in range(q):
                if math.gcd(a, q) == 1 and math.gcd(b, q) == 1:
                    add(f"T2-res q={q} ({a},{b})", obs["res"][:, qi, a, b], pred["res"][:, qi, a, b])
    for i in range(NLAG):
        for j in range(NLAG):
            add(f"T2-lag ({2*i+2},{2*j+2})", obs["lag"][:, i, j], pred["lag"][:, i, j])
    return rows


def run(out_dir: str, ks=range(11, 19), W=10**10, mults=(1, 3)):
    os.makedirs(out_dir, exist_ok=True)
    for mlt in mults:
        for k in ks:
            H = mlt * 10**k
            f = os.path.join(out_dir, f"w_{mlt}e{k}.npz")
            if os.path.exists(f):
                continue
            r = window_counts(H, W)
            np.savez_compressed(f, **{kk: v for kk, v in r.items()})
            print(f"{mlt}e{k}: {r['count'].sum():,} primes, {r['seconds']:.0f} s", flush=True)


# ---------------------------------------------------------------- analysis
def _load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def _bh(p, q):
    p = np.asarray(p); n = len(p)
    order = np.argsort(p)
    thr = q * np.arange(1, n + 1) / n
    ok = p[order] <= thr
    k = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    sig = np.zeros(n, bool); sig[order[:k]] = True
    return sig


def _stage(data_dir, mult, ks, predict=None):
    predict = predict or predictions
    from scipy.stats import norm
    per = {}
    for k in ks:
        obs = _load(os.path.join(data_dir, f"w_{mult}e{k}.npz"))
        rows = test_table(obs, predict(obs))
        L = math.log(float(obs["H"]) + float(obs["W"]) / 2)
        for r in rows:
            per.setdefault(r["test"], []).append(dict(k=k, L=L, z=r["z"], rel=r["rel"],
                                                      obs=r["obs"], pred=r["pred"]))
    tests = sorted(per, key=lambda t: list(per).index(t))
    out = []
    for t in tests:
        zs = np.array([w["z"] for w in per[t]])
        Z = zs.sum() / math.sqrt(len(zs))
        out.append(dict(test=t, Z=float(Z), p=float(2 * norm.sf(abs(Z))), windows=per[t]))
    return out


def analyse(data_dir, out_json, ks=range(11, 19), q=0.01, predict=None):
    from scipy.stats import norm
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    disc = _stage(data_dir, 1, ks, predict)
    sig = _bh([d["p"] for d in disc], q)
    cands = [d["test"] for d, s in zip(disc, sig) if s]
    frozen = dict(frozen_at=t0, n_tests=len(disc), bh_q=q, candidates=cands)
    with open(out_json.replace(".json", "_candidates.json"), "w") as f:
        json.dump(frozen, f, indent=1)
    # held-out stage, opened only after the candidate list is on disk
    held = {d["test"]: d for d in _stage(data_dir, 3, ks, predict)}
    res = []
    for d, s in zip(disc, sig):
        h = held[d["test"]]
        rep = bool(s and np.sign(h["Z"]) == np.sign(d["Z"]) and norm.sf(abs(h["Z"])) < 0.01)
        allw = d["windows"] + h["windows"]
        L = np.array([w["L"] for w in allw]); r = np.array([w["rel"] for w in allw])
        X = np.c_[1 / L, 1 / L ** 2]
        coef, *_ = np.linalg.lstsq(X, r, rcond=None)
        resid = r - X @ coef
        dof = max(len(r) - 2, 1)
        cov = np.linalg.inv(X.T @ X) * (resid @ resid) / dof
        se = np.sqrt(np.diag(cov))
        res.append(dict(test=d["test"], tier=d["test"][:2], Z_disc=d["Z"], p_disc=d["p"],
                        bh_sig=bool(s), Z_held=h["Z"], replicated=rep,
                        alpha=float(coef[0]), alpha_se=float(se[0]),
                        beta=float(coef[1]), beta_se=float(se[1]),
                        first_order=bool(rep and abs(coef[0]) > 3 * se[0]),
                        disc_windows=d["windows"], held_windows=h["windows"]))
    summary = dict(started=t0, finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   n_tests=len(res), bh_q=q,
                   n_bh=int(sum(r["bh_sig"] for r in res)),
                   n_replicated=int(sum(r["replicated"] for r in res)),
                   n_first_order=int(sum(r["first_order"] for r in res)),
                   by_tier={})
    for tier in ["T1", "T2"]:
        rr = [r for r in res if r["tier"] == tier]
        summary["by_tier"][tier] = dict(n=len(rr), bh=sum(r["bh_sig"] for r in rr),
                                        replicated=sum(r["replicated"] for r in rr),
                                        first_order=sum(r["first_order"] for r in rr))
    with open(out_json, "w") as f:
        json.dump(dict(summary=summary, tests=res), f, indent=1)
    return summary
