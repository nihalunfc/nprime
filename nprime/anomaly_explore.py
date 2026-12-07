"""Exploratory (post hoc) analyses that follow the registered anomaly search.

Nothing here is part of the pre-registered family. Each analysis is labelled
post hoc in the write-up and is tested on all 16 windows at once.

X1  Second-cumulant Hardy-Littlewood gap model. The registered Tier 2 model keeps
    only the first factorial moment of the number N of primes inside a gap:
        log P(N = 0) = -F1 + (F2 - F1^2)/2 + O(L^-3),
    F1 = A(g)/L, F2 = 2 B(g)/L^2, B(g) = sum_{0<m<m'<g} S(0,m,m',g)/S(0,g).
    X1 adds the second term (no free parameter).
X2  Largest gap per window against the Gumbel law implied by the observed gap
    distribution's own tail (a consistency check, not a new prediction).
X3  Lemke Oliver-Soundararajan last-digit diagonal against their published
    leading term 1/4 (1 - 1.5 loglog x / log x).
"""
from __future__ import annotations

import math
import os

import numpy as np

from .anomaly import _PR, tail, _A_fast


def B_second(gmax: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return g, S2(g), A(g), B(g) for even g <= gmax."""
    gs, S2, A = _A_fast(gmax)
    B = np.zeros(len(gs))
    small = [int(p) for p in _PR if 2 < p <= gmax]
    for gi, g in enumerate(gs):
        g = int(g)
        m = np.arange(2, g, 2)
        if m.size < 2:
            continue
        M1, M2 = np.meshgrid(m, m, indexing="ij")
        iu = M1 < M2
        a = M1[iu]; b = M2[iu]
        lg = np.full(a.shape, math.log(4.0))       # p = 2 factor
        ok = np.ones(a.shape, bool)
        for p in small:
            ra = a % p; rb = b % p; rg = g % p
            # residues of {0, a, b, g} mod p
            nu4 = 1 + (ra != 0) + ((rb != 0) & (rb != ra)) + ((rg != 0) & (rg != ra) & (rg != rb))
            nu2 = 1 + (rg != 0)
            ok &= nu4 < p
            with np.errstate(divide="ignore", invalid="ignore"):
                lg += (np.log1p(-nu4 / p) - 4 * math.log1p(-1 / p)) - (math.log1p(-nu2 / p) - 2 * math.log1p(-1 / p))
        lg += tail(4, gmax) - tail(2, gmax)
        B[gi] = np.where(ok, np.exp(np.where(ok, lg, 0.0)), 0.0).sum()
    return gs, S2, A, B


def gap_model(L: float, gs, S2, A, B=None) -> np.ndarray:
    """Normalised gap law at height e^L, first (B=None) or second cumulant."""
    e = -A / L
    if B is not None:
        e = e + (B - A ** 2 / 2) / L ** 2
    f = S2 * np.exp(e)
    return f / f.sum()


# ------------------------------------------------------------ general second cumulant
_LOG1 = None


def _tail_ratio(k: int, j: int, pmin: int) -> float:
    p = _PR[_PR > pmin].astype(float)
    s = float(np.sum(np.log1p(-(k + j) / p) - np.log1p(-k / p) - j * np.log1p(-1 / p)))
    X = 2e5
    # log factor ~ -(C(k+j,2) - C(k,2))/p^2 beyond X
    return s - ((k + j) * (k + j - 1) - k * (k - 1)) / 2 / (X * math.log(X))


def moments(H, cond=None, second=True):
    """Return (S_ratio_sum F1*L, pair sum F2*L^2/2) for base set H (sorted, even
    differences): B1 = sum_m S(H+m)/S(H), B2 = sum_{m<m'} S(H+m+m')/S(H) over even m
    strictly inside the span of H and not in H. cond=(q,a) conditions n = a mod q."""
    H = tuple(int(h) for h in H)
    span = H[-1]
    k = len(H)
    m = np.array([x for x in range(2, span, 2) if x not in H], np.int64)
    if m.size == 0:
        return 0.0, 0.0
    qdiv = set()
    if cond:
        q, a = cond
        qdiv = {int(p) for p in _PR[_PR <= q] if q % p == 0}
    lg1 = np.full(m.shape, math.log(2.0))   # p = 2: nu unchanged (all even), factor (1-1/2)^-1
    ok1 = np.ones(m.shape, bool)
    if second:
        I, J = np.triu_indices(m.size, 1)
        a2, b2 = m[I], m[J]
        lg2 = np.full(a2.shape, math.log(4.0))
        ok2 = np.ones(a2.shape, bool)
    for p in _PR[(_PR > 2) & (_PR <= max(span, 2))]:
        p = int(p)
        inH = np.zeros(p, bool)
        for h in H:
            inH[h % p] = True
        nuH = int(inH.sum())
        if p in qdiv:
            bad = np.zeros(p, bool)
            for r in range(p):
                bad[r] = (cond[1] + r) % p == 0
            ok1 &= ~bad[m % p]
            lg1 -= math.log1p(-1 / p)
            if second:
                ok2 &= ~bad[a2 % p] & ~bad[b2 % p]
                lg2 -= 2 * math.log1p(-1 / p)
            continue
        add = ~inH[m % p]
        nu = nuH + add
        ok1 &= nu < p
        with np.errstate(divide="ignore", invalid="ignore"):
            lg1 += np.log1p(-nu / p) - math.log1p(-nuH / p) - math.log1p(-1 / p)
        if second:
            ra, rb = a2 % p, b2 % p
            aa = ~inH[ra]; ab = ~inH[rb]
            addp = aa.astype(int) + ab - (aa & ab & (ra == rb))
            nu2 = nuH + addp
            ok2 &= nu2 < p
            with np.errstate(divide="ignore", invalid="ignore"):
                lg2 += np.log1p(-nu2 / p) - math.log1p(-nuH / p) - 2 * math.log1p(-1 / p)
    pm = max(span, cond[0] if cond else 0)
    # primes in (span, pm] that divide q were handled above only if <= span; handle q > span
    if cond:
        for p in sorted(qdiv):
            if p > span:
                bad1 = ((cond[1] + m) % p == 0)
                ok1 &= ~bad1; lg1 -= math.log1p(-1 / p)
                if second:
                    ok2 &= ~(((cond[1] + a2) % p == 0) | ((cond[1] + b2) % p == 0))
                    lg2 -= 2 * math.log1p(-1 / p)
        # primes in (span, q] not dividing q: all distinct
        for p in _PR[(_PR > span) & (_PR <= pm)]:
            p = int(p)
            if p in qdiv:
                continue
            lg1 += math.log1p(-(k + 1) / p) - math.log1p(-k / p) - math.log1p(-1 / p)
            if second:
                lg2 += math.log1p(-(k + 2) / p) - math.log1p(-k / p) - 2 * math.log1p(-1 / p)
    lg1 += _tail_ratio(k, 1, pm)
    B1 = float(np.where(ok1, np.exp(np.where(ok1, lg1, 0)), 0).sum())
    B2 = 0.0
    if second:
        lg2 += _tail_ratio(k, 2, pm)
        B2 = float(np.where(ok2, np.exp(np.where(ok2, lg2, 0)), 0).sum())
    return B1, B2


def factorial_moment(H, r: int, cond=None) -> float:
    """sum over r-subsets X of even interior points of S(H u X) / S(H);
    cond=(q, a) conditions on n = a mod q (local factors at p | q = indicator)."""
    from itertools import combinations
    H = tuple(int(h) for h in H)
    span = H[-1]; k = len(H)
    qdiv = set()
    if cond:
        qdiv = {int(p) for p in _PR[_PR <= cond[0]] if cond[0] % p == 0}
    m = np.array([x for x in range(2, span, 2) if x not in H], np.int64)
    if m.size < r:
        return 0.0
    X = np.array(list(combinations(m.tolist(), r)), np.int64)
    lg = np.full(len(X), r * math.log(2.0))
    ok = np.ones(len(X), bool)
    for p in sorted(qdiv - {2}):
        bad = (cond[1] + X) % p == 0
        ok &= ~bad.any(axis=1)
        lg -= r * math.log1p(-1 / p)
    for p in _PR[(_PR > 2) & (_PR <= span)]:
        p = int(p)
        if p in qdiv:
            continue
        inH = np.zeros(p, bool)
        for h in H:
            inH[h % p] = True
        nuH = int(inH.sum())
        R = X % p
        Rm = np.where(inH[R], -1, R)
        Rm.sort(axis=1)
        new = (Rm[:, 0] >= 0).astype(int)
        for j in range(1, r):
            new += (Rm[:, j] >= 0) & (Rm[:, j] != Rm[:, j - 1])
        nu = nuH + new
        ok &= nu < p
        with np.errstate(divide="ignore", invalid="ignore"):
            lg += np.log1p(-nu / p) - math.log1p(-nuH / p) - r * math.log1p(-1 / p)
    pm = span
    if cond:
        pm = max(span, cond[0])
        for p in _PR[(_PR > span) & (_PR <= pm)]:
            p = int(p)
            if p not in qdiv:
                lg += math.log1p(-(k + r) / p) - math.log1p(-k / p) - r * math.log1p(-1 / p)
    lg += _tail_ratio(k, r, pm)
    return float(np.where(ok, np.exp(np.where(ok, lg, 0)), 0).sum())


def gap_model3(L: float, gs, S2, A, B, C) -> np.ndarray:
    """Third-order factorial-cumulant model: log P0 = -k1 + k2/2 - k3/6 with
    k1 = A/L, k2 = (2B - A^2)/L^2, k3 = (6C - 6 B A + 2 A^3)/L^3 (C = triple sum).
    C is NaN where not computed; there the second-order form is used."""
    k1 = A / L
    k2 = (2 * B - A ** 2) / L ** 2
    k3 = (6 * np.nan_to_num(C) - 6 * B * A + 2 * A ** 3) / L ** 3
    e = -k1 + k2 / 2 - np.where(np.isnan(C), 0.0, k3) / 6
    f = S2 * np.exp(e)
    return f / f.sum()


# ------------------------------------------------------------ X1 predictions
_X1: dict = {}


def _x1_tables(gmax=400):
    """Cached g, S2, k-moments for gaps (3rd order to 150), residues (2nd order),
    and two-gap cells (2nd order)."""
    from .anomaly import QS, NLAG, sing
    if "gaps" in _X1:
        return _X1
    gs, S2, A, B = B_second(gmax)
    C = np.full(len(gs), np.nan)
    D = np.full(len(gs), np.nan)
    for i, g in enumerate(gs):
        if g <= 200:
            C[i] = factorial_moment((0, int(g)), 3)
        if g <= 130:
            D[i] = factorial_moment((0, int(g)), 4)
    _X1["gaps"] = (gs, S2, A, B, C, D)
    from multiprocessing import Pool
    conds = [(q, a) for q in QS for a in range(q) if math.gcd(a, q) == 1]
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        tabs = pool.map(_res_table, [(c, gs) for c in conds])
    _X1["res"] = dict(zip(conds, tabs))
    lag = {}
    for i in range(NLAG):
        for j in range(NLAG):
            g1, g2 = 2 * (i + 1), 2 * (j + 1)
            H = (0, g1, g1 + g2)
            s3 = sing(H)
            if s3 > 0:
                lag[(g1, g2)] = (s3,) + moments(H) + (factorial_moment(H, 3), factorial_moment(H, 4))
            else:
                lag[(g1, g2)] = (0.0, 0.0, 0.0, 0.0, 0.0)
    _X1["lag"] = lag
    return _X1


def _res_table(arg):
    """Conditioned S(0,g) and interior sums of orders 1-4 for one residue class."""
    from .anomaly import sing
    (q, a), gs = arg
    S = np.array([sing((0, int(g)), (q, a)) for g in gs])
    M = np.array([moments((0, int(g)), (q, a)) if s > 0 else (0.0, 0.0) for g, s in zip(gs, S)])
    C = np.array([factorial_moment((0, int(g)), 3, (q, a)) if (s > 0 and g <= 200) else np.nan
                  for g, s in zip(gs, S)])
    D = np.array([factorial_moment((0, int(g)), 4, (q, a)) if (s > 0 and g <= 120) else np.nan
                  for g, s in zip(gs, S)])
    return (S, M[:, 0], M[:, 1], C, D)


def _log_p0(L, A, B, C=None, D=None):
    """log P(no prime inside) from the factorial cumulants of orders 1..4.
    Sums A, B, C, D run over 1-, 2-, 3- and 4-subsets of the interior; F_k = k! sum / L^k.
    Where C or D is NaN (not computed for that g) the series stops one order earlier."""
    F1 = A / L
    F2 = 2 * B / L ** 2
    k1 = F1
    k2 = F2 - F1 ** 2
    e = -k1 + k2 / 2
    if C is not None:
        F3 = 6 * np.nan_to_num(C) / L ** 3
        k3 = F3 - 3 * F2 * F1 + 2 * F1 ** 3
        e = e - np.where(np.isnan(C), 0.0, k3) / 6
        if D is not None:
            F4 = 24 * np.nan_to_num(D) / L ** 4
            k4 = F4 - 4 * F3 * F1 - 3 * F2 ** 2 + 12 * F2 * F1 ** 2 - 6 * F1 ** 4
            e = e + np.where(np.isnan(D) | np.isnan(C), 0.0, k4) / 24
    return e


def predictions_x1(obs: dict) -> dict:
    """Same tests and normalisation rules as anomaly.predictions (Amendment 1), with
    the higher-order factorial-cumulant model. Block density is evaluated at the
    block midpoint (blocks are 1e8 wide, far below the scale on which L changes)."""
    from .anomaly import predictions as base_pred, QS, NLAG
    T = _x1_tables()
    out = base_pred(obs)          # Tier 1 unchanged
    H, W, blk = int(obs["H"]), int(obs["W"]), int(obs["blk"])
    nblk = W // blk
    gs, S2, A, B, C, D = T["gaps"]
    gaps_obs = obs["gaps"]
    n_b = gaps_obs.sum(axis=1).astype(float)
    gp = np.zeros(gaps_obs.shape); res = np.zeros(obs["res"].shape); lag = np.zeros(obs["lag"].shape)
    for s in range(nblk):
        L = math.log(H + (s + 0.5) * blk)
        f = S2 * np.exp(_log_p0(L, A, B, C, D)) / L ** 2
        gp[s, 1:len(gs) + 1] = n_b[s] * f / f.sum()
        for qi, q in enumerate(QS):
            for a0 in range(q):
                if math.gcd(a0, q) != 1:
                    continue
                Sc, Ac, Bc, Cc, Dc = T["res"][(q, a0)]
                fc = Sc * np.exp(_log_p0(L, Ac, Bc, Cc, Dc))
                row = np.zeros(q)
                np.add.at(row, (a0 + gs) % q, fc)
                res[s, qi, a0, :q] = obs["res"][s, qi, a0, :q].sum() * row / row.sum()
        unn = S2 * np.exp(_log_p0(L, A, B, C, D)) / L ** 2  # same order as the joint
        for i in range(NLAG):
            for j in range(NLAG):
                g1, g2 = 2 * (i + 1), 2 * (j + 1)
                s3, a3, b3, c3, d3 = T["lag"][(g1, g2)]
                if s3 == 0:
                    continue
                joint = s3 * np.exp(_log_p0(L, a3, b3, c3, d3)) / L ** 3
                R = joint / (L * unn[g1 // 2 - 1] * unn[g2 // 2 - 1])
                lag[s, i, j] = gaps_obs[s, g1 // 2] * gaps_obs[s, g2 // 2] / n_b[s] * R
    out["gaps"] = gp; out["res"] = res; out["lag"] = lag
    return out
