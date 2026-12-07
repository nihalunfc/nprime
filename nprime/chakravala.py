"""Phase 7E: why the chakravala is so efficient.

Brahmagupta (628) and Bhaskara II (1150) solved x^2 - d y^2 = 1 with the cyclic method
(chakravala). This module measures it exactly against the regular continued fraction (RCF)
for every non-square d up to a bound and checks three laws.

  L1 (exact, known: Ayyangar 1938-41, Matthews-Robertson 2011)
      C(d) = R(d) - S(d)
      C = chakravala triples to reach k = 1 (initial triple included),
      R = RCF steps to the norm +1 solution (l if the period l is even, 2l if odd),
      S = sum over maximal runs of m partial quotients equal to 1 of floor((m+1)/2),
          counted over the same R quotients.
  L2 (asymptotic, conjectured by Matthews-Robertson 2010 from data; heuristic = Gauss measure)
      sum C / sum R  ->  tau = log2(golden ratio) = 0.6942419...
      Each chakravala step grows x + y sqrt(d) by e^(pi^2 / (12 ln phi)) ~ 5.52 on average,
      each RCF step by e^(pi^2 / (12 ln 2)) ~ 3.28 (Levy constants of the two expansions).
  L3 (this study) Bhaskara's stopping rule. Bhaskara composes as soon as k is -1, +-2 or +-4.
      For every prime p = 1, 3, 7 (mod 8), p > 7, the first such k sits exactly at the middle of
      the cycle: B = (C - 2) / 2. For p = 5 (mod 8) it sits either at the middle or, when the
      fundamental unit is not in Z[sqrt p] (unit index 3), near one sixth of the cycle.

Run `nprime chakravala --out DIR [--upto N]`. Nothing is stored in the repository: every
number is recomputed from scratch.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

PHI = (1 + 5 ** 0.5) / 2
TAU = math.log2(PHI)                       # 0.69424191363...
LEVY_RCF = math.pi ** 2 / (12 * math.log(2))
LEVY_NSCF = math.pi ** 2 / (12 * math.log(PHI))


# ------------------------------------------------------------------ exact, big-integer versions
def rcf(d):
    """Period of the RCF of sqrt(d) and its partial quotients a_1..a_l."""
    s = math.isqrt(d)
    if s * s == d:
        raise ValueError("d is a square")
    P, Q, a, out = 0, 1, s, []
    while True:
        P = a * Q - P
        Q = (d - P * P) // Q
        a = (s + P) // Q
        out.append(a)
        if Q == 1:
            return out


def removed(quotients):
    """S: sum of floor((m+1)/2) over maximal runs of m ones (each run closed by a quotient > 1)."""
    S = run = 0
    for a in quotients:
        if a == 1:
            run += 1
        else:
            S += (run + 1) // 2
            run = 0
    return S + (run + 1) // 2 if run else S


def rcf_solution(d):
    """Fundamental solution of x^2 - d y^2 = 1 from the RCF, plus R (RCF steps used)."""
    q = rcf(d)
    l = len(q)
    s = math.isqrt(d)
    seq = [s] + (q * (1 if l % 2 == 0 else 2))
    h0, h1, k0, k1 = 1, seq[0], 0, 1
    for a in seq[1:-1]:
        h0, h1 = h1, a * h1 + h0
        k0, k1 = k1, a * k1 + k0
    assert h1 * h1 - d * k1 * k1 == 1
    return h1, k1, len(seq) - 1


def chakravala(d, trace=False):
    """Pure cyclic method. Returns (x, y, steps, triples) with x^2 - d y^2 = 1.

    Start: a = nearest integer to sqrt(d), b = 1, k = a^2 - d. Step: pick m > 0 with
    a + b m = 0 (mod |k|) and |m^2 - d| least (ties: larger m), then
    a' = (a m + d b) / |k|, b' = (a + b m) / |k|, k' = (m^2 - d) / k.
    """
    s = math.isqrt(d)
    if s * s == d:
        raise ValueError("d is a square")
    a = s if d - s * s <= (s + 1) ** 2 - d else s + 1
    b, k, mp = 1, a * a - d, a
    rows = [(a, b, k, None)] if trace else None
    steps = 0
    while k != 1:
        K = abs(k)
        r = (-mp) % K
        m1 = s - ((s - r) % K)
        m2 = m1 + K
        if m1 <= 0:
            m = m2
        else:
            m = m1 if d - m1 * m1 < m2 * m2 - d else m2
        a, b = (a * m + d * b) // K, (a + b * m) // K
        k = (m * m - d) // k
        mp = m
        steps += 1
        if trace:
            rows.append((a, b, k, m))
    assert a * a - d * b * b == 1
    return a, b, steps, rows


def _compose_finish(a, b, k, d):
    """Bhaskara/Brahmagupta finish from a triple with k in {-1, +-2, +-4}."""
    if k == 1:
        return a, b
    if k == -1 or abs(k) == 2:
        x, y = (a * a + d * b * b) // abs(k), (2 * a * b) // abs(k)
    elif abs(k) == 4:
        if a % 2 == 0:                       # then 4 | d: square and divide by 4
            x, y = (a * a + d * b * b) // 4, (a * b) // 2
        else:                                # a, b odd: cube of (a + b sqrt d)/2
            x, y = (a ** 3 + 3 * a * d * b * b) // 8, (3 * a * a * b + d * b ** 3) // 8
    else:
        raise ValueError(k)
    n = x * x - d * y * y
    if n == -1:
        x, y = x * x + d * y * y, 2 * x * y
    assert x * x - d * y * y == 1, (d, a, b, k)
    return x, y


def bhaskara(d):
    """Chakravala with Bhaskara's shortcuts. Returns (x, y, B) where B = steps before composing."""
    s = math.isqrt(d)
    a = s if d - s * s <= (s + 1) ** 2 - d else s + 1
    b, k, mp, steps = 1, a * a - d, a, 0
    while k not in (1, -1, 2, -2, 4, -4):
        K = abs(k)
        r = (-mp) % K
        m1 = s - ((s - r) % K)
        m2 = m1 + K
        m = m2 if m1 <= 0 else (m1 if d - m1 * m1 < m2 * m2 - d else m2)
        a, b = (a * m + d * b) // K, (a + b * m) // K
        k = (m * m - d) // k
        mp = m
        steps += 1
    x, y = _compose_finish(a, b, k, d)
    return x, y, steps


# ------------------------------------------------------------------ fast scan (small integers only)
def _scan_kernel():
    import numba as nb

    @nb.njit(cache=True)
    def one(d):
        s = np.int64(math.sqrt(d))
        while s * s > d:
            s -= 1
        while (s + 1) * (s + 1) <= d:
            s += 1
        if s * s == d:
            return 0, 0, 0, -1, 0.0, False
        sd = math.sqrt(d)
        P = np.int64(0); Q = np.int64(1); a = s
        l = 0; rem = 0; run = 0; lr = 0.0
        done = False
        while not done:
            P = a * Q - P
            Q = (d - P * P) // Q
            a = (s + P) // Q
            l += 1
            lr += math.log((P + sd) / Q)
            if a == 1:
                run += 1
            else:
                rem += (run + 1) // 2
                run = 0
            done = Q == 1
        R = l if l % 2 == 0 else 2 * l
        SR = rem if l % 2 == 0 else 2 * rem
        m0 = s if d - s * s <= (s + 1) * (s + 1) - d else s + 1
        mp = m0; k = m0 * m0 - d; steps = 0; bst = -1
        if k == -1 or k == 2 or k == -2 or k == 4 or k == -4:
            bst = 0
        while k != 1:
            K = k if k > 0 else -k
            r = (-mp) % K
            m1 = s - ((s - r) % K)
            m2 = m1 + K
            if m1 <= 0:
                m = m2
            elif d - m1 * m1 < m2 * m2 - d:
                m = m1
            else:
                m = m2
            k = (m * m - d) // k
            mp = m
            steps += 1
            if bst < 0 and (k == 1 or k == -1 or k == 2 or k == -2 or k == 4 or k == -4):
                bst = steps
        lne = lr if l % 2 == 0 else 2 * lr
        return l, SR, steps + 1, bst, lne, steps + 1 == R - SR

    @nb.njit(cache=True, parallel=True)
    def scan(lo, hi):
        n = hi - lo
        L = np.zeros(n, np.int64); S = np.zeros(n, np.int64)
        C = np.zeros(n, np.int64); B = np.full(n, -1, np.int64)
        LNE = np.zeros(n, np.float64); OK = np.zeros(n, np.bool_)
        for i in nb.prange(n):
            l, sr, c, bst, lne, ok = one(lo + i)
            L[i] = l; S[i] = sr; C[i] = c; B[i] = bst; LNE[i] = lne; OK[i] = ok
        return L, S, C, B, LNE, OK

    return scan


def scan(lo, hi):
    """Every non-square d in [lo, hi): period l, S, C, Bhaskara stop B, ln(epsilon), L1 holds."""
    L, S, C, B, LNE, OK = _scan_kernel()(np.int64(lo), np.int64(hi))
    d = np.arange(lo, hi, dtype=np.int64)
    keep = L > 0
    return dict(d=d[keep], l=L[keep], S=S[keep], C=C[keep], B=B[keep], lnE=LNE[keep], ok=OK[keep])


def _primes(n):
    s = np.ones(n + 1, bool); s[:2] = False
    for i in range(2, math.isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = False
    return s


# ------------------------------------------------------------------ study
def analyse(T, upto):
    d, l, S, C, B, lnE = T["d"], T["l"], T["S"], T["C"], T["B"], T["lnE"]
    R = np.where(l % 2 == 0, l, 2 * l)
    out = {"upto": int(upto), "n_d": int(d.size), "L1_holds": int(T["ok"].sum()),
           "tau": TAU, "levy_rcf": LEVY_RCF, "levy_nscf": LEVY_NSCF}
    pooled = []
    k = 2
    while 10 ** k <= upto:
        m = d <= 10 ** k
        pooled.append({"X": 10 ** k, "C_over_R": float(C[m].sum() / R[m].sum()),
                       "growth_per_rcf_step": float(lnE[m].sum() / R[m].sum()),
                       "growth_per_chak_step": float(lnE[m].sum() / C[m].sum())})
        k += 1
    if pooled and pooled[-1]["X"] < upto:
        pooled.append({"X": int(upto), "C_over_R": float(C.sum() / R.sum()),
                       "growth_per_rcf_step": float(lnE.sum() / R.sum()),
                       "growth_per_chak_step": float(lnE.sum() / C.sum())})
    out["pooled"] = pooled
    # L2: extremes of the per-period ratio
    rho = (l - np.where(l % 2 == 0, S, S // 2)) / l
    long_ = l >= 50
    out["rho_min_long"] = float(rho[long_].min()); out["rho_max_long"] = float(rho[long_].max())
    out["count_rho_half"] = int((rho == 0.5).sum())
    out["first_rho_half_long"] = [int(x) for x in d[long_ & (rho == 0.5)][:8]]
    # L3: Bhaskara stop for primes
    isP = _primes(int(d.max()))[d]
    st = C - 1
    cls = {}
    for r in (1, 3, 5, 7):
        m = isP & (d % 8 == r) & (d > 7)
        mid = (2 * B[m] == st[m] - 1)
        cls[str(r)] = {"n": int(m.sum()), "midpoint": int(mid.sum())}
        if r == 5:
            e = ~mid
            cls[str(r)]["early"] = int(e.sum())
            cls[str(r)]["early_fraction"] = float(e.mean())
            cls[str(r)]["early_B_over_steps"] = float(B[m][e].sum() / st[m][e].sum())
    out["bhaskara_primes"] = cls
    Bc = np.where(B < 0, 0, B)
    pm = isP & (d > 7)
    out["bhaskara_over_pure"] = {"primes": float(Bc[pm].sum() / st[pm].sum()),
                                 "composites": float(Bc[~isP].sum() / np.maximum(st[~isP], 1).sum())}
    out["bhaskara_over_rcf"] = {"primes": float(Bc[pm].sum() / R[pm].sum()),
                                "composites": float(Bc[~isP].sum() / R[~isP].sum())}
    return out


def figures(T, res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#888888"
    d, l, S, C, B = T["d"], T["l"], T["S"], T["C"], T["B"]
    R = np.where(l % 2 == 0, l, 2 * l)
    files = []

    # k01: cumulative pooled ratio vs X
    order = np.argsort(d)
    cs = np.cumsum(C[order]); rs = np.cumsum(R[order])
    idx = np.unique(np.geomspace(100, d.size - 1, 400).astype(int))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(d[order][idx], cs[idx] / rs[idx], color=BLUE, lw=1.6, label="chakravala steps / RCF steps, all d ≤ X")
    ax.axhline(TAU, color=ORANGE, ls="--", lw=1.2, label=f"log₂ φ = {TAU:.7f}")
    ax.set_xscale("log"); ax.set_xlabel("X"); ax.set_ylabel("pooled ratio")
    ax.set_ylim(TAU - 0.004, TAU + 0.006); ax.legend(frameon=False)
    ax.set_title("Chakravala needs 69.42% of the continued-fraction steps")
    fig.tight_layout(); p = os.path.join(out, "k01_ratio.png"); fig.savefig(p, dpi=160); plt.close(fig); files.append(p)

    # k02: per-d ratio against period length
    rho = (l - np.where(l % 2 == 0, S, S // 2)) / l
    rng = np.random.default_rng(0)
    pick = rng.choice(d.size, size=min(60000, d.size), replace=False)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.scatter(l[pick], rho[pick], s=1, color=BLUE, alpha=0.25, lw=0)
    ax.axhline(TAU, color=ORANGE, ls="--", lw=1.2, label="log₂ φ")
    ax.axhline(0.5, color=RED, lw=0.8, label="floor 1/2 (every run of 1s odd)")
    ax.axhline(1.0, color=GREEN, lw=0.8, label="ceiling 1 (no 1s in the period)")
    ax.set_xscale("log"); ax.set_xlabel("RCF period length l"); ax.set_ylabel("chakravala / RCF, one d")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("Each d sits between 1/2 and 1; long periods squeeze onto log₂ φ")
    fig.tight_layout(); p = os.path.join(out, "k02_spread.png"); fig.savefig(p, dpi=160); plt.close(fig); files.append(p)

    # k03: Bhaskara stop position for primes by class mod 8
    isP = _primes(int(d.max()))[d]
    st = C - 1
    fig, axs = plt.subplots(1, 4, figsize=(9, 2.8), sharey=True)
    for ax, r, col in zip(axs, (1, 3, 5, 7), (BLUE, GREEN, ORANGE, BLUE)):
        m = isP & (d % 8 == r) & (st >= 12)
        ax.hist(B[m] / st[m], bins=np.linspace(0, 0.6, 61), color=col)
        ax.set_title(f"p ≡ {r} (mod 8)"); ax.set_xlabel("stop / full cycle")
    axs[0].set_ylabel("primes")
    fig.suptitle("Where Bhaskara's shortcut fires: exactly half way, or near one sixth")
    fig.tight_layout(); p = os.path.join(out, "k03_bhaskara.png"); fig.savefig(p, dpi=160); plt.close(fig); files.append(p)

    # k04: growth per step
    P = res["pooled"]
    X = [q["X"] for q in P]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(X, [q["growth_per_chak_step"] for q in P], "o-", color=BLUE, label="per chakravala step")
    ax.plot(X, [q["growth_per_rcf_step"] for q in P], "o-", color=GREY, label="per RCF step")
    ax.axhline(LEVY_NSCF, color=BLUE, ls="--", lw=1, label="π²/(12 ln φ) = 1.7092")
    ax.axhline(LEVY_RCF, color=GREY, ls="--", lw=1, label="π²/(12 ln 2) = 1.1866")
    ax.set_xscale("log"); ax.set_xlabel("X (all d ≤ X)"); ax.set_ylabel("ln(x + y√d) per step")
    ax.legend(frameon=False, fontsize=8); ax.set_title("How much the solution grows per step")
    fig.tight_layout(); p = os.path.join(out, "k04_growth.png"); fig.savefig(p, dpi=160); plt.close(fig); files.append(p)
    return files


def example_61():
    """Bhaskara's own example d = 61 laid next to the RCF."""
    x, y, steps, rows = chakravala(61, trace=True)
    q = rcf(61)
    xb, yb, B = bhaskara(61)
    return {"d": 61, "x": str(x), "y": str(y), "chakravala_rows": [[str(a), str(b), k, m] for a, b, k, m in rows],
            "rcf_period": q, "rcf_steps": rcf_solution(61)[2], "chakravala_triples": len(rows),
            "bhaskara_steps_before_compose": B, "bhaskara_solution_matches": (xb, yb) == (x, y)}


def run(out="chakravala", upto=10 ** 7, quick=False):
    if quick:
        upto = 10 ** 5
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    T = scan(2, int(upto) + 1)
    res = analyse(T, upto)
    # exact big-integer cross-checks on a prefix: same solution three ways
    lim = 3000 if quick else 20000
    bad = []
    for dd in range(2, lim):
        if math.isqrt(dd) ** 2 == dd:
            continue
        x, y, _, _ = chakravala(dd)
        xr, yr, _ = rcf_solution(dd)
        xb, yb, _ = bhaskara(dd)
        if not ((x, y) == (xr, yr) == (xb, yb)):
            bad.append(dd)
    res["bigint_check"] = {"upto": lim, "mismatches": bad}
    res["example_61"] = example_61()
    res["variants"] = variants(5000 if quick else 20000, cap=20000)
    res["general_compose"] = general_study(20000 if quick else 200000)
    res["fluctuations"] = fluctuations(T)
    res["gauss_sigma2"] = gauss_sigma2(samples=10 if quick else 120, bits=20000 if quick else 60000)
    res["seconds"] = round(time.time() - t0, 1)
    res["figures"] = [os.path.basename(f) for f in figures(T, res, out)]
    with open(os.path.join(out, "chakravala.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


# ------------------------------------------------------------------ every variant of the cyclic step
RULES = {0: "nearest square, ties to larger m (Bhaskara)", 1: "nearest square, ties to smaller m",
         2: "largest m below sqrt d (gives the RCF)", 3: "smallest m above sqrt d (ceiling rule)",
         4: "nearest square but never repeat m (anti-backtrack)", 5: "random of the two neighbours"}
STARTS = {0: "a = nearest integer to sqrt d", 1: "a = floor(sqrt d)", 2: "a = ceil(sqrt d)"}
STOPS = {0: "k = 1 only (pure)", 1: "k = +-1 (square at -1)", 2: "k in {-1, +-2}", 3: "k in {-1, +-2, +-4} (Bhaskara)"}


def _variant_kernel():
    import numba as nb

    @nb.njit(cache=True)
    def hit(k, stop):
        if k == 1:
            return True
        if stop >= 1 and k == -1:
            return True
        if stop >= 2 and (k == 2 or k == -2):
            return True
        if stop >= 3 and (k == 4 or k == -4):
            return True
        return False

    @nb.njit(cache=True)
    def one(d, rule, start, cap, seed):
        s = np.int64(math.sqrt(d))
        while s * s > d:
            s -= 1
        while (s + 1) * (s + 1) <= d:
            s += 1
        if s * s == d:
            return -2, -2, -2, -2
        if start == 0:
            a = s if d - s * s <= (s + 1) * (s + 1) - d else s + 1
        elif start == 1:
            a = s
        else:
            a = s + 1
        mp = a; k = a * a - d; steps = 0
        first = np.full(4, -1, np.int64)
        for st in range(4):
            if hit(k, st):
                first[st] = 0
        x = np.uint64(seed * 2654435761 + d)
        while k != 1 and steps < cap:
            K = k if k > 0 else -k
            r = (-mp) % K
            m1 = s - ((s - r) % K)
            m2 = m1 + K
            if rule == 2:
                m = m1 if m1 > 0 else m2
            elif rule == 3:
                m = m2
            elif rule == 5:
                x ^= x << np.uint64(13); x ^= x >> np.uint64(7); x ^= x << np.uint64(17)
                m = m1 if (m1 > 0 and (x & np.uint64(1)) == 0) else m2
            else:
                if m1 <= 0:
                    m = m2
                else:
                    e1 = d - m1 * m1; e2 = m2 * m2 - d
                    if e1 < e2:
                        m = m1
                    elif e2 < e1:
                        m = m2
                    else:
                        m = m2 if rule != 1 else m1
                    if rule == 4 and m == mp:
                        m = m2 if m == m1 else (m1 if m1 > 0 else m2 + K)
            k = (m * m - d) // k
            mp = m
            steps += 1
            for st in range(4):
                if first[st] < 0 and hit(k, st):
                    first[st] = steps
        if k != 1:
            return -1, -1, -1, -1
        return first[0], first[1], first[2], first[3]

    @nb.njit(cache=True, parallel=True)
    def run(lo, hi, rule, start, cap, seed):
        n = hi - lo
        F = np.zeros((n, 4), np.int64)
        for i in nb.prange(n):
            a0, a1, a2, a3 = one(lo + i, rule, start, cap, seed)
            F[i, 0] = a0; F[i, 1] = a1; F[i, 2] = a2; F[i, 3] = a3
        return F

    return run


def variants(upto=10 ** 6, cap=200000):
    """Pooled steps of every (step rule, start, stop rule) combination, relative to the plain RCF."""
    run_ = _variant_kernel()
    T = scan(2, upto + 1)
    d = T["d"]; l = T["l"]
    R = np.where(l % 2 == 0, l, 2 * l)
    isP = _primes(upto)[d]
    rows = []
    for rule in RULES:
        for start in STARTS:
            F = run_(np.int64(2), np.int64(upto + 1), rule, start, cap, 1)
            F = F[F[:, 0] != -2]
            fail = int((F[:, 0] == -1).sum())
            ok = F[:, 0] >= 0
            for stop in STOPS:
                if ok.sum() == 0:
                    rows.append({"upto": upto, "rule": rule, "rule_name": RULES[rule], "start": start,
                                 "start_name": STARTS[start], "stop": stop, "stop_name": STOPS[stop],
                                 "nonterminating": fail, "ratio_all": None})
                    continue
                steps = F[:, stop] + 1      # count triples, as C does
                rows.append({"upto": upto, "rule": rule, "rule_name": RULES[rule], "start": start, "start_name": STARTS[start],
                             "stop": stop, "stop_name": STOPS[stop], "nonterminating": fail,
                             "ratio_all": float(steps[ok].sum() / R[ok].sum()),
                             "ratio_primes": float(steps[ok & isP].sum() / R[ok & isP].sum()),
                             "ratio_composites": float(steps[ok & ~isP].sum() / R[ok & ~isP].sum())})
    # RCF with its own shortcuts (Q_n in {1}, {1 at odd}, {1,2}, {1,2,4}) for a fair comparison
    rows.append(_rcf_shortcuts(upto, R, isP))
    return rows


def _rcf_shortcuts(upto, R, isP):
    import numba as nb

    @nb.njit(cache=True, parallel=True)
    def rcfq(lo, hi):
        n = hi - lo
        F = np.full((n, 4), -2, np.int64)
        for i in nb.prange(n):
            d = lo + i
            s = np.int64(math.sqrt(d))
            while s * s > d:
                s -= 1
            while (s + 1) * (s + 1) <= d:
                s += 1
            if s * s == d:
                continue
            P = np.int64(0); Q = np.int64(1); a = s; j = 0
            f = np.full(4, -1, np.int64)
            while f[0] < 0:
                P = a * Q - P
                Q = (d - P * P) // Q
                a = (s + P) // Q
                j += 1
                sign = 1 if j % 2 == 0 else -1     # p_{j-1}^2 - d q_{j-1}^2 = (-1)^j Q_j
                k = sign * Q
                if k == 1 and f[0] < 0:
                    f[0] = j
                if f[1] < 0 and (k == 1 or k == -1):
                    f[1] = j
                if f[2] < 0 and (k == 1 or k == -1 or Q == 2):
                    f[2] = j
                if f[3] < 0 and (k == 1 or k == -1 or Q == 2 or Q == 4):
                    f[3] = j
            for t in range(4):
                F[i, t] = f[t]
        return F

    F = rcfq(np.int64(2), np.int64(upto + 1))
    F = F[F[:, 0] != -2]
    assert (F[:, 0] == R).all()
    out = {"rule": "rcf", "rule_name": "plain RCF with the same stop rules", "stops": {}}
    for t in range(4):
        out["stops"][STOPS[t]] = {"ratio_all": float(F[:, t].sum() / R.sum()),
                                  "ratio_primes": float(F[isP, t].sum() / R[isP].sum()),
                                  "ratio_composites": float(F[~isP, t].sum() / R[~isP].sum())}
    return out


def general_compose(d):
    """Bhaskara's idea pushed to every k: stop at the first triple where (a + b sqrt d)^2 / |k| is integral.

    That element has norm 1, so it is a power of the fundamental unit; returns (x, y, steps before
    composing, k at the stop).
    """
    s = math.isqrt(d)
    a = s if d - s * s <= (s + 1) ** 2 - d else s + 1
    b, k, mp, steps = 1, a * a - d, a, 0
    while True:
        K = abs(k)
        if K == 1 or ((a * a + d * b * b) % K == 0 and (2 * a * b) % K == 0):
            x, y = (a * a + d * b * b) // K, (2 * a * b) // K
            if K == 1 and k == 1:
                x, y = a, b
            if x * x - d * y * y == -1:
                x, y = x * x + d * y * y, 2 * x * y
            return x, y, steps, k
        r = (-mp) % K
        m1 = s - ((s - r) % K)
        m2 = m1 + K
        m = m2 if m1 <= 0 else (m1 if d - m1 * m1 < m2 * m2 - d else m2)
        a, b = (a * m + d * b) // K, (a + b * m) // K
        k = (m * m - d) // k
        mp = m
        steps += 1


def general_study(upto=10 ** 5):
    T = scan(2, upto + 1)
    d, l, C = T["d"], T["l"], T["C"]
    R = np.where(l % 2 == 0, l, 2 * l)
    isP = _primes(upto)[d]
    G = np.zeros(d.size, np.int64); wrong = 0; mid = 0
    for i, dd in enumerate(d):
        x, y, g, k = general_compose(int(dd))
        xr, yr, _, _ = chakravala(int(dd))
        if (x, y) != (xr, yr):
            wrong += 1
        G[i] = g
        mid += int(2 * g == C[i] - 2 or 2 * g == C[i] - 1 or 2 * g == C[i] - 3)
    return {"upto": upto, "wrong_solution": wrong, "stops_within_one_of_middle": mid, "n": int(d.size),
            "steps_over_rcf_all": float(G.sum() / R.sum()), "steps_over_rcf_primes": float(G[isP].sum() / R[isP].sum()),
            "steps_over_pure_chakravala": float(G.sum() / (C - 1).clip(1).sum())}


def fluctuations(T):
    """How much S (quotients saved) scatters at a given period length, vs a Gauss-measure model."""
    l = T["l"]; S = np.where(l % 2 == 0, T["S"], T["S"] // 2)
    rows = []
    lo = 20
    while lo < l.max():
        hi = int(lo * 1.25)
        m = (l >= lo) & (l < hi)
        if m.sum() > 200:
            c = np.polyfit(l[m], S[m], 1)
            r = S[m] - np.polyval(c, l[m])
            rows.append({"l_from": lo, "l_to": hi, "n": int(m.sum()),
                         "offset": float((S[m] - (1 - TAU) * l[m]).mean()),
                         "sd_over_sqrt_l": float(r.std() / math.sqrt(l[m].mean()))})
        lo = hi
    return rows


def gauss_sigma2(samples=120, bits=60000, lags=20, seed=0):
    """Variance per quotient of the saving count for Gauss-typical reals (random rationals with huge denominators)."""
    import random
    rnd = random.Random(seed)
    tot_w = 0; acc = np.zeros(lags + 1); mean_acc = 0.0
    for _ in range(samples):
        q = rnd.getrandbits(bits) | 1; p = rnd.randrange(q)
        ds = []
        while p:
            a, r = divmod(q, p); ds.append(a); q, p = p, r
        ds = ds[5:-5]
        run = 0; inc = []
        for a in ds:
            if a == 1:
                run += 1; inc.append(0)
            else:
                inc.append((run + 1) // 2); run = 0
        x = np.array(inc, float); mean_acc += x.sum(); x -= 1 - TAU
        g = np.array([(x[:x.size - k] * x[k:]).mean() for k in range(lags + 1)])
        acc += g * x.size; tot_w += x.size
    g = acc / tot_w
    return {"mean_saving_per_quotient": mean_acc / tot_w, "one_minus_tau": 1 - TAU,
            "sigma2": float(g[0] + 2 * g[1:].sum()), "quotients": int(tot_w)}
