"""Clay Millennium study: P vs NP, seen through random 3-SAT and factoring.

This module does NOT attack P vs NP. It makes honest, reproducible
measurements of the phenomena people point to when they explain why NP-complete
problems look hard, with every number labelled:

  Proven        a published theorem
  Exact         computed here with no error (e.g. brute-force solution counts)
  Empirical     measured on a seeded random sample, with the sample size stated
  Reproduction  our measurement of a known published result
  Open          nobody knows

Figures (``run(out)`` writes s01-s08 and ``clay_sat.json``):

  s01  random 3-SAT: P(satisfiable) against clause density alpha, n = 25..200
  s02  finite-size scaling collapse of s01 (fit alpha_c and nu)
  s03  easy-hard-easy: median solver work against alpha
  s04  how the work grows with n: at the threshold vs far from it
  s05  entropy of solutions (exact counts, n <= 24) against the annealed bound
  s06  per instance at alpha = 4.2: fewer solutions <-> more solver work?
  s07  factoring as SAT: semiprimes vs primes vs numbers with a factor 3
  s08  the transition sharpens like n^(-1/nu): an "emergence scale"

All randomness is seeded; solver work is counted in conflicts (deterministic
for a fixed formula), never in wall-clock seconds, except where stated.
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import json
import math
import time

import numpy as np
from numba import njit

from .explained import BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED, _plt, _finish, _note

ALPHA_C = 4.26675          # Mertens, Mezard, Zecchina (2006), 1RSB cavity
ALPHA_ANNEALED = math.log(2) / -math.log(7 / 8)   # 5.191: first-moment bound
SOLVER = "minisat22"
SEED = 20261207
NCOL = {25: BLUE, 50: AQUA, 100: ORANGE, 200: RED}


# --------------------------------------------------------------------------
# random 3-SAT instances and the solver
# --------------------------------------------------------------------------

def random_3sat(n, m, rng):
    """m clauses, each on 3 distinct variables of n, random signs (DIMACS ints)."""
    v = rng.integers(0, n, size=(m, 3))
    bad = (v[:, 0] == v[:, 1]) | (v[:, 0] == v[:, 2]) | (v[:, 1] == v[:, 2])
    while bad.any():
        v[bad] = rng.integers(0, n, size=(int(bad.sum()), 3))
        bad = (v[:, 0] == v[:, 1]) | (v[:, 0] == v[:, 2]) | (v[:, 1] == v[:, 2])
    s = rng.integers(0, 2, size=(m, 3)) * 2 - 1
    return (v + 1) * s


def solve(clauses, budget=None):
    """Return (sat, conflicts, decisions) with MiniSat 2.2 via python-sat.
    sat is None if a conflict budget was given and exhausted."""
    from pysat.solvers import Solver
    cl = clauses.tolist() if isinstance(clauses, np.ndarray) else clauses
    with Solver(name=SOLVER, bootstrap_with=cl) as s:
        if budget is None:
            r = s.solve()
        else:
            s.conf_budget(int(budget))
            r = s.solve_limited()
        st = s.accum_stats()
        model = s.get_model() if r else None
    return r, int(st.get("conflicts", 0)), int(st.get("decisions", 0)), model


# --------------------------------------------------------------------------
# exact solution counting by brute force (bit-parallel, numba)
# --------------------------------------------------------------------------

_PAT = np.array([0xAAAAAAAAAAAAAAAA, 0xCCCCCCCCCCCCCCCC, 0xF0F0F0F0F0F0F0F0,
                 0xFF00FF00FF00FF00, 0xFFFF0000FFFF0000, 0xFFFFFFFF00000000],
                dtype=np.uint64)


@njit(cache=True)
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True)
def count_solutions(n, clauses, pat):
    """Exact #SAT of a CNF (DIMACS literals, n >= 6 variables) by checking all
    2^n assignments, 64 at a time. Assignment index a sets variable i to bit i of a."""
    W = 1 << (n - 6)
    m = clauses.shape[0]
    k = clauses.shape[1]
    ones = np.uint64(0xFFFFFFFFFFFFFFFF)
    zero = np.uint64(0)
    total = 0
    for w in range(W):
        acc = ones
        for c in range(m):
            cl = zero
            for t in range(k):
                lit = clauses[c, t]
                if lit == 0:
                    continue
                v = abs(lit) - 1
                if v < 6:
                    tab = pat[v]
                else:
                    tab = ones if (w >> (v - 6)) & 1 else zero
                if lit < 0:
                    tab = ~tab
                cl |= tab
            acc &= cl
            if acc == zero:
                break
        total += _popcount(acc)
    return total


def n_solutions(n, clauses):
    cl = np.asarray(clauses, dtype=np.int64)
    if cl.ndim == 1:
        cl = cl.reshape(1, -1)
    return int(count_solutions(int(n), cl, _PAT))


# --------------------------------------------------------------------------
# factoring as SAT: array multiplier + Tseitin encoding
# --------------------------------------------------------------------------

class _CNF:
    def __init__(self):
        self.nv = 0
        self.cl = []

    def new(self):
        self.nv += 1
        return self.nv

    def AND(self, x, y):
        if x is None or y is None:
            return None
        z = self.new()
        self.cl += [[-z, x], [-z, y], [z, -x, -y]]
        return z

    def XOR(self, x, y):
        if x is None:
            return y
        if y is None:
            return x
        z = self.new()
        self.cl += [[-z, x, y], [-z, -x, -y], [z, -x, y], [z, x, -y]]
        return z

    def add3(self, x, y, w):
        """Full adder on literals (None = constant 0). Returns (sum, carry)."""
        ins = [t for t in (x, y, w) if t is not None]
        if not ins:
            return None, None
        if len(ins) == 1:
            return ins[0], None
        if len(ins) == 2:
            return self.XOR(*ins), self.AND(*ins)
        x, y, w = ins
        s, k = self.new(), self.new()
        self.cl += [[-s, x, y, w], [-s, -x, -y, w], [-s, -x, y, -w], [-s, x, -y, -w],
                    [s, -x, -y, -w], [s, x, y, -w], [s, x, -y, w], [s, -x, y, w]]
        self.cl += [[-k, x, y], [-k, x, w], [-k, y, w], [k, -x, -y], [k, -x, -w], [k, -y, -w]]
        return s, k


def factor_cnf(N):
    """CNF that is satisfiable iff N = p*q with p, q >= 2.

    p has ceil(L/2) bits, q has L-1 bits (L = bit length of N). This is complete:
    if N is composite its smallest factor p <= sqrt(N) < 2^ceil(L/2) and
    q = N/p <= N/2 < 2^(L-1). So for a prime N the CNF is UNSAT, and a SAT
    solver that says UNSAT has proved N prime. Returns (clauses, p_vars, q_vars).
    """
    L = N.bit_length()
    la, lb = (L + 1) // 2, L - 1
    c = _CNF()
    a = [c.new() for _ in range(la)]
    b = [c.new() for _ in range(lb)]
    W = la + lb
    acc = [None] * W
    for i in range(la):
        row = [None] * W
        for j in range(lb):
            row[i + j] = c.AND(a[i], b[j])
        carry, new = None, [None] * W
        for k in range(W):
            new[k], carry = c.add3(acc[k], row[k], carry)
        if carry is not None:
            c.cl.append([-carry])
        acc = new
    for k in range(W):
        bit = (N >> k) & 1
        if acc[k] is None:
            if bit:          # impossible: force UNSAT
                z = c.new()
                c.cl += [[z], [-z]]
        else:
            c.cl.append([acc[k] if bit else -acc[k]])
    c.cl.append(a[1:])       # p != 1 (and p != 0)
    c.cl.append(b[1:])       # q != 1
    return c.cl, a, b


def sat_factor(N, budget=None):
    """Factor N with the SAT solver. Returns dict(sat, p, q, conflicts, seconds, vars, clauses)."""
    cl, a, b = factor_cnf(N)
    t = time.perf_counter()
    r, conf, dec, model = solve(cl, budget)
    dt = time.perf_counter() - t
    p = q = None
    if r:
        pos = set(x for x in model if x > 0)
        p = sum(1 << i for i, v in enumerate(a) if v in pos)
        q = sum(1 << i for i, v in enumerate(b) if v in pos)
        assert p * q == N and p > 1 and q > 1
    nv = max(abs(x) for c in cl for x in c)
    return dict(sat=r, p=p, q=q, conflicts=conf, decisions=dec, seconds=dt, vars=nv, clauses=len(cl))


# --------------------------------------------------------------------------
# small number theory helpers (deterministic Miller-Rabin, seeded prime draws)
# --------------------------------------------------------------------------

def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):   # deterministic below 3.18e23 (Sorenson-Webster 2017)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rand_prime(bits, rng):
    while True:
        x = int(rng.integers(1 << (bits - 1), 1 << bits)) | 1
        if is_prime(x):
            return x


def number_classes(L, rng):
    """One L-bit semiprime with balanced factors, one L-bit prime, one L-bit 3*prime."""
    h = L // 2
    while True:
        p, q = rand_prime(h, rng), rand_prime(L - h, rng)
        if p != q and (p * q).bit_length() == L:
            semi = p * q
            break
    prime = rand_prime(L, rng)
    while True:
        r = rand_prime(L - 1, rng)
        if (3 * r).bit_length() == L:
            three = 3 * r
            break
    return semi, prime, three


# --------------------------------------------------------------------------
# fits
# --------------------------------------------------------------------------

def _logistic(a, a50, w):
    return 1.0 / (1.0 + np.exp((a - a50) / w))


def fit_crossing(alphas, psat, ninst):
    """Logistic fit P = 1/(1+exp((alpha-a50)/w)); returns a50, w, width(90%->10%)."""
    from scipy.optimize import curve_fit
    sig = np.sqrt(np.clip(psat * (1 - psat), 0.25 / ninst, None) / ninst)
    (a50, w), cov = curve_fit(_logistic, alphas, psat, p0=(4.25, 0.2), sigma=sig, maxfev=20000)
    return float(a50), float(abs(w)), float(2 * math.log(9) * abs(w)), [float(x) for x in np.sqrt(np.diag(cov))]


def fit_collapse(data, ns):
    """Global fit P(alpha,n) = 1/(1+exp(n^(1/nu) (alpha-ac)/ac / w0)). Returns ac, nu, w0, rms."""
    from scipy.optimize import least_squares
    A, Nn, P, S = [], [], [], []
    for n in ns:
        d = data[n]
        A += list(d["alpha"])
        Nn += [n] * len(d["alpha"])
        P += list(d["psat"])
        S += list(np.sqrt(np.clip(np.array(d["psat"]) * (1 - np.array(d["psat"])), 0.25 / d["inst"], None) / d["inst"]))
    A, Nn, P, S = map(np.array, (A, Nn, P, S))

    def res(th):
        ac, nu, w0 = th
        x = (A - ac) / ac * Nn ** (1 / nu)
        return (1 / (1 + np.exp(x / w0)) - P) / S

    r = least_squares(res, x0=(4.2, 1.5, 0.5), bounds=([3.5, 0.5, 0.01], [5.0, 5.0, 10.0]))
    J = r.jac
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, (r.fun ** 2).sum() / (len(P) - 3))
        err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.full(3, np.nan)
    chi2 = float((r.fun ** 2).sum() / (len(P) - 3))
    return dict(alpha_c=float(r.x[0]), nu=float(r.x[1]), w0=float(r.x[2]),
                alpha_c_err=float(err[0]), nu_err=float(err[1]), chi2_per_dof=chi2)


def fit_collapse_centred(data, ns, centres):
    """Collapse with each size centred on its own 50% point: P = 1/(1+exp(n^(1/nu) (alpha-a50(n))/a50(n) / w0))."""
    from scipy.optimize import least_squares
    A, Nn, C0, P, S = [], [], [], [], []
    for n in ns:
        d = data[n]
        p = np.array(d["psat"])
        A += list(d["alpha"]); Nn += [n] * len(p); C0 += [centres[n]] * len(p); P += list(p)
        S += list(np.sqrt(np.clip(p * (1 - p), 0.25 / d["inst"], None) / d["inst"]))
    A, Nn, C0, P, S = map(np.array, (A, Nn, C0, P, S))

    def res(th):
        nu, w0 = th
        return (1 / (1 + np.exp((A - C0) / C0 * Nn ** (1 / nu) / w0)) - P) / S

    r = least_squares(res, x0=(1.5, 0.5), bounds=([0.5, 0.01], [5.0, 10.0]))
    cov = np.linalg.inv(r.jac.T @ r.jac) * max(1.0, (r.fun ** 2).sum() / (len(P) - 2))
    return dict(nu=float(r.x[0]), w0=float(r.x[1]), nu_err=float(np.sqrt(cov[0, 0])),
                chi2_per_dof=float((r.fun ** 2).sum() / (len(P) - 2)))


def fit_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    ss = ((y - yhat) ** 2).sum()
    r2 = 1 - ss / max(((y - y.mean()) ** 2).sum(), 1e-300)
    se = math.sqrt(ss / max(len(x) - 2, 1) / max(((x - x.mean()) ** 2).sum(), 1e-300))
    return float(coef[0]), float(coef[1]), float(r2), float(se)


# --------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------

def exp_transition(quick, log):
    ns = [25, 50, 100, 200]
    alphas = np.round(np.arange(3.0, 6.01, 0.1), 2) if not quick else np.round(np.arange(3.0, 6.01, 0.25), 2)
    inst = {25: 400, 50: 400, 100: 300, 200: 200} if not quick else {25: 60, 50: 60, 100: 40, 200: 10}
    data = {}
    for n in ns:
        t = time.time()
        if quick and n == 200:
            al = alphas[(alphas >= 3.75) & (alphas <= 5.0)]
        else:
            al = alphas
        ps, med_conf, q25, q75, med_dec = [], [], [], [], []
        for k, a in enumerate(al):
            rng = np.random.default_rng([SEED, 1, n, int(round(a * 100))])
            m = int(round(a * n))
            sat, conf, dec = [], [], []
            for _ in range(inst[n]):
                r, c, d, _m = solve(random_3sat(n, m, rng))
                sat.append(bool(r))
                conf.append(c)
                dec.append(d)
            ps.append(float(np.mean(sat)))
            med_conf.append(float(np.median(conf)))
            q25.append(float(np.percentile(conf, 25)))
            q75.append(float(np.percentile(conf, 75)))
            med_dec.append(float(np.median(dec)))
        data[n] = dict(alpha=[float(x) for x in al], psat=ps, conf_med=med_conf, conf_q25=q25,
                       conf_q75=q75, dec_med=med_dec, inst=inst[n])
        log(f"  transition n={n}: {time.time() - t:.1f}s")
    return data


def exp_growth(quick, log):
    ns = [25, 50, 75, 100, 125, 150, 175, 200] if not quick else [25, 50, 75, 100, 125]
    al = [3.0, 3.5, 4.26, 5.0, 6.0]
    inst = 60 if not quick else 12
    out = {}
    for a in al:
        rows = []
        for n in ns:
            rng = np.random.default_rng([SEED, 2, n, int(round(a * 100))])
            m = int(round(a * n))
            conf, dec = [], []
            for _ in range(inst):
                _r, c, d, _m = solve(random_3sat(n, m, rng))
                conf.append(c)
                dec.append(d)
            rows.append(dict(n=n, conf_med=float(np.median(conf)), dec_med=float(np.median(dec))))
        out[str(a)] = rows
    log("  growth done")
    return dict(ns=ns, alphas=al, inst=inst, rows=out)


def exp_entropy(quick, log):
    ns = [12, 16, 20, 24] if not quick else [12, 16, 20]
    al = np.round(np.arange(0.5, 6.01, 0.25), 2)
    inst = {12: 200, 16: 200, 20: 100, 24: 60} if not quick else {12: 40, 16: 40, 20: 20}
    res = {}
    for n in ns:
        t = time.time()
        rows = []
        for a in al:
            rng = np.random.default_rng([SEED, 3, n, int(round(a * 100))])
            m = int(round(a * n))
            counts = [n_solutions(n, random_3sat(n, m, rng)) for _ in range(inst[n])]
            counts = np.array(counts, dtype=float)
            sat = counts > 0
            rows.append(dict(
                alpha=float(a), m=m, psat=float(sat.mean()),
                mean_count=float(counts.mean()),
                expected_count=float(2.0 ** n * (7 / 8) ** m),
                s_quenched_sat=float(np.mean(np.log(counts[sat])) / n) if sat.any() else None,
                s_annealed_emp=float(math.log(counts.mean()) / n) if counts.mean() > 0 else None,
            ))
        res[n] = dict(rows=rows, inst=inst[n])
        log(f"  entropy n={n}: {time.time() - t:.1f}s")
    return res


def exp_scatter(quick, log):
    n = 24 if not quick else 20
    a = 4.2
    inst = 400 if not quick else 80
    reps = 5
    rng = np.random.default_rng([SEED, 4, n])
    m = int(round(a * n))
    pts = []
    for _ in range(inst):
        cl = random_3sat(n, m, rng)
        cnt = n_solutions(n, cl)
        costs = []
        for _r in range(reps):     # average over random relabelings of the variables
            perm = rng.permutation(n) + 1
            flip = rng.integers(0, 2, n) * 2 - 1
            cl2 = np.sign(cl) * perm[np.abs(cl) - 1] * flip[np.abs(cl) - 1]
            costs.append(solve(cl2)[1])
        pts.append((cnt, float(np.mean(costs))))
    cnt = np.array([p[0] for p in pts], float)
    cost = np.array([p[1] for p in pts], float)
    from scipy.stats import spearmanr
    sat = cnt > 0
    rho, pv = spearmanr(np.log(cnt[sat]), np.log1p(cost[sat]))
    log("  scatter done")
    return dict(n=n, alpha=a, inst=inst, reps=reps, counts=cnt.tolist(), cost=cost.tolist(),
                spearman_sat=float(rho), spearman_p=float(pv),
                median_cost_sat=float(np.median(cost[sat])), median_cost_unsat=float(np.median(cost[~sat])) if (~sat).any() else None,
                frac_sat=float(sat.mean()))


def exp_factoring(quick, log):
    Ls = list(range(8, 35, 2)) if not quick else list(range(8, 23, 2))
    K = 5 if not quick else 3
    rng = np.random.default_rng([SEED, 5])
    rows = []
    for L in Ls:
        t = time.time()
        rec = dict(L=L, semi=[], prime=[], three=[], semi_s=[], prime_s=[], three_s=[],
                   semi_d=[], prime_d=[], three_d=[], examples={})
        for _ in range(K):
            nums = number_classes(L, rng)
            for key, N in zip(("semi", "prime", "three"), nums):
                r = sat_factor(N)
                assert (r["sat"] is True) == (key != "prime")
                rec[key].append(r["conflicts"])
                rec[key + "_s"].append(r["seconds"])
                rec[key + "_d"].append(r["decisions"])
                rec["examples"].setdefault(key, dict(N=N, p=r["p"], q=r["q"], vars=r["vars"], clauses=r["clauses"]))
        # time for a classical primality test on the same primes (Miller-Rabin)
        rows.append(rec)
        log(f"  factoring L={L}: {time.time() - t:.1f}s")
    return dict(Ls=Ls, K=K, rows=rows)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

def _plain(ax, which):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fmt = FuncFormatter(lambda v, _p: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    for w in which:
        axis = ax.xaxis if w == "x" else ax.yaxis
        axis.set_major_formatter(fmt)
        axis.set_minor_formatter(NullFormatter())


def s01_transition(path, T, fits):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=110)
    for n, d in T.items():
        ax.plot(d["alpha"], d["psat"], "o-", color=NCOL[n], ms=4, lw=1.8,
                label=f"n = {n} variables ({d['inst']} formulas per point)")
    ax.axvline(ALPHA_C, color=INK, ls="--", lw=1.2)
    ax.text(ALPHA_C + 0.04, 0.93, f"theory for n → ∞:\nα_c = {ALPHA_C:.3f}\n(Mertens–Mézard–Zecchina 2006)",
            color=INK, fontsize=11, va="top")
    ax.axhline(0.5, color=FAINT, lw=1)
    ax.set_xlabel("clause density α = clauses ÷ variables  (more rules per switch →)")
    ax.set_ylabel("share of random formulas that can be satisfied")
    ax.set_title("Random 3-SAT: a sudden switch from 'almost always solvable' to 'almost never'")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="lower left")
    w25, w200 = fits["per_n"][25]["width"], fits["per_n"][max(T)]["width"]
    ax.text(5.25, 0.55, f"The switch gets sharper as n grows:\n10%→90% width {w25:.2f} at n = 25,\n"
                        f"{w200:.2f} at n = {max(T)}  (Reproduction, Empirical)",
            color=MUTED, fontsize=11, ha="left")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.1)
    _finish(fig, path)


def s02_collapse(path, T, fits):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=110, gridspec_kw=dict(width_ratios=[1.5, 1]))
    c = fits["collapse"]
    cc = fits["collapse_centred"]
    for n, d in T.items():
        a50 = fits["per_n"][n]["a50"]
        x = (np.array(d["alpha"]) - a50) / a50 * n ** (1 / cc["nu"])
        a1.plot(x, d["psat"], "o", color=NCOL[n], ms=4.5, label=f"n = {n}")
    xs = np.linspace(-4, 4, 300)
    a1.plot(xs, 1 / (1 + np.exp(xs / cc["w0"])), color=INK, lw=1.5, label="one master curve")
    a1.set_xlim(-4, 4)
    a1.set_xlabel("rescaled distance from each size's 50% point   (α − α₅₀(n))/α₅₀(n) × n^(1/ν)")
    a1.set_ylabel("share satisfiable")
    a1.set_title("Finite-size scaling: rescaled, all sizes share one curve")
    a1.legend(loc="lower left")
    a1.text(0.4, 0.72, f"best fit: ν = {cc['nu']:.2f} ± {cc['nu_err']:.2f}\n(χ²/dof = {cc['chi2_per_dof']:.1f}; Empirical)\n"
                       f"Kirkpatrick–Selman 1994 found ν ≈ 1.5.\n"
                       f"One fixed centre instead: α_c = {c['alpha_c']:.2f},\nν = {c['nu']:.2f}, χ²/dof = {c['chi2_per_dof']:.1f} (worse)",
            color=INK, fontsize=11)
    ns = sorted(fits["per_n"])
    a50 = [fits["per_n"][n]["a50"] for n in ns]
    e50 = [fits["per_n"][n]["err"][0] for n in ns]
    a2.errorbar(ns, a50, yerr=e50, fmt="o-", color=ORANGE, lw=1.8, capsize=3, label="50% point of each curve")
    a2.axhline(ALPHA_C, color=INK, ls="--", lw=1.2, label=f"α_c = {ALPHA_C} (n → ∞, theory)")
    a2.axhline(c["alpha_c"], color=AQUA, ls=":", lw=1.5, label=f"collapse fit {c['alpha_c']:.3f}")
    a2.set_xscale("log")
    a2.set_xticks(ns)
    a2.set_xticklabels([str(n) for n in ns])
    a2.xaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
    a2.set_xlabel("number of variables n")
    a2.set_ylabel("α where half the formulas are solvable")
    a2.set_title("Where is the threshold?")
    a2.legend(loc="center right", fontsize=10.5)
    d = fits["drift"]
    if d.get("alpha_inf") is not None:
        xs = np.logspace(math.log10(20), math.log10(3000), 100)
        a2.plot(xs, d["alpha_inf"] + d["b"] * xs ** (-d["lam"]), ":", color=ORANGE, lw=1.2)
        a2.set_xlim(18, 3500)
        a2.set_xticks([25, 50, 100, 200, 400, 1000, 3000])
        a2.set_xticklabels(["25", "50", "100", "200", "400", "1000", "3000"])
        a2.text(0.97, 0.74, f"drift fit α_50(n) = α_∞ + b n^(−λ):\nα_∞ = {d['alpha_inf']:.2f}, λ = {d['lam']:.2f}\n(4 points, 3 parameters: rough)",
                transform=a2.transAxes, ha="right", color=ORANGE, fontsize=10.5)
    a2.text(0.97, 0.97, "Small formulas switch later (higher α)\nand drift down towards 4.267 as n grows.",
            transform=a2.transAxes, color=MUTED, fontsize=10.5, va="top", ha="right")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.12, wspace=0.28)
    _finish(fig, path)


def s03_cost(path, T, fits):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=110)
    for n, d in T.items():
        al = np.array(d["alpha"])
        ax.plot(al, np.array(d["conf_med"]) + 1, "o-", color=NCOL[n], ms=3.5, lw=1.8, label=f"n = {n}")
        ax.fill_between(al, np.array(d["conf_q25"]) + 1, np.array(d["conf_q75"]) + 1, color=NCOL[n], alpha=0.15, lw=0)
        pk = fits["peaks"][n]
        ax.plot([pk["alpha"]], [pk["conf"] + 1], "v", color=NCOL[n], ms=11)
    ax.axvline(ALPHA_C, color=INK, ls="--", lw=1.2)
    ax.text(ALPHA_C + 0.04, 1.4, "α_c ≈ 4.267", color=INK, fontsize=11)
    ax.set_yscale("log")
    ax.set_xlabel("clause density α")
    ax.set_ylabel("solver work: median conflicts + 1 (log scale)")
    ax.set_title("Easy – hard – easy: the solver struggles most right at the switch")
    top = max(max(d["conf_q75"]) for d in T.values()) + 1
    ax.set_ylim(0.7, top * 30)
    ax.legend(loc="upper left", title="▼ = peak; band = middle half of formulas", title_fontsize=11, ncol=2)
    n = max(T)
    pk = fits["peaks"][n]
    _note(ax, f"n = {n}: peak at α = {pk['alpha']:.1f},\n{pk['conf']:,.0f} conflicts (median)",
          (pk["alpha"], pk["conf"] + 1), (pk["alpha"] + 0.45, (pk["conf"] + 1) * 4), color=RED, fontsize=11)
    ax.text(0.01, 0.5, "too few rules: a solution\nis easy to stumble on", transform=ax.transAxes, color=MUTED, fontsize=11)
    ax.text(0.99, 0.64, "too many rules: a short\ncontradiction is easy to find", transform=ax.transAxes, color=MUTED,
            fontsize=11, ha="right")
    _plain(ax, "y")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=0.1)
    _finish(fig, path)


def s04_growth(path, G, fits):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=110)
    cols = {"3.0": AQUA, "3.5": BLUE, "4.26": RED, "5.0": ORANGE, "6.0": INK}
    for a, rows in G["rows"].items():
        ns = np.array([r["n"] for r in rows])
        y = np.array([r["conf_med"] for r in rows]) + 1
        f = fits["growth"][a]
        lab = f"α = {a}: ×{math.exp(f['rate'] * 25):.1f} per 25 variables" if a != "3.0" and a != "3.5" else f"α = {a}"
        a1.plot(ns, y, "o-", color=cols[a], lw=1.8, ms=5, label=lab)
        a2.plot(ns, np.array([r["dec_med"] for r in rows]), "o-", color=cols[a], lw=1.8, ms=5, label=f"α = {a}")
    a1.set_yscale("log")
    a1.set_xlabel("number of variables n")
    a1.set_ylabel("median conflicts + 1 (log scale)")
    a1.set_title("At and above the threshold: exponential growth")
    a1.text(0.02, 0.66, "above α_c the solver must prove 'no solution';\nthose proofs also grow exponentially\n(Chvátal–Szemerédi 1988), just more slowly",
            transform=a1.transAxes, ha="left", va="top", color=MUTED, fontsize=10)
    a1.legend(loc="upper left", fontsize=10.5)
    f = fits["growth"]["4.26"]
    a1.text(0.98, 0.04, f"α = 4.26: work ∝ e^({f['rate']:.3f} n),\ndoubles every {math.log(2) / f['rate']:.0f} variables (Empirical)",
            transform=a1.transAxes, ha="right", color=RED, fontsize=11)
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlabel("number of variables n (log scale)")
    a2.set_ylabel("median decisions (log scale)")
    a2.set_title("Below it: straight on log-log = polynomial")
    a2.legend(loc="upper left", fontsize=10.5)
    p = fits["growth"]["3.0"]
    a2.text(0.98, 0.04, f"α = 3.0: decisions ∝ n^{p['power']:.2f}\n(straight line on log-log, Empirical)",
            transform=a2.transAxes, ha="right", color=AQUA, fontsize=11)
    _plain(a1, "y"); _plain(a2, "xy")
    a2.set_xticks([25, 50, 100, 200])
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.12, wspace=0.25)
    _finish(fig, path)


def s05_entropy(path, E, fits):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15.5, 7), dpi=110, gridspec_kw=dict(width_ratios=[1.35, 1]))
    al = np.linspace(0.3, 6.1, 200)
    ann = lambda a: math.log(2) + np.asarray(a) * math.log(7 / 8)
    a1.plot(al, ann(al), color=INK, lw=2, label="average-count bound  ln 2 + α ln(7/8)  (Proven)")
    cols = {12: BLUE, 16: AQUA, 20: ORANGE, 24: RED}
    for n, d in E.items():
        rows = [r for r in d["rows"] if r["s_quenched_sat"] is not None and r["psat"] >= 0.5]
        a1.plot([r["alpha"] for r in rows], [r["s_quenched_sat"] for r in rows], "o-", color=cols[n], ms=4, lw=1.6,
                label=f"typical formula, n = {n}  ({d['inst']} per point)")
        a2.plot([r["alpha"] for r in rows], [ann(r["alpha"]) - r["s_quenched_sat"] for r in rows], "o-",
                color=cols[n], ms=4, lw=1.6, label=f"n = {n}")
    a1.axhline(0, color=FAINT, lw=1)
    for ax in (a1, a2):
        ax.axvline(ALPHA_C, color=MUTED, ls="--", lw=1)
    a1.axvline(ALPHA_ANNEALED, color=MUTED, ls=":", lw=1)
    a1.text(ALPHA_C - 0.05, 0.66, "α_c ≈ 4.27", color=MUTED, ha="right", fontsize=11)
    a1.text(ALPHA_ANNEALED + 0.05, 0.66, f"bound hits 0\nat α = {ALPHA_ANNEALED:.2f}", color=MUTED, fontsize=11)
    a1.set_xlabel("clause density α")
    a1.set_ylabel("entropy per variable  s = (1/n) ln(number of solutions)")
    a1.set_title("How many solutions does a formula have?")
    a1.set_ylim(-0.12, 0.72)
    a1.legend(loc="lower left", fontsize=10)
    a1.text(4.4, 0.58, "Exact counts: all 2ⁿ assignments\nchecked. 'Typical' = average of\nln(count) over solvable formulas,\nshown while ≥ half are solvable.",
            color=MUTED, fontsize=10, va="top")
    e = fits["entropy"]
    nmax = max(e)
    _note(a1, f"at α ≈ 4.25 solvable formulas\nstill have s ≈ {e[nmax]['s_quenched_sat']:.2f}\n(≈ {math.exp(e[nmax]['s_quenched_sat'] * nmax):.0f} solutions at n = {nmax}):\n"
              "theory: s stays > 0 at α_c\neven as n → ∞ (cavity method)",
          (4.25, e[nmax]["s_quenched_sat"]), (4.4, 0.22), color=INK, fontsize=10)
    a2.axhline(0, color=FAINT, lw=1)
    a2.set_xlabel("clause density α")
    a2.set_ylabel("gap = bound − typical  (per variable)")
    a2.set_title("Typical vs average: the gap grows")
    a2.text(0.97, 0.97, "past α_c only solvable formulas are\nkept, which biases the gap down",
            transform=a2.transAxes, ha="right", va="top", color=MUTED, fontsize=10)
    a2.legend(loc="upper left", fontsize=10.5)
    e = fits["entropy"]
    nmax = max(e)
    a2.text(0.03, 0.04, f"n = {nmax}: gap {e[nmax]['gap_at_3']:.3f} at α = 3,\n{e[nmax]['gap_at_4']:.3f} at α = 4.\n"
                        "The average is carried by rare formulas\nwith many solutions (Exact, small n).",
            transform=a2.transAxes, color=INK, fontsize=10.5)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.12, wspace=0.25)
    _finish(fig, path)


def s06_scatter(path, S):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7.2), dpi=110)
    cnt = np.array(S["counts"])
    cost = np.array(S["cost"])
    rng = np.random.default_rng(1)
    sat = cnt > 0
    x = np.log(cnt[sat])
    ax.plot(x, cost[sat] + 1, "o", color=BLUE, ms=4, alpha=0.6, label=f"satisfiable ({sat.sum()} formulas)")
    xu = -0.9 + 0.35 * rng.random((~sat).sum())
    ax.plot(xu, cost[~sat] + 1, "o", color=RED, ms=4, alpha=0.6, label=f"unsatisfiable ({(~sat).sum()}), 0 solutions")
    # binned medians
    edges = np.quantile(x, np.linspace(0, 1, 7))
    mids, meds = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (x >= lo) & (x <= hi)
        if sel.sum() > 3:
            mids.append(np.median(x[sel]))
            meds.append(np.median(cost[sat][sel]) + 1)
    ax.plot(mids, meds, "s-", color=ORANGE, lw=2.2, ms=8, label="median in each sixth")
    ax.set_yscale("log")
    ax.set_xlabel("ln(number of solutions), counted exactly  (red: no solutions, placed left of 0)")
    ax.set_ylabel(f"solver work: mean conflicts + 1 over {S['reps']} relabelings (log)")
    ax.set_title(f"Fewer solutions, more work: n = {S['n']}, α = {S['alpha']}, {S['inst']} random formulas")
    _plain(ax, "y")
    ax.set_yticks([2, 3, 5, 10, 20, 30])
    ax.legend(loc="upper right", fontsize=10.5)
    ax.text(0.02, 0.04, f"Spearman rank correlation (satisfiable only): ρ = {S['spearman_sat']:.2f}  (Empirical, small n)",
            transform=ax.transAxes, color=INK, fontsize=11.5)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.1)
    _finish(fig, path)


def s07_factoring(path, F, fits):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15.5, 7), dpi=110, gridspec_kw=dict(width_ratios=[1.6, 1]))
    Ls = np.array(F["Ls"])
    spec = [("prime", RED, "primes: SAT must prove 'no factors' (UNSAT)"),
            ("semi", BLUE, "p × q with p, q of equal size"),
            ("three", AQUA, "3 × prime (a small factor)")]
    for key, col, lab in spec:
        med = np.array([np.median(r[key]) for r in F["rows"]]) + 1
        f = fits["factoring"][key]
        tail = (f"×2 every {f['bits_per_doubling']:.1f} bits" if f["bits_per_doubling"] and f["r2"] > 0.5
                else "0 conflicts at every size")
        a1.plot(Ls, med, "o-", color=col, lw=1.8, ms=5, label=f"{lab}: {tail}")
        for r in F["rows"]:
            a1.plot([r["L"]] * len(r[key]), np.array(r[key]) + 1, ".", color=col, alpha=0.35, ms=4)
    a1.set_yscale("log")
    a1.set_xlabel("size of the number N in bits")
    a1.set_ylabel("SAT solver work: conflicts + 1 (log scale)")
    a1.set_title("Factoring written as a SAT puzzle: work doubles every few bits")
    a1.legend(loc="upper left", fontsize=10.5, title=f"dots = single numbers, line = median of {F['K']} (Empirical)",
               title_fontsize=10.5)
    if not fits["factoring"]["three"]["bits_per_doubling"] or fits["factoring"]["three"]["r2"] <= 0.5:
        a1.text(Ls[len(Ls) // 2], 2.2, "3 × prime: solved with no backtracking, because MiniSat's default\n"
                "guess sets bits to 0 and so tries small p first: a solver habit, not insight",
                color=AQUA, fontsize=10, ha="center")
    # right panel: seconds for SAT 'primality proof' vs Miller-Rabin
    sat_s = np.array([np.median(r["prime_s"]) for r in F["rows"]])
    mr = np.array(fits["factoring"]["mr_seconds"])
    a2.plot(Ls, sat_s, "o-", color=RED, lw=1.8, label="SAT solver proves N prime")
    a2.plot(Ls, mr, "s-", color=AQUA, lw=1.8, label="Miller–Rabin test on the same N\n(12 fixed bases: a proof below 3·10²³)")
    a2.set_yscale("log")
    a2.set_xlabel("bits of the prime N")
    a2.set_ylabel("seconds (log scale, one core)")
    a2.set_title("Same question, two encodings")
    a2.legend(loc="upper left", fontsize=10.5)
    a2.text(0.98, 0.04, "Primality is in P (AKS 2002).\nThe circuit encoding throws that away.",
            transform=a2.transAxes, ha="right", color=INK, fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.12, wspace=0.25)
    _finish(fig, path)


def s08_width(path, fits):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13.5, 7), dpi=110)
    pn = fits["per_n"]
    ns = np.array(sorted(pn))
    w = np.array([pn[n]["width"] for n in ns])
    ax.plot(ns, w, "o", color=ORANGE, ms=9, label="measured 10%→90% width of the switch")
    e = fits["emergence"]
    xs = np.logspace(math.log10(20), math.log10(max(e["n_width_0p05"] * 1.5, 3000)), 100)
    ax.plot(xs, e["C"] * xs ** e["slope"], "--", color=INK, lw=1.4,
            label=f"fit: width ≈ {e['C']:.2f} × n^({e['slope']:.2f})   (1/ν = {-e['slope']:.2f})")
    for tgt, key, col in ((0.1, "n_width_0p1", AQUA), (0.05, "n_width_0p05", BLUE)):
        ax.axhline(tgt, color=col, ls=":", lw=1)
        ax.plot([e[key]], [tgt], "D", color=col, ms=8)
        ax.text(e[key] * 0.92, tgt * 1.08, f"width {tgt}: n ≈ {e[key]:,.0f} (extrapolated)", color=col, fontsize=11,
                ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of variables n (log scale)")
    ax.set_ylabel("width of the solvable → unsolvable switch in α (log)")
    ax.set_title("When does the switch 'emerge' as sharp?  Width shrinks like a power of n")
    _plain(ax, "xy")
    ax.legend(loc="upper right")
    ax.text(0.02, 0.22, "Same rule as the project's emergence study (N* ∝ ε^(−ν)): to resolve the\n"
                        "threshold to within ε you need about n ≈ (C/ε)^ν variables. Extrapolation, Empirical.",
            transform=ax.transAxes, color=MUTED, fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.1)
    _finish(fig, path)


# --------------------------------------------------------------------------

def _analyse(T, G, F):
    fits = dict(per_n={}, peaks={}, growth={}, factoring={})
    for n, d in T.items():
        a50, w, width, err = fit_crossing(np.array(d["alpha"]), np.array(d["psat"]), d["inst"])
        fits["per_n"][n] = dict(a50=a50, w=w, width=width, err=err)
        i = int(np.argmax(d["conf_med"]))
        fits["peaks"][n] = dict(alpha=d["alpha"][i], conf=d["conf_med"][i])
    fits["collapse"] = fit_collapse(T, sorted(T))
    fits["collapse_centred"] = fit_collapse_centred(T, sorted(T), {n: fits["per_n"][n]["a50"] for n in T})
    try:
        from scipy.optimize import curve_fit
        nn = np.array(sorted(T), float)
        yy = np.array([fits["per_n"][n]["a50"] for n in sorted(T)])
        ee = np.array([fits["per_n"][n]["err"][0] for n in sorted(T)])
        (ai, b, lam), cov = curve_fit(lambda x, ai, b, lam: ai + b * x ** (-lam), nn, yy, p0=(4.27, 5.0, 1.0),
                                      sigma=ee, maxfev=20000)
        fits["drift"] = dict(alpha_inf=float(ai), b=float(b), lam=float(lam),
                             alpha_inf_err=float(np.sqrt(cov[0, 0])), lam_err=float(np.sqrt(cov[2, 2])))
    except Exception as exc:          # 4 points can fail to fit; report, do not crash
        fits["drift"] = dict(alpha_inf=None, error=str(exc))
    ns = sorted(T)
    slope, icpt, r2, se = fit_line(np.log(ns), np.log([fits["per_n"][n]["width"] for n in ns]))
    C = math.exp(icpt)
    fits["emergence"] = dict(slope=slope, slope_se=se, C=C, r2=r2, nu_from_width=-1 / slope,
                             n_width_0p1=(0.1 / C) ** (1 / slope), n_width_0p05=(0.05 / C) ** (1 / slope))
    for a, rows in G["rows"].items():
        ns_ = np.array([r["n"] for r in rows], float)
        yc = np.log(np.array([r["conf_med"] for r in rows]) + 1)
        yd = np.log(np.array([r["dec_med"] for r in rows]) + 1)
        rate, _, r2e, se_e = fit_line(ns_, yc)
        pw, _, r2p, se_p = fit_line(np.log(ns_), yd)
        pwc, _, r2pc, _ = fit_line(np.log(ns_), yc)
        fits["growth"][a] = dict(rate=rate, rate_se=se_e, r2_exp=r2e, power=pw, power_se=se_p, r2_pow_dec=r2p,
                                 power_conf=pwc, r2_pow_conf=r2pc)
    Ls = np.array(F["Ls"], float)
    for key in ("semi", "prime", "three"):
        y = np.log(np.array([np.median(r[key]) for r in F["rows"]]) + 1)
        sel = Ls >= 14
        rate, _, r2, se = fit_line(Ls[sel], y[sel])
        yd = np.log(np.array([np.median(r[key + "_d"]) for r in F["rows"]]))
        rd, _, r2d, sed = fit_line(Ls[sel], yd[sel])
        fits["factoring"][key] = dict(rate=rate, rate_se=se, r2=r2,
                                      bits_per_doubling=math.log(2) / rate if rate > 1e-9 else None,
                                      rate_decisions=rd, rate_decisions_se=sed, r2_decisions=r2d,
                                      median_conflicts=[float(np.median(r[key])) for r in F["rows"]],
                                      median_decisions=[float(np.median(r[key + "_d"])) for r in F["rows"]])
    # Miller-Rabin timing on primes of each size (deterministic set of bases)
    rng = np.random.default_rng([SEED, 6])
    mr = []
    for L in F["Ls"]:
        ps = [rand_prime(L, rng) for _ in range(20)]
        t = time.perf_counter()
        for _ in range(50):
            for p in ps:
                is_prime(p)
        mr.append((time.perf_counter() - t) / 1000)
    fits["factoring"]["mr_seconds"] = mr
    last = F["rows"][-1]
    fits["factoring"]["largest"] = dict(L=last["L"], prime_seconds_median=float(np.median(last["prime_s"])),
                                        semi_seconds_median=float(np.median(last["semi_s"])),
                                        mr_seconds=mr[-1], example=last["examples"])
    fits["factoring"]["prime_over_semi_at_largest"] = float(np.median(last["prime"]) / max(np.median(last["semi"]), 1))
    return fits


def _intkeys(d):
    return {int(k): v for k, v in d.items()}


def finalise(out, raw, seconds=None, log=print):
    """Fits, figures and clay_sat.json from the raw measurements (also used by rerender)."""
    p = lambda name: os.path.join(out, name)
    T, G, E, S, F = raw["T"], raw["G"], raw["E"], raw["S"], raw["F"]
    fits = _analyse(T, G, F)
    ent = {}
    for n, d in E.items():
        r = min(d["rows"], key=lambda r: abs(r["alpha"] - 4.25))
        r4 = min(d["rows"], key=lambda r: abs(r["alpha"] - 4.0))
        r3 = min(d["rows"], key=lambda r: abs(r["alpha"] - 3.0))
        ann = lambda a: math.log(2) + a * math.log(7 / 8)
        ent[n] = dict(alpha=r["alpha"], s_quenched_sat=r["s_quenched_sat"], psat=r["psat"], s_annealed=ann(r["alpha"]),
                      gap_at_3=ann(3.0) - r3["s_quenched_sat"], gap_at_4=ann(4.0) - r4["s_quenched_sat"],
                      psat_at_4=r4["psat"],
                      max_rel_err_mean_vs_expected_alpha_le_2=max(abs(x["mean_count"] / x["expected_count"] - 1)
                                                                  for x in d["rows"] if x["alpha"] <= 2.0))
    fits["entropy"] = ent
    log("figures")
    s01_transition(p("s01.png"), T, fits)
    s02_collapse(p("s02.png"), T, fits)
    s03_cost(p("s03.png"), T, fits)
    s04_growth(p("s04.png"), G, fits)
    s05_entropy(p("s05.png"), E, fits)
    s06_scatter(p("s06.png"), S)
    s07_factoring(p("s07.png"), F, fits)
    s08_width(p("s08.png"), fits)
    R = dict(
        labels=dict(transition="Reproduction (Empirical)", collapse="Empirical", easy_hard_easy="Reproduction (Empirical)",
                    growth="Empirical", entropy_counts="Exact", annealed_bound="Proven", scatter="Empirical",
                    factoring="Empirical", width_extrapolation="Empirical (extrapolation)", p_vs_np="Open"),
        quick=raw["quick"], solver=SOLVER, seed=SEED,
        alpha_c_theory=ALPHA_C, alpha_annealed=ALPHA_ANNEALED,
        transition=dict(ns=sorted(T), inst={n: T[n]["inst"] for n in T}, per_n=fits["per_n"], peaks=fits["peaks"],
                        collapse=fits["collapse"], collapse_centred=fits["collapse_centred"], drift=fits["drift"]),
        emergence=fits["emergence"],
        growth=fits["growth"],
        entropy=ent,
        scatter={k: v for k, v in S.items() if k not in ("counts", "cost")},
        factoring=dict(fits=fits["factoring"], Ls=F["Ls"], K=F["K"]),
        seconds=seconds if seconds is not None else raw.get("seconds"),
    )
    dflt = lambda o: o.item() if hasattr(o, "item") else str(o)
    with open(p("clay_sat.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=dflt)
    raw = dict(raw, seconds=R["seconds"])
    with open(p("clay_sat_raw.json"), "w") as fh:
        json.dump(raw, fh, default=dflt)
    return R


def rerender(out, log=print):
    """Rebuild figures and clay_sat.json from clay_sat_raw.json without re-measuring."""
    with open(os.path.join(out, "clay_sat_raw.json")) as fh:
        raw = json.load(fh)
    raw["T"] = _intkeys(raw["T"])
    raw["E"] = _intkeys(raw["E"])
    return finalise(out, raw, log=log)


def run(out: str, quick: bool = False, log=print) -> dict:
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    log("transition"); T = exp_transition(quick, log)
    log("growth"); G = exp_growth(quick, log)
    log("entropy"); E = exp_entropy(quick, log)
    log("scatter"); S = exp_scatter(quick, log)
    log("factoring"); F = exp_factoring(quick, log)
    raw = dict(T=T, G=G, E=E, S=S, F=F, quick=quick)
    R = finalise(out, raw, seconds=round(time.time() - t0, 1), log=log)
    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "clay_sat.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return R


if __name__ == "__main__":
    import sys
    if "--rerender" in sys.argv:
        rerender(sys.argv[1])
    else:
        r = run(sys.argv[1] if len(sys.argv) > 1 else "/tmp/clay/sat", quick="--quick" in sys.argv)
        print("seconds", r["seconds"])
