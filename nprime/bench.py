"""N Prime Bench (NPB-1): a benchmark for discovering better prime equations.

Phase 5 asks for formulas that beat the classics. A benchmark makes "beat"
precise and hard to fake. NPB-1 has four tasks, each with a fixed training
range and a much larger, held-out test range:

  G  generator   submit f(n); score = share of prime outputs on n in three random
                 blocks of 2*10^5 consecutive n drawn from [10^6, 10^8]
                 (train: n < 10^5)
  C  counting    submit F(x) ~ pi(x); score = mean |F - pi| / (sqrt(x) / ln x)
                 on 24 x drawn log-uniformly from [10^9, 10^12]
                 (train: any x <= 10^8)
  N  nth prime   submit P(n) ~ p_n; score = rank error pi(floor P(n)) - n on 24 n
                 drawn log-uniformly from [10^8, 3*10^10] (train: n <= 5*10^6)
  K  constant    information track: decimal digits a prime-representing
                 constant needs per prime (first 10^6 primes); must decode exactly

Leakage guards (why a model cannot just memorise the primes):
  1. Extrapolation: every test range starts 10x to 1,000x beyond training.
  2. Fresh draws: test points are drawn from a seed at scoring time; the
     published seed 0 is for reproducibility only.
  3. Formula track: a submission is an expression in a whitelisted grammar
     (+ - * / ^, log, sqrt, exp, floor, li, R, EXPL, INV_*), at most 40
     operations and 8 numeric constants of at most 15 significant digits
     (about 400 bits: far too little to store test answers). No prime
     tables, sieves, primality tests or exact pi(x) algorithms.
  4. Open track (any model): trained only on the training range, features
     limited to the input number (n or x), parameter count reported.
  5. Cost cap: one second per test point.
  6. Answers come from two independent exact methods (Lucy-Hedgehog pi(x)
     and the segmented sieve), so the referee is not itself a formula.

``nprime bench --out DIR`` runs every baseline (classic, N1-N4, and machine
learning) on seeds 0-2 and writes bench.json and figures b01-b04.
``nprime bench-kaggle --out DIR`` writes a Kaggle-style package (train and
test CSVs, hidden solution, metric, starter notebook) for tasks C and N.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .sieve import primes_between, is_prime_array, prime_pi as sieve_pi
from .lucy import prime_pi as lucy_pi

SPEC = {
    "G": dict(train_max=10**5, test_lo=10**6, test_hi=10**8, blocks=3, block=200_000),
    "C": dict(train_max=10**8, test_lo=10**9, test_hi=10**12, points=24),
    "N": dict(train_max=5 * 10**6, test_lo=10**8, test_hi=3 * 10**10, points=24),
    "K": dict(primes=10**6),
}
MAX_OPS, MAX_CONSTS, MAX_SIGDIG = 40, 8, 15

# --------------------------------------------------------------------------
# Formula track: parse and police submissions
# --------------------------------------------------------------------------

_ZEROS = None


def _zeros():
    global _ZEROS
    if _ZEROS is None:
        from .formulas.counting import zeta_zeros
        _ZEROS = zeta_zeros(1001)
    return _ZEROS


def _prim_li(x):
    import mpmath as mp
    return float(mp.li(x))


def _prim_R(x):
    import mpmath as mp
    return float(mp.riemannr(x))


def _prim_expl(x, K):
    from .candidates import n2_pi
    return float(n2_pi([float(x)], _zeros(), int(K))[0])


def _invert(F, n):
    """x with F(x) = n by Newton (slope 1/ln x), from Cipolla's start."""
    L = math.log(n)
    x = n * (L + math.log(L) - 1)
    for _ in range(8):
        x = max(3.0, x - (F(x) - n) * math.log(x))
    return x


PRIMITIVES = {
    "li": _prim_li,
    "R": _prim_R,
    "EXPL": _prim_expl,                                   # N2: explicit formula, K zeros (K <= 1000)
    "INV_LI": lambda n: _invert(_prim_li, n),
    "INV_R": lambda n: _invert(_prim_R, n),
    "INV_EXPL": lambda n, K: _invert(lambda x: _prim_expl(x, K), n),   # N3 without prime snapping
}


class FormulaError(ValueError):
    pass


def check_formula(expr: str, var: str):
    """Parse ``expr`` in one variable and enforce the formula-track rules.
    Returns (sympy expression, report)."""
    import sympy as sp
    v = sp.Symbol(var, positive=True)
    funcs = {k: sp.Function(k) for k in PRIMITIVES}
    allowed = {var: v, "log": sp.log, "sqrt": sp.sqrt, "exp": sp.exp, "floor": sp.floor,
               "pi": sp.pi, "E": sp.E, **funcs}
    bad = [w for w in __import__("re").findall(r"(?<![\d.])[A-Za-z_]\w*", expr) if w not in allowed]
    if bad:
        raise FormulaError(f"not allowed: {sorted(set(bad))}")
    e = sp.sympify(expr, locals=allowed)
    if e.free_symbols - {v}:
        raise FormulaError(f"unknown symbols {e.free_symbols - {v}}")
    ops = int(sp.count_ops(e))
    consts = [a for a in e.atoms(sp.Number) if a not in (0, 1, -1, 2, sp.Rational(1, 2))]
    def _sig(c):
        if c.is_Integer:
            return len(str(abs(int(c))).rstrip("0")) or 1
        if c.is_Rational:
            return len(str(abs(c.p))) + len(str(c.q))
        m = repr(abs(float(c))).split("e")[0].replace(".", "").strip("0")
        return len(m) or 1
    sig = max([_sig(c) for c in consts] or [0])
    rep = dict(ops=ops, constants=len(consts), max_sig_digits=sig)
    if ops > MAX_OPS:
        raise FormulaError(f"{ops} operations > {MAX_OPS}")
    if len(consts) > MAX_CONSTS:
        raise FormulaError(f"{len(consts)} constants > {MAX_CONSTS}")
    if sig > MAX_SIGDIG:
        raise FormulaError(f"constant with {sig} significant digits > {MAX_SIGDIG}")
    for f in e.atoms(sp.Function):
        if f.func.__name__ in ("EXPL", "INV_EXPL") and int(f.args[1]) > 1000:
            raise FormulaError("EXPL uses at most 1000 zeros")
    return e, v, rep


def compile_formula(expr: str, var: str, integer=False):
    import sympy as sp
    e, v, rep = check_formula(expr, var)
    if integer:
        f = sp.lambdify(v, e, modules=[{"floor": np.floor}, "numpy"])
        return (lambda n: np.asarray(f(n))), rep
    mods = [{k: fn for k, fn in PRIMITIVES.items()}, "math"]
    f = sp.lambdify(v, e, modules=mods)
    return (lambda t: float(f(t))), rep


# --------------------------------------------------------------------------
# Test draws and exact answers
# --------------------------------------------------------------------------

def draw(task, seed):
    rng = np.random.default_rng(1_000_003 * seed + ord(task))
    s = SPEC[task]
    if task == "G":
        starts = rng.integers(s["test_lo"], s["test_hi"] - s["block"], size=s["blocks"])
        return sorted(int(a) for a in starts)
    lo, hi = math.log(s["test_lo"]), math.log(s["test_hi"])
    pts = np.exp(rng.uniform(lo, hi, size=s["points"]))
    return sorted(int(p) for p in pts)


def nth_prime_exact(n):
    """p_n by an estimate, one exact Lucy count, and a short sieve."""
    from .candidates import n3_locate
    x0, _ = n3_locate(int(n), _zeros(), 1000)
    x0 = int(x0)
    c = lucy_pi(x0)                           # primes <= x0
    W = int((abs(c - n) + 60) * math.log(x0) * 1.5)
    if c >= n:
        ps = primes_between(max(2, x0 - W), x0 + 1)
        cnt_before = c - len(ps)
        return int(ps[n - cnt_before - 1])
    ps = primes_between(x0 + 1, x0 + W)
    return int(ps[n - c - 1])


def answers(task, pts):
    if task == "C":
        return [lucy_pi(x) for x in pts]
    if task == "N":
        return [nth_prime_exact(n) for n in pts]
    raise ValueError(task)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def score_C(pred, pts, truth):
    e = np.array([(p - t) / (math.sqrt(x) / math.log(x)) for p, x, t in zip(pred, pts, truth)])
    abs_err = np.abs(np.array(pred) - np.array(truth))
    return dict(score=float(np.mean(np.abs(e))), median_abs_error=float(np.median(abs_err)),
                exact=float(np.mean(abs_err < 0.5)), rh_units=e.tolist())


def score_N(pred, pts, truth):
    """Rank error r = pi(floor P) - n. r = 0: P lands in [p_n, p_{n+1})."""
    r = []
    for P, n, pn in zip(pred, pts, truth):
        if not np.isfinite(P) or P < 2:
            r.append(-int(n))
            continue
        y = int(math.floor(P))
        if abs(y - pn) < 10**7:                  # cheap local count of primes in (lo, hi]
            lo, hi = sorted((y, pn))
            k = len(primes_between(lo + 1, hi + 1))
            r.append(k if y >= pn else -k)
        else:
            r.append(lucy_pi(y) - int(n))
    r = np.array(r)
    return dict(score=float(np.median(np.abs(r))), mean_abs_rank=float(np.mean(np.abs(r))),
                exact=float(np.mean(r == 0)), rank_errors=r.tolist())


def score_G(fn, starts, block):
    hits = tot = 0
    vals_all = []
    for a in starts:
        n = np.arange(a, a + block, dtype=np.int64)
        v = np.asarray(fn(n), dtype=np.float64)
        if np.any(v > 9.2e18):
            raise FormulaError("values overflow 2^63 in the test range")
        vi = np.asarray(fn(n)).astype(np.int64)
        ok = is_prime_array(np.abs(vi))
        hits += int(ok.sum())
        tot += len(vi)
        vals_all.append(float(np.median(np.abs(vi))))
    purity = hits / tot
    lnf = math.log(np.median(vals_all))
    return dict(score=purity, primes=hits, outputs=tot, lift=purity * lnf)


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------

FORMULAS = {
    "C": {
        "x / ln x (Gauss 1792)": "x/log(x)",
        "Legendre 1808": "x/(log(x) - 1.08366)",
        "li(x) (Gauss)": "li(x)",
        "R(x) (Riemann)": "R(x)",
        "N2, 100 zeros": "EXPL(x, 100)",
        "N2, 1,000 zeros": "EXPL(x, 1000)",
    },
    "N": {
        "n ln n (Rosser)": "n*log(n)",
        "Cipolla, 3 terms": "n*(log(n) + log(log(n)) - 1 + (log(log(n)) - 2)/log(n))",
        "li⁻¹(n)": "INV_LI(n)",
        "R⁻¹(n)": "INV_R(n)",
        "N3, 100 zeros": "INV_EXPL(n, 100)",
        "N3, 1,000 zeros": "INV_EXPL(n, 1000)",
    },
    "G": {
        "Euler n²+n+41": "n**2 + n + 41",
        "Legendre 2n²+29": "2*n**2 + 29",
        "Fung–Ruby": "47*n**2 - 1701*n + 10181",
        "N1 n²+n+247757": "n**2 + n + 247757",
    },
}


# ---- machine-learning baselines (open track) ------------------------------

def _train_C(n_pts=400):
    """Training data for task C: x log-spaced in [10^3, 10^8] with exact pi."""
    xs = np.unique(np.round(np.logspace(3, 8, n_pts)).astype(np.int64))
    ps = primes_between(2, 10**8 + 1)
    pi = np.searchsorted(ps, xs, side="right")
    return xs, pi


def _train_N(n_pts=400):
    ns = np.unique(np.round(np.logspace(2, math.log10(SPEC["N"]["train_max"]), n_pts)).astype(np.int64))
    ps = primes_between(2, 10**8)
    return ns, ps[ns - 1]


def _library(t):
    """Candidate terms for sparse symbolic regression (SINDy-style)."""
    L = np.log(t)
    import mpmath as mp
    li = np.array([float(mp.li(v)) for v in t])
    return {
        "li": li, "t/L": t / L, "t/L^2": t / L**2, "t/L^3": t / L**3, "sqrt(t)": np.sqrt(t),
        "sqrt(t)/L": np.sqrt(t) / L, "t^(1/3)": t ** (1 / 3), "L": L, "1": np.ones_like(t),
        "t*L": t * L, "t*lnL": t * np.log(L), "t": t,
    }


def sparse_sr(t, y, alpha=1e-6, keep=4):
    """Sparse symbolic regression: Lasso on a term library, then refit the top
    terms by least squares, relative error weighting. Returns (terms, coef)."""
    from sklearn.linear_model import Lasso
    lib = _library(t.astype(float))
    names = list(lib)
    X = np.column_stack([lib[k] for k in names]) / y[:, None]
    tgt = np.ones(len(y))
    sc = np.abs(X).max(0)
    m = Lasso(alpha=alpha, fit_intercept=False, max_iter=200_000).fit(X / sc, tgt)
    idx = np.argsort(-np.abs(m.coef_))[:keep]
    idx = [i for i in idx if abs(m.coef_[i]) > 0] or [names.index("li")]
    A = X[:, idx]
    coef, *_ = np.linalg.lstsq(A, tgt, rcond=None)
    terms = [names[i] for i in idx]
    return terms, coef


def _sr_expr(terms, coef, var):
    tr = {"li": f"li({var})", "t/L": f"{var}/log({var})", "t/L^2": f"{var}/log({var})**2",
          "t/L^3": f"{var}/log({var})**3", "sqrt(t)": f"sqrt({var})", "sqrt(t)/L": f"sqrt({var})/log({var})",
          "t^(1/3)": f"{var}**(1/3)", "L": f"log({var})", "1": "1", "t*L": f"{var}*log({var})",
          "t*lnL": f"{var}*log(log({var}))", "t": var}
    return " + ".join(f"({c:.12g})*{tr[t]}" for t, c in zip(terms, coef))


def ml_models(task):
    """Open-track baselines: gradient boosting and an MLP on ln(input), predicting
    the ratio to the classic smooth term, plus a sparse symbolic regression whose
    output is a formula-track expression."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if task == "C":
        t, y = _train_C()
        base = lambda v: v / math.log(v)
    else:
        t, y = _train_N()
        base = lambda v: v * math.log(v)
    X = np.log(t.astype(float))[:, None]
    r = y / np.array([base(float(v)) for v in t])
    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05).fit(X, r)
    mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=5000, random_state=0)).fit(X, r)
    # hybrid: learn only what Riemann's R leaves over, in RH units
    if task == "C":
        resid = np.array([(yy - _prim_R(float(v))) / (math.sqrt(v) / math.log(v)) for v, yy in zip(t, y)])
        hyb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05).fit(X, resid)
        hyb_f = lambda v: _prim_R(v) + math.sqrt(v) / math.log(v) * float(hyb.predict([[math.log(v)]])[0])
    else:
        resid = np.array([(yy - PRIMITIVES["INV_R"](float(v))) / math.sqrt(yy) for v, yy in zip(t, y)])
        hyb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05).fit(X, resid)
        def hyb_f(v):
            x = PRIMITIVES["INV_R"](v)
            return x + math.sqrt(x) * float(hyb.predict([[math.log(v)]])[0])
    terms, coef = sparse_sr(t, y.astype(float))
    var = "x" if task == "C" else "n"
    out = {
        "Gradient boosting (ML)": dict(kind="open", params=400 * 31,
                                       f=lambda v: base(v) * float(gbm.predict([[math.log(v)]])[0])),
        "Neural net, 2×64 (ML)": dict(kind="open", params=64 * 2 + 64 * 64 + 64 * 2 + 1,
                                      f=lambda v: base(v) * float(mlp.predict([[math.log(v)]])[0])),
        "Symbolic regression (ML)": dict(kind="formula", expr=_sr_expr(terms, coef, var)),
        "ML hybrid: R + boosted residual": dict(kind="open", params=400 * 31, f=hyb_f),
    }
    return out


def search_G(samples=20_000_000, seed=0, head_max=41, tail_max=3000, top=8):
    """Theory-guided search for n^2 + n + A (found N5).

    1. Head: for every prime p <= 41 choose A so that the discriminant 1 - 4A
       is a non-residue mod p, so no prime <= 41 can ever divide f(n). The
       choices combine by the Chinese remainder theorem into one A below
       M = 2*3*5*...*41 = 304,250,263,527,210 (15 digits, inside the
       formula-track limit).
    2. Tail: score each A by its Bateman-Horn factor over primes 43..3000.
    3. Re-score the leaders exactly (primes <= 10^6). No primality test is used.
    Same idea as Jacobson & Williams (2003), who sieve discriminants of up to
    70 digits; here A is held to 15 digits.
    """
    from numba import njit, prange
    from .candidates import _legendre_tables, bh_constant
    head = [int(p) for p in primes_between(3, head_max + 1)]
    M = 2
    for p in head:
        M *= p
    allowed = [[a for a in range(p) if pow((1 - 4 * a) % p, (p - 1) // 2, p) == p - 1] for p in head]
    E = np.array([((M // p) * pow((M // p) % p, -1, p)) % M for p in head], np.int64)
    e2 = ((M // 2) * pow((M // 2) % 2, -1, 2)) % M
    AL = np.full((len(head), max(map(len, allowed))), -1, np.int64)
    NA = np.array([len(a) for a in allowed], np.int64)
    for j, a in enumerate(allowed):
        AL[j, :len(a)] = a
    tail = primes_between(head_max + 1, tail_max + 1).astype(np.int64)
    chi = _legendre_tables(tail)

    @njit(parallel=True, cache=False)
    def sample(N, sd, AL, NA, E, e2, M, tail, chi):
        outA = np.empty(N, np.int64)
        outF = np.empty(N)
        for i in prange(N):
            st = (sd * 6364136223846793005 + i * 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
            A = e2
            for j in range(AL.shape[0]):
                st = (st * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
                A = (A + AL[j, (st >> 33) % NA[j]] * E[j]) % M
            f = 0.0
            for t in range(tail.shape[0]):
                q = tail[t]
                w = 1 + chi[t, (1 - 4 * (A % q)) % q]
                f += math.log((1.0 - w / q) / (1.0 - 1.0 / q))
            outA[i] = A
            outF[i] = f
        return outA, outF

    best = []
    chunk = 2_000_000
    for k in range(max(1, samples // chunk)):
        A, F = sample(chunk, 1000 * seed + k + 1, AL, NA, E, e2, M, tail, chi)
        idx = np.argsort(-F)[:top]
        best += [(float(F[i]), int(A[i])) for i in idx]
    best = sorted(set(best), reverse=True)[:top]
    out = [dict(A=A, C=bh_constant(A, 10**6) / 2, expr=f"n**2 + n + {A}") for _, A in best]
    return sorted(out, key=lambda d: -d["C"])


def overfit_G(seed=0, gens=30, pop=64, window=1000):
    """Search with no theory: maximise the number of primes on the training
    window n < 1000 only (exact counts), then score on the test range."""
    rng = np.random.default_rng(seed + 99)
    n = np.arange(0, window, dtype=np.int64)
    cand = [int(c) | 1 for c in rng.integers(1, 10**7, pop)]
    hist = []
    for g in range(gens):
        sc = sorted(((float(is_prime_array(n * n + n + c).mean()), c) for c in cand), reverse=True)
        hist.append(sc[0])
        el = [c for _, c in sc[: pop // 4]]
        cand = el + [(c + 2 * int(rng.integers(-10**5, 10**5))) | 1 for c in el for _ in range(3)]
        cand = [max(1, c) for c in cand]
    s, c = max(hist)
    return dict(train_purity=s, expr=f"n**2 + n + {c}")


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def _eval_points(f, pts):
    out, t0 = [], time.time()
    for p in pts:
        t = time.time()
        out.append(f(float(p)))
        if time.time() - t > 1.0 + 0.5:
            raise FormulaError("over one second per test point")
    return out, time.time() - t0


def run(out="bench", seeds=(0, 1, 2), quick=False):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    if quick:
        SPEC["C"]["points"] = SPEC["N"]["points"] = 6
        SPEC["G"]["block"] = 20_000
        seeds = seeds[:1]
    R = dict(spec=SPEC, rules=dict(max_ops=MAX_OPS, max_constants=MAX_CONSTS, max_sig_digits=MAX_SIGDIG),
             seeds=list(seeds), tasks={})

    # ---- C and N ----------------------------------------------------------
    for task in ("C", "N"):
        var = "x" if task == "C" else "n"
        entries = {}
        for name, ex in FORMULAS[task].items():
            f, rep = compile_formula(ex, var)
            entries[name] = dict(kind="formula", expr=ex, f=f, rep=rep,
                                 group="N Prime" if name.startswith("N") and "zeros" in name else "classic")
        for name, m in ml_models(task).items():
            if m["kind"] == "formula":
                f, rep = compile_formula(m["expr"], var)
                entries[name] = dict(kind="formula", expr=m["expr"], f=f, rep=rep, group="ML")
            else:
                entries[name] = dict(kind="open", f=m["f"], params=m["params"], group="ML")
        res = {k: dict(group=v["group"], kind=v["kind"], expr=v.get("expr"), rep=v.get("rep"),
                       params=v.get("params"), per_seed=[]) for k, v in entries.items()}
        draws = {}
        for sd in seeds:
            pts = draw(task, sd)
            truth = answers(task, pts)
            draws[sd] = dict(points=pts, truth=truth)
            for name, e in entries.items():
                pred, secs = _eval_points(e["f"], pts)
                sc = score_C(pred, pts, truth) if task == "C" else score_N(pred, pts, truth)
                sc["seconds"] = secs
                res[name]["per_seed"].append(sc)
            print(f"{task} seed {sd} done {time.time() - t0:.0f}s")
        for v in res.values():
            v["score"] = float(np.mean([s["score"] for s in v["per_seed"]]))
            v["exact"] = float(np.mean([s["exact"] for s in v["per_seed"]]))
        R["tasks"][task] = dict(results=res, draws={str(k): v for k, v in draws.items()})

    # ---- G -----------------------------------------------------------------
    cands = dict(FORMULAS["G"])
    srch = search_G(samples=2_000_000 if quick else 20_000_000)
    cands["N5, theory-guided search"] = srch[0]["expr"]
    ov = overfit_G(gens=6 if quick else 30)
    cands["Search on training counts only (no theory)"] = ov["expr"]
    res = {}
    for name, ex in cands.items():
        f, rep = compile_formula(ex, "n", integer=True)
        grp = "N Prime" if name.startswith("N") and not name.startswith("Neural") else ("ML" if "search" in name.lower() else "classic")
        res[name] = dict(group=grp, expr=ex, rep=rep, per_seed=[])
        for sd in seeds:
            res[name]["per_seed"].append(score_G(f, draw("G", sd), SPEC["G"]["block"]))
        res[name]["score"] = float(np.mean([s["score"] for s in res[name]["per_seed"]]))
        # training purity on n < 10^4 for the overfitting comparison
        n = np.arange(0, 1000, dtype=np.int64)
        res[name]["train_purity"] = float(is_prime_array(np.abs(np.asarray(f(n)).astype(np.int64))).mean())
        res[name]["C"] = None
        if ex.replace(" ", "").startswith("n**2+n+"):
            from .candidates import bh_constant
            res[name]["C"] = bh_constant(int(ex.split("+")[-1]), 10**6) / 2
    R["tasks"]["G"] = dict(results=res, search_top=srch, overfit=ov)
    print(f"G done {time.time() - t0:.0f}s")

    # ---- K -----------------------------------------------------------------
    from .candidates import n4_digits
    dg = n4_digits(10**5 if quick else SPEC["K"]["primes"])
    R["tasks"]["K"] = dict(results={
        "Fridman et al. 2019": dict(group="classic", score=dg["fridman"][-1] / dg["n"][-1]),
        "N4u (proven)": dict(group="N Prime", score=dg["dusart"][-1] / dg["n"][-1]),
        "N4c (ln² p radix)": dict(group="N Prime", score=dg["conj"][-1] / dg["n"][-1]),
        "Information floor (gap entropy)": dict(group="floor", score=dg["entropy"][-1] / dg["n"][-1]),
    }, primes=dg["n"][-1])

    R["seconds"] = round(time.time() - t0)
    with open(os.path.join(out, "bench.json"), "w") as fh:
        json.dump(R, fh, separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    figures(R, out)
    return R


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

GROUP_COL = None


def _cols():
    from .explained import INK, BLUE, ORANGE, AQUA, MUTED
    return {"classic": INK, "N Prime": BLUE, "ML": ORANGE, "floor": AQUA, "trap": MUTED}


def _bar(path, rows, title, xlabel, note, log=False, fmt="{:.3g}", higher_better=False):
    from .explained import _plt, _finish, MUTED, INK
    from matplotlib.patches import Patch
    plt = _plt()
    cols = _cols()
    rows = sorted(rows, key=lambda r: -r[1] if higher_better else r[1])
    H = 0.6 * len(rows) + 2.6
    fig, ax = plt.subplots(figsize=(15, H), dpi=100)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[cols[r[2]] for r in rows], height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    if log:
        ax.set_xscale("log")
    xmax = max(r[1] for r in rows)
    ax.set_xlim(right=xmax * (12 if log else 1.18))
    for yi, r in zip(y, rows):
        ax.text(r[1], yi, "  " + fmt.format(r[1]), va="center", color=INK, fontsize=11.5)
    ax.set_xlabel(xlabel)
    seen = []
    for r in rows:
        if r[2] not in seen:
            seen.append(r[2])
    lab = {"classic": "classic formula", "N Prime": "N Prime candidate", "ML": "machine learning / search",
           "floor": "information floor"}
    fig.text(0.02, 1 - 0.55 / H, title, fontsize=17, fontweight="bold", color=INK, va="top")
    fig.legend(handles=[Patch(color=cols[g], label=lab[g]) for g in seen], loc="upper left",
               bbox_to_anchor=(0.02, 1 - 1.0 / H), ncol=len(seen), fontsize=11.5)
    fig.text(0.02, 0.25 / H, note, color=MUTED, fontsize=11.5, va="bottom")
    fig.subplots_adjust(left=0.27, right=0.97, top=1 - 1.75 / H, bottom=1.25 / H)
    return _finish(fig, path)


def figures(R, out):
    T = R["tasks"]
    rC = [(k, v["score"], v["group"]) for k, v in T["C"]["results"].items()]
    _bar(os.path.join(out, "b01_counting.jpg"), rC,
         "Task C, counting the primes: error on unseen x from 10⁹ to 10¹² (lower is better)",
         "average |estimate − π(x)| in units of √x / ln x",
         "Trained only on x ≤ 10⁸. Machine learning matches the classics inside the training range "
         "and breaks outside it.", log=True)
    rN = [(k, max(v["score"], 0.5), v["group"]) for k, v in T["N"]["results"].items()]
    _bar(os.path.join(out, "b02_nth_prime.jpg"), rN,
         "Task N, the n-th prime: how many primes away, for unseen n from 10⁸ to 3·10¹⁰",
         "median |rank error| (primes away; 0.5 drawn for an exact hit)",
         "Trained only on n ≤ 5·10⁶. Rank error 0 means the estimate lands between p(n) and p(n+1).", log=True,
         fmt="{:,.0f}")
    rG = [(k, v["score"], v["group"]) for k, v in T["G"]["results"].items()]
    _bar(os.path.join(out, "b03_generator.jpg"), rG,
         "Task G, prime generators: share of prime outputs on unseen n from 10⁶ to 10⁸",
         "purity on the test blocks (higher is better)",
         "The no-theory search maximised primes on n < 1,000 only. N5 used theory (which primes can divide f) and no primality test.",
         higher_better=True, fmt="{:.3f}")
    rK = [(k, v["score"], v["group"]) for k, v in T["K"]["results"].items()]
    _bar(os.path.join(out, "b04_constant.jpg"), rK,
         "Task K, prime constants: digits needed per prime (first 10⁶ primes, lower is better)",
         "decimal digits per prime", "All of these are circular (built from the primes); K measures information, not discovery.",
         fmt="{:.2f}")


# --------------------------------------------------------------------------
# Kaggle-style package
# --------------------------------------------------------------------------

KAGGLE_README = """# N Prime Bench (NPB-1): count the primes, find the n-th prime

Part of N Prime, a research project by Nihal Sulaiman (nihalsulaiman.com/n-prime).

Two tasks. In both, the training data stops far below the test data, so a model
must **extrapolate**: it has to capture the law, not memorise the primes.

* **count**: given x, predict pi(x), the number of primes <= x.
  Train: x <= 10^8. Test: x in [10^9, 10^12].
  Metric: mean of |prediction - pi(x)| / (sqrt(x) / ln x). Lower is better.
  For scale: li(x) scores about {li:.2f}, Riemann's R(x) about {R:.2f}.
* **nth**: given n, predict the n-th prime p_n.
  Train: n <= 5,000,000. Test: n in [10^8, 3*10^10].
  Metric: median over rows of |prediction - p_n| / ln(p_n) (about how many primes away).
  For scale: Cipolla's formula scores about {cip:,.0f}, R^-1(n) about {rinv:,.0f}.

Files: train_count.csv (x, pi), train_nth.csv (n, p), test_count.csv (id, x),
test_nth.csv (id, n), sample_submission_*.csv, metric.py, starter.ipynb.
solution_*.csv is the hidden answer key (about a third of rows Public, the rest Private): keep it out of any public upload.

## Rules (leakage guards)

1. No prime tables, sieves, primality tests or exact pi(x) / n-th-prime
   algorithms (Meissel-Lehmer, Lucy, primecount, ...) at inference time.
   Zeta zeros are allowed.
2. Train only on the training files (or on primes you generate below the
   training limits).
3. Winning notebooks must be public and reproducible; the organiser re-runs
   them on fresh test points drawn from the same ranges.
4. Formula track: also submit your model as a single formula (at most 40
   operations and 8 constants), checked with `nprime bench --check`.
"""


def kaggle_package(out, seed=0, n_test=200, quick=False):
    """Write a Kaggle-ready package for tasks C and N. Exact answers for the
    test rows via Lucy-Hedgehog pi(x) (about 1 s each at 10^12)."""
    import csv
    os.makedirs(out, exist_ok=True)
    if quick:
        n_test = 10
    xs, pi = _train_C(2000)
    ns, pn = _train_N(2000)
    with open(os.path.join(out, "train_count.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["x", "pi"]); w.writerows(zip(xs.tolist(), pi.tolist()))
    with open(os.path.join(out, "train_nth.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["n", "p"]); w.writerows(zip(ns.tolist(), pn.tolist()))
    SPEC["C"]["points"] = SPEC["N"]["points"] = n_test
    for task, name, col in (("C", "count", "x"), ("N", "nth", "n")):
        pts = draw(task, 10_000 + seed)
        truth = answers(task, pts)
        with open(os.path.join(out, f"test_{name}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", col]); w.writerows(enumerate(pts))
        with open(os.path.join(out, f"solution_{name}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", col, "answer", "Usage"])
            w.writerows((i, p, t, "Public" if i % 3 == 0 else "Private") for i, (p, t) in enumerate(zip(pts, truth)))
        with open(os.path.join(out, f"sample_submission_{name}.csv"), "w", newline="") as f:
            base = (lambda v: v / math.log(v)) if task == "C" else (lambda v: v * math.log(v))
            w = csv.writer(f); w.writerow(["id", "prediction"])
            w.writerows((i, round(base(float(p)), 3)) for i, p in enumerate(pts))
    # reference scores on this package's own test rows, with the Kaggle metrics
    import pandas as pd
    ns_ = {}
    exec(KAGGLE_METRIC, ns_)
    solc = pd.read_csv(os.path.join(out, "solution_count.csv"))
    soln = pd.read_csv(os.path.join(out, "solution_nth.csv"))
    sub = lambda ids, vals: pd.DataFrame({"id": ids, "prediction": vals})
    cip = lambda n: n * (math.log(n) + math.log(math.log(n)) - 1 + (math.log(math.log(n)) - 2) / math.log(n))
    sc = dict(li=ns_["score_count"](solc, sub(solc.id, [_prim_li(float(x)) for x in solc.x])),
              R=ns_["score_count"](solc, sub(solc.id, [_prim_R(float(x)) for x in solc.x])),
              cip=ns_["score_nth"](soln, sub(soln.id, [cip(float(n)) for n in soln.n])),
              rinv=ns_["score_nth"](soln, sub(soln.id, [PRIMITIVES["INV_R"](float(n)) for n in soln.n])))
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(KAGGLE_README.format(**sc))
    with open(os.path.join(out, "metric.py"), "w") as f:
        f.write(KAGGLE_METRIC)
    with open(os.path.join(out, "starter.ipynb"), "w") as f:
        json.dump(_starter_nb(), f, indent=1)
    return out


KAGGLE_METRIC = '''"""Scoring for N Prime Bench (NPB-1), Kaggle custom-metric style:
score(solution, submission, row_id_column_name) -> float, lower is better.
The solution file has columns id, answer, Usage; the test file's x / n is
merged in by id (Kaggle passes the solution only, so the solution keeps x / n).

count: mean |pred - pi(x)| / (sqrt(x) / ln x)
nth:   median |pred - p_n| / ln(p_n): about how many primes away the guess is
       (the nprime harness uses the exact rank error, pi(floor pred) - n)
"""
import numpy as np
import pandas as pd


def score_count(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str = "id") -> float:
    s = solution.merge(submission, on=row_id_column_name)
    x = s["x"].astype(float)
    return float(np.mean(np.abs(s["prediction"].astype(float) - s["answer"]) / (np.sqrt(x) / np.log(x))))


def score_nth(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str = "id") -> float:
    s = solution.merge(submission, on=row_id_column_name)
    p = s["answer"].astype(float)
    return float(np.median(np.abs(s["prediction"].astype(float) - p) / np.log(p)))
'''


def _starter_nb():
    cells = [
        ("markdown", "# N Prime Bench: starter\nFit on the training range, predict far beyond it. "
                     "The baseline is Riemann's R(x); can you beat it without counting primes?"),
        ("code", "import numpy as np, pandas as pd, mpmath as mp\n"
                 "train = pd.read_csv('train_count.csv'); test = pd.read_csv('test_count.csv')\n"
                 "R = lambda x: float(mp.riemannr(x))\n"
                 "test['prediction'] = [R(x) for x in test.x]\n"
                 "test[['id','prediction']].to_csv('submission_count.csv', index=False)"),
        ("code", "train_n = pd.read_csv('train_nth.csv'); test_n = pd.read_csv('test_nth.csv')\n"
                 "def inv_R(n):\n    L = np.log(n); x = n*(L+np.log(L)-1)\n"
                 "    for _ in range(8): x -= (R(x)-n)*np.log(x)\n    return x\n"
                 "test_n['prediction'] = [inv_R(n) for n in test_n.n]\n"
                 "test_n[['id','prediction']].to_csv('submission_nth.csv', index=False)"),
    ]
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}
