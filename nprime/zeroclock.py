"""Study Z3: the Riemann zeros as a clock. How many instants do they tell apart?

The flagship paper's time count (Quantity of Time, Q1) for a tick sequence on a history [0, T] is
    ln N_T = H(X_t) = ln T - (1/T) sum_k g_k ln g_k,      X_t = number of ticks <= t, t uniform on [0, T],
so the count per tick is r = N_T / n = exp(-E[S ln S]) with S = gap / mean gap (the "clock rate", Q1 optimal clock).
For the primes r -> e^(gamma-1) = 0.6552 (Poisson-like gaps, conditional on Hardy-Littlewood).
Here: the same count for the zeros of zeta, against GUE/CUE random matrices.

    nprime zeroclock --out zeroclock/            full run (Odlyzko tables + own Riemann-Siegel windows), ~1 h on 4 cores
    nprime zeroclock --quick --out /tmp/zc       theory + Odlyzko tables only, ~2 min
    nprime zeroclock --theory-only --out DIR     constants and the pre-registered predictions only

Zeros are downloaded (Odlyzko's tables, GitHub mirror) or recomputed (nprime.rzeros), never stored in the repository.
"""
import json, math, os, time, datetime, urllib.request
import numpy as np
import mpmath as mp
from numpy.polynomial import chebyshev as C
from numpy.polynomial.legendre import leggauss

GAMMA = float(mp.euler)
LAM = 1.57314                      # Bogomolny-Bohigas-Leboeuf-Monastra 2006: N_eff = log(T/2pi)/sqrt(12 Lambda)
SQ = math.sqrt(12 * LAM)
ODLYZKO_SHA = "a49d7d5e9908db5c702be35031d7ab9c2bf117cd"
ODLYZKO_URL = f"https://raw.githubusercontent.com/nightbay/odzeros/{ODLYZKO_SHA}/odlyzko_data/{{name}}"
ODLYZKO = {"zeros3": 10**12 + 1, "zeros4": 10**21 + 1, "zeros5": 10**22 + 1}
RS_WINDOWS = [(1e4, 5e4), (1e5, 1e5), (1e6, 2e5), (1e7, 2e5), (1e8, 2e5), (1e9, 2e5),
              (1e10, 2e5), (1e11, 1e5), (1e12, 5e4), (1e13, 5e4)]
CALIB_MAX_N0 = 1e9                 # model C is fitted on windows with n0 <= this only (pre-registered)


def Neff(T):
    return math.log(T / (2 * math.pi)) / SQ


# ----------------------------------------------------------------------------- gap probabilities (Bornemann 2010)
def _det(kern, a, b, m=48):
    x, w = leggauss(m)
    x = (x + 1) * (b - a) / 2 + a
    w = w * (b - a) / 2
    K = kern(x[:, None], x[None, :])
    A = np.sqrt(w)[:, None] * K * np.sqrt(w)[None, :]
    return np.linalg.det(np.eye(m) - A)


def E_gue(s):
    return 1.0 if s <= 0 else _det(lambda x, y: np.sinc(x - y), 0, s)


def _Epm(s, sg):
    return 1.0 if s <= 0 else _det(lambda x, y: np.sinc(x - y) + sg * np.sinc(x + y), 0, s / 2)


def E_goe(s):
    return _Epm(s, +1)


def E_gse(s):
    return 0.5 * (_Epm(2 * s, 1) + _Epm(2 * s, -1))


def E_cue(N):
    """Gap probability of CUE(N), spacing unit 1; valid for real N (Bogomolny's continuation)."""
    def f(s):
        if s <= 0:
            return 1.0

        def k(x, y):
            d = x - y
            with np.errstate(invalid="ignore", divide="ignore"):
                K = np.sin(np.pi * d) / (N * np.sin(np.pi * d / N))
            K[np.isnan(K)] = 1.0
            return K
        return _det(k, 0, s)
    return f


def spacing_moments(E, smax=6.0, deg=140):
    """p = E''; returns norm, mean, var, E[s ln s], differential entropy."""
    k = np.arange(deg + 1)
    t = np.cos(np.pi * (k + 0.5) / (deg + 1))
    s = (t + 1) * smax / 2
    c = C.chebfit(t, np.array([E(v) for v in s]), deg)
    c2 = C.chebder(c, 2) * (2 / smax) ** 2
    x, w = leggauss(400)
    x = (x + 1) * smax / 2
    w = w * smax / 2
    p = C.chebval(2 * x / smax - 1, c2)
    pc = np.clip(p, 1e-300, None)
    return dict(norm=float(w @ p), mean=float(w @ (x * p)), var=float(w @ (x * x * p) - (w @ (x * p)) ** 2),
                slns=float(w @ (x * np.log(x) * p)), H=float(-(w @ (p * np.log(pc)))))


def wigner_r(beta):
    """Closed form for the Wigner surmise p = a s^beta exp(-b s^2): r = Gamma(1+b/2)/Gamma((1+b)/2) * exp(-psi(1+b/2)/2)."""
    b = mp.mpf(beta)
    return float(mp.gamma(1 + b / 2) / mp.gamma((1 + b) / 2) * mp.exp(-mp.psi(0, 1 + b / 2) / 2))


def gamma_r(k):
    """Gamma(k) spacings (k=1 Poisson, k=2 semi-Poisson): r = k exp(-psi(k+1))."""
    return float(k * mp.exp(-mp.psi(0, k + 1)))


def frontier_r(h):
    """Largest r at mean 1 and differential entropy h (Q1 optimal-clock frontier): Gibbs p ~ exp(-a s - b s ln s)."""
    from scipy.optimize import brentq
    s = np.linspace(1e-9, 40, 400001)

    def law(b):
        # choose a so that the mean is 1
        def mean_minus_1(a):
            lw = -a * s - b * s * np.log(s)
            lw -= lw.max()
            p = np.exp(lw)
            return np.trapezoid(s * p, s) / np.trapezoid(p, s) - 1
        a = brentq(mean_minus_1, -60, 60)
        lw = -a * s - b * s * np.log(s)
        lw -= lw.max()
        p = np.exp(lw)
        p /= np.trapezoid(p, s)
        pc = np.clip(p, 1e-300, None)
        return float(-np.trapezoid(p * np.log(pc), s)), float(np.trapezoid(s * np.log(s) * p, s))
    b = brentq(lambda b: law(b)[0] - h, 1e-6, 60)
    return math.exp(-law(b)[1]), b


def closed_form_search(x, tol):
    """Try simple combinations q0 + q1*gamma + q2*ln(pi) + q3*ln2 (small rationals) for x; report hits within tol."""
    hits = []
    from fractions import Fraction
    qs = sorted({Fraction(a, b) for a in range(-6, 7) for b in (1, 2, 3, 4, 6, 8)})
    L = {"gamma": GAMMA, "ln_pi": math.log(math.pi), "ln2": math.log(2)}
    for q1 in qs:
        for q2 in qs:
            for q3 in qs:
                rest = x - float(q1) * L["gamma"] - float(q2) * L["ln_pi"] - float(q3) * L["ln2"]
                for q0 in qs:
                    if abs(rest - float(q0)) < tol:
                        hits.append(f"{q0} + {q1} gamma + {q2} ln pi + {q3} ln 2")
    return hits


def theory():
    out = {"constants": {"gamma": GAMMA, "e^(gamma-1)": math.exp(GAMMA - 1), "e^(2(gamma-1))": math.exp(2 * (GAMMA - 1))}}
    ens = {}
    for name, E in (("GOE", E_goe), ("GUE", E_gue), ("GSE", E_gse)):
        m = spacing_moments(E)
        m2 = spacing_moments(E, 6.5, 180)
        m["r"] = math.exp(-m["slns"])
        m["slns_err"] = abs(m["slns"] - m2["slns"])
        ens[name] = m
    ens["Poisson"] = dict(var=1.0, slns=1 - GAMMA, r=math.exp(GAMMA - 1), H=1.0)
    out["ensembles"] = ens
    out["wigner"] = {str(b): wigner_r(b) for b in (1, 2, 4)}
    out["wigner_GUE_closed_form"] = "(2/sqrt(pi)) e^((gamma-1)/2)"
    out["wigner_GUE_check"] = 2 / math.sqrt(math.pi) * math.exp((GAMMA - 1) / 2)
    out["gamma_family"] = {str(k): gamma_r(k) for k in (1, 2, 3, 5, 1 / ens["GUE"]["var"])}
    # finite N: CUE(N) and its 1/N^2 expansion
    Ns = np.array([20., 30., 40., 60., 80., 120.])
    e = np.array([spacing_moments(E_cue(N))["slns"] for N in Ns])
    A = np.vstack([np.ones_like(Ns), Ns ** -2, Ns ** -4]).T
    c = np.linalg.lstsq(A, e, rcond=None)[0]
    out["cue"] = dict(N=Ns.tolist(), slns=e.tolist(), fit_inf=float(c[0]), a2=float(c[1]), a4=float(c[2]))
    small = {}
    for N in (3, 4, 5, 6, 8, 10):     # exact finite-N (integer) via the circular kernel, s < N
        small[str(N)] = spacing_moments(E_cue(float(N)), smax=min(6.0, N - 1e-9), deg=140)["slns"]
    out["cue_small_N"] = small
    # optimal-clock frontier at the GUE spacing entropy: how efficiently does level repulsion buy instants?
    for name in ("GOE", "GUE", "GSE"):
        rs, b = frontier_r(ens[name]["H"])
        ens[name]["frontier_r"] = rs
        ens[name]["efficiency"] = ens[name]["r"] / rs
    out["closed_form_hits_GUE_ln_r"] = closed_form_search(-ens["GUE"]["slns"], 3e-8)
    return out


# ----------------------------------------------------------------------------- models for zeros at height T
def model_slns(T, th, which="A", c3=None):
    """E[s ln s] at height T. A: CUE(N_eff) to O(N^-4). C: A plus c3/N^3 fitted on low windows."""
    N = Neff(T)
    cue = th["cue"]
    # a2 = -1/12 exactly: Forrester-Shen (2025) operator P1 = -(1/12)(s^2 P0)'' gives <s ln s> shift -<s>/12
    v = th["ensembles"]["GUE"]["slns"] - 1 / (12 * N ** 2) + cue["a4"] / N ** 4
    if which == "C":
        v += c3 / N ** 3
    return v


def whole_history_prediction(T, th, which="A", c3=None, tmin=None):
    """ln r_whole = -<e(t)>_t - J,  J = ln<rho> - <ln rho> over the history, rho(t) = log(t/2pi)/2pi.

    e(t) = local E[s ln s] from the model; time average over [tmin, T] (below N_eff=1.2 the GUE value is used)."""
    t = np.exp(np.linspace(math.log(tmin or 14.134725), math.log(T), 200001))
    wt = np.gradient(t)
    rho = np.log(t / (2 * np.pi)) / (2 * np.pi)
    Nn = np.log(t / (2 * np.pi)) / SQ
    e = np.full_like(t, th["ensembles"]["GUE"]["slns"])
    ok = Nn > 1.2
    e[ok] = [model_slns(x, th, which, c3) for x in t[ok][::1]] if ok.sum() < 5000 else \
        np.interp(t[ok], t[ok][::50], [model_slns(x, th, which, c3) for x in t[ok][::50]])
    W = wt.sum()
    J = math.log((wt @ rho) / W) - (wt @ np.log(rho)) / W
    return float(-(wt @ e) / W - J), float(J)


# ----------------------------------------------------------------------------- data
def _get(name, cache):
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, name)
    if not os.path.exists(p):
        urllib.request.urlretrieve(ODLYZKO_URL.format(name=name), p + ".part")
        os.replace(p + ".part", p)
    return p


def read_odlyzko(path):
    """Returns (offset C, values d) with gamma = C + d."""
    txt = open(path).read().split("\n")
    C0 = 0
    vals = []
    for line in txt:
        s = line.strip()
        if not s:
            continue
        try:
            vals.append(float(s))
        except ValueError:
            for tok in s.replace(",", " ").split():
                if tok.isdigit() and len(tok) >= 10 and C0 == 0:
                    C0 = int(tok)
    return C0, np.array(vals)


def unfold_exact(C0, d):
    """x = smooth Riemann-von Mangoldt N(C0 + d), relative to its value at C0, in high precision."""
    if C0 == 0:
        t = d
        return t / (2 * np.pi) * np.log(t / (2 * np.pi * np.e)) + 7 / 8 + 1 / (48 * np.pi * t)
    t0 = mp.mpf(C0)
    d1 = float(mp.log(t0 / (2 * mp.pi)) / (2 * mp.pi))
    d2 = float(1 / (2 * mp.pi * t0))
    return d * d1 + d * d * d2 / 2


def slns_stats(s, B=100, nb=400, seed=1):
    S = s / s.mean()
    v = S * np.log(S)
    n = len(v) // B
    blocks = v[:n * B].reshape(n, B).mean(1)
    rng = np.random.default_rng(seed)
    boot = [blocks[rng.integers(0, n, n)].mean() for _ in range(nb)]
    return float(v.mean()), float(np.std(boot))


def whole_history(t):
    """Exact time count of the zero clock on [0, t_n]: ticks at the zeros, X_t = #zeros <= t."""
    g = np.diff(np.concatenate([[0.0], t]))
    T = t[-1]
    lnNT = math.log(T) - float(np.sum(g * np.log(g))) / T
    return lnNT, lnNT - math.log(len(t))


def crosscheck(cache, rs_cache):
    """Own Riemann-Siegel zeros at zero 10^12 against Odlyzko's table, one to one."""
    f = os.path.join(rs_cache, "z_1e+12.npz")
    if not os.path.exists(f):
        return None
    C0, d = read_odlyzko(_get("zeros3", cache))
    r = np.load(f)
    a = r["d"] + (float(r["t0"]) - C0)
    i = int(np.argmin(np.abs(a - d[0])))
    m = a[i:i + len(d)] - d
    return dict(n=int(len(m)), max_abs_diff=float(np.abs(m).max()), median_abs_diff=float(np.median(np.abs(m))))


# ----------------------------------------------------------------------------- run
def preregister(th, out):
    """Predictions written before any zero window is analysed."""
    rows = []
    for name, n0 in ODLYZKO.items():
        rows.append(dict(window=f"Odlyzko {name}", n0=n0, T_note="from table header"))
    for n0, K in RS_WINDOWS:
        rows.append(dict(window=f"RS {n0:.0e}", n0=n0, K=K))
    from nprime.rzeros.rs import t_of_index
    for r in rows:
        T = float(t_of_index(int(r["n0"])))
        r["T"] = T
        r["Neff"] = Neff(T)
        r["slns_GUE"] = th["ensembles"]["GUE"]["slns"]
        r["slns_A"] = model_slns(T, th, "A")
        r["r_A"] = math.exp(-r["slns_A"])
    lnr_whole_A, J = whole_history_prediction(1.1e6, th, "A")
    pre = dict(made_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               hypothesis="H-Z3: the zeros' clock rate r = N_T/n tends to r_GUE (Gaudin) and, at height T, follows "
                          "CUE(N_eff) (model A); model C adds c3/N_eff^3 fitted ONLY on windows n0 <= 1e9 and must "
                          "predict the 7 windows above 1e9 (RS 1e10..1e13, Odlyzko 1e12/1e21/1e22) within 2 standard errors.",
               refutation="H-Z3 refuted if the zeros' r at the 1e21/1e22 windows differs from r_GUE by more than "
                          "3 s.e. in the direction away from CUE(N_eff), or if model C misses >= 3 of the 7 "
                          "out-of-sample windows at 2 s.e.",
               r_GUE=th["ensembles"]["GUE"]["r"], r_primes_limit=math.exp(GAMMA - 1),
               windows=rows,
               whole_history_first_2e6=dict(T_approx=1.1e6, lnr_pred_A=lnr_whole_A, J=J, r_pred_A=math.exp(lnr_whole_A)))
    json.dump(pre, open(os.path.join(out, "preregistration.json"), "w"), indent=1)
    return pre


def run(out="zeroclock", quick=False, theory_only=False, cache="data/zeros", rs_cache="data/rzeros"):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    thf = os.path.join(out, "theory.json")
    if os.path.exists(thf):
        th = json.load(open(thf))
    else:
        th = theory()
        json.dump(th, open(thf, "w"), indent=1)
    print("theory", round(time.time() - t0, 1), "s; r_GUE", th["ensembles"]["GUE"]["r"], flush=True)
    pf = os.path.join(out, "preregistration.json")
    pre = json.load(open(pf)) if os.path.exists(pf) else preregister(th, out)
    if theory_only:
        return th, pre
    R = dict(study="Z3 zero clock", theory=th, preregistration_made_utc=pre["made_utc"], windows=[])
    # first 2,001,052 zeros (Odlyzko zeros6): whole history and local windows
    C0, t = read_odlyzko(_get("zeros6" if not quick else "zeros1", cache))
    lnNT, lnr = whole_history(t)
    x = unfold_exact(0, t)
    pred, J = whole_history_prediction(float(t[-1]), th, "A")
    R["whole_history"] = dict(n=len(t), T=float(t[-1]), ln_NT=lnNT, ln_r=lnr, r=math.exp(lnr), lnr_pred_A=pred,
                              r_pred_A=math.exp(pred), J=J, r_primes_limit=math.exp(GAMMA - 1))
    print("whole", R["whole_history"], flush=True)
    s_all = np.diff(x)
    edges = [0, 10**3, 10**4, 10**5, 3 * 10**5, 10**6, len(s_all)]
    for a, b in zip(edges[:-1], edges[1:]):
        if a >= len(s_all) - 1:
            continue
        b = min(b, len(s_all))
        s = s_all[a:b]
        T = float(np.exp(np.mean(np.log(t[a:b + 1]))))
        m, se = slns_stats(s)
        R["windows"].append(dict(src="odlyzko-low", n0=a + 1, n=len(s), T=T, Neff=Neff(T), slns=m, se=se,
                                 slns_A=model_slns(T, th, "A") if Neff(T) > 1.2 else None))
    for name, n0 in ODLYZKO.items():
        C0, d = read_odlyzko(_get(name, cache))
        s = np.diff(unfold_exact(C0, d))
        T = float(C0)
        m, se = slns_stats(s)
        R["windows"].append(dict(src="odlyzko", table=name, n0=n0, n=len(s), T=T, Neff=Neff(T), slns=m, se=se,
                                 slns_A=model_slns(T, th, "A")))
    if not quick:
        from nprime.rzeros.study import get_zeros
        from nprime.rzeros.stats import unfold
        os.makedirs(rs_cache, exist_ok=True)
        C6, t6 = read_odlyzko(_get("zeros6", cache))
        for n0, K in RS_WINDOWS:
            tt = time.time()
            if n0 + K <= len(t6):      # inside Odlyzko's first 2,001,052 zeros: use his table (same zeros, 1e-9 accuracy)
                z = t6[int(n0) - 1:int(n0 + K) - 1]
                z0, d, src = float(z[0]), z - z[0], "odlyzko6"
            else:
                z0, d, src = get_zeros(n0, K, rs_cache)
            s = np.diff(unfold(z0, d))
            T = float(np.exp(np.mean(np.log(z0 + d))))
            m, se = slns_stats(s)
            R["windows"].append(dict(src="rs-" + src, n0=n0, n=len(s), T=T, Neff=Neff(T), slns=m, se=se,
                                     slns_A=model_slns(T, th, "A"), seconds=time.time() - tt))
            print(R["windows"][-1], flush=True)
        R["crosscheck_1e12"] = crosscheck(cache, rs_cache)
    # model C: c3 fitted on calibration windows only, then out-of-sample
    W = [w for w in R["windows"] if w["slns_A"] is not None and w["Neff"] >= 2.0]
    cal = [w for w in W if w["n0"] <= CALIB_MAX_N0]
    g = th["ensembles"]["GUE"]["slns"]
    if cal:
        N = np.array([w["Neff"] for w in cal]); y = np.array([w["slns"] - w["slns_A"] for w in cal])
        wt = 1 / np.array([w["se"] for w in cal]) ** 2
        c3 = float(np.sum(wt * y * N ** -3) / np.sum(wt * N ** -6))
        c3se = float(1 / math.sqrt(np.sum(wt * N ** -6)))
        R["modelC"] = dict(c3=c3, se=c3se, calibration=[w["n0"] for w in cal])
        for w in R["windows"]:
            if w["slns_A"] is None:
                continue
            w["slns_C"] = model_slns(w["T"], th, "C", c3)
            w["z_GUE"] = (w["slns"] - g) / w["se"]
            w["z_A"] = (w["slns"] - w["slns_A"]) / w["se"]
            w["z_C"] = (w["slns"] - w["slns_C"]) / w["se"]
            w["out_of_sample"] = w["n0"] > CALIB_MAX_N0
            w["r"] = math.exp(-w["slns"])
        oos = [w for w in R["windows"] if w.get("out_of_sample")]
        R["modelC"]["oos_misses_2se"] = int(sum(abs(w["z_C"]) > 2 for w in oos))
        R["modelC"]["oos_n"] = len(oos)
        predC, _ = whole_history_prediction(R["whole_history"]["T"], th, "C", c3)
        R["whole_history"]["lnr_pred_C"] = predC
        R["whole_history"]["r_pred_C"] = math.exp(predC)
    # GUE sanity: simulated CUE(N) matrices against the Fredholm values
    from nprime.rzeros.cue import cue_spacings
    rng = np.random.default_rng(20261208)
    R["cue_sim"] = []
    for N, nm in ((10, 40000 if not quick else 4000), (40, 10000 if not quick else 1000)):
        sp = cue_spacings(N, nm, rng).ravel()
        m, se = slns_stats(sp, B=N)
        R["cue_sim"].append(dict(N=N, slns=m, se=se,
                                 fredholm=th["cue_small_N"].get(str(N), th["ensembles"]["GUE"]["slns"] + th["cue"]["a2"] / N ** 2 + th["cue"]["a4"] / N ** 4)))
    R["seconds"] = time.time() - t0
    json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1)
    return R


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="zeroclock")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--theory-only", action="store_true")
    a = ap.parse_args()
    run(a.out, a.quick, a.theory_only)


# ----------------------------------------------------------------------------- figures
def running_r(t):
    """r(n) = N_T/n for the history [0, t_n], every n."""
    g = np.diff(np.concatenate([[0.0], t]))
    cs = np.cumsum(g * np.log(g))
    n = np.arange(1, len(t) + 1)
    return n, np.exp(np.log(t) - cs / t - np.log(n))


def prime_ticks(n):
    N = int(n * (math.log(n) + math.log(math.log(n)) + 2))
    s = np.ones(N + 1, bool)
    s[:2] = False
    for p in range(2, int(N ** 0.5) + 1):
        if s[p]:
            s[p * p::p] = False
    return np.nonzero(s)[0][:n].astype(float)


def figures(R, out, cache="data/zeros"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    th = R["theory"]
    E = th["ensembles"]
    BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#777777"
    os.makedirs(out, exist_ok=True)
    # 1. ladder
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    items = [("ideal quantum clock\n(per level) $e^{2(\\gamma-1)}$", th["constants"]["e^(2(gamma-1))"], GREY),
             ("primes (Poisson)\n$e^{\\gamma-1}$", E["Poisson"]["r"], ORANGE),
             ("GOE", E["GOE"]["r"], GREEN), ("GUE\n(Riemann zeros)", E["GUE"]["r"], BLUE), ("GSE", E["GSE"]["r"], GREEN),
             ("equal gaps\n(ceiling)", 1.0, GREY)]
    ax.bar(range(len(items)), [v for _, v, _ in items], color=[c for *_, c in items])
    for i, (_, v, _) in enumerate(items):
        ax.text(i, v + 0.015, f"{v:.4f}", ha="center", fontsize=8)
    ax.axhline(th["wigner"]["2"], color=BLUE, ls=":", lw=1)
    ax.set_xticks(range(len(items)), [k for k, *_ in items], fontsize=7.5)
    ax.set_ylabel("instants per tick  $r=N_T/n$")
    ax.set_ylim(0, 1.1)
    ax.set_title("How many instants each clock tells apart, per tick (limit)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "zc1_ladder.png"), dpi=160); fig.savefig(os.path.join(out, "zc1_ladder.pdf")); plt.close(fig)
    # 2. windows vs N_eff
    fig, ax = plt.subplots(figsize=(7.2, 4))
    W = [w for w in R["windows"] if w.get("slns_A") is not None]
    for w in W:
        col = BLUE if not w.get("out_of_sample") else ORANGE
        mk = "o" if w["src"].startswith("rs") else ("s" if w["src"] == "odlyzko" else "^")
        ax.errorbar(1 / w["Neff"] ** 2, -w["slns"], yerr=2 * w["se"], fmt=mk, color=col, ms=4, capsize=2)
    x = np.linspace(0, 0.4, 200)
    g = E["GUE"]["slns"]
    ax.plot(x, -(g - x / 12 + th["cue"]["a4"] * x ** 2), color=GREY, label="model A: CUE($N_{\\rm eff}$), slope 1/12")
    if "modelC" in R:
        ax.plot(x, -(g - x / 12 + th["cue"]["a4"] * x ** 2 + R["modelC"]["c3"] * x ** 1.5), color=GREEN, ls="--", label=f"model C: + $c_3/N^3$, $c_3$={R['modelC']['c3']:.3f}")
    ax.axhline(-g, color=BLUE, lw=0.8, ls=":", label="GUE limit")
    ax.set_xlabel("$1/N_{\\rm eff}^2$  (height decreases to the right)")
    ax.set_ylabel("$\\ln r = -E[S\\ln S]$")
    ax.set_xlim(0, 0.3)
    ax.legend(fontsize=8)
    ax.set_title("Zeros' clock rate by height (blue: calibration, orange: out of sample; ±2 s.e.)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "zc2_height.png"), dpi=160); fig.savefig(os.path.join(out, "zc2_height.pdf")); plt.close(fig)
    # 3. running r(n), zeros vs primes
    C0, t = read_odlyzko(_get("zeros6" if R["whole_history"]["n"] > 10**5 else "zeros1", cache))
    nz, rz = running_r(t)
    p = prime_ticks(len(t))
    npr, rp = running_r(p)
    idx = np.unique(np.geomspace(10, len(t), 400).astype(int)) - 1
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.semilogx(nz[idx], rz[idx], color=BLUE, label=f"Riemann zeros (Odlyzko, first {len(t):,})")
    ax.semilogx(npr[idx], rp[idx], color=ORANGE, label=f"primes (first {len(t):,})")
    ax.axhline(E["GUE"]["r"], color=BLUE, ls=":", lw=1, label=f"GUE limit {E['GUE']['r']:.4f}")
    ax.axhline(E["Poisson"]["r"], color=ORANGE, ls=":", lw=1, label=f"$e^{{\\gamma-1}}$ = {E['Poisson']['r']:.4f}")
    ax.set_xlabel("ticks $n$"); ax.set_ylabel("instants per tick $N_T/n$ (whole history)")
    ax.legend(fontsize=8); ax.set_ylim(0.6, 1.0)
    fig.tight_layout(); fig.savefig(os.path.join(out, "zc3_running.png"), dpi=160); fig.savefig(os.path.join(out, "zc3_running.pdf")); plt.close(fig)
    R["running_final"] = dict(zeros=float(rz[-1]), primes=float(rp[-1]), n=int(len(t)))
    return R
