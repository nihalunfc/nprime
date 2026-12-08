"""Study Q1 (onset): the one-nat onset rule beyond the Gaussian case.

The flagship paper Q1 ("How much time is there?") says that a new phase emerges when twin
systems at distance +-eps from the threshold become distinguishable, about one nat of relative
entropy, and that this gives N* ~ eps^-(2 beta + gamma). Its derivation was Gaussian. This
module checks the three results that replace it:

  T1  Exponential-family identity (exact, any N, any model whose control parameter couples to a
      statistic T): KL(P+||P-) + KL(P-||P+) = (theta+ - theta-) (E+ T - E- T). Checked to machine
      precision on Curie-Weiss and on the mean-field Potts model.
  T2  Curie-Weiss theorem: with x = eps sqrt(N), every twin criterion has a limit,
      D_N -> D(x) = KL(Q_x || Q_-x), Q_x(y) ~ exp(-y^4/12 + x y^2/2), so N* eps^2 -> x_c^2 with
      x_c fixed by the criterion. Constants: one nat 0.8417, twin ratio 4 3.585, twin ratio 2
      0.7897; the one-nat / twin ratio is (x_1/x_4)^2 = 0.2348 (measured 0.235).
  T3  Where the 2 beta + gamma form fails: a first-order transition (mean-field 3-state Potts).
      The one-nat rule still holds, with the finite-size exponent 1 (latent heat), and its constant
      follows from a two-state limit; 2 beta + gamma = 0 would predict no onset at all.

Every number in the paper supplement comes from `run()`; `--quick` runs a small version for CI.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp

KC_POTTS3 = 4 * math.log(2)          # critical coupling of the mean-field 3-state Potts model


# ----------------------------------------------------------------------------- T1 identity
def expfam_kl(lw0, T, th_a, th_b):
    """KL(P_a||P_b), KL(P_b||P_a) and (th_a - th_b)(E_a T - E_b T) for P_th ~ exp(lw0 + th T)."""
    la, lb = lw0 + th_a * T, lw0 + th_b * T
    la, lb = la - logsumexp(la), lb - logsumexp(lb)
    pa, pb = np.exp(la), np.exp(lb)
    kab = float((pa * (la - lb)).sum())
    kba = float((pb * (lb - la)).sum())
    return kab, kba, float((th_a - th_b) * ((pa * T).sum() - (pb * T).sum()))


def cw_base(N):
    """Curie-Weiss: log binomial weights and T = M^2 / 2N (the statistic K couples to)."""
    M = np.arange(-N, N + 1, 2)
    lw0 = gammaln(N + 1) - gammaln((N + M) // 2 + 1) - gammaln((N - M) // 2 + 1)
    return M, lw0, M.astype(float) ** 2 / (2 * N)


def potts_base(N):
    """Mean-field 3-state Potts, grouped by S2 = n1^2 + n2^2 + n3^2 (the statistic K couples to).
    Returns unique S2 values, log of total multinomial weight per value, and the fraction of weight
    in each S2 class that is ordered (largest fraction above 5/9, the midpoint of 1/3 and 7/9)."""
    s2_all, lw_all = [], []
    n1 = np.arange(N + 1)
    for a in range(N + 1):            # n1 = a, n2 = b, n3 = N - a - b
        b = n1[: N - a + 1]
        c = N - a - b
        s2_all.append(a * a + b * b + c * c)
        lw_all.append(gammaln(N + 1) - gammaln(a + 1) - gammaln(b + 1) - gammaln(c + 1))
    s2 = np.concatenate(s2_all).astype(np.int64)
    lw = np.concatenate(lw_all)
    u, inv = np.unique(s2, return_inverse=True)
    g = np.full(len(u), -np.inf)
    np.logaddexp.at(g, inv, lw)
    return u.astype(float), g


def potts_kl(u, g, N, eps):
    T = u / (2 * N)
    return expfam_kl(g, T, KC_POTTS3 * (1 + eps), KC_POTTS3 * (1 - eps))


# ----------------------------------------------------------------------------- T2 Curie-Weiss limit
def _q_moment(x, f):
    return quad(lambda y: f(y) * math.exp(-y ** 4 / 12 + x * y * y / 2), -40, 40, limit=400, points=[0])[0]


def cw_limit_D(x):
    """KL(Q_x || Q_-x), Q_x(y) ~ exp(-y^4/12 + x y^2/2): the one-nat statistic of the scaling limit."""
    z, zm = _q_moment(x, lambda y: 1.0), _q_moment(-x, lambda y: 1.0)
    return x * _q_moment(x, lambda y: y * y) / z + math.log(zm / z)


def cw_limit_ratio(x):
    """E_x|y| / E_-x|y|: the twin ratio of <|m|> in the scaling limit."""
    return (_q_moment(x, abs) / _q_moment(x, lambda y: 1.0)) / (_q_moment(-x, abs) / _q_moment(-x, lambda y: 1.0))


def cw_constants():
    x1 = brentq(lambda x: cw_limit_D(x) - 1, 0.05, 10)
    x4 = brentq(lambda x: cw_limit_ratio(x) - 4, 0.05, 20)
    x2 = brentq(lambda x: cw_limit_ratio(x) - 2, 0.05, 20)
    return dict(x1=x1, x4=x4, x2=x2, c_kl=x1 ** 2, c_twin4=x4 ** 2, c_twin2=x2 ** 2, kl_over_twin=(x1 / x4) ** 2)


def cw_finite_D(N, x):
    """Exact finite-N KL between Curie-Weiss twins at K = 1 +- x / sqrt(N)."""
    _, lw0, T = cw_base(N)
    e = x / math.sqrt(N)
    return expfam_kl(lw0, T, 1 + e, 1 - e)[0]


def exp_cw(quick=False, q1_results=None):
    C = cw_constants()
    xs = [0.5, 0.9174, 1.5] if quick else [0.3, 0.6, 0.9174, 1.2, 1.5, 2.0, 2.5]
    Ns = [10 ** 3, 10 ** 4, 10 ** 5] if quick else [10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7]
    conv = [dict(x=x, D_limit=cw_limit_D(x), D_N={str(N): cw_finite_D(N, x) for N in Ns}) for x in xs]
    # identity check (T1) on a few exact laws
    ident = []
    for N, e in ((100, 0.1), (10 ** 4, 0.01), (10 ** 6, 0.001)):
        _, lw0, T = cw_base(N)
        kab, kba, rhs = expfam_kl(lw0, T, 1 + e, 1 - e)
        ident.append(dict(N=N, eps=e, J=kab + kba, rhs=rhs, rel_err=abs(kab + kba - rhs) / rhs))
    # N* eps^2 from the exact finite-N study (Q1 results), against the limit constants
    scaled = None
    if q1_results and os.path.exists(q1_results):
        cw = json.load(open(q1_results))["curie_weiss"]
        scaled = [dict(eps=r["eps"], kl=r["Nkl"] * r["eps"] ** 2 if r["Nkl"] else None,
                       twin4=r["N4"] * r["eps"] ** 2 if r["N4"] else None,
                       twin2=r["N2"] * r["eps"] ** 2 if r["N2"] else None) for r in cw["rows"]]
        # first-order correction: N* eps^2 = c (1 + a eps); fit a on eps <= 0.012
        for k, c in (("kl", C["c_kl"]), ("twin4", C["c_twin4"])):
            pts = [(s["eps"], s[k] / c - 1) for s in scaled if s[k] and s["eps"] <= 0.012]
            C["slope_a_" + k] = float(np.dot([p[0] for p in pts], [p[1] for p in pts]) / np.dot([p[0] for p in pts], [p[0] for p in pts]))
    return dict(constants=C, convergence=conv, identity=ident, scaled=scaled)


# ----------------------------------------------------------------------------- T3 first-order (Potts)
def potts_two_state(Ns):
    """Ordered/disordered weight ratio r_N at K_c, and its limit (the two-state constant)."""
    out = []
    for N in Ns:
        u, g = potts_base(N)
        g = g + KC_POTTS3 * u / (2 * N)
        ordered = u / N ** 2 > (1 / 3 + 1 / 2) / 2        # S2/N^2 = 1/3 disordered, 1/2 ordered at K_c
        out.append(dict(N=N, ln_r=float(logsumexp(g[ordered]) - logsumexp(g[~ordered]))))
    return out


def potts_ln_r_exact(K=KC_POTTS3):
    """Laplace (saddle-point) value of ln r at K_c: three ordered saddles (2/3, 1/6, 1/6) against
    the disordered one (1/3, 1/3, 1/3); r = 3 sqrt(prod x_d / prod x_o) sqrt(det H_d / det H_o),
    with H the Hessian of sum x ln x - K/2 sum x^2 in (x1, x2), x3 = 1 - x1 - x2."""
    def hess(x1, x2, x3):
        return (1 / x1 - K + 1 / x3 - K) * (1 / x2 - K + 1 / x3 - K) - (1 / x3 - K) ** 2
    hd, ho = hess(1 / 3, 1 / 3, 1 / 3), hess(2 / 3, 1 / 6, 1 / 6)
    return math.log(3) + 0.5 * math.log((1 / 27) / (2 / 3 / 36)) + 0.5 * math.log(hd / ho)


def potts_limit_D(x, ln_r):
    """Two-state scaling limit: logits ln r +- x K_c / 12, KL of the two Bernoulli laws."""
    lp, lm = ln_r + x * KC_POTTS3 / 12, ln_r - x * KC_POTTS3 / 12
    sp = lambda z: float(np.logaddexp(0.0, z))     # softplus, stable for large |z|
    p = math.exp(-sp(-lp))
    return p * (sp(-lm) - sp(-lp)) + (1 - p) * (sp(lm) - sp(lp))


def _cross(Ns, vals, level):
    for i in range(1, len(Ns)):
        if vals[i - 1] < level <= vals[i]:
            f = (math.log(level) - math.log(vals[i - 1])) / (math.log(vals[i]) - math.log(vals[i - 1]))
            return float(math.exp(math.log(Ns[i - 1]) + f * (math.log(Ns[i]) - math.log(Ns[i - 1]))))
    return None


def _fit(eps, ns):
    x = np.log([e for e, n in zip(eps, ns) if n]); y = np.log([n for n in ns if n])
    A = np.vstack([x, np.ones(len(x))]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    se = math.sqrt((r ** 2).sum() / max(1, len(x) - 2) / ((x - x.mean()) ** 2).sum()) if len(x) > 2 else float("nan")
    return dict(exponent=float(-c[0]), se=se, C=float(math.exp(c[1])), points=len(x))


def exp_potts(quick=False):
    Ns = np.unique(np.round(np.logspace(1.3, 3.0 if quick else 4.0, 14 if quick else 30)).astype(int)).tolist()
    eps = [0.04, 0.02, 0.01] if quick else [0.04, 0.028, 0.02, 0.014, 0.01, 0.007, 0.005, 0.0035, 0.0025]
    D = {e: [] for e in eps}
    ident = []
    for N in Ns:
        u, g = potts_base(N)
        for e in eps:
            kab, kba, rhs = potts_kl(u, g, N, e)
            D[e].append(kab)
            if N == Ns[-1]:
                ident.append(dict(N=N, eps=e, J=kab + kba, rhs=rhs, rel_err=abs(kab + kba - rhs) / rhs))
    Nstar = [_cross(Ns, D[e], 1.0) for e in eps]
    tw = potts_two_state([Ns[-3], Ns[-2], Ns[-1]])
    ln_r = potts_ln_r_exact()
    x1 = brentq(lambda x: potts_limit_D(x, ln_r) - 1, 1e-3, 1e3)
    x1_numeric_r = brentq(lambda x: potts_limit_D(x, tw[-1]["ln_r"]) - 1, 1e-3, 1e3)
    return dict(N=Ns, eps=eps, D={str(e): D[e] for e in eps}, Nstar=Nstar, fit=_fit(eps, Nstar),
                fit_small=_fit([e for e in eps if e <= 0.01], [n for e, n in zip(eps, Nstar) if e <= 0.01]),
                Nstar_eps=[n * e if n else None for n, e in zip(Nstar, eps)], two_state=tw, ln_r=ln_r,
                x1_two_state=x1, x1_two_state_numeric_r=x1_numeric_r, identity=ident, two_beta_plus_gamma=0.0, latent_dT=1 / 12)


# ----------------------------------------------------------------------------- run
def run(out="onset_theorem", quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results")
    R = dict(study="Q1 one-nat onset theorem", quick=quick, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    for name, f in (("curie_weiss", lambda: exp_cw(quick, os.path.join(root, "Q1_quantity_of_time.json"))),
                    ("potts", lambda: exp_potts(quick))):
        t0 = time.time()
        R[name] = f()
        log(f"{name}: {time.time() - t0:.0f} s")
        json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
    R["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
    return R
