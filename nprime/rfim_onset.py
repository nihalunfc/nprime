"""Emergence with frozen disorder: the one-nat / twin onset of the mean-field random-field Ising model.

H = -(1/2N)(sum s)^2 - sum h_i s_i with frozen h_i ~ N(0, sigma^2). For fixed fields the
Hubbard-Stratonovich identity makes every moment of m = (1/N) sum s a one-dimensional integral:
    w(x) ~ exp(-N x^2/(2 beta) + sum log cosh(x + beta h_i)),
    E[m^2 | h] = int w [ (mean tanh(x + beta h))^2 + mean sech^2(x + beta h)/N ] / int w.
So the order parameter is exact for any N; only the frozen fields are sampled.
Critical point: beta_c E[sech^2(beta_c h)] = 1. Twin test: phi = sqrt(E_h E[m^2]) at
beta = beta_c (1 + eps) (ordered) against beta_c (1 - eps); N* is the size where the ratio is 4.
Pure Curie-Weiss (sigma = 0) gives N* eps^2 -> 3.585 (onset theorem). The question is whether
frozen disorder keeps the exponent 2.
    python -m nprime.rfim_onset -> docs/results/EM_rfim_onset.json
"""
import json, math, time
import numpy as np
from scipy.optimize import brentq


def beta_c(sigma, n=200_001):
    if sigma == 0:
        return 1.0
    z = np.linspace(-8, 8, n); w = np.exp(-z * z / 2); w /= w.sum()
    return brentq(lambda b: b * (w / np.cosh(b * sigma * z) ** 2).sum() - 1, 0.5, 50)


def m2(N, beta, h, nx=4001):
    xs = np.linspace(-1.5 * beta, 1.5 * beta, nx)
    A = xs[:, None] + beta * h[None, :]
    lc = np.logaddexp(A, -A) - math.log(2)          # log cosh, stable
    lw = -N * xs ** 2 / (2 * beta) + lc.sum(1)
    w = np.exp(lw - lw.max()); w /= w.sum()
    t = np.tanh(A)
    return float((w * (t.mean(1) ** 2 + (1 - t * t).mean(1) / N)).sum())


def phi(N, beta, sigma, samples, rng):
    if sigma == 0:
        return math.sqrt(m2(N, beta, np.zeros(N)))
    return math.sqrt(np.mean([m2(N, beta, sigma * rng.standard_normal(N)) for _ in range(samples)]))


def nstar(eps, sigma, Ns, samples=40, seed=0):
    bc = beta_c(sigma); rows = []
    for N in Ns:
        rng = np.random.default_rng(seed + N)
        a = phi(N, bc * (1 + eps), sigma, samples, rng); b = phi(N, bc * (1 - eps), sigma, samples, rng)
        rows.append((N, a / b))
    for (n1, r1), (n2, r2) in zip(rows, rows[1:]):
        if r1 < 4 <= r2:
            f = (math.log(4) - math.log(r1)) / (math.log(r2) - math.log(r1))
            return math.exp(math.log(n1) + f * (math.log(n2) - math.log(n1))), rows
    return None, rows


def run(sigmas=(0.0, 0.3, 0.6), eps_list=(0.4, 0.3, 0.2, 0.14, 0.1)):
    t0 = time.time(); out = dict(sigmas={})
    for sg in sigmas:
        res = {}
        for e in eps_list:
            Ns = np.unique(np.round(np.geomspace(4, 60 / e ** 2.5, 28)).astype(int))
            ns, rows = nstar(e, sg, Ns)
            res[str(e)] = dict(nstar=ns, nstar_eps2=(ns * e * e if ns else None))
            print(sg, e, ns, ns * e * e if ns else None, flush=True)
        es = [float(k) for k, v in res.items() if v["nstar"]]
        slope = float(np.polyfit(np.log(es), np.log([res[str(e)]["nstar"] for e in es]), 1)[0]) if len(es) >= 3 else None
        out["sigmas"][str(sg)] = dict(beta_c=beta_c(sg), eps=res, nu_bar=-slope if slope else None)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def predict(sigma, eps, n=200):
    """Parameter-free large-N estimate. Below threshold phi^2 = (chi_th + chi_dis)/N with
    chi_th = E sech^2 / kappa and chi_dis = Var tanh / kappa^2 (kappa = 1 - beta E sech^2 at
    beta_c(1 - eps)); above it phi^2 = m0^2, the mean-field order parameter at beta_c(1 + eps).
    The twin test (ratio 4) gives N* = 16 (chi_th + chi_dis) / m0^2. chi_dis ~ eps^-2, so with
    disorder N* ~ eps^-3 for eps << sigma^2, against eps^-2 without."""
    z, w = np.polynomial.hermite_e.hermegauss(n); w = w / w.sum()
    if sigma == 0:
        b0 = 1.0
    else:
        b0 = brentq(lambda b: b * (w / np.cosh(b * sigma * z) ** 2).sum() - 1, 0.5, 10)
    bm, bp = b0 * (1 - eps), b0 * (1 + eps); h = sigma * z
    sech2 = (w / np.cosh(bm * h) ** 2).sum(); kap = 1 - bm * sech2
    vt = (w * np.tanh(bm * h) ** 2).sum()
    m0 = brentq(lambda m: m - (w * np.tanh(bp * (m + h))).sum(), 1e-9, 1.0)
    return float(16 * (sech2 / kap + vt / kap ** 2) / m0 ** 2)


def from_log(path):
    """Rebuild the result file from the run log (lines: sigma eps N* N*eps^2)."""
    out = dict(sigmas={})
    for line in open(path):
        sg, e, ns, _ = line.split()
        d = out["sigmas"].setdefault(sg, dict(beta_c=beta_c(float(sg)), eps={}))
        d["eps"][e] = dict(nstar=float(ns), nstar_eps2=float(ns) * float(e) ** 2,
                           predicted=predict(float(sg), float(e)))
    for sg, d in out["sigmas"].items():
        es = sorted(float(k) for k in d["eps"])
        d["nu_bar"] = -float(np.polyfit(np.log(es), np.log([d["eps"][str(e) if str(e) in d["eps"] else repr(e)]["nstar"] for e in es]), 1)[0])
        d["nu_bar_smallest_pair"] = -float(np.polyfit(np.log(es[:2]), np.log([d["eps"][str(e)]["nstar"] for e in es[:2]]), 1)[0])
    return out


if __name__ == "__main__":
    r = run()
    json.dump(r, open("docs/results/EM_rfim_onset.json", "w"), indent=1)
    for k, v in r["sigmas"].items(): print(k, v["beta_c"], v["nu_bar"])
