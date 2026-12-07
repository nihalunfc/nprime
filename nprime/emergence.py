"""Emergence: at what group size does a collective phenomenon appear, and what starts it?

Four systems, one yardstick.

  E1  Percolation (Erdos-Renyi): when does one giant cluster appear?           continuous
  E2  Synchronisation (Kuramoto): when do oscillators start to beat together?  continuous
  E3  Cascades (Watts threshold model): when does one seed tip a whole crowd?  discontinuous
  E4  Erdos-Kac (number theory): when does the bell curve of prime factors appear?

The yardstick for continuous transitions is finite-size scaling.  A system at distance
eps above its threshold only *shows* the collective once N passes the crossover size
N*(eps) = C * eps^(-nu_bar).  We measure N*(eps) directly as the N where the finite
system reaches half of its infinite-size order parameter and fit nu_bar.

Everything here is seeded and regenerates in a few minutes; nothing big is stored.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

GOLD = (math.sqrt(5.0) - 1.0) / 2.0

# --------------------------------------------------------------------------- E1 percolation


@njit(cache=True)
def _find(par, x):
    r = x
    while par[r] != r:
        r = par[r]
    while par[x] != r:
        nx = par[x]
        par[x] = r
        x = nx
    return r


@njit(cache=True)
def er_largest_curve(n, cs, seed):
    """Newman-Ziff: add random edges one by one; largest-cluster fraction at each mean degree c.

    Mean degree c means c*n/2 edges (G(n, M) model; self-loops/multi-edges are O(1/n))."""
    np.random.seed(seed)
    par = np.arange(n)
    size = np.ones(n, np.int64)
    big = 1
    out = np.empty(len(cs))
    m = 0
    for k in range(len(cs)):
        target = int(cs[k] * n / 2.0)
        while m < target:
            a = np.random.randint(n)
            b = np.random.randint(n)
            ra = _find(par, a)
            rb = _find(par, b)
            if ra != rb:
                if size[ra] < size[rb]:
                    ra, rb = rb, ra
                par[rb] = ra
                size[ra] += size[rb]
                if size[ra] > big:
                    big = size[ra]
            m += 1
        out[k] = big / n
    return out


@njit(parallel=True, cache=True)
def er_batch(n, cs, seeds):
    res = np.empty((len(seeds), len(cs)))
    for s in prange(len(seeds)):
        res[s] = er_largest_curve(n, cs, seeds[s])
    return res


def er_infinite(c):
    """Giant-component fraction S solving S = 1 - exp(-c S) (exact as n -> infinity)."""
    if c <= 1:
        return 0.0
    s = 1.0
    for _ in range(500):
        s = 1 - math.exp(-c * s)
    return s


# --------------------------------------------------------------------------- E2 Kuramoto


def _norm_ppf(u):
    from scipy.special import ndtri
    return ndtri(u)


def frequencies(n, scheme, rng):
    """Natural frequencies, all drawn from the same bell curve N(0,1); only the *way* we draw differs.

    random  : independent random draws (what nature usually does)
    regular : evenly spaced quantiles (a perfectly planned population)
    golden  : quantile of frac(i * golden ratio)  (Weyl, equidistributed)
    sqrtp   : quantile of frac(sqrt(p_i)) for the first n primes (equidistributed: theorem)
    """
    i = np.arange(1, n + 1)
    if scheme == "random":
        w = rng.standard_normal(n)
    elif scheme == "regular":
        w = _norm_ppf((i - 0.5) / n)
    elif scheme == "golden":
        u = np.mod(i * GOLD + rng.random(), 1.0)
        w = _norm_ppf(np.clip(u, 0.5 / n, 1 - 0.5 / n))
    elif scheme == "sqrtp":
        from nprime.sieve import primes_between
        lim = max(100, int(n * (math.log(n + 2) + math.log(math.log(n + 3)) + 3)))
        p = primes_between(2, lim)[:n].astype(np.float64)
        u = np.mod(np.sqrt(p), 1.0)
        w = _norm_ppf(np.clip(u, 0.5 / n, 1 - 0.5 / n))
    else:
        raise ValueError(scheme)
    return w - w.mean()  # co-rotating frame


@njit(cache=True)
def _kura_one(w, th, K, dt, nburn, nmeas):
    n = len(w)
    acc = 0.0
    k1 = np.empty(n)
    th2 = np.empty(n)
    for step in range(nburn + nmeas):
        # Heun step on the mean-field form dtheta_i = w_i + K r sin(psi - theta_i)
        sx = 0.0
        sy = 0.0
        for i in range(n):
            sx += math.cos(th[i])
            sy += math.sin(th[i])
        sx /= n
        sy /= n
        for i in range(n):
            k1[i] = w[i] + K * (sy * math.cos(th[i]) - sx * math.sin(th[i]))
            th2[i] = th[i] + dt * k1[i]
        sx2 = 0.0
        sy2 = 0.0
        for i in range(n):
            sx2 += math.cos(th2[i])
            sy2 += math.sin(th2[i])
        sx2 /= n
        sy2 /= n
        for i in range(n):
            k2 = w[i] + K * (sy2 * math.cos(th2[i]) - sx2 * math.sin(th2[i]))
            th[i] += 0.5 * dt * (k1[i] + k2)
        if step >= nburn:
            acc += math.sqrt(sx * sx + sy * sy)
    return acc / nmeas


@njit(parallel=True, cache=True)
def kura_batch(W, TH, K, dt, nburn, nmeas):
    out = np.empty(W.shape[0])
    for s in prange(W.shape[0]):
        th = TH[s].copy()
        out[s] = _kura_one(W[s], th, K, dt, nburn, nmeas)
    return out


def kura_run(n, K, scheme, samples, seed=0, dt=0.1, T_burn=150.0, T_meas=150.0, init="random"):
    rng = np.random.default_rng(seed)
    W = np.stack([frequencies(n, scheme, rng) for _ in range(samples)])
    if init == "random":
        TH = rng.uniform(0, 2 * np.pi, (samples, n))
    else:  # all in phase: start fully synchronised
        TH = np.zeros((samples, n))
    return kura_batch(W, TH, K, dt, int(T_burn / dt), int(T_meas / dt))


def kura_infinite(K, sigma=1.0):
    """Infinite-N order parameter r for Gaussian g(w): r = K r * int cos^2 g(K r sin) (self-consistency)."""
    Kc = 2.0 / (math.pi * (1 / math.sqrt(2 * math.pi) / sigma))
    if K <= Kc:
        return 0.0
    th = np.linspace(-np.pi / 2, np.pi / 2, 4001)

    def f(r):
        g = np.exp(-(K * r * np.sin(th)) ** 2 / (2 * sigma**2)) / (math.sqrt(2 * math.pi) * sigma)
        return K * np.trapezoid(np.cos(th) ** 2 * g, th) - 1.0

    lo, hi = 1e-12, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


KC = 2.0 / (math.pi / math.sqrt(2 * math.pi))  # 1.5958 for sigma = 1

# --------------------------------------------------------------------------- E3 Watts cascades


@njit(cache=True)
def _er_csr(n, z, seed):
    np.random.seed(seed)
    m = np.random.poisson(z * n / 2.0)
    a = np.random.randint(0, n, m)
    b = np.random.randint(0, n, m)
    deg = np.zeros(n + 1, np.int64)
    for k in range(m):
        if a[k] != b[k]:
            deg[a[k] + 1] += 1
            deg[b[k] + 1] += 1
    for i in range(n):
        deg[i + 1] += deg[i]
    adj = np.empty(deg[n], np.int64)
    fill = deg[:-1].copy()
    for k in range(m):
        if a[k] != b[k]:
            adj[fill[a[k]]] = b[k]
            fill[a[k]] += 1
            adj[fill[b[k]]] = a[k]
            fill[b[k]] += 1
    return deg, adj


@njit(cache=True)
def watts_one(n, z, phi, seed_frac, seed):
    """Fraction finally active.  A node adopts once >= phi of its neighbours have adopted."""
    ptr, adj = _er_csr(n, z, seed)
    act = np.zeros(n, np.uint8)
    cnt = np.zeros(n, np.int64)
    queue = np.empty(n, np.int64)
    qh = 0
    qt = 0
    nseed = max(1, int(round(seed_frac * n)))
    perm = np.random.permutation(n)
    for k in range(nseed):
        v = perm[k]
        act[v] = 1
        queue[qt] = v
        qt += 1
    while qh < qt:
        v = queue[qh]
        qh += 1
        for e in range(ptr[v], ptr[v + 1]):
            u = adj[e]
            if act[u] == 0:
                cnt[u] += 1
                d = ptr[u + 1] - ptr[u]
                if cnt[u] >= phi * d:
                    act[u] = 1
                    queue[qt] = u
                    qt += 1
    return qt / n


@njit(parallel=True, cache=True)
def watts_batch(n, z, phi, seed_frac, seeds):
    out = np.empty(len(seeds))
    for s in prange(len(seeds)):
        out[s] = watts_one(n, z, phi, seed_frac, seeds[s])
    return out


# --------------------------------------------------------------------------- E4 Erdos-Kac


@njit(cache=True)
def _omega_window(lo, L, primes):
    """omega(n) = number of distinct prime factors, for n in [lo, lo+L), lo+L <= (max prime)^2."""
    rem = np.empty(L, np.int64)
    om = np.zeros(L, np.int64)
    for i in range(L):
        rem[i] = lo + i
    for p in primes:
        if p * p > lo + L:
            break
        start = ((lo + p - 1) // p) * p
        for m in range(start, lo + L, p):
            i = m - lo
            om[i] += 1
            r = rem[i] // p
            while r % p == 0:
                r //= p
            rem[i] = r
    for i in range(L):
        if rem[i] > 1:
            om[i] += 1
    return om


# --------------------------------------------------------------------------- experiments
# Each returns plain dicts (JSON-able).  "quick" shrinks every grid for CI.


def exp_percolation(quick=False):
    Ns = [10**2, 10**3, 10**4] if quick else [int(round(10 ** (k / 2))) for k in range(4, 15)]
    eps = np.logspace(-2.2, -0.3, 6 if quick else 14)
    cs = np.sort(np.concatenate([1 - eps, [1.0], 1 + eps]))
    curve_c = np.linspace(0.0, 3.0, 61)
    out = {"N": Ns, "eps": eps.tolist(), "c": cs.tolist(), "S": [], "S_sd": [], "curve_c": curve_c.tolist(), "curve": []}
    for n in Ns:
        samples = int(np.clip(3e7 / n, 16, 3000)) if not quick else 16
        r = er_batch(n, cs, np.arange(samples) + 7919 * n % 100003)
        out["S"].append(r.mean(0).tolist())
        out["S_sd"].append(r.std(0).tolist())
        rc = er_batch(n, curve_c, np.arange(min(samples, 64)) + 31)
        out["curve"].append(rc.mean(0).tolist())
    out["curve_inf"] = [er_infinite(c) for c in curve_c]
    return out


def exp_kuramoto(quick=False, schemes=("random", "regular", "golden", "sqrtp")):
    Ns = [50, 200, 800] if quick else [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
    eps = np.logspace(-1.3, -0.3, 3 if quick else 7)
    Ks = np.sort(np.concatenate([KC * (1 - eps), KC * (1 + eps)]))
    T = 60.0 if quick else 150.0
    out = {"N": Ns, "eps": eps.tolist(), "K": Ks.tolist(), "Kc": KC, "r": {}, "r_sd": {},
           "r_inf": [kura_infinite(k) for k in Ks]}
    for sc in schemes:
        out["r"][sc] = []
        out["r_sd"][sc] = []
        for n in Ns:
            if sc == "random":
                samples = int(np.clip(1.6e5 / n, 16, 400))
            else:
                samples = int(np.clip(2e4 / n, 4, 50))
            if quick:
                samples = 4
            row, sd = [], []
            for j, K in enumerate(Ks):
                r = kura_run(n, K, sc, samples, seed=1000 * j + n, T_burn=T, T_meas=T)
                row.append(float(r.mean()))
                sd.append(float(r.std()))
            out["r"][sc].append(row)
            out["r_sd"][sc].append(sd)
    return out


def exp_kuramoto_det(quick=False):
    """Deterministic frequency layouts: cheap per sample, so go to smaller eps and smaller N."""
    Ns = [6, 12, 25, 50] if quick else [6, 12, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
    eps = np.logspace(-2, -0.3, 3 if quick else 9)
    Ks = np.sort(np.concatenate([KC * (1 - eps), KC * (1 + eps)]))
    out = {"N": Ns, "eps": eps.tolist(), "K": Ks.tolist(), "Kc": KC, "r": {}}
    for sc in ("regular", "golden", "sqrtp"):
        out["r"][sc] = []
        for n in Ns:
            samples = 2 if quick else int(np.clip(1e4 / n, 2, 32))
            out["r"][sc].append([float(kura_run(n, K, sc, samples, seed=31 * j + n, T_burn=60 if quick else 200,
                                                 T_meas=40 if quick else 100).mean()) for j, K in enumerate(Ks)])
    return out


def star_discrepancy(u):
    u = np.sort(np.asarray(u))
    n = len(u)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - u), np.max(u - (i - 1) / n)))


def exp_discrepancy(quick=False):
    """How evenly does each layout fill [0,1)?  N * D*_N for the uniform numbers behind each frequency layout."""
    from nprime.sieve import primes_between
    Ns = [50, 200, 800, 3200] if quick else [50, 200, 800, 3200, 12800, 51200, 204800, 819200]
    p = primes_between(2, 2 * 10**7 if not quick else 10**5).astype(np.float64)
    rng = np.random.default_rng(0)
    out = {"N": Ns, "regular": [], "golden": [], "sqrtp": [], "random": []}
    for n in Ns:
        out["regular"].append(n * star_discrepancy((np.arange(1, n + 1) - 0.5) / n))
        out["golden"].append(n * star_discrepancy(np.mod(np.arange(1, n + 1) * GOLD, 1.0)))
        out["sqrtp"].append(n * star_discrepancy(np.mod(np.sqrt(p[:n]), 1.0)))
        out["random"].append(float(np.mean([n * star_discrepancy(rng.random(n)) for _ in range(8)])))
    return out


def exp_kuramoto_memory(quick=False):
    """Does the starting state matter?  Same population, start scattered vs start all in step."""
    n = 400 if quick else 2000
    Ks = KC * np.linspace(0.6, 1.6, 6 if quick else 21)
    res = {"N": n, "K": Ks.tolist(), "scattered": [], "aligned": []}
    for K in Ks:
        for init, key in (("random", "scattered"), ("aligned", "aligned")):
            r = kura_run(n, K, "random", 4 if quick else 16, seed=5, init=init, T_burn=150, T_meas=100)
            res[key].append(float(r.mean()))
    return res


def exp_cascades(quick=False, phi=0.18):
    Ns = [10**3, 10**4] if quick else [10**3, 10**4, 10**5, 10**6]
    zs = np.linspace(0.5, 12, 8 if quick else 24)
    out = {"phi": phi, "N": Ns, "z": zs.tolist(), "p_global": [], "mean_size": []}
    for n in Ns:
        trials = 64 if quick else int(np.clip(2e7 / n, 40, 1000))
        pg, ms = [], []
        for j, z in enumerate(zs):
            f = watts_batch(n, z, phi, 0.0, np.arange(trials) + 100000 * j + n)  # one seed node
            pg.append(float((f > 0.1).mean()))
            ms.append(float(f.mean()))
        out["p_global"].append(pg)
        out["mean_size"].append(ms)
    # critical mass: outside the window, how big must the seed group be?
    rho = np.logspace(-4, -0.5, 8 if quick else 22)
    out["rho"] = rho.tolist()
    out["cm_z"] = [8.0, 11.0, 14.0]
    out["cm"] = {}
    for z in out["cm_z"]:
        out["cm"][str(z)] = []
        for n in Ns:
            trials = 16 if quick else int(np.clip(2e6 / n, 8, 200))
            out["cm"][str(z)].append([float(watts_batch(n, z, phi, r, np.arange(trials) + 77 + n).mean()) for r in rho])
    return out


def exp_erdos_kac(quick=False):
    from nprime.sieve import primes_between
    ks = list(range(3, 10)) if quick else list(range(3, 19))
    L = 200_000 if quick else 2_000_000
    pmax = int(math.isqrt(10 ** ks[-1] + L)) + 2
    primes = primes_between(2, pmax + 1).astype(np.int64)
    from scipy.stats import norm
    out = {"k": ks, "L": L, "hist": {}, "ks_normal": [], "ks_sathe": [], "mean": [], "var": [], "loglog": []}
    for k in ks:
        lo = 10**k
        om = _omega_window(lo, L, primes)
        mu = math.log(math.log(lo + L / 2))
        m = np.arange(0, om.max() + 2)
        emp = np.searchsorted(np.sort(om), m, side="right") / L
        ksn = float(np.max(np.abs(emp - norm.cdf((m + 0.5 - mu) / math.sqrt(mu)))))
        # Sathe-Selberg law (established): P(omega = k) ~ e^-l l^(k-1)/(k-1)! * G((k-1)/l)
        pk = sathe_selberg(mu, len(m), primes[primes < 10**7])
        ksp = float(np.max(np.abs(emp - np.cumsum(pk))))
        out["ks_normal"].append(ksn)
        out["ks_sathe"].append(ksp)
        out["mean"].append(float(om.mean()))
        out["var"].append(float(om.var()))
        out["loglog"].append(mu)
        out["hist"][str(k)] = np.bincount(om).tolist()
    return out


def sathe_selberg(lam, kmax, primes):
    """Sathe-Selberg probabilities P(omega = k), k = 0..kmax-1, normalised (omega >= 1 for n >= 2)."""
    from scipy.special import gammaln
    p = primes.astype(np.float64)
    out = np.zeros(kmax)
    for k in range(1, kmax):
        z = (k - 1) / lam
        logG = -gammaln(z + 1) + np.sum(np.log1p(z / (p - 1)) + z * np.log1p(-1 / p))
        out[k] = math.exp(-lam + (k - 1) * math.log(lam) - gammaln(k) + logG)
    return out / out.sum()


# --------------------------------------------------------------------------- analysis


def twin_crossing(Ns, eps, phi_above, phi_below, ratio=2.0):
    """For each eps: smallest N (log-interpolated) at which Phi_N(xc+eps) >= ratio * Phi_N(xc-eps)."""
    lN = np.log(np.asarray(Ns, float))
    res = []
    for j in range(len(eps)):
        R = np.asarray(phi_above)[:, j] / np.maximum(np.asarray(phi_below)[:, j], 1e-300)
        lr = np.log(R)
        target = math.log(ratio)
        hit = None
        for i in range(len(Ns)):
            if lr[i] >= target:
                if i == 0:
                    hit = None if lr[0] > target else lN[0]
                else:
                    t = (target - lr[i - 1]) / (lr[i] - lr[i - 1])
                    hit = lN[i - 1] + t * (lN[i] - lN[i - 1])
                break
        res.append(None if hit is None else float(math.exp(hit)))
    return res


def fit_power(eps, nstar, max_eps=None):
    pts = [(math.log(e), math.log(n)) for e, n in zip(eps, nstar)
           if n is not None and (max_eps is None or e <= max_eps)]
    if len(pts) < 3:
        return None
    x, y = np.array(pts).T
    A = np.vstack([x, np.ones_like(x)]).T
    (s, b), res, *_ = np.linalg.lstsq(A, y, rcond=None)
    # standard error of the slope
    yhat = A @ np.array([s, b])
    se = math.sqrt(np.sum((y - yhat) ** 2) / max(1, len(x) - 2) / np.sum((x - x.mean()) ** 2))
    return {"nu_bar": float(-s), "se": float(se), "C": float(math.exp(b)), "points": len(x)}


def split_sides(xs, vals, xc, eps, rel=False):
    """Pick the columns at xc*(1 +- eps) (rel) or xc +- eps from a curve sampled at xs."""
    xs = np.asarray(xs)
    vals = np.asarray(vals)
    up, dn = [], []
    for e in eps:
        a = xc * (1 + e) if rel else xc + e
        b = xc * (1 - e) if rel else xc - e
        up.append(int(np.argmin(np.abs(xs - a))))
        dn.append(int(np.argmin(np.abs(xs - b))))
    return vals[:, up], vals[:, dn]


def compute_all(quick=False, log=print, cache=None):
    """cache: optional dict of already-computed parts (key -> result), reused as is."""
    import time
    res = dict(cache or {})
    for key, f in (("erdos_kac", exp_erdos_kac), ("percolation", exp_percolation), ("cascades", exp_cascades),
                   ("kuramoto_memory", exp_kuramoto_memory), ("kuramoto", exp_kuramoto),
                   ("kuramoto_det", exp_kuramoto_det), ("discrepancy", exp_discrepancy)):
        if key in res:
            continue
        t = time.time()
        res[key] = f(quick=quick)
        log(f"  {key}: {time.time() - t:.0f} s")
    return res


# Mean-field prediction used here: nu_bar = 2*beta + gamma (Ginzburg / hyperscaling at the upper
# critical dimension).  Percolation on ER: beta = 1, gamma = 1 -> 3.  Kuramoto: beta = 1/2, gamma = 1 -> 2.
PREDICT_2B_G = {"percolation": 3.0, "kuramoto_random": 2.0}

EXPECTED = {  # established finite-size exponents (literature)
    "percolation": 3.0,        # Erdos-Renyi critical window n^(-1/3) (Bollobas 1984, Luczak 1990)
    "kuramoto_random": 2.5,    # Hong, Chate, Park, Tang, PRL 99, 184101 (2007)
    "kuramoto_regular": 1.25,  # Hong, Chate, Tang, Park, PRE 92, 022122 (2015)
}


def analyze(res):
    A = {}
    p = res["percolation"]
    up, dn = split_sides(p["c"], p["S"], 1.0, p["eps"])
    A["percolation"] = {"eps": p["eps"]}
    for ratio in (2.0, 4.0):
        ns = twin_crossing(p["N"], p["eps"], up, dn, ratio)
        A["percolation"][f"R{int(ratio)}"] = {"nstar": ns, "fit": fit_power(p["eps"], ns, max_eps=0.1),
                                               "fit_all": fit_power(p["eps"], ns)}
    A["kuramoto"] = {}
    for sc in ("random", "regular", "golden", "sqrtp"):
        k = res["kuramoto_det"] if (sc != "random" and "kuramoto_det" in res) else res["kuramoto"]
        vals = k["r"][sc]
        up, dn = split_sides(k["K"], vals, k["Kc"], k["eps"], rel=True)
        A["kuramoto"][sc] = {"source": "kuramoto_det" if k is res.get("kuramoto_det") else "kuramoto", "eps": k["eps"]}
        for ratio in (2.0, 4.0):
            ns = twin_crossing(k["N"], k["eps"], up, dn, ratio)
            below = [bool(n is None and (up[0, j] / max(dn[0, j], 1e-300)) >= ratio) for j, n in enumerate(ns)]
            A["kuramoto"][sc][f"R{int(ratio)}"] = {"nstar": ns, "below_smallest_N": below, "fit": fit_power(k["eps"], ns)}
    c = res["cascades"]
    win = []
    for i, n in enumerate(c["N"]):
        pg = np.array(c["p_global"][i])
        z = np.array(c["z"])
        on = z[pg > 0.05]
        win.append({"N": n, "z_low": float(on.min()) if len(on) else None, "z_high": float(on.max()) if len(on) else None,
                    "p_max": float(pg.max())})
    A["cascades"] = {"window": win, "critical_mass": {}}
    rho = np.array(c["rho"])
    for z, rows in c["cm"].items():
        A["cascades"]["critical_mass"][z] = []
        for i, n in enumerate(c["N"]):
            f = np.array(rows[i])
            j = np.argmax(f > 0.5)
            A["cascades"]["critical_mass"][z].append(float(rho[j]) if f[j] > 0.5 else None)
    e = res["erdos_kac"]
    ll = np.array(e["loglog"])
    ksn = np.array(e["ks_normal"])
    # Renyi-Turan: distance to the bell curve ~ a / sqrt(loglog x).  Fit a on the upper half.
    sel = ll >= np.median(ll)
    a = float(np.sum(ksn[sel] / np.sqrt(ll[sel])) / np.sum(1 / ll[sel]))
    target = {}
    for d in (0.05, 0.01):
        L = (a / d) ** 2
        target[str(d)] = {"loglog": L, "log10_log10_x": float((L + math.log(math.log(10))) / math.log(10))}
    A["erdos_kac"] = {"a": a, "scale_for": target}
    d = res["discrepancy"]
    A["discrepancy_slope"] = {}
    for key in ("random", "sqrtp", "golden"):
        y = np.log(np.array(d[key]) / np.array(d["N"]))
        x = np.log(np.array(d["N"], float))
        A["discrepancy_slope"][key] = float(-np.polyfit(x[2:], y[2:], 1)[0])  # D*_N ~ N^(-slope)
    m = res["kuramoto_memory"]
    A["kuramoto_memory"] = {"max_abs_diff": float(np.max(np.abs(np.array(m["scattered"]) - np.array(m["aligned"]))))}
    return A
