"""Study PC1: the time count in physical systems with known dissipation.

Pre-registration: docs/research/PHYSICAL_CLOCKS_PREREG.md (commits 2ea5ef6 and 48bf095, made before any
statistic was computed). Results: docs/research/PHYSICAL_CLOCKS.md, docs/results/PC1_physical_clocks.json.

The quantity of time held by a system is N_T = exp I(t; X_t), t uniform over a history of length T.
This module tests the claims of the paper "How much time is there?" that involve entropy production,
on open data whose dissipation is known:

* D1, a colloidal particle in optical force fields (Argun, Thalheim, Bo, Cichos, Volpe, Appl. Phys. Rev.
  7, 041404 (2020); data github.com/softmatterlab/DeepCalib): harmonic trap and double well (equilibrium),
  a rotational force field (non-equilibrium steady state), a trap switched between two stiffnesses;
* D2, satellite atomic clocks in final multi-GNSS clock products (CODE MGEX 2024-128, CNES/CLS MGEX
  2020-177 and OPS 2023-179, 30 s): Galileo passive hydrogen masers and rubidium clocks, GPS rubidium,
  GLONASS caesium, BeiDou and QZSS (untyped);
* D3, laboratory oscillators (AllanTools test data; the Keysight 53230A noise floor).

Entropy production of the colloid is computed in units of k_B per sample step from a Gaussian AR(1)
model (exact for linear overdamped dynamics at any sampling interval), cross-fitted between the two
halves of each trajectory; the continuous-time rate follows from the matrix logarithm.

Run: ``nprime physclocks --out DIR`` (downloads about 25 MB from raw.githubusercontent.com into the
nprime cache; nothing is committed). ``--quick`` skips the GNSS station clocks.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import re
import urllib.request

import numpy as np

from .clockdata import cache_dir, nt_counter_q

KB = 1.380649e-23
T_ENV = 293.0
HALF_BIT = 0.5 * math.log(2.0)

DEEPCALIB = "https://raw.githubusercontent.com/softmatterlab/DeepCalib/bea01cc09413d9a19c5e23aad9e594fe879fea61/"
NAVSOL = "https://raw.githubusercontent.com/nav-solutions/data/ac313e643ca24e8f06bd6c280198b28c14d467a9/CLK/V3/"
FRANC = ("https://raw.githubusercontent.com/FrancescoEC/Integrity_PPP_2024/"
         "4a188675752002b1affea36f0905e2d81734c8d4/data/200LEO_T/")
META = ("https://raw.githubusercontent.com/ctu-vras/gnss-info/41bc48ec2d5b6c1323d84f0e543365411927f862/"
        "gnss_info/test/test_2026/igs_satellite_metadata.snx")
ALLAN = "https://raw.githubusercontent.com/aewallin/allantools/cb1db078ba54c716edc30d7aae78c3e0164accb1/tests/"

CLK_FILES = [
    dict(id="cod2024", url=NAVSOL + "COD0MGXFIN_20241280000_01D_30S_CLK.CLK.gz", date="2024-05-07",
         ac="CODE (MGEX final)"),
    dict(id="grg2020", url=NAVSOL + "GRG0MGXFIN_20201770000_01D_30S_CLK.CLK.gz", date="2020-06-25",
         ac="CNES/CLS (MGEX final)"),
    dict(id="grg2023", url=FRANC + "GRG0OPSFIN_20231790000_01D_30S_CLK.CLK", date="2023-06-28",
         ac="CNES/CLS (IGS final)"),
]

# Galileo active clock per PRN, European GNSS Service Centre constellation page, read 2026-12-10.
GALILEO_CLOCK = {
    "E11": "RAFS", "E12": "RAFS", "E19": "RAFS", "E18": "PHM", "E14": "RAFS", "E26": "PHM", "E22": "RAFS",
    "E30": "PHM", "E07": "PHM", "E08": "PHM", "E09": "RAFS", "E01": "RAFS", "E02": "PHM", "E03": "PHM",
    "E04": "RAFS", "E05": "PHM", "E21": "PHM", "E25": "PHM", "E27": "PHM", "E31": "PHM", "E36": "PHM",
    "E13": "PHM", "E15": "PHM", "E33": "PHM", "E34": "PHM", "E10": "PHM", "E29": "PHM", "E23": "PHM",
    "E06": "PHM", "E16": "PHM", "E28": "PHM", "E32": "PHM",
}
# Steady power (W): [low, high]; the ceiling test uses the high value (the conservative choice).
POWER = {
    "Galileo PHM": dict(P=[60.0, 70.0], src="Leonardo PHM datasheet: <= 70 W at -5 C, <= 60 W at +10 C baseplate"),
    "Galileo RAFS": dict(P=[25.0, 35.0], src="Safran RAFS datasheet: < 35 W nominal (lower end assumed)"),
    "GPS Rb": dict(P=[14.0, 39.0], src="Excelitas space RAFS: 14 W clock, 39 W with baseplate controller"),
    "GLONASS Cs": dict(P=[50.0, 80.0], src="not published; assumed range for a space caesium beam"),
}
Q_MIN = 1.0e7   # lowest atomic-line quality factor among the clock types (Cs, Rb ~ 1e7 - 1e8; H ~ 1e9)


def fetch(url, name):
    p = os.path.join(cache_dir(), name)
    if not os.path.exists(p):
        req = urllib.request.Request(url, headers={"User-Agent": "nprime-physclocks"})
        with urllib.request.urlopen(req, timeout=300) as r, open(p + ".part", "wb") as f:
            f.write(r.read())
        os.replace(p + ".part", p)
    return p


# ============================================================================ Gaussian time counts
def nt_mixture(mean, var, npts=6000):
    """exp I(t; X) for X | t ~ N(mean(t), var(t)), t uniform over the given (equally weighted) points.

    Exact up to the X-grid quadrature: H(X) of the Gaussian mixture minus the mean conditional entropy."""
    mean = np.asarray(mean, float)
    sd = np.sqrt(np.asarray(var, float))
    lo = float(np.min(mean - 8 * sd))
    hi = float(np.max(mean + 8 * sd))
    # grid fine enough to resolve the narrowest component
    step = max(min(float(sd.min()) / 4.0, (hi - lo) / 200.0), (hi - lo) / 400000.0)
    X = np.arange(lo, hi + step, step)
    px = np.zeros_like(X)
    for m, s in zip(mean, sd):
        a = max(0, int((m - 8 * s - lo) / step))
        b = min(len(X), int((m + 8 * s - lo) / step) + 2)
        px[a:b] += np.exp(-0.5 * ((X[a:b] - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))
    px /= len(mean)
    ok = px > 1e-300
    hx = -np.sum(px[ok] * np.log(px[ok])) * step
    hc = np.mean(0.5 * np.log(2 * math.pi * math.e * sd ** 2))
    return float(math.exp(hx - hc))


def increment_stats(z, lags):
    """Mean and variance of z[s+l] - z[s] over all s, for each lag (z: 1D array, NaN = missing)."""
    mu, var = [], []
    for l in lags:
        d = z[l:] - z[:-l]
        d = d[np.isfinite(d)]
        mu.append(d.mean())
        var.append(d.var())
    return np.array(mu), np.array(var)


def count_curve(z, Ts, drift=True, npts=400):
    """N_T(T) for the reading X_t = z[s+t] - z[s], t uniform on {1..T}, Gaussian conditionals with the
    measured mean and variance of the increments (mean forced to 0 if drift is False). For T > npts the
    uniform t is represented by npts equally spaced lags."""
    cache = {}
    out = []
    for T in Ts:
        ts = np.round(np.linspace(1, T, min(npts, T))).astype(int)
        need = [l for l in np.unique(ts) if l not in cache]
        if need:
            mu, var = increment_stats(z, need)
            cache.update({l: (m, v) for l, m, v in zip(need, mu, var)})
        mu = np.array([cache[l][0] for l in ts])
        var = np.array([cache[l][1] for l in ts])
        if not drift:
            mu = np.zeros_like(mu)
        out.append(nt_mixture(mu, var))
    return np.array(out)


# ============================================================================ colloid (D1)
def load_mat(i):
    from scipy.io import loadmat
    return loadmat(fetch(DEEPCALIB + f"Data_Example{i}b.mat", f"deepcalib_Data_Example{i}b.mat"))


def fit_ar1(r):
    """Gaussian AR(1) fit r_{n+1} = M r_n + xi, cov(xi) = Q (r centred, shape (n, d))."""
    a, b = r[:-1], r[1:]
    M = np.linalg.lstsq(a, b, rcond=None)[0].T
    res = b - a @ M.T
    Q = np.atleast_2d(np.cov(res.T, bias=True))
    return M, Q


def stationary_cov(M, Q):
    from scipy.linalg import solve_discrete_lyapunov
    return solve_discrete_lyapunov(M, Q)


def step_llr(r, M, Q, C):
    """Per-transition log ratio ln p(r'|r) - ln p(r|r') under the AR(1) model, plus the boundary terms
    ln p_s(r_n) - ln p_s(r_{n+1}) of the stationary density, so that sums over a segment give the exact
    log ratio of forward and time-reversed path probabilities."""
    Qi = np.linalg.inv(Q)
    Ci = np.linalg.inv(C)
    a, b = r[:-1], r[1:]
    ef = b - a @ M.T
    eb = a - b @ M.T
    lf = -0.5 * np.einsum("ni,ij,nj->n", ef, Qi, ef)
    lb = -0.5 * np.einsum("ni,ij,nj->n", eb, Qi, eb)
    sa = -0.5 * np.einsum("ni,ij,nj->n", a, Ci, a)
    sb = -0.5 * np.einsum("ni,ij,nj->n", b, Ci, b)
    return (lf - lb) + (sa - sb)


def sigma_continuous(M, Q):
    """Continuous-time entropy production per step of the linear diffusion that the AR(1) samples:
    A = logm(M), D from the Lyapunov equation A C + C A^T + 2 D = 0, sigma = Tr(W^T D^-1 W C),
    W = A + D C^-1 (the irreversible part of the drift)."""
    from scipy.linalg import logm
    C = stationary_cov(M, Q)
    A = np.real(logm(M))
    D = -0.5 * (A @ C + C @ A.T)
    W = A + D @ np.linalg.inv(C)
    return float(np.trace(W.T @ np.linalg.inv(D) @ W @ C)), A, D, C


def binned_llr_rate(z, nb=8, train=None):
    """Model-free cross-check: KL rate of forward vs reversed transition pairs of the series z
    (1D: quantile bins; returns the per-step mean log ratio evaluated on z with pair frequencies from
    `train`, Laplace smoothing). Expectation ~0 for reversible dynamics, slightly negative bias."""
    train = z if train is None else train
    edges = np.quantile(train, np.linspace(0, 1, nb + 1)[1:-1])
    bt = np.digitize(train, edges)
    bz = np.digitize(z, edges)
    P = np.ones((nb, nb))
    np.add.at(P, (bt[:-1], bt[1:]), 1.0)
    L = np.log(P) - np.log(P.T)
    return L[bz[:-1], bz[1:]]


def triplet_llr(z, nb=4, train=None):
    """Second model-free estimator for 1D series: log ratio of the frequencies of the bin triplet
    (a, b, c) and its reversal (c, b, a), frequencies from `train` (Laplace smoothing), evaluated on
    consecutive triplets of z. Pair statistics of a continuous 1D path are nearly blind to
    irreversibility (every crossing of a bin edge upward is followed by one downward); triplets are not."""
    train = z if train is None else train
    edges = np.quantile(train, np.linspace(0, 1, nb + 1)[1:-1])
    bt = np.digitize(train, edges)
    bz = np.digitize(z, edges)
    P = np.ones((nb, nb, nb))
    np.add.at(P, (bt[:-2], bt[1:-1], bt[2:]), 1.0)
    L = np.log(P) - np.log(np.transpose(P, (2, 1, 0)))
    return L[bz[:-2], bz[1:-1], bz[2:]]


def arrow_table(llr, Ls, step_rate):
    """Accuracy of the sign test and direction information for non-overlapping segments of length L."""
    rows = []
    cs = np.concatenate([[0.0], np.cumsum(llr)])
    for L in Ls:
        m = (len(llr)) // L
        if m < 20:
            continue
        lam = cs[L:m * L + 1:L] - cs[0:(m - 1) * L + 1:L]
        acc = float(np.mean(lam > 0) + 0.5 * np.mean(lam == 0))
        idir = float(math.log(2) - np.mean(np.logaddexp(0.0, -lam)))
        rows.append(dict(L=int(L), segments=int(m), Sigma=float(step_rate * L), mean_llr=float(lam.mean()),
                         accuracy=acc, acc_se=float(math.sqrt(max(acc * (1 - acc), 1e-12) / m)), I_dir=idir))
    return rows


def crossing(xs, ys, level):
    """Interpolated x (log scale) where ys first reaches level (ys increasing); None if never."""
    for i in range(1, len(xs)):
        if ys[i - 1] < level <= ys[i]:
            lx0, lx1 = math.log(xs[i - 1]), math.log(xs[i])
            f = (level - ys[i - 1]) / (ys[i] - ys[i - 1])
            return float(math.exp(lx0 + f * (lx1 - lx0)))
    return None


def rotational_trap(nblocks=10):
    d = load_mat(3)
    r = np.stack([d["x"].ravel(), d["y"].ravel()], 1).astype(float)
    r = r - r.mean(0)
    n = len(r)
    h = n // 2
    halves = [(slice(0, h), slice(h, n)), (slice(h, n), slice(0, h))]
    llr_parts, sig_c, fits = [], [], []
    for fit_s, ev_s in halves:
        M, Q = fit_ar1(r[fit_s])
        C = stationary_cov(M, Q)
        llr_parts.append(step_llr(r[ev_s], M, Q, C))
        sc, A, D, Cc = sigma_continuous(M, Q)
        sig_c.append(sc)
        fits.append(dict(M=M.tolist(), Q=Q.tolist(), A=A.tolist(), D=D.tolist(), C=C.tolist(),
                         relax_steps=float(-1.0 / np.log(np.max(np.abs(np.linalg.eigvals(M))))),
                         rotation_per_step=float(0.5 * (A[1, 0] - A[0, 1]))))
    sigma_disc = float(np.mean([p.mean() for p in llr_parts]))
    sigma_cont = float(np.mean(sig_c))
    # block spread of the discrete entropy rate (held-out llr)
    allllr = np.concatenate(llr_parts)
    bl = np.array_split(allllr, nblocks)
    sigma_se = float(np.std([b.mean() for b in bl], ddof=1) / math.sqrt(nblocks))

    # winding-angle counter
    th = np.unwrap(np.arctan2(r[:, 1], r[:, 0]))
    dth = np.diff(th)
    J = float(dth.mean())
    if J < 0:
        th = -th
        J = -J
    Ts = np.unique(np.round(np.logspace(0, math.log10(n // 4), 28)).astype(int))
    mu, var = increment_stats(th, Ts)
    q = 2 * (J * Ts) ** 2 / var                 # = J^2 T / D_eff
    NT = count_curve(th, Ts, drift=True)
    # block jackknife of q/Sigma at each T: recompute J and var on block-deleted series
    qb = []
    idx = np.array_split(np.arange(n), nblocks)
    for k in range(nblocks):
        keep = np.concatenate([idx[j] for j in range(nblocks) if j != k])
        seg_breaks = np.diff(keep) != 1
        # use increments within kept contiguous pieces only
        vals = []
        for T in Ts:
            pieces = np.split(keep, np.where(seg_breaks)[0] + 1)
            ds = np.concatenate([th[p[T:]] - th[p[:-T]] for p in pieces if len(p) > T])
            vals.append(2 * ds.mean() ** 2 / ds.var())
        qb.append(vals)
    qb = np.array(qb)
    q_se = np.sqrt((nblocks - 1) / nblocks * np.sum((qb - qb.mean(0)) ** 2, 0))
    rows = []
    for i, T in enumerate(Ts):
        Sd = sigma_disc * T
        Sc = sigma_cont * T
        Fsat = nt_counter_q(max(Sc, 1e-6)) if Sc < 2000 else math.sqrt(Sc / (4 * math.pi)) + 0.37
        rows.append(dict(T=int(T), q=float(q[i]), q_se=float(q_se[i]), Sigma_disc=Sd, Sigma_cont=Sc,
                         q_over_Sigma=float(q[i] / Sc), q_over_Sigma_up=float((q[i] + 1.96 * q_se[i]) / Sc),
                         q_over_Sigma_disc=float(q[i] / Sd),
                         NT=float(NT[i]), F_of_Sigma=float(Fsat), NT_over_F=float(NT[i] / Fsat),
                         eta=float(NT[i] / math.sqrt(Sc / (4 * math.pi))) if Sc >= 4 * math.pi else None))
    arrow = arrow_table(allllr, [2 ** k for k in range(0, 15)], sigma_disc)
    # model-free cross-check: 8 angular sectors
    ang = np.arctan2(r[:, 1], r[:, 0])
    sec = np.floor((ang + math.pi) / (2 * math.pi) * 8).astype(int) % 8
    P = np.ones((8, 8))
    np.add.at(P, (sec[:h - 1], sec[1:h]), 1.0)
    Lr = np.log(P) - np.log(P.T)
    sigma_sector = float(Lr[sec[h:-1], sec[h + 1:]].mean())
    # robustness of H1 against the model: the model-free sector rate is a lower bound on the entropy
    # production (coarse-graining can only lower it), so the TUR must also hold with it
    for row in rows:
        Ss = sigma_sector * row["T"]
        row["Sigma_sector"] = Ss
        row["q_over_Sigma_sector"] = row["q"] / Ss
        row["NT_over_F_sector"] = row["NT"] / (nt_counter_q(max(Ss, 1e-6)) if Ss < 2000 else math.sqrt(Ss / (4 * math.pi)) + 0.37)
    # fluctuation-theorem check of the model log-ratio: E[exp(-Lambda)] = 1 and var = 2 mean if exact
    ft = []
    csum = np.concatenate([[0.0], np.cumsum(allllr)])
    for L in (1, 4, 16, 64, 256):
        m = len(allllr) // L
        lam = csum[L:m * L + 1:L] - csum[0:(m - 1) * L + 1:L]
        ft.append(dict(L=L, mean=float(lam.mean()), var_over_mean=float(lam.var() / lam.mean()),
                       E_exp_minus=float(np.mean(np.exp(-lam)))))
    zc = allllr - allllr.mean()
    llr_acf = [float(np.mean(zc[k:] * zc[:-k]) / zc.var()) for k in (1, 2, 3, 5, 10)]
    return dict(n=n, sigma_disc=sigma_disc, sigma_disc_se=sigma_se, sigma_cont=sigma_cont,
                sigma_cont_halves=sig_c, sigma_sector_lowerbound=sigma_sector, J=J, fits=fits,
                ft_check=ft, llr_acf=llr_acf, sigma_tau=float(sigma_cont * np.mean([f["relax_steps"] for f in fits])),
                counter=rows, arrow=arrow, llr=allllr)


def model_arrow_check(rot, scales=(1.0, 0.3, 0.1), seed=1):
    """Verification of H3/H4: simulate the fitted linear model (rotation scaled by `scales`, same
    stationary covariance) and run the identical fit-on-half / evaluate-on-half arrow pipeline."""
    from scipy.linalg import expm, logm
    f = rot["fits"][0]
    M = np.array(f["M"])
    Q = np.array(f["Q"])
    C = stationary_cov(M, Q)
    A = np.real(logm(M))
    As, Aa = 0.5 * (A + A.T), 0.5 * (A - A.T)
    out = []
    for sc in scales:
        M2 = expm(As + sc * Aa)
        Q2 = C - M2 @ C @ M2.T
        n = 100000 if sc == 1.0 else 400000
        rng = np.random.default_rng(seed)
        Lc = np.linalg.cholesky(Q2)
        noise = rng.normal(size=(n, 2)) @ Lc.T
        r = np.zeros((n, 2))
        for i in range(1, n):
            r[i] = M2 @ r[i - 1] + noise[i]
        h = n // 2
        Mf, Qf = fit_ar1(r[:h])
        llr = step_llr(r[h:], Mf, Qf, stationary_cov(Mf, Qf))
        sg = float(llr.mean())
        ar = arrow_table(llr, [2 ** k for k in range(0, 17)], sg)
        out.append(dict(rotation_scale=sc, sigma_step=sg, sigma_tau=sg * f["relax_steps"],
                        Sigma_at_90=crossing([a["Sigma"] for a in ar], [a["accuracy"] for a in ar], 0.9),
                        Sigma_dir_halfbit=crossing([a["Sigma"] for a in ar], [a["I_dir"] for a in ar], HALF_BIT)))
    return out


def equilibrium_set(name, z, nblocks=10):
    z = np.asarray(z, float).ravel()
    z = z - z.mean()
    n = len(z)
    h = n // 2
    r = z[:, None]
    llr, sdisc = [], []
    fits = []
    for fit_s, ev_s in [(slice(0, h), slice(h, n)), (slice(h, n), slice(0, h))]:
        M, Q = fit_ar1(r[fit_s])
        C = stationary_cov(M, Q)
        fits.append(dict(M=float(M[0, 0]), Q=float(Q[0, 0]), relax_steps=float(-1.0 / math.log(abs(M[0, 0])))))
    # model-free (binned Markov) log ratios, cross-fitted, and the linear-model value (0 in 1D)
    for fit_s, ev_s in [(slice(0, h), slice(h, n)), (slice(h, n), slice(0, h))]:
        llr.append(binned_llr_rate(z[ev_s], 8, z[fit_s]))
    allllr = np.concatenate(llr)
    rate = float(allllr.mean())
    trip = np.concatenate([triplet_llr(z[ev_s], 4, z[fit_s]) for fit_s, ev_s in
                           [(slice(0, h), slice(h, n)), (slice(h, n), slice(0, h))]])
    tb = np.array_split(trip, nblocks)
    trip_rate = float(trip.mean())
    trip_se = float(np.std([b.mean() for b in tb], ddof=1) / math.sqrt(nblocks))
    zc = z - np.mean(z)
    acf = [float(np.mean(zc[k:] * zc[:-k]) / zc.var()) for k in (1, 2, 3, 5, 10)]
    bl = np.array_split(allllr, nblocks)
    se = float(np.std([b.mean() for b in bl], ddof=1) / math.sqrt(nblocks))
    # block bootstrap of the rate
    rng = np.random.default_rng(1)
    bm = np.array([b.mean() for b in bl])
    boot = [rng.choice(bm, len(bm)).mean() for _ in range(2000)]
    tau = float(np.mean([f["relax_steps"] for f in fits]))
    Tmax = n // 4
    Ts = np.unique(np.round(np.logspace(0, math.log10(Tmax), 24)).astype(int))
    NT = count_curve(z, Ts, drift=False)
    arrow = arrow_table(allllr, [2 ** k for k in range(0, 15)], max(rate, 0.0))
    return dict(name=name, n=n, relax_steps=tau, fits=fits, rate_binned=rate, rate_se=se,
                rate_triplet=trip_rate, rate_triplet_se=trip_se, acf=acf,
                rate_boot_95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                counts=[dict(T=int(T), T_over_tau=float(T / tau), NT=float(v)) for T, v in zip(Ts, NT)],
                arrow=arrow)


def switching_trap(win=100, min_stay=300, K=20):
    """E1 (exploratory): the trap switched between two stiffnesses. Switches are found from the running
    variance (window `win`); each cycle (low->high switch to the next) is cut into K phases; the count
    is the number of phases a single position reading tells apart (Gaussian mixture, mean 0)."""
    d = load_mat(4)
    x = d["x"].ravel().astype(float)
    x = x - np.median(x)
    n = len(x)
    c = np.convolve(x * x, np.ones(win) / win, mode="same")
    lc = np.log(c + 1e-12)
    thr = 0.5 * (np.percentile(lc, 10) + np.percentile(lc, 90))
    st = (lc < thr).astype(int)                    # 1 = high stiffness (small variance)
    # remove short flickers
    ch = np.where(np.diff(st) != 0)[0] + 1
    keep = [0]
    for i in ch:
        if i - keep[-1] >= min_stay:
            keep.append(i)
    sw = np.array(keep[1:])
    ups = [i for i in sw if st[min(i + win, n - 1)] == 1]
    cycles = [(ups[j], ups[j + 1]) for j in range(len(ups) - 1)]
    ph_var = np.zeros(K)
    cnt = np.zeros(K)
    for a0, b0 in cycles:
        idx = np.arange(a0, b0)
        k = ((idx - a0) * K) // (b0 - a0)
        np.add.at(ph_var, k, x[idx] ** 2)
        np.add.at(cnt, k, 1)
    v = ph_var / np.maximum(cnt, 1)
    NT_phase = nt_mixture(np.zeros(K), v)
    k_low, k_high = 4.1e-9, 52e-9                 # N/m, published values in the example notebook
    kT = KB * 300.0
    W = []
    for a0, b0 in cycles:
        # up-switch at a0 (low -> high), the down-switch is the change point inside the cycle
        inner = [i for i in sw if a0 < i < b0]
        W.append(0.5 * (k_high - k_low) * (x[a0] * 1e-6) ** 2 / kT
                 - (0.5 * (k_high - k_low) * (x[inner[0]] * 1e-6) ** 2 / kT if inner else 0.0))
    W = np.array(W)
    lens = np.array([b0 - a0 for a0, b0 in cycles])
    return dict(n=n, cycles=len(cycles), cycle_steps_median=float(np.median(lens)) if len(lens) else None,
                phase_var=v.tolist(), var_ratio_expected=k_high / k_low,
                var_ratio_measured=float(v.max() / v.min()), NT_phase=NT_phase, lnNT_phase=math.log(NT_phase),
                work_per_cycle_kT=float(W.mean()) if len(W) else None,
                work_per_cycle_se=float(W.std(ddof=1) / math.sqrt(len(W))) if len(W) > 1 else None)


def colloid():
    eq = []
    d1 = load_mat(1)
    eq.append(equilibrium_set("harmonic trap (1b)", d1["x"]))
    d2 = load_mat(2)
    for j in range(d2["x"].shape[0]):
        eq.append(equilibrium_set(f"double well, trace {j + 1} (2b)", d2["x"][j]))
    d4 = load_mat(4)
    eq.append(equilibrium_set("fixed low stiffness (4b)", d4["x_klow"]))
    eq.append(equilibrium_set("fixed high stiffness (4b)", d4["x_khigh"]))
    rot = rotational_trap()
    rot["model_check"] = model_arrow_check(rot)
    # the rotating trap read from x alone (one coordinate) for the position-count comparison
    rot_x = equilibrium_set("rotational trap, x only (3b)", load_mat(3)["x"])
    sw = switching_trap()
    return dict(equilibrium=eq, rotational=rot, rotational_x=rot_x, switching=sw)


# ============================================================================ GNSS clocks (D2)
def read_clk(path):
    """Satellite ('AS') and receiver ('AR') clock biases: dict name -> (seconds-of-day array, bias s)."""
    op = gzip.open if path.endswith(".gz") else open
    sats, recs = {}, {}
    t0 = None
    with op(path, "rt", errors="replace") as f:
        for line in f:
            if "END OF HEADER" in line:
                break
        for line in f:
            if not (line.startswith("AS ") or line.startswith("AR ")):
                continue
            p = line.split()
            name = p[1]
            y, mo, dd, hh, mi = map(int, p[2:7])
            ss = float(p[7])
            bias = float(p[9])
            tod = hh * 3600 + mi * 60 + ss
            if t0 is None:
                t0 = (y, mo, dd)
            if (y, mo, dd) != t0:
                tod += 86400.0
            (sats if p[0] == "AS" else recs).setdefault(name, []).append((tod, bias))
    conv = lambda d: {k: (np.array([a for a, _ in v]), np.array([b for _, b in v])) for k, v in d.items()}
    return conv(sats), conv(recs)


def gps_blocks(date):
    """PRN -> block (e.g. GPS-IIF) valid on the date, from the IGS satellite metadata SINEX."""
    txt = open(fetch(META, "igs_satellite_metadata_41bc48e.snx"), errors="replace").read()

    def block(name):
        m = re.search(r"\+SATELLITE/" + name + r"(.*?)-SATELLITE/" + name, txt, re.S)
        return [l for l in m.group(1).splitlines() if l.startswith(" ")]

    ident = {l.split()[0]: l.split()[3] for l in block("IDENTIFIER") if len(l.split()) > 3}
    y, mo, d = map(int, date.split("-"))
    import datetime as dt
    doy = (dt.date(y, mo, d) - dt.date(y, 1, 1)).days + 1
    key = y * 1000 + doy
    out = {}
    for l in block("PRN"):
        svn, fr, to, prn = l[1:5], l[6:20], l[21:35], l[36:39]
        a = int(fr[:4]) * 1000 + int(fr[5:8])
        b = 9999999 if to.startswith("0000") else int(to[:4]) * 1000 + int(to[5:8])
        if a <= key < b:
            out[prn] = ident.get(svn, "?")
    return out


def clock_type(prn, blocks):
    s = prn[0]
    if s == "E":
        t = GALILEO_CLOCK.get(prn)
        return f"Galileo {t}" if t else "Galileo (untyped)"
    if s == "G":
        return "GPS Rb"
    if s == "R":
        return "GLONASS Cs"
    if s == "C":
        return "BeiDou (untyped)"
    if s == "J":
        return "QZSS (untyped)"
    return "other"


def screen_and_detrend(t, b, dt0, expect, order=2):
    """Pre-registered screening. Returns (grid-index array of residuals with NaN gaps, info) or None."""
    info = dict(present=int(len(t)), expected=int(expect))
    if len(t) < 0.95 * expect:
        info["reject"] = "fewer than 95% of epochs"
        return None, info
    if np.any(np.abs(np.diff(b)) > 1e-6):
        info["reject"] = "step larger than 1 microsecond"
        return None, info
    k = np.round(t / dt0).astype(int)
    k -= k.min()
    z = np.full(k.max() + 1, np.nan)
    z[k] = b
    ok = np.isfinite(z)
    tt = np.arange(len(z)) * dt0
    res = z - np.polyval(np.polyfit(tt[ok], z[ok], order), tt)
    # outliers: > 8 robust SDs from a 2-hour running median
    w = int(round(7200 / dt0))
    from scipy.ndimage import median_filter
    filled = np.where(ok, res, np.nanmedian(res))
    med = median_filter(filled, size=w, mode="nearest")
    dev = res - med
    mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev)))
    bad = ok & (np.abs(dev) > 8 * mad)
    res[bad] = np.nan
    info.update(outliers=int(bad.sum()), rms_residual=float(np.nanstd(res)))
    return res, info


def nt_clock(res, dt0, T=None, nlag=120):
    """ln N_T = ln T - <ln sqrt(2 pi e S(t))>, S the structure function of the residual time error."""
    n = len(res)
    Tmax = (n - 1) * dt0 if T is None else T
    lags = np.unique(np.round(np.logspace(0, math.log10(int(Tmax / dt0)), nlag)).astype(int))
    S = []
    for l in lags:
        d = res[l:] - res[:-l]
        d = d[np.isfinite(d)]
        S.append(np.mean(d * d) if len(d) > 10 else np.nan)
    S = np.array(S)
    ok = np.isfinite(S) & (S > 0)
    lt = lags[ok] * dt0
    S = S[ok]
    grid = (np.arange(20000) + 0.5) / 20000 * Tmax
    lS = np.interp(np.log(np.maximum(grid, lt[0])), np.log(lt), np.log(S))
    lnNT = math.log(Tmax) - float(np.mean(0.5 * (math.log(2 * math.pi * math.e) + lS)))
    # Allan deviation at the base interval and at 1e4 s (overlapping, from phase)
    def adev(m):
        x = res
        d2 = x[2 * m:] - 2 * x[m:-m] + x[:-2 * m]
        d2 = d2[np.isfinite(d2)]
        return float(math.sqrt(0.5 * np.mean(d2 * d2)) / (m * dt0)) if len(d2) > 10 else None
    return lnNT, lt, S, dict(adev_base=adev(1), adev_1e3=adev(max(1, int(1000 / dt0))),
                             adev_1e4=adev(max(1, int(10000 / dt0))))


def gnss(quick=False):
    files = []
    sat_rows = []
    station_rows = []
    for spec in CLK_FILES:
        path = fetch(spec["url"], "clk_" + spec["url"].rsplit("/", 1)[1])
        sats, recs = read_clk(path)
        blocks = gps_blocks(spec["date"])
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt", errors="replace") as fh:
            refs = set()
            for line in fh:
                if "ANALYSIS CLK REF" in line:
                    refs.add(line[:4])
                if "END OF HEADER" in line:
                    break
        rej = {}
        for prn, (t, b) in sorted(sats.items()):
            dt0 = float(np.median(np.diff(t)))
            expect = int(round(86400 / dt0))
            res, info = screen_and_detrend(t, b, dt0, expect)
            typ = clock_type(prn, blocks)
            if res is None:
                rej[prn] = info["reject"]
                continue
            lnNT, lt, S, ad = nt_clock(res, dt0)
            lnNT6, _, _, _ = nt_clock(res, dt0, T=6 * 3600.0)
            # sensitivity: linear detrend only
            res1, _ = screen_and_detrend(t, b, dt0, expect, order=1)
            lnNT_lin = nt_clock(res1, dt0)[0]
            row = dict(file=spec["id"], prn=prn, type=typ, block=blocks.get(prn) if prn[0] == "G" else None,
                       dt=dt0, lnNT_day=lnNT, NT_day=math.exp(lnNT), lnNT_6h=lnNT6, lnNT_day_lineardetrend=lnNT_lin,
                       rms_ns=info["rms_residual"] * 1e9, outliers=info["outliers"], **ad)
            if typ in POWER:
                P = POWER[typ]["P"]
                for tag, p in (("hi", P[1]), ("lo", P[0])):
                    sig = p * 86400.0 / (KB * T_ENV)
                    row[f"eta_{tag}"] = math.exp(lnNT) / math.sqrt(sig / (4 * math.pi))
                row["Sigma_day_hi"] = P[1] * 86400.0 / (KB * T_ENV)
            sat_rows.append(row)
        if not quick:
            for st, (t, b) in sorted(recs.items()):
                if len(t) < 10 or st[:4] in refs:          # the analysis reference clock is excluded
                    continue
                dt0 = float(np.median(np.diff(t)))
                expect = int(round(86400 / dt0))
                res, info = screen_and_detrend(t, b, dt0, expect)
                if res is None:
                    continue
                lnNT, _, _, ad = nt_clock(res, dt0)
                station_rows.append(dict(file=spec["id"], station=st, dt=dt0, lnNT_day=lnNT,
                                         rms_ns=info["rms_residual"] * 1e9, **ad))
        files.append(dict(id=spec["id"], date=spec["date"], ac=spec["ac"], satellites=len(sats),
                          stations=len(recs), rejected=rej))
    return dict(files=files, satellites=sat_rows, stations=station_rows)


def lab_floor():
    """E4: Keysight 53230A time-interval noise floor (phase data, 1 s)."""
    p = fetch(ALLAN + "Keysight53230A_ti_noise_floor/tic_phase.txt", "allan_keysight_tic_phase.txt")
    v = []
    for line in open(p):
        s = line.strip()
        if s and s[0] != "#":
            v.append(float(s.split()[-1]))
    x = np.array(v)
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    lnNT, lt, S, ad = nt_clock(x, 1.0)
    return dict(n=len(x), rms_ps=float(np.std(x) * 1e12), lnNT=lnNT, NT=math.exp(lnNT), **ad)


# ============================================================================ verdicts
def verdicts(col, gn):
    v = {}
    rot = col["rotational"]
    rows = rot["counter"]
    h1a = max(r["q_over_Sigma_up"] for r in rows)
    h1b = max(r["NT_over_F"] for r in rows)
    etas = [r["eta"] for r in rows if r["eta"] is not None]
    v["H1"] = dict(max_q_over_Sigma_up95=h1a, max_NT_over_F=h1b, max_eta=max(etas) if etas else None,
                   pass_a=h1a < 1.05, pass_b=h1b < 1.05, pass_c=(max(etas) < 1.05) if etas else None)
    v["H1"]["pass"] = bool(v["H1"]["pass_a"] and v["H1"]["pass_b"] and (v["H1"]["pass_c"] in (True, None)))
    Ts = [r["T"] for r in rows]
    NTs = [r["NT"] for r in rows]
    S2 = S2d = None
    for i in range(1, len(rows)):
        if NTs[i - 1] < 2 <= NTs[i]:
            f = (2 - NTs[i - 1]) / (NTs[i] - NTs[i - 1])
            T2 = Ts[i - 1] + f * (Ts[i] - Ts[i - 1])
            S2 = rot["sigma_cont"] * T2
            S2d = rot["sigma_disc"] * T2
    v["H2"] = dict(Sigma_at_NT2_cont=S2, Sigma_at_NT2_disc=S2d,
                   pass_=(S2 is not None and S2 >= 26.0))
    ar = rot["arrow"]
    S90 = crossing([a["Sigma"] for a in ar], [a["accuracy"] for a in ar], 0.9)
    v["H3"] = dict(Sigma_at_90=S90, pass_=(S90 is not None and 2.8 <= S90 <= 3.8))
    Sdir = crossing([a["Sigma"] for a in ar], [a["I_dir"] for a in ar], HALF_BIT)
    Stime = None
    lnN = [math.log(r["NT"]) for r in rows]
    for i in range(1, len(rows)):
        if lnN[i - 1] < HALF_BIT <= lnN[i]:
            f = (HALF_BIT - lnN[i - 1]) / (lnN[i] - lnN[i - 1])
            Stime = rot["sigma_cont"] * (Ts[i - 1] + f * (Ts[i] - Ts[i - 1]))
    ratio = Stime / Sdir if (Stime and Sdir) else None
    v["H4"] = dict(Sigma_dir_halfbit=Sdir, Sigma_time_halfbit=Stime, ratio=ratio,
                   pass_=(ratio is not None and ratio >= 3.0), in_band_3_6=(ratio is not None and 3 <= ratio <= 6))
    eqv = []
    for e in col["equilibrium"]:
        accs = [a for a in e["arrow"] if a["segments"] >= 50]
        a_ok = all(abs(a["accuracy"] - 0.5) <= 0.03 for a in accs)
        a_ok_2se = all(abs(a["accuracy"] - 0.5) <= 2 * 0.5 / math.sqrt(a["segments"]) for a in accs)
        r_ok = abs(e["rate_binned"]) < 2 * e["rate_se"]
        n_all = max(c["NT"] for c in e["counts"])
        late = [c["NT"] for c in e["counts"] if c["T_over_tau"] >= 100]
        c_ok = bool(n_all <= 1.142 + 0.03 and all(x <= 1.05 for x in late))   # late part untestable if T<100 tau
        t_ok = abs(e["rate_triplet"]) < 2 * e["rate_triplet_se"]
        eqv.append(dict(name=e["name"], arrow_ok=a_ok, arrow_ok_2se=a_ok_2se, max_acc_dev=max(abs(a["accuracy"] - 0.5) for a in accs),
                        rate_ok=r_ok, rate=e["rate_binned"], rate_se=e["rate_se"], max_NT=n_all,
                        late_max_NT=max(late) if late else None, late_testable=bool(late), count_ok=c_ok,
                        triplet_ok=t_ok, rate_triplet=e["rate_triplet"], rate_triplet_se=e["rate_triplet_se"]))
    v["H5"] = dict(sets=eqv, pass_=all(x["arrow_ok"] and x["rate_ok"] and x["count_ok"] for x in eqv),
                   pass_a=all(x["arrow_ok"] for x in eqv), pass_b=all(x["rate_ok"] for x in eqv),
                   pass_c=all(x["count_ok"] for x in eqv))
    sats = gn["satellites"]
    groups = {}
    for s in sats:
        groups.setdefault(s["type"], []).append(s)
    g = {}
    for k, lst in groups.items():
        g[k] = dict(n=len(lst), median_lnNT=float(np.median([s["lnNT_day"] for s in lst])),
                    median_NT=float(np.exp(np.median([s["lnNT_day"] for s in lst]))),
                    median_eta_hi=float(np.median([s["eta_hi"] for s in lst])) if "eta_hi" in lst[0] else None,
                    min_eta_hi=float(np.min([s["eta_hi"] for s in lst])) if "eta_hi" in lst[0] else None,
                    max_eta_lo=float(np.max([s["eta_lo"] for s in lst])) if "eta_lo" in lst[0] else None)
    typed = ["Galileo PHM", "Galileo RAFS", "GPS Rb", "GLONASS Cs"]
    h6 = all(g[k]["median_eta_hi"] > 1 for k in typed if k in g)
    h6b = all(s.get("eta_lo", 0) < 2 * Q_MIN for s in sats)
    v["H6"] = dict(groups=g, pass_=bool(h6 and h6b), median_above_1=h6, below_2Q=h6b)
    if all(k in g for k in typed):
        med = {k: g[k]["median_lnNT"] for k in typed}
        v["H7"] = dict(order=sorted(typed, key=lambda k: -med[k]), phm_gt_rafs=med["Galileo PHM"] > med["Galileo RAFS"],
                       glonass_lowest=min(med, key=med.get) == "GLONASS Cs")
        v["H7"]["pass_"] = bool(v["H7"]["phm_gt_rafs"] and v["H7"]["glonass_lowest"])
        v["H7"]["per_file"] = {f: {k: float(np.median([s["lnNT_day"] for s in sats if s["file"] == f and s["type"] == k]))
                                   for k in typed if any(s["file"] == f and s["type"] == k for s in sats)}
                               for f in sorted({s["file"] for s in sats})}
    return v


def run(out, quick=False):
    os.makedirs(out, exist_ok=True)
    col = colloid()
    gn = gnss(quick=quick)
    lab = lab_floor()
    v = verdicts(col, gn)
    llr = col["rotational"].pop("llr")
    np.save(os.path.join(out, "rot_llr.npy"), llr.astype(np.float32))
    res = dict(study="PC1", prereg=["2ea5ef6", "48bf095"], colloid=col, gnss=gn, lab_floor=lab, verdicts=v)
    with open(os.path.join(out, "PC1_physical_clocks.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return res
