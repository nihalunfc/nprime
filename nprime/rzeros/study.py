"""Study Z2 driver: `nprime rzeros --out rzeros/` (full: ~45 min on 4 cores; --quick: ~1 min).

Zeros are recomputed, never stored in the repository. Windows of K consecutive zeros start at index n0.
Low windows (n0 <= 1e5) use Arb's certified zeros (python-flint) when available, otherwise Riemann-Siegel.
"""
import json, math, os, time, datetime
import numpy as np
from .theory import density, SMAX
from .stats import (Neff, unfold, H_of, block_boot, ratio_mean, MI, binned_entropy_density, BINS, LAM)

C_BOG = 1.4720          # Bogomolny et al. 2006, alpha = 1 + C / log(T / 2 pi)
FULL = [(1e4, 5e4), (1e5, 1e5), (1e6, 2e5), (1e7, 2e5), (1e8, 2e5), (1e9, 2e5), (1e10, 2e5), (1e11, 1e5), (1e12, 5e4)]
QUICK = [(1e5, 2e4), (1e6, 2e4)]


class Models:
    """p_inf (sine kernel), r2 = O(N^-2) CUE correction (Richardson from N=60,120), predictions A and B."""
    def __init__(self):
        self.pinf = density(None)
        p60, p120 = density(60.0), density(120.0)
        self.r2 = lambda x: (4 * 14400 * (p120(x) - self.pinf(x)) - 3600 * (p60(x) - self.pinf(x))) / 3
        self.H_gue_bin = binned_entropy_density(self.pinf)[0]

    def pA(self, N):
        return lambda x: self.pinf(x) + self.r2(np.asarray(x)) / N ** 2

    def pB(self, T):
        N, al = Neff(T), 1 + C_BOG / math.log(T / (2 * math.pi))
        return lambda x: self.pinf(x) + self.r2(al * np.asarray(x)) / N ** 2

    def H(self, p):
        return binned_entropy_density(p)[0]


def kappa_constants(M):
    """H_GUE (continuous), kappa = -lim N^2 (H_CUE(N) - H_GUE), CUE N^-4 coefficient."""
    from .theory import entropy
    H0 = entropy(M.pinf)[0]
    Ns = np.array([20, 30, 40, 60, 80, 120.])
    d = np.array([N * N * (entropy(density(N))[0] - H0) for N in Ns])
    A = np.vstack([np.ones_like(Ns), 1 / Ns ** 2]).T
    k, c4 = np.linalg.lstsq(A, d, rcond=None)[0]
    return dict(H_GUE=float(H0), kappa=float(-k), cue_c4=float(c4), kappa_in_L=float(-k * 12 * LAM))


def get_zeros(n0, K, cache):
    f = os.path.join(cache, f"z_{n0:.0e}.npz")
    if os.path.exists(f):
        r = np.load(f)
        return float(r["t0"]), r["d"], "cache"
    if n0 <= 1e5:
        try:
            import flint
            zs = []
            for s in range(int(n0), int(n0 + K), 5000):
                z = flint.acb.zeta_zeros(s, min(5000, int(n0 + K) - s))
                zs += [float(x.imag.mid()) for x in z]
            zs = np.array(zs)
            np.savez_compressed(f, t0=zs[0], d=zs - zs[0], n0=n0)
            return float(zs[0]), zs - zs[0], "arb"
        except ImportError:
            pass
    from .rs import window
    t0, d, info = window(int(n0), int(K))
    np.savez_compressed(f, t0=t0, d=d, n0=n0)
    return t0, d, "riemann-siegel"


def analyse(t0, d, M, nboot=100):
    s = np.diff(unfold(t0, d))
    T = float(np.exp(np.mean(np.log(t0 + d))))
    N = Neff(T)
    H = H_of(s)
    se = block_boot(s, H_of, nb=nboot)
    pA, pB = M.pA(N), M.pB(T)
    row = dict(T=T, log_T_2pi=math.log(T / (2 * math.pi)), Neff=N, n=len(s), mean=float(s.mean()), max=float(s.max()),
               H=float(H), seH=se, dH=float(H - M.H_gue_bin), dH_A=float(M.H(pA) - M.H_gue_bin), dH_B=float(M.H(pB) - M.H_gue_bin))
    row["z_GUE"] = row["dH"] / se
    row["z_A"] = (row["dH"] - row["dH_A"]) / se
    row["z_B"] = (row["dH"] - row["dH_B"]) / se
    for eps in (0.1, 0.2, 0.3):
        k = int(np.sum(s < eps))
        x = np.linspace(0, eps, 2001)
        g = float(np.trapezoid(M.pinf(x), x))
        row[f"lehmer_{eps}"] = dict(count=k, ratio=k / len(s) / g, se=math.sqrt(max(k, 1)) / len(s) / g,
                                    A=float(np.trapezoid(pA(x), x)) / g, B=float(np.trapezoid(pB(x), x)) / g)
    row["rmean"] = ratio_mean(s)
    row["se_rmean"] = block_boot(s, ratio_mean, nb=nboot)
    row["MI"] = MI(s)
    row["se_MI"] = block_boot(s, MI, nb=max(20, nboot // 2))
    c, _ = np.histogram(s, BINS)
    row["hist"] = c.tolist()
    return row


def cue_reference(nmat_scale=1.0, seed=20261207):
    from .cue import cue_spacings
    rng = np.random.default_rng(seed)
    out = []
    for N, nm in [(3, 400000), (4, 300000), (5, 240000), (6, 200000), (8, 150000), (10, 120000), (20, 60000), (60, 20000)]:
        sp = cue_spacings(N, int(nm * nmat_scale), rng)
        s = sp.ravel()
        y = np.roll(sp, -1, axis=1).ravel()
        b = np.arange(0, 4.0001, 0.1)
        cc, _, _ = np.histogram2d(s, y, [b, b]); n = cc.sum(); P = cc / n; px = P.sum(1); py = P.sum(0); m = P > 0
        I = np.sum(P[m] * np.log(P[m] / (px[:, None] * py[None, :])[m])) - (np.count_nonzero(cc) - np.count_nonzero(px) - np.count_nonzero(py) + 1) / (2 * n)
        r = y / s
        out.append(dict(N=N, n=len(s), H=float(H_of(s)), MI=float(I), rmean=float(np.mean(np.minimum(r, 1 / r))), lehmer_0p2=float(np.mean(s < 0.2))))
    return out


def fits(rows, kappa):
    """Fit N^2 dH + kappa = c3/N (+ c4/N^2) on windows with Neff >= 2.5."""
    R = [r for r in rows if r["Neff"] >= 2.5]
    N = np.array([r["Neff"] for r in R]); y = np.array([r["dH"] for r in R]); w = 1 / np.array([r["seH"] for r in R])
    out = {}
    A1 = np.vstack([N ** -3.]).T
    c, *_ = np.linalg.lstsq(A1 * w[:, None], (y + kappa / N ** 2) * w, rcond=None)
    res = (y + kappa / N ** 2 - A1 @ c) * w
    cov = np.linalg.inv((A1 * w[:, None]).T @ (A1 * w[:, None]))
    out["c3_only"] = dict(c3=float(c[0]), se=float(math.sqrt(cov[0, 0])), chi2=float(res @ res), dof=len(N) - 1)
    A2 = np.vstack([N ** -3., N ** -4.]).T
    c, *_ = np.linalg.lstsq(A2 * w[:, None], (y + kappa / N ** 2) * w, rcond=None)
    res = (y + kappa / N ** 2 - A2 @ c) * w
    cov = np.linalg.inv((A2 * w[:, None]).T @ (A2 * w[:, None]))
    out["c3_c4"] = dict(c3=float(c[0]), c4=float(c[1]), se3=float(math.sqrt(cov[0, 0])), se4=float(math.sqrt(cov[1, 1])), chi2=float(res @ res), dof=len(N) - 2)
    # chi2 of parameter-free models
    for k in ("A", "B"):
        z = np.array([r["z_" + k] for r in R]); out[f"chi2_model{k}"] = float(z @ z)
    z = np.array([r["z_GUE"] for r in R]); out["chi2_GUE"] = float(z @ z)
    out["dof_models"] = len(R)
    return out


def run(out="rzeros", quick=False, cache=None):
    os.makedirs(out, exist_ok=True)
    cache = cache or os.path.join(out, "zeros_cache")
    os.makedirs(cache, exist_ok=True)
    M = Models()
    K = kappa_constants(M)
    rows = []
    for n0, Kz in (QUICK if quick else FULL):
        tic = time.time()
        t0, d, src = get_zeros(n0, Kz, cache)
        row = analyse(t0, d, M, nboot=30 if quick else 100)
        row.update(n0=n0, source=src, seconds=time.time() - tic)
        rows.append(row)
        print(f"n0={n0:.0e} N={row['Neff']:.3f} H={row['H']:.5f}±{row['seH']:.5f} dH={row['dH']:.5f} A={row['dH_A']:.5f} B={row['dH_B']:.5f}", flush=True)
    R = dict(study="Z2 Riemann zero spacing entropy", made=datetime.datetime.now(datetime.UTC).isoformat(),
             constants=K, H_GUE_binned=float(M.H_gue_bin), estimator="binned entropy, bins 0.02 on [0,4], Miller-Madow; block bootstrap (blocks of 100)",
             Neff="log(T/2pi)/sqrt(12*1.57314)", C_bogomolny=C_BOG, windows=rows)
    R["fits"] = fits(rows, K["kappa"]) if len([r for r in rows if r["Neff"] >= 2.5]) >= 3 else None
    R["cue_reference"] = cue_reference(0.05 if quick else 1.0)
    with open(os.path.join(out, "rzeros.json"), "w") as f:
        json.dump(R, f, indent=1)
    return R
