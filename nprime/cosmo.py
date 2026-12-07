"""Study C1: Einstein's constant, Boltzmann's entropy, and the expansion clock.

Background-cosmology fits to public data, kept small and reproducible:

* **Pantheon+SH0ES** supernovae (Brout et al. 2022, Scolnic et al. 2022),
  1701 light curves with the full STAT+SYS covariance. Downloaded at run time
  from the public DataRelease repository into a cache folder (33 MB, never
  committed).
* **DESI DR2 BAO** (DESI Collaboration 2025, arXiv:2503.14738): 13 numbers and
  their covariance, from the public Cobaya ``bao_data`` repository. Small,
  so a copy ships in ``nprime/data/desi_dr2``.
* **Planck 2018 distance priors** (R, l_A, omega_b) from Chen, Huang & Wang
  2019 (arXiv:1808.05724, TT,TE,EE+lowE), the n_s row marginalised out.

Models (all spatially flat, radiation and one 0.06 eV neutrino included):
``lcdm`` (Einstein's cosmological constant), ``wcdm`` (constant w),
``w0wa`` (CPL, the DESI evolving-dark-energy form), ``hde`` (Li 2004
holographic dark energy, rho_de = 3 c^2 M_p^2 / L_eh^2, with L_eh the future
event horizon; an entropy-bound model).

On top of the fits the module computes the entropy ledger (Boltzmann):
apparent-horizon entropy S_H = pi (c/H)^2 / l_p^2 along each fitted history,
the generalised-second-law and maximum-entropy checks, and what each fitted
future says about a finite maximum entropy (the setting of the Boltzmann-brain
problem). Every statement is labelled in the write-up.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy import linalg, optimize

C_KM = 299792.458                     # km/s
OMEGA_GAMMA_H2 = 2.4728e-5            # T_CMB = 2.7255 K
NEFF = 3.044
OMEGA_NU_H2 = 0.06 / 93.14            # one massive neutrino, minimal mass
OMEGA_R_H2 = OMEGA_GAMMA_H2 * (1 + 0.2271 * NEFF)   # photons + relativistic neutrinos

PPLUS_BASE = ("https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
              "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/")
PPLUS_FILES = {"dat": "Pantheon%2BSH0ES.dat", "cov": "Pantheon%2BSH0ES_STAT%2BSYS.cov"}
DATA_DIR = Path(__file__).parent / "data" / "desi_dr2"

# Planck 2018 TT,TE,EE+lowE distance priors (Chen, Huang & Wang 2019, table I)
PLANCK_MEAN = np.array([1.7502, 301.471, 0.02236])
_sig = np.array([0.0046, 0.0895, 0.00015])
_corr = np.array([[1.00, 0.46, -0.66], [0.46, 1.00, -0.33], [-0.66, -0.33, 1.00]])
PLANCK_COV = _corr * np.outer(_sig, _sig)
PLANCK_ICOV = np.linalg.inv(PLANCK_COV)

# physical constants for the entropy ledger
L_P = 1.616255e-35                    # Planck length, m
MPC = 3.0856775814913673e22           # m
GYR = 3.15576e16                      # s


# ---------------------------------------------------------------- data
def cache_dir() -> Path:
    d = Path(os.environ.get("NPRIME_CACHE", Path.home() / ".cache" / "nprime")) / "cosmo"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_pantheon(zmin=0.01):
    d = cache_dir()
    for k, f in PPLUS_FILES.items():
        p = d / f"pplus.{k}"
        if not p.exists():
            print(f"  downloading Pantheon+ {k} ...")
            urllib.request.urlretrieve(PPLUS_BASE + f, p)
    names = open(d / "pplus.dat").readline().split()
    raw = np.genfromtxt(d / "pplus.dat", skip_header=1, dtype=None, encoding=None)
    col = {n: i for i, n in enumerate(names)}
    get = lambda n: np.array([r[col[n]] for r in raw], dtype=float)
    zhd, zhel, mb = get("zHD"), get("zHEL"), get("m_b_corr")
    ceph, iscal = get("CEPH_DIST"), get("IS_CALIBRATOR").astype(bool)
    cov = np.loadtxt(d / "pplus.cov", skiprows=1).reshape(len(zhd), len(zhd))
    def subset(keep):
        idx = np.where(keep)[0]
        c = cov[np.ix_(idx, idx)]
        cho = linalg.cho_factor(c)
        return dict(zhd=zhd[idx], zhel=zhel[idx], mb=mb[idx], ceph=ceph[idx], iscal=iscal[idx],
                    cho=cho, icov=linalg.cho_solve(cho, np.eye(len(idx))), n=len(idx))
    # calibrated (SH0ES) likelihood: Cepheid hosts + Hubble flow z > 0.01 (Brout et al. 2022, eq. 14-15)
    out = subset((zhd > zmin) | iscal)
    # uncalibrated: Hubble flow only, z > 0.01; calibrators enter only through SH0ES
    out["flow"] = subset(zhd > zmin)
    return out


def load_desi():
    rows = [l.split() for l in open(DATA_DIR / "desi_gaussian_bao_ALL_GCcomb_mean.txt")
            if not l.startswith("#")]
    z = np.array([float(r[0]) for r in rows])
    v = np.array([float(r[1]) for r in rows])
    kind = [r[2] for r in rows]
    cov = np.loadtxt(DATA_DIR / "desi_gaussian_bao_ALL_GCcomb_cov.txt")
    return dict(z=z, v=v, kind=kind, icov=np.linalg.inv(cov), sig=np.sqrt(np.diag(cov)))


# ---------------------------------------------------------------- models
MODELS = {
    # name: (parameter names, start, bounds)
    "lcdm": (["Om", "h", "ob"], [0.31, 0.68, 0.0224], [(0.1, 0.6), (0.5, 0.9), (0.019, 0.026)]),
    "wcdm": (["Om", "h", "ob", "w"], [0.31, 0.68, 0.0224, -1.0],
             [(0.1, 0.6), (0.5, 0.9), (0.019, 0.026), (-2.0, -0.3)]),
    "w0wa": (["Om", "h", "ob", "w0", "wa"], [0.31, 0.68, 0.0224, -0.8, -0.6],
             [(0.1, 0.6), (0.5, 0.9), (0.019, 0.026), (-2.0, 0.0), (-3.5, 2.0)]),
    "hde": (["Om", "h", "ob", "c"], [0.31, 0.68, 0.0224, 0.7],
            [(0.1, 0.6), (0.5, 0.9), (0.019, 0.026), (0.3, 2.0)]),
    # Tsallis / Barrow horizon entropy S ~ A^delta with Hubble cutoff: rho_de ~ H^(4-2 delta)
    "thde": (["Om", "h", "ob", "delta"], [0.31, 0.68, 0.0224, 2.0],
             [(0.1, 0.6), (0.5, 0.9), (0.019, 0.026), (1.0, 3.0)]),
    # sign-switching Lambda (Akarsu et al. 2021/2023): Lambda < 0 above z_dag, > 0 below
    "lscdm": (["Om", "h", "ob", "zdag"], [0.30, 0.70, 0.0224, 2.0],
              [(0.1, 0.6), (0.5, 0.9), (0.019, 0.026), (0.8, 4.0)]),
}
NLNA = 3000
LNA = np.linspace(0.0, -math.log(1 + 1500.0), NLNA)       # today -> z = 1500
A = np.exp(LNA)


def hde_omega(Om0, Or0, c, lna):
    """Omega_de(ln a) for Li holographic DE with radiation; RK4 on a coarse grid."""
    def f(x, om):
        a = math.exp(x)
        om = min(max(om, 0.0), 1.0)
        wde = -1 / 3 - 2 * math.sqrt(om) / (3 * c)
        rm, rr = Om0 * a**-3, Or0 * a**-4
        orad = (1 - om) * rr / (rm + rr)
        wtot = orad / 3 + wde * om
        return 3 * om * (wtot - wde)
    xs, ys = [], []
    for end in (lna.min(), lna.max()):
        if abs(end) < 1e-12:
            continue
        grid = np.linspace(0.0, end, max(40, int(abs(end) / 0.02)))
        h = grid[1] - grid[0]
        y = np.empty_like(grid)
        y[0] = 1 - Om0 - Or0
        for i in range(len(grid) - 1):
            x, om = grid[i], y[i]
            k1 = f(x, om); k2 = f(x + h / 2, om + h * k1 / 2)
            k3 = f(x + h / 2, om + h * k2 / 2); k4 = f(x + h, om + h * k3)
            y[i + 1] = om + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        xs.append(grid); ys.append(y)
    gx, gy = np.concatenate(xs), np.concatenate(ys)
    o = np.argsort(gx)
    return np.interp(lna, gx[o], gy[o])


def hubble_E(model, p, a=A, lna=None):
    """E(a) = H/H0 on the grid (or any a for the analytic models)."""
    Om, h = p[0], p[1]
    Or = OMEGA_R_H2 / h**2
    if model == "hde":
        lna = np.log(a) if lna is None else lna
        ode = hde_omega(Om, Or, p[3], lna)
        return np.sqrt((Om * a**-3 + Or * a**-4) / np.clip(1 - ode, 1e-12, None))
    Ode = 1 - Om - Or
    if model == "thde":
        # E^2 = Om a^-3 + Or a^-4 + Ode E^(4 - 2 delta): Newton on E^2 (delta = 2 is LCDM)
        g = 2 - p[3]                                  # exponent on E^2
        bg = Om * a**-3 + Or * a**-4
        x = bg + Ode
        for _ in range(60):
            F = x - bg - Ode * x**g
            dF = 1 - Ode * g * x ** (g - 1)
            x = np.maximum(x - F / dF, 1e-6)
        return np.sqrt(x)
    if model == "lscdm":
        z = 1 / a - 1
        return np.sqrt(Om * a**-3 + Or * a**-4 + Ode * np.where(z < p[3], 1.0, -1.0))
    if model == "lcdm":
        de = Ode * np.ones_like(a)
    elif model == "wcdm":
        de = Ode * a ** (-3 * (1 + p[3]))
    elif model == "w0wa":
        w0, wa = p[3], p[4]
        de = Ode * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
    return np.sqrt(Om * a**-3 + Or * a**-4 + de)


def background(model, p):
    """Comoving distance D_C(z) [Mpc] interpolator and H(z) on the grid."""
    h = p[1]
    E = hubble_E(model, p, A, LNA)
    integrand = 1 / (A * E)                                  # dD/dlna in c/H0 units
    dl = -np.diff(LNA)
    DC = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * dl)])
    DC *= C_KM / (100 * h)
    z = 1 / A - 1
    return z, DC, E


def rd_drag(p):
    """Sound horizon at the drag epoch, DESI's calibrated fitting form (Brieden et al. 2023)."""
    Om, h, ob = p[0], p[1], p[2]
    ocb = Om * h**2 - OMEGA_NU_H2
    return 147.05 * (ob / 0.02236) ** -0.13 * (ocb / 0.1432) ** -0.23 * (NEFF / 3.04) ** -0.1


def cmb_obs(model, p, z, DC, E):
    Om, h, ob = p[0], p[1], p[2]
    om = Om * h**2
    g1 = 0.0783 * ob**-0.238 / (1 + 39.5 * ob**0.763)
    g2 = 0.560 / (1 + 21.1 * ob**1.81)
    # Hu & Sugiyama (1996) fit, rescaled by 0.998177 so that the Planck 2018 best fit gives z* = 1089.92
    zs = 0.998177 * 1048 * (1 + 0.00124 * ob**-0.738) * (1 + g1 * om**g2)
    DM = np.interp(zs, z, DC)
    # sound horizon at z*: integrate c_s/(a^2 H) da from 0 to a*
    a_s = 1 / (1 + zs)
    lna = np.linspace(math.log(a_s), math.log(1e-8), 4000)
    a = np.exp(lna)
    Or = OMEGA_R_H2 / h**2
    # at z>z* dark energy is negligible for all fitted models; matter+radiation
    # the massive neutrino is still relativistic here and already counted in Or
    Ez = np.sqrt((Om - OMEGA_NU_H2 / h**2) * a**-3 + Or * a**-4)
    Rb = 3 * ob / (4 * OMEGA_GAMMA_H2)
    cs = 1 / np.sqrt(3 * (1 + Rb * a))
    f = cs / (a * Ez)
    rs = np.sum(0.5 * (f[1:] + f[:-1]) * -np.diff(lna)) * C_KM / (100 * h)
    R = math.sqrt(Om) * (100 * h) * DM / C_KM
    lA = math.pi * DM / rs
    return np.array([R, lA, ob]), zs, rs


def desi_theory(desi, p, z, DC, E):
    rd = rd_drag(p)
    h = p[1]
    out = []
    for zi, k in zip(desi["z"], desi["kind"]):
        DM = np.interp(zi, z, DC)
        Ez = np.interp(zi, z, E)
        DH = C_KM / (100 * h * Ez)
        if k == "DM_over_rs":
            out.append(DM / rd)
        elif k == "DH_over_rs":
            out.append(DH / rd)
        else:
            out.append((zi * DM**2 * DH) ** (1 / 3) / rd)
    return np.array(out)


class Likelihood:
    def __init__(self, model, use=("desi", "cmb", "sn"), calibrated=False, desi=None, sn=None):
        self.model, self.use, self.cal = model, set(use), calibrated
        self.names, self.start, self.bounds = MODELS[model]
        self.desi = desi
        self.sn = sn if (sn is None or calibrated) else sn["flow"]
        if calibrated:
            self.names = self.names + ["M"]
            self.start = self.start + [-19.25]
            self.bounds = self.bounds + [(-20.0, -18.5)]
        if sn is not None:
            ones = np.ones(self.sn["n"])
            self._cinv1 = self.sn["icov"] @ ones
            self._11 = ones @ self._cinv1

    def chi2_parts(self, p):
        p = np.asarray(p, float)
        for v, (lo, hi) in zip(p, self.bounds):
            if not lo <= v <= hi:
                return None
        z, DC, E = background(self.model, p)
        zz, DD, EE = z, DC, E                                  # z ascends along the grid
        parts = {}
        if "desi" in self.use:
            t = desi_theory(self.desi, p, zz, DD, EE)
            r = t - self.desi["v"]
            parts["desi"] = float(r @ self.desi["icov"] @ r)
        if "cmb" in self.use:
            o, _, _ = cmb_obs(self.model, p, zz, DD, EE)
            r = o - PLANCK_MEAN
            parts["cmb"] = float(r @ PLANCK_ICOV @ r)
        if "bbn" in self.use:                                 # omega_b from BBN (DESI 2025 choice)
            parts["bbn"] = float(((p[2] - 0.02218) / 0.00055) ** 2)
        if "sn" in self.use:
            s = self.sn
            mu = 5 * np.log10((1 + s["zhel"]) * np.interp(s["zhd"], zz, DD)) + 25
            if self.cal:
                mu = np.where(s["iscal"], s["ceph"], mu)
                r = s["mb"] - p[-1] - mu
                parts["sn"] = float(r @ (s["icov"] @ r))
            else:
                # Hubble-flow only, M analytically marginalised (flat prior)
                r = s["mb"] - mu
                parts["sn"] = float(r @ (s["icov"] @ r) - (r @ self._cinv1) ** 2 / self._11)
        return parts

    def chi2(self, p):
        parts = self.chi2_parts(p)
        return 1e30 if parts is None else sum(parts.values())


def fit(L, starts=6, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for k in range(starts):
        x0 = np.array(L.start, float)
        if k:
            x0 = x0 + rng.normal(0, 0.02, len(x0)) * np.array([hi - lo for lo, hi in L.bounds])
            x0 = np.clip(x0, [lo for lo, _ in L.bounds], [hi for _, hi in L.bounds])
        r = optimize.minimize(L.chi2, x0, method="Nelder-Mead",
                              options=dict(maxiter=6000, xatol=1e-7, fatol=1e-6, adaptive=True))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def mcmc(L, x0, nstep=6000, seed=1, burn=0.3):
    """Adaptive Metropolis (Haario et al. 2001). Returns samples and chi2."""
    rng = np.random.default_rng(seed)
    d = len(x0)
    scale = np.array([(hi - lo) * 0.002 for lo, hi in L.bounds])
    cov = np.diag(scale**2)
    x, c = np.array(x0, float), L.chi2(x0)
    chain, chis = np.empty((nstep, d)), np.empty(nstep)
    acc = 0
    for i in range(nstep):
        if i > 400 and i % 200 == 0:
            cov = np.cov(chain[i // 2:i].T) * 2.38**2 / d + np.diag(scale**2) * 1e-4
        y = rng.multivariate_normal(x, cov)
        cy = L.chi2(y)
        if cy < 1e29 and math.log(rng.random() + 1e-300) < -(cy - c) / 2:
            x, c = y, cy
            acc += 1
        chain[i], chis[i] = x, c
    b = int(nstep * burn)
    return chain[b:], chis[b:], acc / nstep


# ---------------------------------------------------------------- entropy ledger
def horizon_entropy(H_kms_mpc):
    """Apparent-horizon Bekenstein-Hawking entropy S/k_B = pi (c/H)^2 / l_p^2."""
    RH = C_KM / H_kms_mpc * MPC
    return math.pi * RH**2 / L_P**2


def future_history(model, p, amax=1e3, n=4000, freeze_wa=False):
    """E(a), cosmic time t(a) [Gyr] and q(a) from a=1e-3 to amax."""
    lna = np.linspace(math.log(1e-3), math.log(amax), n)
    a = np.exp(lna)
    if model == "w0wa" and freeze_wa:
        Om, h, _, w0, wa = p
        Or = OMEGA_R_H2 / h**2
        Ode = 1 - Om - Or
        lnde = np.where(a <= 1, -3 * (1 + w0 + wa) * np.log(a) - 3 * wa * (1 - a), -3 * (1 + w0) * np.log(a))
        E = np.sqrt(Om * a**-3 + Or * a**-4 + Ode * np.exp(lnde))
    elif model == "hde":
        # stable as Omega_de -> 1: integrate dlnE/dlna = -(3/2)(1 + w_tot) from E(today) = 1
        Om, h, _, c = p
        Or = OMEGA_R_H2 / h**2
        ode = np.clip(hde_omega(Om, Or, c, lna), 0, 1)
        rm, rr = Om * a**-3, Or * a**-4
        wtot = (1 - ode) * rr / (rm + rr) / 3 + (-1 / 3 - 2 * np.sqrt(ode) / (3 * c)) * ode
        g = -1.5 * (1 + wtot)
        lnE = np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(lna))])
        lnE -= np.interp(0.0, lna, lnE)
        E = np.exp(lnE)
    elif model == "w0wa":
        # log space: with wa > 0 the continued CPL density grows like exp(3 wa a) and overflows
        Om, h, _, w0, wa = p
        Or = OMEGA_R_H2 / h**2
        Ode = 1 - Om - Or
        l2 = np.logaddexp(np.logaddexp(math.log(Om) - 3 * lna, math.log(Or) - 4 * lna),
                          math.log(Ode) - 3 * (1 + w0 + wa) * lna - 3 * wa * (1 - a))
        E = np.exp(np.minimum(0.5 * l2, 700))
    else:
        E = hubble_E(model, p, a)
    H0 = 100 * p[1]
    H = H0 * E
    dlnE = np.gradient(np.log(E), lna)
    q = -1 - dlnE                                  # deceleration parameter
    tH = 977.792 / H0                              # Gyr per (1/H0)
    f = 1 / E
    t = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(lna))]) * tH
    with np.errstate(over="ignore", divide="ignore"):
        S = np.pi * (C_KM / H * MPC) ** 2 / L_P**2
    return dict(a=a, E=E, H=H, q=q, t=t, S=S)


# ---------------------------------------------------------------- driver
def summarize(chain, names):
    out = {}
    for i, n in enumerate(names):
        lo, med, hi = np.percentile(chain[:, i], [15.865, 50, 84.135])
        out[n] = dict(median=float(med), lo=float(med - lo), hi=float(hi - med), mean=float(chain[:, i].mean()),
                      sd=float(chain[:, i].std()))
    return out


_DATA = {}


def _job(args):
    cname, m, use, cal, nstep, seed, quick = args
    if "desi" not in _DATA:
        _DATA["desi"] = load_desi()
        _DATA["sn"] = None if quick else load_pantheon()
    desi, sn = _DATA["desi"], _DATA["sn"]
    L = Likelihood(m, use, cal, desi, sn)
    if cname == "SN+SH0ES":            # SN alone cannot fix omega_b: hold it at the BBN value
        L.bounds = [b if n != "ob" else (0.02235, 0.02237) for n, b in zip(L.names, L.bounds)]
    x, c2 = fit(L, starts=3 if quick else 5, seed=seed)
    parts = L.chi2_parts(x)
    ch, chis, acc = mcmc(L, x, nstep=nstep, seed=seed + 1)
    if chis.min() < c2 - 1e-6:          # chain found a better point than the optimiser
        x, c2 = ch[np.argmin(chis)], float(chis.min())
        parts = L.chi2_parts(x)
    k = len(L.names)
    ndata = (13 if "desi" in use else 0) + (3 if "cmb" in use else 0) + (L.sn["n"] if "sn" in use else 0) + \
        (1 if "bbn" in use else 0)
    ent = dict(model=m, best=dict(zip(L.names, map(float, x))), chi2=float(c2),
               parts={k_: float(v) for k_, v in parts.items()}, k=k, ndata=ndata,
               aic=float(c2 + 2 * k), bic=float(c2 + k * math.log(ndata)),
               post=summarize(ch, L.names), acc=float(acc),
               H0=summarize(100 * ch[:, [1]], ["H0"])["H0"], rd=float(rd_drag(x)))
    return cname, m, ent, ch


def run(out="cosmo", quick=False, nstep=None, seed=0):
    t0 = time.time()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sn_n = None if quick else load_pantheon()["n"]
    R = dict(meta=dict(study="C1 cosmology: Einstein's constant, Boltzmann's entropy", quick=quick,
                       data=["DESI DR2 BAO (arXiv:2503.14738)", "Planck 2018 distance priors (arXiv:1808.05724)"]
                       + ([] if quick else ["Pantheon+SH0ES (arXiv:2202.04077), full STAT+SYS covariance"])),
             fits={}, chains={})
    nstep = nstep or (1500 if quick else 12000)
    combos = {"BAO+CMB": (("desi", "cmb"), False)}
    if not quick:
        combos["BAO+CMB+SN"] = (("desi", "cmb", "sn"), False)
        combos["BAO+CMB+SN+SH0ES"] = (("desi", "cmb", "sn"), True)
        combos["SN+SH0ES"] = (("sn",), True)
        combos["BAO+BBN"] = (("desi", "bbn"), False)
        combos["BAO+BBN+SN"] = (("desi", "bbn", "sn"), False)
        combos["CMB+SN"] = (("cmb", "sn"), False)
    jobs = [(cname, m, use, cal, nstep, seed, quick) for cname, (use, cal) in combos.items() for m in MODELS]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        res = pool.map(_job, jobs)
    samples = {}
    for cname, m, ent, ch in res:
        R["fits"].setdefault(cname, {})[m] = ent
        samples[(cname, m)] = ch
        print(f"  {cname:18s} {m:5s} chi2={ent['chi2']:9.2f} H0={ent['H0']['median']:.2f}+-{ent['H0']['sd']:.2f}"
              f" acc={ent['acc']:.2f}")
    # model comparison
    for cname, fits in R["fits"].items():
        base = fits["lcdm"]["chi2"]
        for m, e in fits.items():
            e["dchi2_vs_lcdm"] = e["chi2"] - base
            e["daic_vs_lcdm"] = e["aic"] - fits["lcdm"]["aic"]
    # Hubble tension per model: SN+SH0ES vs BAO+CMB(+SN)
    if not quick:
        R["tension"] = {}
        for m in MODELS:
            a_ = R["fits"]["SN+SH0ES"][m]["H0"]
            for ref in ("BAO+CMB", "BAO+CMB+SN"):
                b_ = R["fits"][ref][m]["H0"]
                R["tension"].setdefault(m, {})[ref] = dict(
                    H0_local=a_["median"], sd_local=a_["sd"], H0_ref=b_["median"], sd_ref=b_["sd"],
                    sigma=(a_["median"] - b_["median"]) / math.hypot(a_["sd"], b_["sd"]))
    R["entropy"] = entropy_ledger(R, samples, "BAO+CMB" if quick else "BAO+CMB+SN", out)
    R["runtime_s"] = time.time() - t0
    np.savez_compressed(out / "chains.npz", **{f"{c}|{m}": v[::5] for (c, m), v in samples.items()})
    (out / "cosmo.json").write_text(json.dumps(R, indent=1))
    return R


def redo_ledger(out):
    """Recompute the entropy ledger from saved fits and (thinned) chains."""
    out = Path(out)
    R = json.loads((out / "cosmo.json").read_text())
    z = np.load(out / "chains.npz")
    samples = {tuple(k.split("|")): z[k] for k in z.files}
    R["entropy"] = entropy_ledger(R, samples, "BAO+CMB+SN" if "BAO+CMB+SN" in R["fits"] else "BAO+CMB", out)
    (out / "cosmo.json").write_text(json.dumps(R, indent=1))
    return R


def entropy_ledger(R, samples, cname, out):
    """Boltzmann side: horizon entropy, GSL, maximum entropy, the futures."""
    E = {}
    fits = R["fits"][cname]
    # Einstein's Lambda in Planck units from the LCDM fit
    lc = fits["lcdm"]["best"]
    H0 = 100 * lc["h"]
    H0_si = H0 / (MPC / 1e3)
    OL = 1 - lc["Om"] - OMEGA_R_H2 / lc["h"] ** 2
    Lam = 3 * OL * H0_si**2 / (2.99792458e8) ** 2           # 1/m^2
    E["Lambda_m-2"] = Lam
    E["Lambda_planck"] = Lam * L_P**2
    E["rho_vac_over_planck"] = Lam * L_P**2 / (8 * math.pi)
    E["qft_mismatch_log10"] = -math.log10(E["rho_vac_over_planck"])
    ch = samples[(cname, "lcdm")]
    lam = 3 * (1 - ch[:, 0]) * (100 * ch[:, 1] / (MPC / 1e3)) ** 2 / (2.99792458e8) ** 2 * L_P**2
    E["Lambda_planck_post"] = dict(median=float(np.median(lam)), sd=float(lam.std()))
    # Padmanabhan's CosMIn (arXiv:1302.3226): Lambda L_P^2 = 3.39e-122 for inflation at 1.16e15 GeV;
    # Lambda L_P^2 ~ beta^-2, beta = 1/(H_inf L_P), H_inf ~ V^(1/2)  =>  V^(1/4) ~ Lambda^(-1/4)
    E["cosmin"] = dict(pred=3.39e-122, ratio=float(np.median(lam)) / 3.39e-122,
                       needed_V14_GeV=1.16e15 * (float(np.median(lam)) / 3.39e-122) ** 0.25)
    V14 = E["cosmin"]["needed_V14_GeV"]
    E["cosmin"]["tensor_r"] = 2 * V14**4 / (3 * math.pi**2 * 2.1e-9 * 2.435e18**4)   # A_s = 2.1e-9
    # de Sitter (maximum) entropy and its recurrence time
    H_inf = H0 * math.sqrt(OL)
    E["S_dS"] = horizon_entropy(H_inf)
    E["S_H_today"] = horizon_entropy(H0)
    E["log10_S_dS"] = math.log10(E["S_dS"])
    E["S_today_over_S_dS"] = E["S_H_today"] / E["S_dS"]          # = Omega_Lambda exactly in LCDM
    E["Omega_Lambda"] = OL
    q0 = 0.5 * lc["Om"] + OMEGA_R_H2 / lc["h"] ** 2 - OL
    E["q0"] = q0
    E["dSdt_today_per_s"] = 2 * E["S_H_today"] * H0_si * (1 + q0)     # dS/dt = 2 S H (1 + q)
    E["log10_recurrence_log10yr"] = E["S_dS"] / math.log(10)   # t_rec ~ exp(S_dS) (units irrelevant)
    # observed contents (Egan & Lineweaver 2010, ApJ 710:1825; central values)
    E["contents"] = dict(cmb_photons=2.03e88, relic_neutrinos=1.93e88, stars=3.5e78,
                         stellar_bh=5.9e97, supermassive_bh=3.1e104)
    E["S_now_total"] = sum(E["contents"].values())
    E["past_hypothesis_log10_log10_odds"] = math.log10((E["S_dS"] - E["S_now_total"]) / math.log(10))
    # futures: LCDM / HDE / w0wa (CPL continued) / w0wa (frozen at w0 after today)
    futures = {}
    rng = np.random.default_rng(7)
    for m, label, kw in [("lcdm", "LCDM", {}), ("hde", "HDE", {}), ("w0wa", "w0wa (CPL continued)", {}),
                         ("w0wa", "w0wa (w frozen at w0)", dict(freeze_wa=True)), ("wcdm", "wCDM", {}),
                         ("thde", "Tsallis/Barrow HDE", {})]:
        ch = samples[(cname, m)]
        idx = rng.choice(len(ch), size=min(300, len(ch)), replace=False)
        fates, Sgrow, phantom_now, qmin, rips = [], [], [], [], []
        for i in idx:
            f = future_history(m, ch[i], amax=1e3, **kw)
            dS = np.diff(f["S"])
            # GSL for the apparent horizon: dS/dt >= 0  <=>  dot H <= 0  <=>  q >= -1
            gsl_past = bool(np.all(f["q"][f["a"] <= 1] >= -1 - 1e-9))
            gsl_future = bool(np.all(f["q"][f["a"] > 1] >= -1 - 1e-9))
            # does S approach a finite maximum? use q(amax): q -> -1 means de Sitter
            q_end = f["q"][-1]
            fate = "de Sitter: S tends to a finite maximum" if abs(q_end + 1) < 2e-3 else (
                "phantom: S shrinks, Big Rip" if q_end < -1 else "S grows without bound (H -> 0)")
            fates.append(fate)
            Sgrow.append((gsl_past, gsl_future))
            qmin.append(float(f["q"].min()))
            if q_end < -1 - 2e-3:                  # phantom future: time left before H diverges (Big Rip)
                fr = future_history(m, ch[i], amax=1e12, n=6000, **kw)
                t_today = np.interp(1.0, fr["a"], fr["t"])
                rips.append(float(fr["t"][-1] - t_today))
        cnt = {k: fates.count(k) / len(fates) for k in set(fates)}
        futures[label] = dict(fates=cnt, gsl_past=float(np.mean([g[0] for g in Sgrow])),
                              gsl_future=float(np.mean([g[1] for g in Sgrow])),
                              q_min_median=float(np.median(qmin)), n=len(idx),
                              big_rip_gyr=(dict(median=float(np.median(rips)), p16=float(np.percentile(rips, 16)),
                                                p84=float(np.percentile(rips, 84)), frac=len(rips) / len(idx))
                                           if rips else None))
        # store the best-fit curve for figures
        best = np.array(list(fits[m]["best"].values()))
        f = future_history(m, best, amax=1e3, **kw)
        sel = np.unique(np.linspace(0, len(f["a"]) - 1, 400).astype(int))
        futures[label]["curve"] = {k: f[k][sel].tolist() for k in ("a", "t", "q", "S", "H")}
    E["futures"] = futures
    return E


if __name__ == "__main__":
    import sys
    run(sys.argv[1] if len(sys.argv) > 1 else "cosmo")
