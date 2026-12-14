"""Study BB1: an entropy-time account of the cosmos, tested on public data.

Pre-registration: docs/research/BIGBANG_PREREG.md (tests T1-T6).

Data (all reached through GitHub-hosted copies, cached under
~/.cache/nprime/cosmos, never committed):

* DESI DR2 BAO + Planck 2018 distance priors + Pantheon+ (reused from study C1,
  ``nprime.cosmo``).
* DES-SN5YR (Dovekie recalibration) Hubble diagram and STAT+SYS inverse
  covariance, des-science/DES-SN5YR.
* SPARC radial acceleration relation (Lelli, McGaugh, Schombert & Pawlowski
  2017, 2693 points).
* Planck 2018 binned TT spectrum (COM_PowerSpect_CMB-TT-binned_R3.01).
* COBE/FIRAS monopole spectrum and residuals (Fixsen et al. 1996).
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy import optimize

from . import cosmo as C

RAW = "https://raw.githubusercontent.com/"
SOURCES = {
    "des_hd.csv": RAW + "des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv",
    "des_cov.npz": RAW + "des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/STAT%2BSYS.npz",
    "RAR.mrt": RAW + "KeithBrodie/SPARC-rotation-paper/main/data/RAR.mrt",
    "planck_tt_binned.txt": RAW + "simonsobs/pspipe_utils/main/pspipe_utils/data/spectra/planck/"
                                  "COM_PowerSpect_CMB-TT-binned_R3.01.txt",
    "firas.txt": RAW + "CMBSPEC/specdist/main/specdist/data/firas_monopole_spec_v1.txt",
}

C_MS = 299792458.0
MPC = 3.0856775814913673e22
L_P = 1.616255e-35
T_P = 1.416784e32            # Planck temperature, K
T_CMB = 2.7255
N_GAMMA0 = 410.7e6           # CMB photons per m^3 today


def cache() -> Path:
    d = Path(os.environ.get("NPRIME_CACHE", Path.home() / ".cache" / "nprime")) / "cosmos"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(name):
    p = cache() / name
    if not p.exists():
        print(f"  downloading {name} ...")
        urllib.request.urlretrieve(SOURCES[name], p)
    return p


# ------------------------------------------------------------------ models
# thaw: CPL restricted to w(a) >= -1 for all a <= 1 (w0 >= -1 and w0 + wa >= -1)
# erde: entropic relaxation dark energy, rho_de = rho_inf + rho_x E^(2 eps)
C.MODELS.setdefault("thaw", (["Om", "h", "ob", "w0", "wa"], [0.31, 0.68, 0.0224, -0.9, 0.0],
                             [(0.1, 0.6), (0.5, 0.9), (0.019, 0.026), (-1.0, 0.0), (-1.0, 1.0)]))
C.MODELS.setdefault("erde", (["Om", "h", "ob", "Ox", "eps"], [0.31, 0.68, 0.0224, 0.05, 0.3],
                             [(0.1, 0.6), (0.5, 0.9), (0.019, 0.026), (0.0, 0.7), (0.0, 0.6)]))
_base_E = C.hubble_E


def hubble_E(model, p, a=C.A, lna=None):
    if model == "thaw":
        return _base_E("w0wa", p, a, lna)
    if model == "erde":
        Om, h, Ox, eps = p[0], p[1], p[3], p[4]
        Or = C.OMEGA_R_H2 / h**2
        Oinf = 1 - Om - Or - Ox
        bg = Om * a**-3 + Or * a**-4 + Oinf
        x = bg + Ox * np.maximum(bg, 1e-12) ** eps      # x = E^2; fixed point start
        for _ in range(80):
            F = x - bg - Ox * x**eps
            dF = 1 - Ox * eps * x ** (eps - 1)
            x = np.maximum(x - F / dF, 1e-8)
        return np.sqrt(x)
    return _base_E(model, p, a, lna)


C.hubble_E = hubble_E           # background() looks the name up at call time


def w_eff(model, p, a):
    """Total effective equation of state -1 - (2/3) dlnE/dlna on a log grid a."""
    lna = np.log(a)
    E = hubble_E(model, p, a, lna)
    return -1 - (2 / 3) * np.gradient(np.log(E), lna)


def w_de(model, p, a):
    lna = np.log(a)
    E = hubble_E(model, p, a, lna)
    Om, h = p[0], p[1]
    Or = C.OMEGA_R_H2 / h**2
    rho = E**2 - Om * a**-3 - Or * a**-4
    return -1 - np.gradient(np.log(np.abs(rho)), lna) / 3, rho


class Lik(C.Likelihood):
    def chi2_parts(self, p):
        if self.model == "thaw" and (p[3] < -1 or p[3] + p[4] < -1):
            return None
        return super().chi2_parts(p)


# ------------------------------------------------------------------ data
def load_des():
    hd = fetch("des_hd.csv")
    rows = [l.split() for l in open(hd) if l.startswith("SN:")]
    names = [l.split()[1:] for l in open(hd) if l.startswith("VARNAMES")][0]
    col = {n: i + 1 for i, n in enumerate(names)}
    get = lambda n: np.array([float(r[col[n]]) for r in rows])
    zhd, zhel, mu = get("zHD"), get("zHEL"), get("MU")
    d = np.load(fetch("des_cov.npz"))
    n = int(d[d.files[0]][0])
    ic = np.zeros((n, n))
    ic[np.triu_indices(n)] = d[d.files[1]]
    il = np.tril_indices(n, -1)
    ic[il] = ic.T[il]
    assert n == len(zhd), (n, len(zhd))
    flow = dict(zhd=zhd, zhel=zhel, mb=mu, icov=ic, n=n)
    return dict(flow=flow, n=n)


_D = {}


def _data():
    if not _D:
        _D["desi"] = C.load_desi()
        _D["pplus"] = C.load_pantheon()
        _D["des"] = load_des()
    return _D


COMBOS = {"BAO+CMB": (("desi", "cmb"), None),
          "BAO+CMB+Pantheon+": (("desi", "cmb", "sn"), "pplus"),
          "BAO+CMB+DESY5": (("desi", "cmb", "sn"), "des")}
MODELS = ["lcdm", "w0wa", "thaw", "erde"]


def _job(args):
    cname, m, nstep, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    D = _data()
    use, snk = COMBOS[cname]
    L = Lik(m, use, False, D["desi"], D[snk] if snk else None)
    x, c2 = C.fit(L, starts=5, seed=seed)
    ch, chis, acc = C.mcmc(L, x, nstep=nstep, seed=seed + 1)
    if chis.min() < c2 - 1e-6:
        x, c2 = ch[np.argmin(chis)], float(chis.min())
    parts = L.chi2_parts(x)
    return cname, m, dict(model=m, best=dict(zip(L.names, map(float, x))), chi2=float(c2),
                          parts={k: float(v) for k, v in parts.items()}, k=len(L.names),
                          post=C.summarize(ch, L.names), acc=float(acc)), ch[::4]


# ------------------------------------------------------------------ T1-T3
def gsl_reading(chain, model="w0wa", amax=100.0, nthin=600, seed=0):
    """Fraction of posterior samples whose history breaks the horizon second law (H rising)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(chain), min(nthin, len(chain)), replace=False)
    a = np.exp(np.linspace(math.log(1e-3), math.log(amax), 3000))
    past, fut, ever, cross, wde0_gt = 0, 0, 0, 0, 0
    a_first = []
    for i in idx:
        p = chain[i]
        we = w_eff(model, p, a)
        bad = we < -1 - 1e-9
        bp, bf = bad[a <= 1].any(), bad[a > 1].any()
        past += bp; fut += bf; ever += (bp or bf)
        if bf:
            a_first.append(float(a[np.argmax(bad)]))
        wd, _ = w_de(model, p, a[a <= 1])
        cross += bool((wd < -1).any())
        wde0_gt += bool(p[3] > -1) if model in ("w0wa", "thaw") else 0
    n = len(idx)
    return dict(n=n, P_H_rises_past=past / n, P_H_rises_future_a_le_100=fut / n, P_any=ever / n,
                P_de_phantom_somewhere_past=cross / n, P_w0_gt_minus1=wde0_gt / n,
                median_a_first_violation=float(np.median(a_first)) if a_first else None,
                median_t_note="a_first is the scale factor at which H first starts to rise")


def run_cosmo(out, nstep=8000, seed=0):
    jobs = [(c, m, nstep, seed) for c in COMBOS for m in MODELS]
    import multiprocessing as mp
    _data()                                    # load once before fork
    with mp.get_context("fork").Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        res = pool.map(_job, jobs)
    fits, chains = {}, {}
    for c, m, e, ch in res:
        fits.setdefault(c, {})[m] = e
        chains[f"{c}|{m}"] = ch
        print(f"  {c:20s} {m:5s} chi2={e['chi2']:9.2f} acc={e['acc']:.2f}")
    T2 = {}
    for c, f in fits.items():
        for m, e in f.items():
            e["dchi2_vs_lcdm"] = e["chi2"] - f["lcdm"]["chi2"]
            e["dchi2_vs_w0wa"] = e["chi2"] - f["w0wa"]["chi2"]
        best_nec = min(("thaw", "erde"), key=lambda m: f[m]["chi2"])
        T2[c] = dict(best_nec_model=best_nec, dchi2=f[best_nec]["chi2"] - f["w0wa"]["chi2"],
                     lcdm_dchi2=f["lcdm"]["chi2"] - f["w0wa"]["chi2"])
    worst = max(v["dchi2"] for v in T2.values())
    verdict = "PASS" if worst < 4 else ("STRAINED" if worst < 9 else "FAIL")
    T1 = {c: gsl_reading(chains[f"{c}|w0wa"]) for c in COMBOS}
    T3 = {}
    for c in COMBOS:
        e = fits[c]["erde"]
        ch = chains[f"{c}|erde"]
        a = np.array([1.0 / (1 + 1089.9)])
        # dark-energy fraction at recombination from the excess term (best fit)
        p = np.array(list(e["best"].values()))
        Ez = hubble_E("erde", p, a)[0]
        T3[c] = dict(best=e["best"], post=e["post"], dchi2_vs_lcdm=e["dchi2_vs_lcdm"],
                     frac_x_at_zstar=float(p[3] * Ez ** (2 * p[4]) / Ez**2),
                     w_de_today_best=float(w_de("erde", p, np.exp(np.linspace(-0.01, 0, 5)))[0][-1]),
                     P_Ox_gt_0p01=float(np.mean(ch[:, 3] > 0.01)))
    return dict(fits=fits, T1=T1, T2=dict(per_combo=T2, worst_dchi2=worst, verdict=verdict), T3=T3), chains


# ------------------------------------------------------------------ T4 RAR
def run_rar():
    rows = []
    for l in open(fetch("RAR.mrt")):
        s = l.split()
        if len(s) == 4:
            try:
                rows.append([float(v) for v in s])
            except ValueError:
                pass
    d = np.array(rows)
    gb, egb, go, ego = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    gbl = 10**gb

    def m_mcgaugh(a0):
        return np.log10(gbl / (1 - np.exp(-np.sqrt(gbl / a0))))

    def m_simple(a0):              # MOND "simple" nu; entropic-elastic reading
        return np.log10(gbl / 2 + np.sqrt(gbl**2 / 4 + a0 * gbl))

    def m_verlinde(a0):            # additive form g = gB + sqrt(a0 gB) (Verlinde 2016 point mass, a0 = cH0/6)
        return np.log10(gbl + np.sqrt(a0 * gbl))

    def _num_slope(f, a0, h):
        nonlocal gbl
        keep = gbl
        gbl = 10 ** (gb + h); fp = f(a0)
        gbl = 10 ** (gb - h); fm = f(a0)
        gbl = keep
        return (fp - fm) / (2 * h)

    out = {}
    for name, f in (("mcgaugh", m_mcgaugh), ("simple", m_simple), ("verlinde_additive", m_verlinde)):
        def nll(th):
            a0, sint = 10 ** th[0], abs(th[1])
            m = f(a0)
            sl = _num_slope(f, a0, 1e-3)   # dlog g_obs / dlog g_bar, carries the g_bar errors
            s2 = ego**2 + (sl * egb) ** 2 + sint**2
            return 0.5 * np.sum((go - m) ** 2 / s2 + np.log(s2))
        r = optimize.minimize(nll, [-9.92, 0.1], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8))
        a0 = 10 ** r.x[0]
        sint = abs(r.x[1])
        # error on log a0 from the curvature
        h = 1e-3
        f0 = nll([r.x[0], sint]); fp = nll([r.x[0] + h, sint]); fm = nll([r.x[0] - h, sint])
        sig_log = 1 / math.sqrt(max((fp - 2 * f0 + fm) / h**2, 1e-30))
        m = f(a0)
        s2 = ego**2 + (_num_slope(f, a0, 1e-3) * egb) ** 2 + sint**2
        chi2 = float(np.sum((go - m) ** 2 / s2))
        out[name] = dict(a0=a0, a0_err_stat=a0 * math.log(10) * sig_log, sigma_int_dex=sint,
                         chi2=chi2, n=len(go), rms_dex=float(np.sqrt(np.mean((go - m) ** 2))))
    nn = np.sqrt(np.mean((go - gb) ** 2))
    out["newton_rms_dex"] = float(nn)
    pred = {}
    for H0 in (67.4, 73.0):
        H = H0 * 1e3 / MPC
        pred[f"cH0/2pi (H0={H0})"] = C_MS * H / (2 * math.pi)
        pred[f"cH0/6 (H0={H0})"] = C_MS * H / 6
    out["predictions"] = pred
    # pass if fitted a0 (McGaugh form for the 2pi reading; additive form for Verlinde) within 25%
    checks = {}
    for k, v in pred.items():
        fit = out["verlinde_additive"]["a0"] if "/6" in k else out["mcgaugh"]["a0"]
        checks[k] = dict(pred=v, fit=fit, ratio=fit / v, pass_25pct=abs(fit / v - 1) < 0.25)
    out["checks"] = checks
    out["verdict"] = "PASS" if any(c["pass_25pct"] for c in checks.values()) else "FAIL"
    return out, d


# ------------------------------------------------------------------ T5 CMB peaks without CDM
_PK = {}


def _pk_data():
    if not _PK:
        d = np.loadtxt(fetch("planck_tt_binned.txt"))
        _PK.update(ell=d[:, 0], Dl=d[:, 1], err=0.5 * (d[:, 2] + d[:, 3]))
    return _PK


def _spec(ombh2, omch2, h, As, ns, mnu=0.06, tau=0.0544, lmax=2600):
    import camb
    P = _pk_data()
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100 * h, ombh2=ombh2, omch2=omch2, mnu=mnu, omk=0, tau=tau)
    pars.InitPower.set_params(As=As, ns=ns)
    pars.set_for_lmax(lmax, lens_potential_accuracy=0)
    res = camb.get_results(pars)
    cl = res.get_cmb_power_spectra(pars, CMB_unit="muK")["total"][:, 0]
    return np.interp(P["ell"], np.arange(len(cl)), cl)


def _pk_chi2(th, cdm):
    P = _pk_data()
    ombh2, h, lnAs, ns = th[:4]
    omch2 = th[4] if cdm else 0.0
    if not (0.005 < ombh2 < 0.1 and 0.3 < h < 1.2 and 0.7 < ns < 1.3 and 1.5 < lnAs < 4.5):
        return 1e12
    if cdm and not 0.0 < omch2 < 0.3:
        return 1e12
    try:
        t = _spec(ombh2, omch2, h, math.exp(lnAs) * 1e-10, ns)
    except Exception:
        return 1e12
    return float(np.sum(((t - P["Dl"]) / P["err"]) ** 2))


def _pk_job(args):
    start, cdm, it = args
    r = optimize.minimize(lambda t: _pk_chi2(t, cdm), start, method="Nelder-Mead",
                          options=dict(maxiter=it, xatol=1e-5, fatol=1e-3))
    return cdm, list(map(float, r.x)), float(r.fun)


def run_peaks(quick=False):
    P = _pk_data()
    it = 60 if quick else 300
    jobs = [([0.02237, 0.6736, 3.044, 0.9649, 0.1200], True, it)]
    jobs += [(s, False, it) for s in ([0.0224, 0.70, 3.044, 0.965], [0.05, 0.80, 3.2, 1.0], [0.08, 1.0, 3.3, 1.05])]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        res = pool.map(_pk_job, jobs)
    lc = [r for r in res if r[0]][0]
    nc = min((r for r in res if not r[0]), key=lambda r: r[2])
    out = dict(lcdm=dict(chi2=lc[2], x=dict(zip(["ombh2", "h", "lnAs", "ns", "omch2"], lc[1]))),
               no_cdm=dict(chi2=nc[2], x=dict(zip(["ombh2", "h", "lnAs", "ns"], nc[1]))),
               no_cdm_all_starts=[r[2] for r in res if not r[0]], n_bins=int(len(P["ell"])))
    out["dchi2"] = out["no_cdm"]["chi2"] - out["lcdm"]["chi2"]
    out["verdict_no_dm_needed"] = "PASS" if out["dchi2"] < 25 else "FAIL"
    x1, x2 = lc[1], nc[1]
    out["spectra"] = dict(ell=P["ell"].tolist(), Dl=P["Dl"].tolist(), err=P["err"].tolist(),
                          lcdm=_spec(x1[0], x1[4], x1[1], math.exp(x1[2]) * 1e-10, x1[3]).tolist(),
                          no_cdm=_spec(x2[0], 0.0, x2[1], math.exp(x2[2]) * 1e-10, x2[3]).tolist())
    return out


# ------------------------------------------------------------------ T6 FIRAS adiabaticity
def run_firas():
    d = np.loadtxt(fetch("firas.txt"))
    nu_cm, res_k, sig_k, gal_k = d[:, 0], d[:, 2], d[:, 3], d[:, 4]
    h, k, c = 6.62607015e-34, 1.380649e-23, C_MS
    T0 = 2.725
    nu = nu_cm * 100 * c
    x = h * nu / (k * T0)
    B0 = 2 * h * nu**3 / c**2 / (np.exp(x) - 1)           # W m^-2 Hz^-1 sr^-1
    to_kJy = 1e26 / 1e3
    dBdT = B0 * x * np.exp(x) / (np.exp(x) - 1) / T0 * to_kJy          # per K
    # mu distortion: dI = -B0 * mu * e^x/(e^x-1) / x ... standard: I_mu = mu * T dB/dT * (1/beta - 1/x), beta = 2.1923
    Imu = T0 * dBdT * (1 / 2.1923 - 1 / x)
    # y distortion: I_y = y * T dB/dT * (x coth(x/2) - 4)
    Iy = T0 * dBdT * (x / np.tanh(x / 2) - 4)
    Amat = np.vstack([dBdT, Imu, Iy, gal_k]).T
    W = 1 / sig_k**2
    F = Amat.T @ (Amat * W[:, None])
    cov = np.linalg.inv(F)
    beta = cov @ (Amat.T @ (W * res_k))
    err = np.sqrt(np.diag(cov))
    chi2 = float(np.sum(W * (res_k - Amat @ beta) ** 2))
    out = dict(dT_K=float(beta[0]), dT_err=float(err[0]), mu=float(beta[1]), mu_err=float(err[1]),
               y=float(beta[2]), y_err=float(err[2]), gal_amp=float(beta[3]), chi2=chi2,
               dof=int(len(res_k) - 4), T_cmb=T0 + float(beta[0]))
    out["mu_95"] = abs(out["mu"]) + 1.96 * out["mu_err"]
    out["y_95"] = abs(out["y"]) + 1.96 * out["y_err"]
    # energy and entropy injected into the photons (fractional), late (y-era) or early (mu-era)
    out["dE_over_E_mu_95"] = out["mu_95"] / 1.401
    out["dE_over_E_y_95"] = 4 * out["y_95"]
    # a photon gas that thermalises extra energy dE gains entropy dS/S = (3/4) dE/E
    out["dS_over_S_95"] = 0.75 * max(out["dE_over_E_mu_95"], out["dE_over_E_y_95"])
    out["verdict"] = "PASS" if (abs(out["mu"]) < 2 * out["mu_err"] and abs(out["y"]) < 2 * out["y_err"]) else "FAIL"
    return out


# ------------------------------------------------------------------ time count of the cosmos (Model)
def time_count(Om=0.3138, h=0.6736):
    """Distinguishable instants of the cosmic photon thermometer, counter law (resolution 1/sqrt N)."""
    Or = C.OMEGA_R_H2 / h**2
    H0 = 100 * h * 1e3 / MPC
    out = {}
    starts = {"Planck temperature": T_P, "end of BBN (T = 1e9 K)": 1e9,
              "recombination (z = 1090)": T_CMB * 1090.9}
    for name, Ti in starts.items():
        lna = np.linspace(math.log(T_CMB / Ti), 0, 200000)
        a = np.exp(lna)
        E = np.sqrt(Om * a**-3 + Or * a**-4 + (1 - Om - Or))
        V = 4 * math.pi / 3 * (C_MS / (H0 * E)) ** 3          # Hubble volume, m^3
        N = N_GAMMA0 * a**-3 * V                             # photons in it
        f = np.sqrt(N)
        NT = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(lna)))
        out[name] = dict(N_T_counter=NT, log10=math.log10(NT))
    # future (Lambda-dominated): the photons in the Hubble volume thin out as a^-3
    lna = np.linspace(0, 60, 200000)
    a = np.exp(lna)
    E = np.sqrt(Om * a**-3 + Or * a**-4 + (1 - Om - Or))
    N = N_GAMMA0 * a**-3 * 4 * math.pi / 3 * (C_MS / (H0 * E)) ** 3
    f = np.sqrt(N)
    fut = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(lna)))
    out["future_counter"] = dict(N_T_counter=fut, log10=math.log10(fut))
    past = out["Planck temperature"]["N_T_counter"]
    out["share_before_recombination"] = 1 - out["recombination (z = 1090)"]["N_T_counter"] / past
    out["share_before_BBN_end"] = 1 - out["end of BBN (T = 1e9 K)"]["N_T_counter"] / past
    out["total_counter_all_time"] = past + fut
    out["past_fraction_of_all_time"] = past / (past + fut)
    V0 = 4 * math.pi / 3 * (C_MS / H0) ** 3
    Ngam = N_GAMMA0 * V0
    S_cmb = 3.602 * Ngam                                      # entropy per photon = 3.602 k_B
    Ode = 1 - Om - Or
    Lam = 3 * H0**2 * Ode / C_MS**2
    S_dS = 3 * math.pi / (Lam * L_P**2)
    t0 = 13.80e9 * 3.15576e7
    out["photons_in_hubble_volume_today"] = Ngam
    out["S_cmb_hubble_volume_kB"] = S_cmb
    out["record_cap_today_log10"] = math.log10(S_cmb)
    out["S_dS_final_kB"] = S_dS
    out["S_dS_log10"] = math.log10(S_dS)
    out["planck_ticks_since_BB_log10"] = math.log10(t0 / 5.391247e-44)
    return out


# ------------------------------------------------------------------ driver
def run(out="bigbang", quick=False, nstep=None, seed=0):
    t0 = time.time()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    R = dict(meta=dict(study="BB1 entropy-time account of the cosmos", prereg="docs/research/BIGBANG_PREREG.md",
                       sources=SOURCES, quick=quick))
    R["time_count"] = time_count()
    R["T6_firas"] = run_firas()
    print("  T6 FIRAS", R["T6_firas"]["verdict"], R["T6_firas"]["mu"], R["T6_firas"]["y"])
    R["T4_rar"], _ = run_rar()
    print("  T4 RAR", R["T4_rar"]["verdict"], {k: round(v["ratio"], 3) for k, v in R["T4_rar"]["checks"].items()})
    if not quick:
        cos, chains = run_cosmo(out, nstep=nstep or 8000, seed=seed)
        R.update(cos)
        np.savez_compressed(out / "chains.npz", **chains)
        print("  T2", R["T2"]["verdict"], R["T2"]["per_combo"])
    R["T5_peaks"] = run_peaks(quick=quick)
    print("  T5 peaks dchi2", R["T5_peaks"]["dchi2"])
    R["runtime_s"] = time.time() - t0
    (out / "BB1_bigbang.json").write_text(json.dumps(R, indent=1, default=float))
    return R
