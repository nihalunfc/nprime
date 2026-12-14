"""Study CM: twelve more tests on CERN open data (items 6-17).

Pre-registration: docs/research/CERN_MORE_PREREG.md (registered before any
number below was computed). Companion study CE1 (`nprime cern`) owns the
multiplicity onset of flow/strangeness (incl. the pp ridge), the collision time
count, the CP arrow, lifetimes and the number-pattern control.

Data are fetched at run time into a git-ignored cache (default data/cern_more):
HEPData tables (hepdata.net) and CERN Open Data CSV files (opendata.cern.ch;
eospublic.cern.ch fails TLS from some proxies, the same paths are served by
https://opendata.cern.ch/eos/opendata/...). PDG masses come from the
`particle` package.

Run:  nprime cern-more --cache data/cern_more --out docs/results
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import tarfile
import time
from pathlib import Path

import numpy as np

HBARC = 0.1973269804  # GeV fm
OD = "https://opendata.cern.ch/eos/opendata/cms"
CMS_FILES = {
    "dimuon": f"{OD}/Run2010B/Mu/CSV/Apr21ReReco-v1/MuRun2010B.csv",
    **{f"h4l_{k}": f"{OD}/derived-data/run1-physics-candidates/higgs/13424-v5/{k}.csv"
       for k in ["4mu_2011", "4e_2011", "2e2mu_2011", "4mu_2012", "4e_2012", "2e2mu_2012"]},
}
HEPDATA = {"cms_mult": 879315, "alice_jet": 2725603, "alice_pid13": 1784041,
           "alice_pbpb": 1222333, "alice_hbt_pp": 884741, "alice_hbt_pbpb": 881884,
           "na49": 586383}
R_POI, R_GOE, R_GUE = 2 * math.log(2) - 1, 4 - 2 * math.sqrt(3), 2 * math.sqrt(3) / math.pi - 0.5


# ---------------------------------------------------------------- fetching
def _get(url: str, dest: Path, tries: int = 4) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    err = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return dest
        except Exception as e:  # pragma: no cover - network
            err = e
            time.sleep(2 ** i)
    raise RuntimeError(f"download failed {url}: {err}")


def hepdata_dir(ins: int, cache: Path) -> Path:
    d = cache / f"hepdata_ins{ins}"
    if not d.exists() or not any(d.rglob("*.csv")):
        tgz = _get(f"https://www.hepdata.net/download/submission/ins{ins}/csv", cache / f"ins{ins}.tgz")
        d.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz) as t:
            for m in t.getmembers():
                if m.isfile() and m.name.endswith(".csv") and ".." not in m.name:
                    m.name = Path(m.name).name
                    t.extract(m, d)
    return d


def hep_blocks(path: Path) -> list[dict]:
    """Parse a HEPData CSV export into blocks {'meta': {..}, 'cols': [...], 'rows': [[...]]}."""
    blocks, meta, cols, rows = [], {}, None, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines() + [""]:
        if not line.strip():
            if cols is not None:
                blocks.append({"meta": dict(meta), "cols": cols, "rows": rows})
            cols, rows = None, []
            meta = {k: v for k, v in meta.items() if k.startswith("_")}
            continue
        if line.startswith("#:"):
            parts = next(csv.reader([line[2:].strip()]))
            if parts:
                meta[parts[0].strip()] = ",".join(p for p in parts[1:] if p).strip()
            continue
        rec = next(csv.reader([line]))
        if cols is None:
            cols = rec
        else:
            rows.append(rec)
    return blocks


def _f(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def _table(d: Path, name: str) -> list[dict]:
    p = d / name
    if not p.exists():
        cand = [q for q in d.iterdir() if q.name.replace(" ", "") == name.replace(" ", "")]
        p = cand[0]
    return hep_blocks(p)


# ---------------------------------------------------------------- helpers
def shannon_binned(n, lo, hi, p):
    """Entropy (nats) of a binned discrete distribution given per-unit-n probabilities."""
    n, lo, hi, p = map(np.asarray, (n, lo, hi, p))
    w = np.maximum(np.round(hi - lo), 1.0)
    p = np.clip(p, 1e-300, None)
    mass = p * w
    Z = mass.sum()
    pz = p / Z
    return float(-(w * pz * np.log(pz)).sum()), float((mass / Z * n).sum()), float((mass / Z * n * n).sum())


def s_geo(mu):
    return (mu + 1) * math.log(mu + 1) - mu * math.log(mu) if mu > 0 else 0.0


def nbd_pmf(nmax, mu, k):
    from scipy.special import gammaln
    n = np.arange(nmax + 1)
    lp = gammaln(n + k) - gammaln(k) - gammaln(n + 1) + n * np.log(mu / (mu + k)) + k * np.log(k / (mu + k))
    return np.exp(lp)


def r_stat(levels_list):
    rs = []
    for lev in levels_list:
        e = np.sort(np.asarray(lev, float))
        s = np.diff(e)
        if len(s) < 2:
            continue
        a, b = s[:-1], s[1:]
        m = np.maximum(a, b)
        ok = m > 0
        rs.extend((np.minimum(a, b)[ok] / m[ok]).tolist())
    rs = np.asarray(rs)
    if len(rs) == 0:
        return float("nan"), float("nan"), 0
    return float(rs.mean()), float(rs.std(ddof=1) / math.sqrt(len(rs))) if len(rs) > 1 else float("nan"), int(len(rs))


def linfit(x, y, sy=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(y) if sy is None else 1 / np.asarray(sy, float) ** 2
    A = np.vstack([np.ones_like(x), x]).T
    C = np.linalg.inv(A.T @ (A * w[:, None]))
    b = C @ (A.T @ (w * y))
    res = y - A @ b
    chi2 = float((w * res ** 2).sum())
    dof = max(len(x) - 2, 1)
    scale = max(chi2 / dof, 1.0) if sy is not None else chi2 / dof
    return b, np.sqrt(np.diag(C) * scale), chi2, dof


# ---------------------------------------------------------------- CM6
def cm6(cache: Path) -> dict:
    d = hepdata_dir(HEPDATA["cms_mult"], cache)
    eta = [0.5, 1.0, 1.5, 2.0, 2.4]
    rows = []
    for ie, E in enumerate([900, 2360, 7000]):
        for iw, w in enumerate(eta):
            t = 2 + ie * 5 + iw
            b = _table(d, f"Table{t}.csv")[0]
            arr = np.array([[_f(v) for v in r[:8]] for r in b["rows"]])
            n, lo, hi, p = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            err = np.sqrt(arr[:, 4] ** 2 + np.maximum(arr[:, 6], -arr[:, 7]) ** 2)
            S, mu, m2 = shannon_binned(n, lo, hi, p)
            rng = np.random.default_rng(t)
            # stat-only and full (independent-point, conservative) errors
            Ss = [shannon_binned(n, lo, hi, np.clip(p + rng.normal(0, 1, len(p)) * err, 1e-12, None))[0] for _ in range(300)]
            # correlated systematic: tilt the distribution by +-1 sigma coherently
            Sup = shannon_binned(n, lo, hi, p + np.maximum(arr[:, 6], 0))[0]
            Sdn = shannon_binned(n, lo, hi, np.clip(p + np.minimum(arr[:, 7], 0), 1e-12, None))[0]
            var = m2 - mu * mu
            k = mu * mu / (var - mu) if var > mu else float("inf")
            rows.append(dict(sqrt_s_gev=E, eta_max=w, mean=mu, var=var, nbd_k=k, S=S,
                             S_err=float(np.std(Ss)), S_sys_band=[Sdn, Sup], S_geo=s_geo(mu),
                             eff=S / s_geo(mu), ln_mean=math.log(mu)))
    x = np.array([r["ln_mean"] for r in rows]); y = np.array([r["S"] for r in rows])
    sy = np.array([max(r["S_err"], 0.01) for r in rows])
    b, eb, chi2, dof = linfit(x, y, sy)
    effs = [r["eff"] for r in rows]
    # jets
    dj = hepdata_dir(HEPDATA["alice_jet"], cache)
    jets = []
    for blk in _table(dj, "Figure1(top).csv"):
        R = blk["cols"][3]
        for r in blk["rows"]:
            pt, N, st, sy_ = _f(r[0]), _f(r[3]), _f(r[4]), _f(r[6])
            Rv = float(R.split("=")[1].strip(" $"))
            jets.append(dict(R=Rv, pt=pt, N=N, err=math.hypot(st, sy_), S_bound=math.log(N) + 1))
    xj = np.array([math.log(j["pt"] * j["R"]) for j in jets]); yj = np.array([math.log(j["N"]) for j in jets])
    sj = np.array([j["err"] / j["N"] for j in jets])
    A = np.vstack([np.ones_like(xj), xj, xj ** 2]).T
    W = 1 / sj ** 2
    C = np.linalg.inv(A.T @ (A * W[:, None])); coef = C @ (A.T @ (W * yj))
    chi2j = float((W * (yj - A @ coef) ** 2).sum()); dofj = len(xj) - 3
    ecoef = np.sqrt(np.diag(C) * max(chi2j / dofj, 1))
    return dict(rows=rows, slope=float(b[1]), slope_err=float(eb[1]), intercept=float(b[0]),
                chi2=chi2, dof=dof, eff_min=min(effs), eff_max=max(effs),
                pass_a=bool(0.9 <= b[1] <= 1.1), pass_b=bool(min(effs) >= 0.9),
                jets=jets, jet_quad=coef.tolist(), jet_quad_err=ecoef.tolist(), jet_chi2=chi2j, jet_dof=dofj,
                pass_c=bool(coef[2] + 2 * ecoef[2] < 0))


# ---------------------------------------------------------------- CM7
def tsallis(pt, A, T, n, m):
    mt = np.sqrt(pt * pt + m * m)
    return A * pt * (1 + (mt - m) / (n * T)) ** (-n)


def _fit_tsallis(pt, y, ey, m):
    from scipy.optimize import curve_fit
    f = lambda x, A, T, n: tsallis(x, A, T, n, m)
    p0 = [y.max() / max(pt[np.argmax(y)], 0.1), 0.12, 7.0]
    popt, pcov = curve_fit(f, pt, y, p0=p0, sigma=ey, absolute_sigma=True, maxfev=40000,
                           bounds=([0, 0.02, 1.5], [np.inf, 1.0, 500]))
    chi2 = float((((y - f(pt, *popt)) / ey) ** 2).sum())
    return popt, np.sqrt(np.diag(pcov)), chi2, len(pt) - 3


MASS = {"pi": 0.13957, "K": 0.49368, "p": 0.93827}


def cm7(cache: Path) -> dict:
    d = hepdata_dir(HEPDATA["alice_pid13"], cache)
    dnde = [_f(r[0]) for r in _table(d, "Table17.csv")[0]["rows"]]  # classes I..X
    out = {"pp13": [], "pbpb": []}
    for sp, tabs in [("pi", (1, 2)), ("K", (3, 4)), ("p", (5, 6))]:
        blocks = []
        for t in tabs:
            blocks += _table(d, f"Table{t}.csv")
        for blk in blocks:
            cls = [v for k, v in blk["meta"].items() if k.lower().startswith("mut") or k.lower().startswith("mult")]
            cname = cls[0].split()[-1] if cls else "?"
            roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
            if cname not in roman:
                continue
            arr = np.array([[_f(v) for v in r[:10]] for r in blk["rows"]])
            pt, y = arr[:, 0], arr[:, 3]
            ey = np.sqrt(arr[:, 4] ** 2 + arr[:, 8] ** 2)  # stat + uncorrelated syst
            sel = pt < (3.0 if sp != "p" else 4.0)
            popt, perr, chi2, dof = _fit_tsallis(pt[sel], y[sel], ey[sel], MASS[sp])
            out["pp13"].append(dict(species=sp, cls=cname, dnde=dnde[roman.index(cname)], T=popt[1], n=popt[2],
                                    n_err=perr[2], q1=1 / popt[2], q1_err=perr[2] / popt[2] ** 2, chi2=chi2, dof=dof))
    dp = hepdata_dir(HEPDATA["alice_pbpb"], cache)
    cen = [(r[0], _f(r[3])) for r in _table(dp, "Table31.csv")[0]["rows"]]
    for sp, t0 in [("pi", 1), ("K", 11), ("p", 21)]:
        for i in range(10):
            blks = _table(dp, f"Table{t0 + i}.csv")
            # first block = positive, second = negative (sum them)
            arrs = [np.array([[_f(v) for v in r] for r in b["rows"]]) for b in blks[:2]]
            a = arrs[0]
            pt, y = a[:, 0], a[:, 3]
            ey = np.sqrt(np.nansum(a[:, 4:6] ** 2, axis=1) / 2 + np.nansum(a[:, 6:8] ** 2, axis=1) / 2) if a.shape[1] >= 8 else np.abs(a[:, 4])
            sel = (pt < (3.0 if sp != "p" else 4.0)) & np.isfinite(y) & (ey > 0)
            try:
                popt, perr, chi2, dof = _fit_tsallis(pt[sel], y[sel] * 1.0, ey[sel], MASS[sp])
            except Exception:
                continue
            if i < len(cen):
                out["pbpb"].append(dict(species=sp, centrality=cen[i][0], dnde=cen[i][1], T=popt[1], n=popt[2],
                                        n_err=perr[2], q1=1 / popt[2], q1_err=perr[2] / popt[2] ** 2, chi2=chi2, dof=dof))
    res = {"fits": out}
    for sys_ in ["pp13", "pbpb"]:
        for sp in MASS:
            pts = [r for r in out[sys_] if r["species"] == sp and r["q1"] > 0]
            if len(pts) < 3:
                continue
            x = np.log([r["dnde"] for r in pts]); y = np.log([r["q1"] for r in pts])
            sy = np.array([max(r["q1_err"] / r["q1"], 0.01) for r in pts])
            b, eb, chi2, dof = linfit(x, y, sy)
            alpha = -b[1]
            nth = math.exp((math.log(0.05) - b[0]) / b[1]) if b[1] < 0 else float("nan")
            res[f"{sys_}_{sp}"] = dict(alpha=float(alpha), alpha_err=float(eb[1]), chi2=chi2, dof=dof, N_th=nth)
    a = res.get("pp13_pi", {}).get("alpha", float("nan"))
    res["pass"] = bool(0.7 <= a <= 1.3)
    return res


# ---------------------------------------------------------------- CM8
def cm8(cache: Path) -> dict:
    d = hepdata_dir(HEPDATA["alice_hbt_pp"], cache)
    bins = _table(d, "Table13.csv")[0]["rows"]
    dnde = [_f(r[4]) for r in bins]
    radii = {}
    for t, key in [(1, "out"), (2, "side"), (3, "long")]:
        for i, blk in enumerate(_table(d, f"Table{t}.csv")):
            rows = np.array([[_f(v) for v in r] for r in blk["rows"]])
            j = int(np.argmin(np.abs(rows[:, 0] - 0.35)))  # kT ~ 0.35 GeV
            radii.setdefault(i, {})[key] = (rows[j, 1], math.hypot(rows[j, 2], rows[j, 4]))
    pp = []
    for i, r in sorted(radii.items()):
        if len(r) == 3 and i < len(dnde):
            g = (r["out"][0] * r["side"][0] * r["long"][0]) ** (1 / 3)
            eg = g / 3 * math.sqrt(sum((r[k][1] / r[k][0]) ** 2 for k in r))
            pp.append(dict(dnde=dnde[i], R_out=r["out"][0], R_side=r["side"][0], R_long=r["long"][0], R_geo=g, R_geo_err=eg))
    x = np.log([p["dnde"] for p in pp]); y = np.log([p["R_geo"] for p in pp]); sy = [p["R_geo_err"] / p["R_geo"] for p in pp]
    bpp, epp, c2pp, dpp = linfit(x, y, sy)
    da = hepdata_dir(HEPDATA["alice_hbt_pbpb"], cache)
    tau = [dict(dnde13=_f(r[0]), exp=r[1], sqrt_s=_f(r[2]), tau=_f(r[3]), err=_f(r[4])) for r in _table(da, "Table14.csv")[0]["rows"]]
    x2 = np.log([t["dnde13"] for t in tau]); y2 = np.log([t["tau"] for t in tau]); s2 = [t["err"] / t["tau"] for t in tau]
    b2, e2, c22, d2 = linfit(x2, y2, s2)
    alpha_tau = float(b2[1]) / 3.0 * 3.0  # x2 already (dN/deta)^0.33 -> exponent on dN/deta = slope*0.33
    alpha_tau = float(b2[1]) * 0.33
    # time count vs entropy (kinetic freeze-out T ~ 0.12 GeV central A-A; entropy per unit rapidity ~ 7.5 dN/deta)
    T_fo = 0.12
    ticks = []
    for t in tau:
        dn = t["dnde13"] ** (1 / 0.33)
        Ntau = t["tau"] * T_fo / HBARC
        S = 7.5 * dn
        ticks.append(dict(exp=t["exp"], sqrt_s=t["sqrt_s"], dnde=dn, N_tau=Ntau, S=S, lnN_over_S=math.log(Ntau) / S))
    return dict(pp=pp, pp_exponent=float(bpp[1]), pp_exponent_err=float(epp[1]), pp_chi2=c2pp, pp_dof=dpp,
                pass_a=bool(0.25 <= bpp[1] <= 0.42),
                AA=tau, AA_exponent=alpha_tau, AA_exponent_err=float(e2[1]) * 0.33, AA_chi2=c22, AA_dof=d2,
                pass_b=bool(0.25 <= alpha_tau <= 0.42), ticks=ticks,
                pass_c=bool(all(t["N_tau"] < t["S"] for t in ticks)))


# ---------------------------------------------------------------- CM9
def cm9() -> dict:
    gamma, tau, etau, tau0 = 29.327, 64.419, 0.058, 2.1969811
    ratio = tau / (gamma * tau0)
    return dict(status="limit (open data); literature check", gamma=gamma, tau_lab_us=tau, tau_lab_err=etau,
                tau0_us=tau0, ratio=ratio, ratio_err=etau / (gamma * tau0), pass_=bool(abs(ratio - 1) < 2e-3),
                note="No CERN open dataset holds muon decay times; LHC muons have gamma c tau of kilometres.")


# ---------------------------------------------------------------- CM10
def cm10(cache: Path) -> dict:
    d = hepdata_dir(HEPDATA["na49"], cache)
    aa = np.array([[_f(r[1]), _f(r[2]), _f(r[3])] for r in _table(d, "Table23.csv")[0]["rows"]])
    pp = np.array([[_f(r[0]), _f(r[1])] for r in _table(d, "Table25.csv")[0]["rows"]])
    order = np.argsort(pp[:, 0]); pp = pp[order]
    # Table 25 is already <pi>/<N_W> for p+p (N_W = 2): e.g. 4.0 at F = 3.7 (158 GeV); smooth locally in F
    def pp_at(F):
        w = np.exp(-0.5 * ((pp[:, 0] - F) / 0.35) ** 2)
        A = np.vstack([np.ones_like(pp[:, 0]), pp[:, 0] - F, (pp[:, 0] - F) ** 2]).T
        c = np.linalg.lstsq(A * np.sqrt(w)[:, None], pp[:, 1] * np.sqrt(w), rcond=None)[0]
        return float(c[0])
    sel = aa[:, 0] <= pp[:, 0].max()
    F, y, e = aa[sel, 0], aa[sel, 1], aa[sel, 2]
    diff = np.array([yy - pp_at(f) for f, yy in zip(F, y)])
    # crossing: first sign change of diff (linear interpolation)
    Fx = float("nan")
    for i in range(len(F) - 1):
        if diff[i] < 0 <= diff[i + 1]:
            Fx = float(F[i] + (0 - diff[i]) * (F[i + 1] - F[i]) / (diff[i + 1] - diff[i]))
            break
    # kink: two-line continuous fit, scan break point
    best = None
    for Fk in np.linspace(F.min() + 0.2, F.max() - 0.2, 400):
        A = np.vstack([np.ones_like(F), F, np.maximum(F - Fk, 0)]).T
        W = 1 / np.maximum(e, 0.05 * y) ** 2
        c = np.linalg.lstsq(A * np.sqrt(W)[:, None], y * np.sqrt(W), rcond=None)[0]
        chi2 = float((W * (y - A @ c) ** 2).sum())
        if best is None or chi2 < best[0]:
            best = (chi2, Fk, c)
    chi_min, Fk, c = best
    # 1-sigma interval on Fk from delta chi2 = 1
    ks = []
    for Fk2 in np.linspace(F.min() + 0.2, F.max() - 0.2, 400):
        A = np.vstack([np.ones_like(F), F, np.maximum(F - Fk2, 0)]).T
        W = 1 / np.maximum(e, 0.05 * y) ** 2
        cc = np.linalg.lstsq(A * np.sqrt(W)[:, None], y * np.sqrt(W), rcond=None)[0]
        if float((W * (y - A @ cc) ** 2).sum()) <= chi_min + 1:
            ks.append(Fk2)
    # entropy excess in nats per wounded nucleon (S/pi ~ 3.6 nats for a massless boson gas, model assumption)
    excess = [dict(F=float(f), AA=float(yy), pp_per_Nw=pp_at(f), diff=float(dd), nats_per_Nw=float(3.6 * dd))
              for f, yy, dd in zip(F, y, diff)]
    return dict(points=excess, F_cross=Fx, F_kink=float(Fk), F_kink_lo=float(min(ks)), F_kink_hi=float(max(ks)),
                slopes=[float(c[1]), float(c[1] + c[2])], chi2=chi_min, dof=len(F) - 4,
                pass_=bool(abs(Fk - Fx) < 0.3), lhc_status="limit: no temperature or baryon-density scan in LHC open data")


# ---------------------------------------------------------------- CM12
def cm12(cm6res: dict, cache: Path) -> dict:
    d = hepdata_dir(HEPDATA["cms_mult"], cache)
    out = []
    for ie, E in enumerate([900, 2360, 7000]):
        part = [r for r in cm6res["rows"] if r["sqrt_s_gev"] == E and r["eta_max"] == 0.5][0]
        for iw, wname in [(1, 1.0), (4, 2.4)]:
            whole = [r for r in cm6res["rows"] if r["sqrt_s_gev"] == E and r["eta_max"] == wname][0]
            b = _table(d, f"Table{2 + ie * 5 + iw}.csv")[0]
            arr = np.array([[_f(v) for v in r[:4]] for r in b["rows"]])
            n, lo, hi, p = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            # expand to integer pmf (uniform within wide bins)
            nmax = int(hi.max()) + 1
            pmf = np.zeros(nmax + 1)
            for a_lo, a_hi, pp_ in zip(lo, hi, p):
                ks = np.arange(math.ceil(a_lo), math.floor(a_hi) + 1)
                ks = ks[(ks >= 0) & (ks <= nmax) & (ks > a_lo) & (ks <= a_hi) | ((ks == 0) & (a_lo < 0))]
                pmf[ks] += max(pp_, 0)
            pmf /= pmf.sum()
            mu = float((np.arange(nmax + 1) * pmf).sum())
            k_ind = mu * part["nbd_k"] / part["mean"]
            q = nbd_pmf(nmax, mu, k_ind); q /= q.sum()
            m = pmf > 0
            KL = float((pmf[m] * np.log(pmf[m] / np.clip(q[m], 1e-300, None))).sum())
            S_obs = float(-(pmf[m] * np.log(pmf[m])).sum())
            S_ind = float(-(q[q > 0] * np.log(q[q > 0])).sum())
            out.append(dict(sqrt_s_gev=E, whole_eta=wname, n_parts=wname / 0.5, mean=mu, k_part=part["nbd_k"],
                            k_indep=k_ind, k_whole=whole["nbd_k"], KL=KL, S_obs=S_obs, S_indep=S_ind, dS=S_obs - S_ind))
    w24 = [o for o in out if o["whole_eta"] == 2.4]
    kl = [o["KL"] for o in w24]
    return dict(rows=out, pass_=bool(min(kl) >= 1 and kl[0] < kl[1] < kl[2]), KL_24=kl)


# ---------------------------------------------------------------- CM13 / CM16
def _hadrons():
    """Established hadrons in the `particle` PDG table, one entry per isospin multiplet,
    grouped by (baryon?, s, c, b content, I, J, P, C, G). Baryons need PDG rank >= 3;
    mesons carry no rank in the table, so all listed mesons are used."""
    from particle import Particle
    seen = {}
    for p in Particle.all():
        if p.pdgid < 0 or p.mass is None or not p.pdgid.is_hadron or p.pdgid.has_top:
            continue
        bar = bool(p.pdgid.is_baryon)
        if bar and (p.rank or 0) < 3:
            continue
        q = (p.quarks or "")
        if "x(" in q:  # light isoscalar mixing u,d,s
            flav = ("light-isoscalar",)
        else:
            ql = q.lower()
            flav = (ql.count("s"), ql.count("c"), ql.count("b"))
        base = re.sub(r"[+\-0]+$", "", p.name.replace("~", ""))
        key = (bar, flav, str(p.I), str(p.J), str(p.P), "" if bar else str(p.C), "" if bar else str(p.G))
        seen.setdefault((key, base), p.mass / 1000.0)
    groups = {}
    for (key, base), m in seen.items():
        groups.setdefault(key, []).append(m)
    return groups


def cm13() -> dict:
    groups = _hadrons()
    seqs = {k: sorted(v) for k, v in groups.items() if len(v) >= 3}
    allr = r_stat(list(seqs.values()))
    bar = r_stat([v for k, v in seqs.items() if k[0]])
    mes = r_stat([v for k, v in seqs.items() if not k[0]])
    mean, err, n = allr
    return dict(n_sequences=len(seqs), n_levels=int(sum(len(v) for v in seqs.values())), r=mean, r_err=err, n_ratios=n,
                baryons=dict(r=bar[0], err=bar[1], n=bar[2]), mesons=dict(r=mes[0], err=mes[1], n=mes[2]),
                ref=dict(poisson=R_POI, goe=R_GOE, gue=R_GUE),
                pass_not_gue=bool(mean + 2 * err < R_GUE), goe_consistent=bool(abs(mean - R_GOE) < 2 * err),
                poisson_consistent=bool(abs(mean - R_POI) < 2 * err),
                sequences=[dict(key=list(map(str, k)), masses=v) for k, v in seqs.items()])


def cm16() -> dict:
    from particle import Particle
    sq = 0.440
    f0 = sorted({(p.name, p.mass / 1000, (p.width or 0) / 1000) for p in Particle.findall(lambda p: p.name.startswith("f(0)") or p.name.startswith("f0"))}, key=lambda t: t[1])
    pred = {"SU3_lit_3.55": 3.55 * sq, "SU2_ours_4.08": 4.08 * sq}
    near = {}
    for k, m in pred.items():
        best = min(f0, key=lambda t: abs(t[1] - m)) if f0 else None
        near[k] = dict(pred_gev=m, nearest=best[0] if best else None, nearest_mass=best[1] if best else None,
                       rel=(best[1] - m) / m if best else None)
    return dict(sqrt_sigma_gev=sq, f0_states=[dict(name=a, mass=b, width=c) for a, b, c in f0], predictions=near,
                pass_=bool(abs(near["SU3_lit_3.55"]["rel"]) < 0.10),
                Tc_SU3_ours_gev=0.628 * sq, Tc_QCD_crossover_gev=0.1565, m2pp_SU3_lit_gev=4.78 * sq)


# ---------------------------------------------------------------- CMS CSV studies
def _csv(path: Path):
    with open(path, newline="") as fh:
        r = csv.reader(fh)
        cols = [c.strip() for c in next(r)]
        rows = [row for row in r if row]
    return cols, rows


def benford_mad(x):
    x = np.abs(np.asarray(x, float)); x = x[x > 0]
    d = (x / 10 ** np.floor(np.log10(x))).astype(int)
    d = d[(d >= 1) & (d <= 9)]
    obs = np.array([(d == k).mean() for k in range(1, 10)])
    exp = np.log10(1 + 1 / np.arange(1, 10))
    return float(np.abs(obs - exp).mean()), obs.tolist(), float(np.log10(x.max() / max(np.percentile(x, 1), 1e-12)))


def cm14_15(cache: Path) -> dict:
    from scipy import stats
    p = _get(CMS_FILES["dimuon"], cache / "MuRun2010B.csv")
    cols, rows = _csv(p)
    ix = {c: i for i, c in enumerate(cols)}
    A = lambda c: np.array([_f(r[ix[c]]) for r in rows])
    run, ev = A("Run").astype(np.int64), A("Event").astype(np.int64)
    gaps = []
    for R in np.unique(run):
        e = np.sort(ev[run == R])
        if len(e) >= 4:
            gaps.append(np.diff(e).astype(float))
    r_ev = r_stat([np.concatenate([[0], np.cumsum(g)]) for g in gaps])
    last = ev % 10
    chi2_last = stats.chisquare(np.bincount(last, minlength=10))
    phi = np.concatenate([A("phi1"), A("phi2")])
    ks_phi = stats.kstest((phi + np.pi) / (2 * np.pi), "uniform")
    hphi, _ = np.histogram(phi, bins=72, range=(-np.pi, np.pi))
    # Fourier power of the phi histogram (detector symmetry harmonics)
    F = np.abs(np.fft.rfft(hphi - hphi.mean())) / hphi.sum()
    top = sorted(range(1, len(F)), key=lambda k: -F[k])[:4]
    ben = {}
    for name, cols_ in [("|px|", ["px1", "px2"]), ("|py|", ["py1", "py2"]), ("|pz|", ["pz1", "pz2"]),
                        ("E", ["E1", "E2"]), ("pT", ["pt1", "pt2"]), ("M", ["M"])]:
        vals = np.concatenate([A(c) for c in cols_])
        mad, obs, dec = benford_mad(vals)
        ben[name] = dict(MAD=mad, digits=obs, decades=dec,
                         nigrini="close" if mad < 0.006 else "acceptable" if mad < 0.012 else "marginal" if mad < 0.015 else "nonconformity")
    E = np.sort(np.concatenate([A("E1"), A("E2")]))
    rE = r_stat([E[(E > lo) & (E < lo * 1.2)] for lo in np.geomspace(3, 200, 25)])
    # diagnostic: the CSV prints 6 significant figures, so below ~30 GeV the spacings are a few
    # grid steps (ties give r = 0, equal spacings r = 1). Above 100 GeV the grid is << spacing.
    n_ties = int(len(E) - len(np.unique(E)))
    Eh = np.unique(E[(E > 100) & (E < 1000)])
    rEu = r_stat([Eh[(Eh > a) & (Eh < a * 1.1)] for a in np.geomspace(100, 1000 / 1.1, 20)])
    pass14 = dict(gaps_poisson=bool(abs(r_ev[0] - R_POI) < 3 * r_ev[1]), last_digit=bool(chi2_last.pvalue > 0.01),
                  phi_uniform=bool(ks_phi.pvalue > 0.01))
    pass15 = dict(pz_E_conform=bool(ben["|pz|"]["MAD"] < 0.012 and ben["E"]["MAD"] < 0.012),
                  pT_M_fail=bool(ben["pT"]["MAD"] > 0.015 and ben["M"]["MAD"] > 0.015),
                  energy_gaps_poisson=bool(abs(rE[0] - R_POI) < 3 * rE[1]))
    return dict(n_events=len(rows), cm14=dict(event_gap_r=r_ev[0], event_gap_r_err=r_ev[1], n=r_ev[2],
                                              last_digit_chi2=float(chi2_last.statistic), last_digit_p=float(chi2_last.pvalue),
                                              phi_ks_p=float(ks_phi.pvalue), phi_harmonics=[dict(k=int(k), amp=float(F[k])) for k in top],
                                              passes=pass14, phi_noise_amp=float(1 / math.sqrt(hphi.sum()))),
                cm15=dict(benford=ben, energy_gap_r=rE[0], energy_gap_r_err=rE[1], n=rE[2], passes=pass15,
                          n_tied_values=n_ties, energy_gap_r_above100=rEu[0], energy_gap_r_above100_err=rEu[1], n_above100=rEu[2]))


def cm17(cache: Path, sig_range=(1.0, 3.0)) -> dict:
    """sig_range: Gaussian width bounds. Default = CMS four-lepton mass resolution (1-2%), chosen after the
    unconstrained fit (0.5-5 GeV) locked onto a 0.56 GeV spike of 5 events; both are reported."""
    from scipy.optimize import minimize
    m = []
    for k, u in CMS_FILES.items():
        if not k.startswith("h4l"):
            continue
        cols, rows = _csv(_get(u, cache / f"{k}.csv"))
        i = cols.index("M")
        m += [_f(r[i]) for r in rows]
    m = np.array(m)
    lo, hi = 110.0, 150.0
    x = m[(m > lo) & (m < hi)]

    from scipy.stats import norm
    L = hi - lo

    def nll(t):
        mu, sig, f, s = t
        g = np.exp(-0.5 * ((x - mu) / sig) ** 2) / (sig * math.sqrt(2 * math.pi))
        g /= norm.cdf(hi, mu, sig) - norm.cdf(lo, mu, sig)
        b = np.clip(1 + s * (x - (lo + hi) / 2), 1e-9, None) / L
        return float(-np.log(f * g + (1 - f) * b).sum())

    bnds = [tuple(sig_range), (1e-4, 0.9999), (-0.049, 0.049)]

    def prof_at(mu):
        best = None
        for s0 in np.linspace(sig_range[0], sig_range[1], 4):
            for f0 in (0.1, 0.3, 0.6):
                r = minimize(lambda t: nll([mu, *t]), [s0, f0, 0.0], method="L-BFGS-B", bounds=bnds)
                if best is None or r.fun < best.fun:
                    best = r
        return best
    grid = np.round(np.arange(115.0, 140.001, 0.1), 2)
    fits = [(float(mu), prof_at(mu)) for mu in grid]
    mu_hat, bfit = min(fits, key=lambda t: t[1].fun)
    best = type("B", (), {"x": [mu_hat, *bfit.x], "fun": bfit.fun})
    prof = [(mu, float(2 * (r.fun - bfit.fun))) for mu, r in fits]
    inside = [mu for mu, d in prof if d <= 1]
    d129 = min(prof, key=lambda t: abs(t[0] - 129))[1]
    return dict(n_events_total=int(len(m)), n_in_window=int(len(x)), mu=float(mu_hat), sigma=float(best.x[1]),
                signal_fraction=float(best.x[2]), n_signal=float(best.x[2] * len(x)),
                mu_lo=float(min(inside)), mu_hi=float(max(inside)), dchi2_129=d129,
                z_129=float(math.sqrt(max(d129, 0))), pass_129=bool(math.sqrt(max(d129, 0)) <= 2),
                profile=prof, masses=sorted(x.tolist()))


# ---------------------------------------------------------------- driver
def run(cache="data/cern_more", out="docs/results", quick=False) -> dict:
    cache, out = Path(cache), Path(out)
    cache.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"study": "CM", "title": "Twelve more tests on CERN open data", "prereg": "docs/research/CERN_MORE_PREREG.md",
           "companion": "CE1 (nprime cern, docs/results/CE1_cern_collisions.json)"}
    res["CM6"] = cm6(cache)
    res["CM7"] = cm7(cache)
    res["CM8"] = cm8(cache)
    res["CM9"] = cm9()
    res["CM10"] = cm10(cache)
    res["CM11"] = {"status": "answered by companion study CE1 (pp ridge / flow onset vs multiplicity)"}
    res["CM12"] = cm12(res["CM6"], cache)
    res["CM13"] = cm13()
    cms = cm14_15(cache)
    res["CM14"], res["CM15"] = cms["cm14"], cms["cm15"]
    res["CM14"]["n_events"] = cms["n_events"]
    res["CM16"] = cm16()
    res["CM17"] = cm17(cache)
    free = cm17(cache, (0.5, 5.0))
    res["CM17"]["free_width"] = {k: free[k] for k in ("mu", "sigma", "mu_lo", "mu_hi", "z_129", "n_signal")}
    res["runtime_s"] = time.time() - t0
    (out / "CM_cern_more.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def summary(res: dict) -> str:
    L = []
    c = res["CM6"]; L.append(f"CM6 dS/dln<n>={c['slope']:.3f}+-{c['slope_err']:.3f} (pass {c['pass_a']}); S/S_geo {c['eff_min']:.3f}-{c['eff_max']:.3f} (pass {c['pass_b']}); jet ln^2 coef {c['jet_quad'][2]:.4f}+-{c['jet_quad_err'][2]:.4f} (pass {c['pass_c']})")
    c = res["CM7"]; L.append("CM7 " + "; ".join(f"{k}: alpha={v['alpha']:.2f}+-{v['alpha_err']:.2f}" for k, v in c.items() if isinstance(v, dict) and "alpha" in v) + f" (pass {c['pass']})")
    c = res["CM8"]; L.append(f"CM8 pp exponent {c['pp_exponent']:.3f}+-{c['pp_exponent_err']:.3f} (pass {c['pass_a']}); AA tau exponent {c['AA_exponent']:.3f}+-{c['AA_exponent_err']:.3f} (pass {c['pass_b']}); N_tau<S {c['pass_c']}")
    c = res["CM9"]; L.append(f"CM9 ratio {c['ratio']:.5f}+-{c['ratio_err']:.5f} (pass {c['pass_']})")
    c = res["CM10"]; L.append(f"CM10 F_kink {c['F_kink']:.2f} [{c['F_kink_lo']:.2f},{c['F_kink_hi']:.2f}] F_cross {c['F_cross']:.2f} (pass {c['pass_']})")
    c = res["CM12"]; L.append(f"CM12 KL(2.4) {', '.join(f'{v:.3f}' for v in c['KL_24'])} (pass {c['pass_']})")
    c = res["CM13"]; L.append(f"CM13 <r>={c['r']:.3f}+-{c['r_err']:.3f} n={c['n_ratios']} seq={c['n_sequences']} notGUE {c['pass_not_gue']} GOE {c['goe_consistent']} Poi {c['poisson_consistent']}")
    c = res["CM14"]; L.append(f"CM14 gap r={c['event_gap_r']:.3f}+-{c['event_gap_r_err']:.3f}; last digit p={c['last_digit_p']:.3g}; phi KS p={c['phi_ks_p']:.3g}; {c['passes']}")
    c = res["CM15"]; L.append("CM15 " + "; ".join(f"{k} MAD {v['MAD']:.4f}" for k, v in c["benford"].items()) + f"; E-gap r={c['energy_gap_r']:.3f}+-{c['energy_gap_r_err']:.3f} {c['passes']}")
    c = res["CM16"]; L.append(f"CM16 {json.dumps(c['predictions'])} pass {c['pass_']}")
    c = res["CM17"]; L.append(f"CM17 m_H={c['mu']:.2f} [{c['mu_lo']:.2f},{c['mu_hi']:.2f}] n_sig={c['n_signal']:.1f} z(129)={c['z_129']:.2f} pass {c['pass_129']}")
    return "\n".join(L)


if __name__ == "__main__":  # pragma: no cover
    import sys
    r = run(*(sys.argv[1:3]))
    print(summary(r))
