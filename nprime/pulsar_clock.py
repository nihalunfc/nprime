"""Study PSR1: pulsars as natural clocks (quantity of time in open pulsar-timing data).

Pre-registration: docs/research/PULSAR_CLOCK_PREREG.md (registered 2026-12-10 07:31 UTC, before any
residual was computed). Results: docs/research/PULSAR_CLOCK.md, docs/results/PSR1_pulsar_clock.json.

A pulsar is read as a clock: its reading is the rotational phase divided by the spin frequency.
The time error x(t) is the timing residual. As for the laboratory clocks (nprime.clockdata), the
quantity of time is N_T = exp I(t; X_t) for t uniform on (0, T] with a Gaussian reading,
    ln N_T(T) = ln T - < ln sqrt(2 pi e S(t)) >_t ,
S(tau) the structure function of the time error.

Data (downloaded on first use into a cache directory, never committed). The canonical hosts
(data.nanograv.org, zenodo.org, atnf.csiro.au, NAIF) are not reachable from the analysis machine,
so exact redistributions on PyPI and GitHub are used:

* NANOGrav 9-year data set v1 (Arzoumanian et al. 2015, ApJ 813, 65): 37 MSPs, GLS par + tim,
  from the enterprise-pulsar 3.5.1 sdist (enterprise/datafiles/ng9/).
* Vela (PPTA Parkes TOAs, WAVE + 2 glitches) and J0007+7303 (Fermi LAT TOAs, IFUNC + 3 glitches),
  from the PINT 1.1.8 sdist (tests/datafile/).
* ATNF Pulsar Catalogue v1.59, psrcat.db, GitHub mirror kernsuite-debian/psrcat.
* JPL DE421 (de421.bsp) from the skyfield-data 7.0.0 wheel; clock corrections from the IPTA
  GitHub repository (PINT's default).

Run: `nprime pulsars --out DIR` (needs `pip install pint-pulsar`, ~5 min on one core).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tarfile
import urllib.request
import warnings
import zipfile

import numpy as np

from .clockdata import nt_gaussian

KB = 1.380649e-23
I_NS = 1e38                       # kg m^2, canonical neutron-star moment of inertia
T_CMB = 2.725
YEAR = 365.25 * 86400.0
DAY = 86400.0

PYPI = "https://files.pythonhosted.org/packages/source"
SOURCES = {
    "enterprise": dict(url=f"{PYPI}/e/enterprise-pulsar/enterprise_pulsar-3.5.1.tar.gz",
                       name="enterprise_pulsar-3.5.1.tar.gz"),
    "pint": dict(url=f"{PYPI}/p/pint-pulsar/pint_pulsar-1.1.8.tar.gz", name="pint_pulsar-1.1.8.tar.gz"),
    "psrcat": dict(url="https://raw.githubusercontent.com/kernsuite-debian/psrcat/master/psrcat.db",
                   name="psrcat_v1.59.db"),
    "skyfield": dict(url="https://files.pythonhosted.org/packages/py2.py3/s/skyfield-data/"
                         "skyfield_data-7.0.0-py2.py3-none-any.whl", name="skyfield_data-7.0.0.whl"),
}
YOUNG = [
    dict(id="J0835-4510", name="Vela", par="tests/datafile/vela_wave.par", tim="tests/datafile/vela_wave.tim",
         noise="Wave", telescope="Parkes (PPTA), radio"),
    dict(id="J0007+7303", name="CTA 1 pulsar", par="tests/datafile/j0007_ifunc.par",
         tim="tests/datafile/j0007_ifunc.tim", noise="IFunc", telescope="Fermi LAT, gamma rays"),
]
# Cs 5071A vs H-maser (study Q1 real clocks): last measured point of the time-error rms.
CS_TAU, CS_RMS = 126583.0, 2.4e-9


# ----------------------------------------------------------------------------- data
def cache_dir(sub="pulsars"):
    d = os.path.join(os.environ.get("NPRIME_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "nprime")), sub)
    os.makedirs(d, exist_ok=True)
    return d


def fetch(key):
    s = SOURCES[key]
    path = os.path.join(cache_dir(), s["name"])
    if not os.path.exists(path):
        with urllib.request.urlopen(s["url"], timeout=300) as r, open(path + ".part", "wb") as f:
            f.write(r.read())
        os.replace(path + ".part", path)
    return path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def extract(key, members_filter, sub):
    """Extract matching members of an sdist into cache/sub (flat), return that directory."""
    out = cache_dir(sub)
    if os.listdir(out):
        return out
    with tarfile.open(fetch(key)) as tf:
        for m in tf.getmembers():
            if m.isfile() and members_filter(m.name):
                rel = m.name.split("/", 1)[1]
                dst = os.path.join(out, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with tf.extractfile(m) as src, open(dst, "wb") as f:
                    f.write(src.read())
    return out


def setup_pint():
    """Offline PINT: DE421 kernel from skyfield-data into the astropy cache, bundled IERS tables."""
    from astropy.utils import iers
    from astropy.utils.data import import_file_to_cache, is_url_in_cache
    iers.conf.auto_download = False
    url = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/a_old_versions/de421.bsp"
    for u in (url, url.replace("a_old_versions/", "")):
        if not is_url_in_cache(u):
            bsp = os.path.join(cache_dir(), "de421.bsp")
            if not os.path.exists(bsp):
                with zipfile.ZipFile(fetch("skyfield")) as z, open(bsp, "wb") as f:
                    f.write(z.read("skyfield_data/data/de421.bsp"))
            import_file_to_cache(u, bsp, remove_original=False)
    import pint.logging
    pint.logging.setup(level="ERROR")
    warnings.filterwarnings("ignore")


def ng9_dir():
    return extract("enterprise", lambda n: "/datafiles/ng9/" in n, "ng9")


def ng9_list():
    d = os.path.join(ng9_dir(), "enterprise", "datafiles", "ng9")
    names = sorted({f.split("_")[0] for f in os.listdir(d) if f.endswith(".tim")})
    out = []
    for p in names:
        par = [f for f in os.listdir(d) if f.startswith(p + "_NANOGrav_9yv1") and f.endswith(".gls.par")]
        par = sorted(par, key=lambda f: ".t2." in f)[0]          # prefer the tempo par over the tempo2 one
        out.append(dict(id=p, par=os.path.join(d, par), tim=os.path.join(d, p + "_NANOGrav_9yv1.tim")))
    return out


def pint_dir():
    return extract("pint", lambda n: "/tests/datafile/vela_wave" in n or "/tests/datafile/j0007_ifunc" in n, "pintdata")


def read_psrcat(path=None):
    """ATNF psrcat.db -> {name: {F0, F1, P0, P1, ...}} (only spin parameters are parsed)."""
    path = path or fetch("psrcat")
    cat, cur = {}, {}
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("@"):
                if "PSRJ" in cur:
                    cat[cur["PSRJ"]] = cur
                cur = {}
                continue
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            if len(p) >= 2:
                if p[0] in ("PSRJ", "PSRB", "TYPE", "BINARY", "ASSOC"):
                    cur[p[0]] = p[1]
                else:
                    try:
                        cur[p[0]] = float(p[1].replace("D", "E"))
                    except ValueError:
                        pass
    if "PSRJ" in cur:
        cat[cur["PSRJ"]] = cur
    return cat


def spin(entry):
    """nu, |nu_dot| from a catalogue entry (F0/F1 or P0/P1)."""
    if "F0" in entry and "F1" in entry:
        return entry["F0"], abs(entry["F1"])
    if "P0" in entry and "P1" in entry:
        return 1.0 / entry["P0"], entry["P1"] / entry["P0"] ** 2
    return None, None


def edot(nu, nudot):
    return 4 * math.pi ** 2 * I_NS * nu * nudot


def q_factor(nu, nudot):
    return math.pi * nu * nu / nudot


# ----------------------------------------------------------------------------- residuals
def residuals_msp(par, tim):
    from pint.models import get_model_and_toas
    from pint.residuals import Residuals
    m, t = get_model_and_toas(par, tim, ephem="DE421", planets=True, allow_T2=True)
    r = Residuals(t, m)
    x = r.time_resids.to_value("s")
    err = m.scaled_toa_uncertainty(t).to_value("s")
    nu = m.F0.value
    nudot = abs(m.F1.value)
    tres = float(m.TRES.value) if "TRES" in m.params and m.TRES.value is not None else None
    return t.get_mjds().value, x, err, nu, nudot, dict(ntoa=len(x), ephem_par=str(m.EPHEM.value),
                                                       wrms_us=float(r.rms_weighted().to_value("us")),
                                                       tres_published_us=tres)


def residuals_young(par, tim, noise):
    """Residuals with the noise-absorbing component removed and F0..F2 refit, phase-connected via
    the pulse numbers of the full published model (so removal cannot introduce phase wraps)."""
    import copy
    from pint.fitter import WLSFitter
    from pint.models import get_model_and_toas
    from pint.residuals import Residuals
    m, t = get_model_and_toas(par, tim, ephem="DE421", planets=True)
    t.compute_pulse_numbers(m)
    full = Residuals(t, m, track_mode="use_pulse_numbers").time_resids.to_value("s")
    m2 = copy.deepcopy(m)
    m2.remove_component(noise)
    if "F2" not in m2.params:
        from pint.models.parameter import prefixParameter
        m2.components["Spindown"].add_param(prefixParameter(name="F2", value=0.0, units="Hz/s^2",
                                                                    tcb2tdb_scale_factor=1.0))
        m2.setup()
    for p in m2.free_params:
        getattr(m2, p).frozen = True
    for p in ("F0", "F1", "F2"):
        getattr(m2, p).frozen = False
    f = WLSFitter(t, m2, track_mode="use_pulse_numbers")
    f.fit_toas(maxiter=5)
    r = Residuals(t, f.model, track_mode="use_pulse_numbers")
    x = r.time_resids.to_value("s")
    err = f.model.scaled_toa_uncertainty(t).to_value("s")
    return (t.get_mjds().value, x, err, m.F0.value, abs(m.F1.value),
            dict(ntoa=len(x), ephem_par=str(m.EPHEM.value), rms_with_noise_terms=float(np.std(full)),
                 noise_component=noise))


def residuals_young_glitch_refit(par, tim, noise):
    """Sensitivity (exploratory): as residuals_young, but the linear glitch terms (GLPH, GLF0, GLF1,
    GLF0D) are refit too. GLTD (recovery time) stays fixed: refitting it diverges for Vela."""
    import copy
    from pint.fitter import WLSFitter
    from pint.models import get_model_and_toas
    from pint.residuals import Residuals
    m, t = get_model_and_toas(par, tim, ephem="DE421", planets=True)
    t.compute_pulse_numbers(m)
    m2 = copy.deepcopy(m)
    m2.remove_component(noise)
    for p in m2.free_params:
        getattr(m2, p).frozen = True
    free = [p for p in m2.params if p in ("F0", "F1", "F2")
            or (p.split("_")[0] in ("GLPH", "GLF0", "GLF1", "GLF0D") and getattr(m2, p).value)]
    for p in free:
        getattr(m2, p).frozen = False
    f = WLSFitter(t, m2, track_mode="use_pulse_numbers")
    f.fit_toas(maxiter=10)
    x = Residuals(t, f.model, track_mode="use_pulse_numbers").time_resids.to_value("s")
    err = f.model.scaled_toa_uncertainty(t).to_value("s")
    return t.get_mjds().value, x, err, m.F0.value, abs(m.F1.value), dict(ntoa=len(x), free=free)


def epochs(mjd, x, err, gap=1.0):
    """Combine TOAs closer than `gap` days into weighted-mean epochs."""
    o = np.argsort(mjd)
    mjd, x, err = mjd[o], x[o], err[o]
    cut = np.flatnonzero(np.diff(mjd) > gap) + 1
    tk, xk, ek = [], [], []
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(mjd)]):
        w = 1.0 / err[a:b] ** 2
        tk.append(np.sum(w * mjd[a:b]) / np.sum(w))
        xk.append(np.sum(w * x[a:b]) / np.sum(w))
        ek.append(1.0 / math.sqrt(np.sum(w)))
    return np.array(tk), np.array(xk), np.array(ek)


# ----------------------------------------------------------------------------- estimators
def structure_pairs(t, x, nbins=25, tmin=1.0, minpairs=20, err=None, center="mean"):
    """Pair structure function of an irregularly sampled series (t in days).

    center="mean" places each bin at the mean lag of its pairs (amendment A2: the geometric bin
    centre biases a growing S low at long lags, where pairs crowd the lower edge of a log bin).
    err given: pairs weighted by 1 / (err_k^2 + err_l^2) (amendment A3, sensitivity only)."""
    i, j = np.triu_indices(len(t), 1)
    lag = np.abs(t[j] - t[i])
    d2 = (x[j] - x[i]) ** 2
    w = np.ones_like(d2) if err is None else 1.0 / (err[i] ** 2 + err[j] ** 2)
    span = t.max() - t.min()
    edges = np.logspace(math.log10(tmin), math.log10(span * 1.0001), nbins + 1)
    k = np.digitize(lag, edges) - 1
    lt, S, n = [], [], []
    for b in range(nbins):
        m = k == b
        if m.sum() >= minpairs:
            lt.append(np.average(lag[m], weights=w[m]) if center == "mean" else math.sqrt(edges[b] * edges[b + 1]))
            S.append(np.average(d2[m], weights=w[m]))
            n.append(int(m.sum()))
    return np.array(lt), np.array(S), np.array(n)


def nt_curve(lag_d, S, span_d, Tmin_d=30.0, n=30):
    Ts = np.logspace(math.log10(Tmin_d), math.log10(span_d), n)
    return Ts, np.array([nt_gaussian(T * DAY, lag_d * DAY, S) for T in Ts])


def growth_exponent(Ts_d, NT, lo_d=YEAR / DAY):
    m = Ts_d >= lo_d
    if m.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(Ts_d[m]), np.log(NT[m]), 1)[0])


def nt_at(Ts_d, NT, T_d):
    if T_d > Ts_d[-1] * 1.0001 or T_d < Ts_d[0]:
        return None
    return float(math.exp(np.interp(math.log(T_d), np.log(Ts_d), np.log(NT))))


def out_of_sample(t, x, err):
    """Fit a quadratic on the first half, extrapolate over the second; R = rms_in / rms_out."""
    mid = t.min() + 0.5 * (t.max() - t.min())
    a, b = t <= mid, t > mid
    if a.sum() < 5 or b.sum() < 5:
        return None
    t0 = t.mean()
    w = 1.0 / err
    pa = np.polyfit(t[a] - t0, x[a], 2, w=w[a])
    eo = x[b] - np.polyval(pa, t[b] - t0)
    pb = np.polyfit(t[b] - t0, x[b], 2, w=w[b])
    ei = x[b] - np.polyval(pb, t[b] - t0)
    rin, rout = float(np.sqrt(np.mean(ei ** 2))), float(np.sqrt(np.mean(eo ** 2)))
    return dict(rms_in=rin, rms_out=rout, R=rin / rout)


def cs_nt(T_s, grid=4000):
    """Caesium 5071A N_T with its time error extrapolated as white FM past the measured record
    (S(tau) = CS_RMS^2 * tau / CS_TAU beyond CS_TAU; the measured floor ~0.27 ns is ignored, so this
    is optimistic for caesium at short T and exact in form at long T)."""
    tg = (np.arange(grid) + 0.5) / grid * T_s
    S = CS_RMS ** 2 * tg / CS_TAU
    return math.exp(math.log(T_s) - np.mean(0.5 * np.log(2 * math.pi * math.e * S)))


def thermo(NT, T_s, Edot):
    sig = Edot * T_s / (KB * T_CMB)            # Sigma / k_B with the sink at the CMB temperature
    return dict(Sigma_over_k=sig, N_TUR=math.sqrt(sig / (4 * math.pi)), eta=4 * math.pi * NT * NT / sig,
                T_break=Edot * T_s / (4 * math.pi * KB * NT * NT))


# ----------------------------------------------------------------------------- analysis
def analyse(pid, mjd, x, err, nu, nudot, meta, kind, shuffle_seed=None):
    tk, xk, ek = epochs(mjd, x, err)
    span = tk.max() - tk.min()
    lag, S, npairs = structure_pairs(tk, xk)
    if len(lag) < 2:
        return dict(id=pid, kind=kind, excluded=f"only {len(tk)} epochs over {span:.0f} d: no lag bin has 20 pairs",
                    n_epoch=len(tk), span_yr=span * DAY / YEAR, meta=meta)
    Ts, NT = nt_curve(lag, S, span)
    b = growth_exponent(Ts, NT)
    E = edot(nu, nudot)
    res = dict(id=pid, kind=kind, n_toa=meta["ntoa"], n_epoch=len(tk), span_yr=span * DAY / YEAR,
               rms_epoch=float(np.std(xk)), median_epoch_err=float(np.median(ek)), nu=nu, nudot=nudot,
               Edot_W=E, Q=q_factor(nu, nudot), b=b, NT_span=float(NT[-1]),
               NT_1yr=nt_at(Ts, NT, YEAR / DAY), NT_3yr=nt_at(Ts, NT, 3 * YEAR / DAY),
               NT_5yr=nt_at(Ts, NT, 5 * YEAR / DAY),
               curve=[dict(T_yr=float(a * DAY / YEAR), NT=float(c)) for a, c in zip(Ts, NT)],
               structure=[dict(lag_d=float(a), rms=float(math.sqrt(s)), pairs=int(n)) for a, s, n in zip(lag, S, npairs)],
               oos=out_of_sample(tk, xk, ek), meta=meta)
    T_s = span * DAY
    res["thermo_span"] = thermo(res["NT_span"], T_s, E)
    res["resonator_ceiling"] = 2 * res["Q"] * res["thermo_span"]["N_TUR"]
    res["cs_NT_span"] = cs_nt(T_s)
    res["beats_cs"] = res["NT_span"] > res["cs_NT_span"]
    # crossover: smallest T on the curve where the pulsar holds more instants than caesium
    cross = [a for a, c in zip(Ts, NT) if c > cs_nt(a * DAY)]
    res["cs_crossover_yr"] = float(cross[0] * DAY / YEAR) if cross else None
    # sensitivity (amendment A3): pairs weighted by their measurement errors
    lagw, Sw, _ = structure_pairs(tk, xk, err=ek)
    Tsw, NTw = nt_curve(lagw, Sw, span)
    res["weighted"] = dict(b=growth_exponent(Tsw, NTw), NT_span=float(NTw[-1]), NT_3yr=nt_at(Tsw, NTw, 3 * YEAR / DAY),
                           NT_5yr=nt_at(Tsw, NTw, 5 * YEAR / DAY), beats_cs=bool(NTw[-1] > res["cs_NT_span"]),
                           wrms_epoch=float(math.sqrt(np.average(xk ** 2, weights=1 / ek ** 2))))
    # a clock with a flicker-frequency floor sigma_y holds N_T = sqrt(e / 2 pi) / sigma_y at every T;
    # the floor at which caesium would hold as many instants as this pulsar over its span:
    res["J_per_instant"] = E * T_s / res["NT_span"]
    res["sigma_y_breakeven"] = math.sqrt(math.e / (2 * math.pi)) / res["NT_span"]
    res["sigma_y_breakeven_weighted"] = math.sqrt(math.e / (2 * math.pi)) / res["weighted"]["NT_span"]
    # shuffled control: same epochs, residual values permuted in time
    rng = np.random.default_rng(shuffle_seed if shuffle_seed is not None else 1)
    xs = rng.permutation(xk)
    lag2, S2, _ = structure_pairs(tk, xs)
    Ts2, NT2 = nt_curve(lag2, S2, span)
    res["b_shuffled"] = growth_exponent(Ts2, NT2)
    res["NT_span_shuffled"] = float(NT2[-1])
    res["_series"] = (tk, xk, ek)
    return res


def synthetic_controls(tk, seed=11):
    """Estimator check at real epochs: white noise and a random walk with known answers."""
    rng = np.random.default_rng(seed)
    span = tk.max() - tk.min()
    out = {}
    sig = 1e-7
    bw, rw = [], []
    for k in range(20):
        xw = rng.normal(0, sig, len(tk))
        lag, S, _ = structure_pairs(tk, xw)
        Ts, NT = nt_curve(lag, S, span)
        bw.append(growth_exponent(Ts, NT))
        exact = span * DAY / math.sqrt(2 * math.pi * math.e * 2 * sig * sig)
        out.setdefault("white_ratio", []).append(float(NT[-1] / exact))
        steps = rng.normal(0, 1, len(tk)) * np.sqrt(np.diff(np.r_[tk[0] - 1, tk]))
        xr = np.cumsum(steps) * 1e-8
        lag, S, _ = structure_pairs(tk, xr)
        Ts, NT = nt_curve(lag, S, span)
        rw.append(growth_exponent(Ts, NT))
    out["white_b"] = float(np.mean(bw))
    out["white_ratio_mean"] = float(np.mean(out.pop("white_ratio")))
    out["randomwalk_b"] = float(np.mean(rw))
    out["randomwalk_b_sd"] = float(np.std(rw))
    out["n_realisations"] = 20
    out["white_pass"] = abs(out["white_ratio_mean"] - 1) < 0.05 and abs(out["white_b"] - 1) < 0.05
    out["randomwalk_pass"] = abs(out["randomwalk_b"] - 0.5) < 0.05
    return out


def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b)
    return float(r.statistic), float(r.pvalue)


def verdicts(msp, young):
    v = {}
    bs = np.array([r["b"] for r in msp])
    frac = float(np.mean(bs >= 0.85))
    v["P1"] = dict(text="b >= 0.85 for >= 80% of MSPs", frac=frac, median_b=float(np.median(bs)), passed=frac >= 0.8)
    yb = {r["id"]: r["b"] for r in young}
    v["P2"] = dict(text="b < 0.7 for both young pulsars", b=yb, passed=all(b < 0.7 for b in yb.values()))
    five = [r for r in msp if r["NT_5yr"] is not None]
    rho5, p5 = spearman([math.log(r["NT_5yr"]) for r in five], [math.log(r["Edot_W"]) for r in five])
    three = [r for r in msp + young if r["NT_3yr"] is not None]
    rho3, p3 = spearman([math.log(r["NT_3yr"]) for r in three], [math.log(r["Edot_W"]) for r in three])
    med3 = float(np.median([r["NT_3yr"] for r in msp if r["NT_3yr"] is not None]))
    below = {r["id"]: (r["NT_3yr"] is not None and r["NT_3yr"] < med3) for r in young}
    v["P3"] = dict(text="rho(lnN_T(5yr), lnEdot) <= 0.2 over MSPs; rho < 0 with young at 3 yr; young below MSP median",
                   n5=len(five), rho5=rho5, p5=p5, n3=len(three), rho3=rho3, p3=p3, msp_median_NT3=med3,
                   young_below=below, passed=(rho5 <= 0.2 and rho3 < 0 and all(below.values())))
    allp = msp + young
    ok = all(r["NT_span"] <= r["thermo_span"]["N_TUR"] for r in allp)
    tmin = min(r["thermo_span"]["T_break"] for r in allp)
    v["P4"] = dict(text="N_T <= N_TUR (CMB sink) for all; T* > 1e20 K for all", all_below=ok, min_T_break=tmin,
                   passed=bool(ok and tmin > 1e20))
    Rm = float(np.median([r["oos"]["R"] for r in msp if r["oos"]]))
    Ry = {r["id"]: r["oos"]["R"] if r["oos"] else None for r in young}
    v["P5"] = dict(text="median R >= 0.5 for MSPs; R <= 0.2 for both young", median_R_msp=Rm, R_young=Ry,
                   passed=Rm >= 0.5 and all(R is not None and R <= 0.2 for R in Ry.values()))
    winners = [r["id"] for r in msp if r["beats_cs"]]
    v["P6"] = dict(text="1-5 MSPs beat white-FM caesium at their span, J1909-3744 among them", winners=winners,
                   passed=1 <= len(winners) <= 5 and "J1909-3744" in winners)
    long5 = [r for r in msp if r["span_yr"] >= 5]
    v["P1_span_ge_5yr_exploratory"] = dict(n=len(long5), frac=float(np.mean([r["b"] >= 0.85 for r in long5])))
    bw = np.array([r["weighted"]["b"] for r in msp])
    v["weighted_sensitivity"] = dict(
        P1_frac=float(np.mean(bw >= 0.85)), median_b=float(np.median(bw)),
        P3_rho5=spearman([math.log(r["weighted"]["NT_5yr"]) for r in five], [math.log(r["Edot_W"]) for r in five])[0],
        P3_rho3=spearman([math.log(r["weighted"]["NT_3yr"]) for r in three], [math.log(r["Edot_W"]) for r in three])[0],
        P6_winners=[r["id"] for r in msp if r["weighted"]["beats_cs"]])
    floor = {}
    for fl in (5e-14, 1e-14, 5e-15, 1e-15):
        floor[f"{fl:.0e}"] = dict(N_cs=math.sqrt(math.e / (2 * math.pi)) / fl,
                                  beat=[r["id"] for r in msp if r["sigma_y_breakeven"] < fl],
                                  beat_weighted=[r["id"] for r in msp if r["sigma_y_breakeven_weighted"] < fl])
    v["caesium_flicker_floor_exploratory"] = floor
    v["energy_per_instant_J"] = dict(msp_median=float(np.median([r["J_per_instant"] for r in msp])),
                                     young={r["id"]: r["J_per_instant"] for r in young})
    rq, pq = spearman([math.log(r["NT_span"] / r["span_yr"]) for r in allp], [math.log(r["Q"]) for r in allp])
    v["NT_per_year_vs_Q_exploratory"] = dict(rho=rq, p=pq, n=len(allp))
    bsh = np.array([r["b_shuffled"] for r in msp])
    v["control_shuffle"] = dict(frac_shuffled_ge_real=float(np.mean(bsh >= bs - 1e-9)), median_b_shuffled=float(np.median(bsh)))
    return v


def population(cat, timed):
    rows = []
    for name, e in cat.items():
        nu, nd = spin(e)
        if nu and nd and nd > 0:
            rows.append(dict(id=name, nu=nu, nudot=nd, Edot=edot(nu, nd), Q=q_factor(nu, nd),
                             msp=nu > 50.0, timed=name in timed))
    lQ = np.array([math.log10(r["Q"]) for r in rows])
    m = np.array([r["msp"] for r in rows])
    return dict(n=len(rows), n_msp=int(m.sum()),
                log10Q_median_msp=float(np.median(lQ[m])), log10Q_median_normal=float(np.median(lQ[~m])),
                log10Q_range=[float(lQ.min()), float(lQ.max())],
                points=[dict(id=r["id"], nu=r["nu"], nudot=r["nudot"], timed=r["timed"]) for r in rows])


def run(out="pulsars", log=print, limit=None):
    os.makedirs(out, exist_ok=True)
    setup_pint()
    msp, young, excluded = [], [], []
    lst = ng9_list()[:limit] if limit else ng9_list()
    for k, p in enumerate(lst):
        mjd, x, err, nu, nd, meta = residuals_msp(p["par"], p["tim"])
        r = analyse(p["id"], mjd, x, err, nu, nd, meta, "MSP", shuffle_seed=k)
        if "excluded" in r:
            excluded.append(r)
            log(f"{p['id']:12s} excluded: {r['excluded']}")
            continue
        msp.append(r)
        log(f"{p['id']:12s} epochs {r['n_epoch']:4d} span {r['span_yr']:.1f} yr rms {r['rms_epoch']*1e6:.3f} us "
            f"b {r['b']:.3f} NT {r['NT_span']:.3g} R {r['oos']['R'] if r['oos'] else float('nan'):.2f}")
    pdir = pint_dir()
    for y in YOUNG:
        mjd, x, err, nu, nd, meta = residuals_young(os.path.join(pdir, y["par"]), os.path.join(pdir, y["tim"]), y["noise"])
        r = analyse(y["id"], mjd, x, err, nu, nd, meta, "young")
        r.update(name=y["name"], telescope=y["telescope"])
        young.append(r)
        log(f"{y['id']:12s} epochs {r['n_epoch']:4d} span {r['span_yr']:.1f} yr rms {r['rms_epoch']*1e6:.1f} us "
            f"b {r['b']:.3f} NT {r['NT_span']:.3g} R {r['oos']['R']:.3f}")
    glitch = {}
    for y in YOUNG:
        mjd, x, err, nu, nd, meta = residuals_young_glitch_refit(os.path.join(pdir, y["par"]), os.path.join(pdir, y["tim"]), y["noise"])
        r = analyse(y["id"], mjd, x, err, nu, nd, meta, "young")
        glitch[y["id"]] = dict(free=meta["free"], rms_s=float(np.std(x)), NT_span=r["NT_span"], NT_3yr=r["NT_3yr"],
                               b=r["b"], R=r["oos"]["R"], J_per_instant=r["J_per_instant"])
        log(f"{y['id']:12s} glitch terms refit: rms {np.std(x):.3f} s NT {r['NT_span']:.3g} b {r['b']:.3f} R {r['oos']['R']:.3f}")
    j1909 = next((r for r in msp if r["id"] == "J1909-3744"), msp[0])
    controls = synthetic_controls(j1909["_series"][0])
    cat = read_psrcat()
    pop = population(cat, {r["id"] for r in msp + young})
    v = verdicts(msp, young) if not limit else {}
    series = {r["id"]: [list(map(float, a)) for a in r.pop("_series")] for r in msp + young}
    res = dict(study="PSR1 pulsars as natural clocks", prereg="docs/research/PULSAR_CLOCK_PREREG.md",
               msp=msp, young=young, excluded=excluded, young_glitch_refit=glitch, controls=controls, verdicts=v, population=pop,
               cs=dict(tau=CS_TAU, rms=CS_RMS, model="white FM extrapolation of Q1 real-clock caesium record"),
               provenance={k: dict(url=s["url"], sha256=sha256(fetch(k))) for k, s in SOURCES.items()},
               constants=dict(I_NS=I_NS, T_CMB=T_CMB, k_B=KB))
    with open(os.path.join(out, "PSR1_pulsar_clock.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(out, "PSR1_series.json"), "w") as f:
        json.dump(series, f)
    return res


# ----------------------------------------------------------------------------- figures
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREY, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#b8bcc4", "#222831"


def figures(res, out, series=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#6b7280", "axes.labelcolor": INK, "xtick.color": "#4b5563",
                         "ytick.color": "#4b5563", "axes.titlesize": 9})
    msp, young = res["msp"], res["young"]
    hi = {"J1713+0747": AQUA, "J1909-3744": BLUE, "B1937+21": YELLOW}
    yc = {"J0835-4510": ORANGE, "J0007+7303": MAGENTA}
    # Fig 1: time count against record length
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for r in msp:
        T = [c["T_yr"] for c in r["curve"]]
        N = [c["NT"] for c in r["curve"]]
        ax.loglog(T, N, color=hi.get(r["id"], GREY), lw=2 if r["id"] in hi else 0.8, zorder=3 if r["id"] in hi else 1)
        if r["id"] in hi:
            ax.annotate(r["id"], (T[-1], N[-1]), xytext=(3, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
    for r in young:
        T = [c["T_yr"] for c in r["curve"]]
        N = [c["NT"] for c in r["curve"]]
        ax.loglog(T, N, color=yc[r["id"]], lw=2)
        ax.annotate(f"{r['id']} ({r['name']})", (T[-1], N[-1]), xytext=(3, 0), textcoords="offset points",
                    fontsize=7, color=INK, va="center")
    Tg = np.logspace(math.log10(30 / 365.25), math.log10(10), 50)
    ax.loglog(Tg, [cs_nt(t * YEAR) for t in Tg], "--", color=INK, lw=1.2)
    ax.annotate("caesium, white FM only", (Tg[-1], cs_nt(Tg[-1] * YEAR)), xytext=(3, 0),
                textcoords="offset points", fontsize=7, va="center")
    ncs = math.sqrt(math.e / (2 * math.pi)) / 1e-14
    ax.axhline(ncs, color=INK, ls=":", lw=1)
    ax.text(12, ncs * 0.62, "caesium with a\n1e-14 flicker floor", fontsize=7, va="top")
    ax.set_xlim(0.08, 30)
    ax.set_xlabel("record length T (years)")
    ax.set_ylabel("instants told apart, $N_T$")
    ax.set_title("Pulsar clocks: instants told apart vs record length (grey: other NANOGrav MSPs)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "psr1_time_count.png"), dpi=200)
    fig.savefig(os.path.join(out, "psr1_time_count.pdf"))
    plt.close(fig)
    # Fig 2: energy does not buy instants; out-of-sample retention
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
    m = [r for r in msp if r["NT_3yr"]]
    ax[0].scatter([r["Edot_W"] for r in m], [r["NT_3yr"] for r in m], s=16, color=BLUE, label="millisecond pulsars")
    ax[0].scatter([r["Edot_W"] for r in young], [r["NT_3yr"] for r in young], s=26, color=ORANGE, marker="s",
                  label="young pulsars")
    for r in young:
        ax[0].annotate(r["name"], (r["Edot_W"], r["NT_3yr"]), xytext=(-4, 5), textcoords="offset points",
                       fontsize=7, ha="right")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("spin-down power $\\dot E$ (W)")
    ax[0].set_ylabel("$N_T$ over 3 years")
    ax[0].set_title(f"Power vs instants (Spearman {res['verdicts']['P3']['rho3']:+.2f})")
    ax[0].legend(frameon=False, fontsize=7, loc="center right")
    ax[1].scatter([r["span_yr"] for r in msp if r["oos"]], [r["oos"]["R"] for r in msp if r["oos"]], s=16, color=BLUE)
    ax[1].scatter([r["span_yr"] for r in young], [r["oos"]["R"] for r in young], s=26, color=ORANGE, marker="s")
    ax[1].axhline(0.5, color=INK, ls=":", lw=1)
    ax[1].text(1.1, 0.53, "registered MSP median threshold", fontsize=7)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("record length (years)")
    ax[1].set_ylabel("retention R = rms in-sample / rms forecast")
    ax[1].set_title("Keeping time past the calibration half")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "psr1_energy_forecast.png"), dpi=200)
    fig.savefig(os.path.join(out, "psr1_energy_forecast.pdf"))
    plt.close(fig)
    # Fig 3: the population, P-Pdot with Q lines
    pop = res["population"]["points"]
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    P = np.array([1 / p["nu"] for p in pop]); Pd = np.array([p["nudot"] / p["nu"] ** 2 for p in pop])
    t = np.array([p["timed"] for p in pop])
    ax.scatter(P[~t], Pd[~t], s=3, color=GREY, lw=0)
    ax.scatter(P[t], Pd[t], s=14, color=BLUE, lw=0, label="timed in this study")
    Pg = np.logspace(-3, 1.3, 20)
    for lq in (12, 15, 18, 21):
        ax.loglog(Pg, math.pi / (10 ** lq * Pg), color=INK, lw=0.6, ls="--")   # Q = pi nu^2/nudot = pi/(P Pdot)
        ax.text(Pg[15], math.pi / (10 ** lq * Pg[15]) * 1.8, f"Q = 1e{lq}", fontsize=6.5, rotation=-28)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-22, 1e-9)
    ax.set_xlabel("period P (s)"); ax.set_ylabel("period derivative $\\dot P$")
    ax.set_title(f"ATNF v1.59: {res['population']['n']} pulsars, flywheel quality Q")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "psr1_population.png"), dpi=200)
    fig.savefig(os.path.join(out, "psr1_population.pdf"))
    plt.close(fig)
    # Fig 4: what the time errors look like
    if series:
        fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.5))
        for a, (pid, unit, sc, col) in zip(ax, [("J1909-3744", "μs", 1e6, BLUE), ("B1937+21", "μs", 1e6, YELLOW),
                                                ("J0835-4510", "ms", 1e3, ORANGE)]):
            tk, xk, ek = (np.array(v) for v in series[pid])
            yr = 2000 + (tk - 51544.5) / 365.25
            a.errorbar(yr, xk * sc, yerr=ek * sc, fmt="o", ms=2, color=col, elinewidth=0.6)
            a.set_title(pid + (" (Vela, no noise model)" if pid == "J0835-4510" else ""), fontsize=8)
            a.set_ylabel(f"time error ({unit})")
            if pid == "J1909-3744":
                a.set_ylim(-1.5, 1.5)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "psr1_residuals.png"), dpi=200)
        fig.savefig(os.path.join(out, "psr1_residuals.pdf"))
        plt.close(fig)
