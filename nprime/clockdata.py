"""Study Q1 experiment: the quantity of time held by real clocks.

The flagship paper defines the quantity of time as N_T = exp I(t; X_t), t uniform over a history
of length T. Law L1 says a counter with drift J and diffusion D holds N_T ~ sqrt(J^2 T / 4 pi D),
and the thermodynamic uncertainty relation (TUR) caps it at sqrt(Sigma / 4 pi k_B), Sigma the
entropy produced over T. This module measures N_T in public experimental data and compares it
with that ceiling.

Data (downloaded on first use into a cache directory, never committed):

* Atomic, GNSS and quartz clocks: phase / frequency records published with AllanTools
  (A. Wallin et al., github.com/aewallin/allantools, LGPL-3.0), all measured against a hydrogen
  maser with an Agilent/Keysight 53230A counter:
    - HP/Agilent 5071A caesium beam clock, 1 PPS vs H-maser, 556,990 s (6.4 days), 1 s samples;
    - GPS receiver 1 PPS vs H-maser, 241,223 s;
    - 10 MHz OCXO (quartz) frequency vs H-maser, 19,985 s, 1 s gate.
* Molecular motor: kinesin-1 MINFLUX step tables of J. O. Wolff, L. Scheiderer, T. Engelhardt,
  J. Engelhardt, J. Matthias, S. W. Hell, "MINFLUX dissects the unimpeded walking of kinesin-1",
  Science 379, 1004 (2023); data Zenodo 10.5281/zenodo.7565676 (CC BY 4.0). 13 construct x [ATP]
  conditions, 1,904 traces with 17,966 timed steps (sub-ms dwell resolution, no load).

Method, clocks. A clock read at true time t shows X_t = t + x(t), x the time error. With the
calibrated rate (and, for quartz, its linear ageing) removed, x has stationary increments; we
estimate the structure function S(tau) = <(x(t+tau) - x(t))^2> from the record and treat X_t | t
as Gaussian. Then I(t; X_t) = ln T - <ln sqrt(2 pi e S(t))>_t exactly up to O(S/T^2) (S/T^2 is
below 1e-26 here). The measured S includes the counter and the maser, so N_T is a lower bound
for the clock itself. The TUR ceiling uses the steady-state entropy production of the whole
instrument, Sigma = P T / (k_B T_room): every watt the clock draws leaves as heat into the room.

Method, kinesin. The motor is a counter of its own position along the microtubule. From the
step table (dwell tau_i, then step d_{i+1}) we get the velocity v = sum d / sum tau and the
effective diffusion D = (C0 + 2 C1 + 2 C2) / (2 <tau>), C_k the lag-k covariance of
z_i = d_i - v tau_i within traces (renewal-reward CLT with short-range correlation; the plain
renewal value uses C0 only). The randomness parameter is r = 2D / (v * 8 nm). Kinesin uses one
ATP per 8 nm (tight coupling), so over a run Sigma >= n_ATP * dmu, and the TUR reads
r * dmu >= 2: it is passed when the free energy per ATP exceeds 2/r k_B T. N_T per run of
n_ATP = vT/8nm steps is sqrt(n_ATP / (2 pi r)).

Everything is reproducible with `nprime clocks --out DIR` (needs `pip install xlrd` and network
access to raw.githubusercontent.com and zenodo.org).
"""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import urllib.request
import zipfile

import numpy as np

KB = 1.380649e-23
T_ROOM = 296.15
ALLAN_COMMIT = "cb1db078ba54c716edc30d7aae78c3e0164accb1"
ALLAN_RAW = f"https://raw.githubusercontent.com/aewallin/allantools/{ALLAN_COMMIT}/tests/"
ZENODO_ZIP = ("https://zenodo.org/api/records/7565676/files/Repository%20for%20MINFLUX%20dissects"
              "%20the%20unimpeded%20walking%20of%20kinesin-1.zip/content")

# Instrument power (steady state) used for the TUR ceiling. 5071A: HP/Agilent datasheet,
# 50 W AC standard tube (45 W DC); the record does not say which option was used, so we also
# give the 56 W high-performance value. OCXO: no datasheet in the record (an OCXO inside an
# impedance analyser); typical steady-state OCXO power is 1-4 W, so we give that range.
CLOCKS = [
    dict(id="cs5071a", name="Caesium beam clock (HP 5071A)", file="Cs5071A/5071A_phase.txt.gz",
         kind="phase", tau0=1.0, detrend=1, P=50.0, P_range=[45.0, 56.0]),
    dict(id="gps", name="GPS receiver 1 PPS", file="gps/gps_1pps_phase_data.txt.gz",
         kind="phase", tau0=1.0, detrend=1, P=None, P_range=None),
    dict(id="ocxo", name="Quartz oscillator (10 MHz OCXO)", file="ocxo/ocxo_frequency.txt",
         kind="freq", f0=1e7, tau0=1.0, detrend=2, P=2.0, P_range=[1.0, 4.0]),
]


def cache_dir():
    d = os.environ.get("NPRIME_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "nprime"))
    os.makedirs(d, exist_ok=True)
    return d


def fetch(url, name):
    p = os.path.join(cache_dir(), name)
    if not os.path.exists(p):
        req = urllib.request.Request(url, headers={"User-Agent": "nprime-clockdata"})
        with urllib.request.urlopen(req, timeout=300) as r, open(p + ".part", "wb") as f:
            f.write(r.read())
        os.replace(p + ".part", p)
    return p


def read_numbers(path):
    op = gzip.open if path.endswith(".gz") else open
    v = []
    with op(path, "rt") as f:
        for line in f:
            s = line.strip()
            if s and s[0] != "#":
                v.append(float(s.split()[0]))
    return np.array(v)


# ----------------------------------------------------------------------------- clocks
def phase_from(values, kind, tau0, f0=None):
    if kind == "phase":
        return values.astype(float)
    y = values / f0 - 1.0                     # fractional frequency
    return np.concatenate([[0.0], np.cumsum(y) * tau0])


def detrend(x, tau0, order):
    t = np.arange(len(x)) * tau0
    return x - np.polyval(np.polyfit(t, x, order), t)


def structure(x, lags):
    return np.array([np.mean((x[l:] - x[:-l]) ** 2) for l in lags])


def nt_gaussian(T, lag_t, S, grid=20000):
    """N_T for X_t = t + e_t, e_t ~ N(0, S(t)), t uniform on [0, T]; S given on lag_t (log-interp)."""
    tg = (np.arange(grid) + 0.5) / grid * T
    lS = np.interp(np.log(np.maximum(tg, lag_t[0])), np.log(lag_t), np.log(S))
    return math.exp(math.log(T) - np.mean(0.5 * (math.log(2 * math.pi * math.e) + lS)))


def nt_exact_check(T, sig, grid=4000):
    """Independent numerical I(t; X) for X = t + N(0, sig(t)^2) on a fine X grid (for tests)."""
    t = (np.arange(grid) + 0.5) / grid * T
    s = sig(t)
    X = np.linspace(-6 * s.max(), T + 6 * s.max(), 8 * grid)
    px = np.zeros_like(X)
    hc = 0.0
    for ti, si in zip(t, s):
        p = np.exp(-0.5 * ((X - ti) / si) ** 2) / (si * math.sqrt(2 * math.pi))
        px += p / grid
        hc += 0.5 * math.log(2 * math.pi * math.e * si * si) / grid
    dx = X[1] - X[0]
    m = px > 0
    hx = -np.sum(px[m] * np.log(px[m])) * dx
    return math.exp(hx - hc)


def analyse_clock(c, x=None):
    if x is None:
        x = phase_from(read_numbers(fetch(ALLAN_RAW + c["file"], "allan_" + c["file"].replace("/", "_"))),
                       c["kind"], c["tau0"], c.get("f0"))
    n = len(x)
    xd = detrend(x, c["tau0"], c["detrend"])
    lags = np.unique(np.round(np.logspace(0, math.log10(n // 2), 160)).astype(int))
    S = structure(xd, lags)
    lag_t = lags * c["tau0"]
    y = np.diff(xd) / c["tau0"]
    adev1 = math.sqrt(0.5 * np.mean(np.diff(y) ** 2))
    Ts = [T for T in np.logspace(1, math.log10(lag_t[-1] / 2), 25)]   # T <= record/4: detrending biases longer lags
    curve = []
    for T in Ts:
        nt = nt_gaussian(T, lag_t, S)
        row = dict(T=float(T), NT=nt)
        if c["P"]:
            sig = c["P"] * T / (KB * T_ROOM)
            row.update(Sigma=sig, TUR=math.sqrt(sig / (4 * math.pi)), eta=4 * math.pi * nt * nt / sig)
        curve.append(row)
    at = {}
    for T in (60.0, 3600.0, 86400.0):
        if T <= lag_t[-1] / 2:
            nt = nt_gaussian(T, lag_t, S)
            at[str(int(T))] = dict(NT=nt)
            if c["P"]:
                sig = c["P"] * T / (KB * T_ROOM)
                at[str(int(T))].update(TUR=math.sqrt(sig / (4 * math.pi)), eta=4 * math.pi * nt * nt / sig,
                                       eta_range=[4 * math.pi * nt * nt * KB * T_ROOM / (p * T) for p in c["P_range"][::-1]])
    Tfull = n * c["tau0"]
    lagf = np.unique(np.round(np.logspace(0, math.log10(n - 2), 200)).astype(int))
    Sf = structure(xd, lagf)
    NTfull = nt_gaussian(Tfull, lagf * c["tau0"], Sf)
    out = dict(id=c["id"], name=c["name"], n=n, T=Tfull, detrend_order=c["detrend"], adev_1s=adev1,
               NT=NTfull, white_fm_shortcut=math.sqrt(Tfull / (2 * math.pi)) / adev1,
               rms_error=[dict(tau=float(a), rms=float(math.sqrt(b))) for a, b in zip(lag_t[::16], S[::16])],
               curve=curve, at=at, P=c["P"], P_range=c["P_range"])
    if c["P"]:
        sig = c["P"] * Tfull / (KB * T_ROOM)
        out.update(Sigma=sig, TUR=math.sqrt(sig / (4 * math.pi)), eta=4 * math.pi * NTfull ** 2 / sig,
                   eta_range=[4 * math.pi * NTfull ** 2 * KB * T_ROOM / (p * Tfull) for p in c["P_range"][::-1]],
                   eta_max_curve=max(r["eta"] for r in curve), eta_min_curve=min(r["eta"] for r in curve))
    return out


def nt_counter_q(q, grid=1500):
    """Exact N_T of a Gaussian counter X_t ~ N(J t, 2 D t), t uniform on [0, T], as a function of
    q = J^2 T / D alone (numerical integral; tends to sqrt(q / 4 pi) for large q, 1 at q = 0)."""
    t = (np.arange(grid) + 0.5) / grid
    s = np.sqrt(2 * t / q)
    X = np.linspace(-8 * s.max() - 0.01, 1 + 8 * s.max(), 20000)
    dx = X[1] - X[0]
    px = np.zeros_like(X)
    hc = 0.0
    for ti, si in zip(t, s):
        px += np.exp(-0.5 * ((X - ti) / si) ** 2) / (si * math.sqrt(2 * math.pi)) / grid
        hc += 0.5 * math.log(2 * math.pi * math.e * si * si) / grid
    m = px > 1e-300
    return math.exp(-np.sum(px[m] * np.log(px[m])) * dx - hc)


def q_for_two_instants():
    """q = J^2 T / D at which a Gaussian counter first tells two instants apart (N_T = 2)."""
    from scipy.optimize import brentq
    return brentq(lambda q: nt_counter_q(q) - 2.0, 5.0, 200.0, xtol=1e-3)


# ----------------------------------------------------------------------------- kinesin
def kinesin_traces(zpath=None):
    """List of (condition, pairs) with pairs = array [[dwell_s, next_step_nm], ...] per trace."""
    import xlrd
    zpath = zpath or fetch(ZENODO_ZIP, "wolff2023_minflux_kinesin_7565676.zip")
    out = []
    with zipfile.ZipFile(zpath) as z:
        names = sorted(n for n in z.namelist() if n.endswith("allsteps_reeval.xls"))
        for n in names:
            cond = n.split("KinesinDataFiles/")[1].rsplit("/", 1)[0]
            sh = xlrd.open_workbook(file_contents=z.read(n)).sheet_by_index(0)
            rows = [sh.row_values(i) for i in range(1, sh.nrows)]
            out.extend((cond, p) for p in split_traces(rows))
    return out


def split_traces(rows):
    """Rows: [on-axis step nm, off-axis, time till next step s, ..., end-of-trace flag (col 7), ...].
    A row with flag 1 separates traces; the last step of a trace has no following dwell."""
    traces, cur = [], []

    def flush():
        if len(cur) >= 2:
            traces.append(np.array([[cur[i][2], cur[i + 1][0]] for i in range(len(cur) - 1)], float))

    for r in rows:
        if r[7] == 1:
            flush()
            cur = []
        else:
            cur.append(r)
    flush()
    return traces


def motor_estimates(traces, step=8.0):
    n = sum(len(t) for t in traces)
    X = sum(t[:, 1].sum() for t in traces)
    T = sum(t[:, 0].sum() for t in traces)
    v = X / T
    c = np.zeros(3)
    m = np.zeros(3)
    for t in traces:
        z = t[:, 1] - v * t[:, 0]
        for k in range(3):
            if len(z) > k:
                c[k] += np.dot(z[k:], z[:len(z) - k])
                m[k] += len(z) - k
    C = np.where(m > 0, c / np.maximum(m, 1), 0.0)
    mt = T / n
    D_iid = C[0] / (2 * mt)
    D = (C[0] + 2 * C[1] + 2 * C[2]) / (2 * mt)
    return dict(n_steps=int(n), n_back=int(sum((t[:, 1] < 0).sum() for t in traces)), T=float(T),
                X=float(X), v=float(v), mean_dwell=float(mt), D_iid=float(D_iid), D=float(D),
                r_iid=float(2 * D_iid / (v * step)), r=float(2 * D / (v * step)))


def analyse_kinesin(traces, boot=1000, seed=7, dmu=(20.0, 25.0)):
    rng = np.random.default_rng(seed)
    q2 = q_for_two_instants()
    conds = sorted({c for c, _ in traces})
    rows = []
    for cond in conds:
        tr = [p for c, p in traces if c == cond]
        e = motor_estimates(tr)
        bs = []
        for _ in range(boot):
            idx = rng.integers(0, len(tr), len(tr))
            q = motor_estimates([tr[i] for i in idx])
            bs.append((q["r"], q["r_iid"]))
        bs = np.array(bs)
        e.update(condition=cond, n_traces=len(tr), r_ci=[float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
                 r_iid_ci=[float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))],
                 mean_run_s=float(e["T"] / len(tr)))
        n_atp = e["v"] * e["mean_run_s"] / 8.0              # q = v^2 T / D = 2 n_ATP / r
        e["ATP_mean_run"] = n_atp
        e["NT_mean_run"] = nt_counter_q(2 * n_atp / e["r"])
        e["NT_per_sqrt_s"] = math.sqrt(e["v"] / 8.0 / (2 * math.pi * e["r"]))
        e["ATP_for_two_instants"] = e["r"] * q2 / 2          # ATP hydrolysed before N_T = 2
        e["kT_for_two_instants"] = [e["ATP_for_two_instants"] * d for d in dmu]
        e["dmu_min_TUR"] = 2.0 / e["r"]                      # k_B T per ATP the TUR demands
        e["eta"] = [2.0 / (e["r"] * d) for d in dmu]         # 4 pi N_T^2 / Sigma for dmu = 20, 25 k_B T
        e["atp"] = "ATPgammaS" not in cond and "ATPyS" not in cond
        rows.append(e)
    return rows


# ----------------------------------------------------------------------------- run
def run(out="clocks", quick=False, log=print, skip_kinesin=False):
    os.makedirs(out, exist_ok=True)
    res = dict(clocks=[], kinesin=None, constants=dict(kB=KB, T_room=T_ROOM, allantools_commit=ALLAN_COMMIT,
                                                         zenodo="10.5281/zenodo.7565676"))
    for c in CLOCKS:
        r = analyse_clock(c)
        log(f"{c['id']}: T={r['T']:.0f} s  N_T={r['NT']:.3e}" + (f"  TUR={r['TUR']:.3e}  eta={r['eta']:.2f}" if c["P"] else ""))
        res["clocks"].append(r)
    if not skip_kinesin:
        tr = kinesin_traces()
        rows = analyse_kinesin(tr, boot=200 if quick else 1000)
        for e in rows:
            log(f"kinesin {e['condition']:<18} traces {e['n_traces']:4d} steps {e['n_steps']:5d} v {e['v']:6.1f} nm/s "
                f"r {e['r']:.2f} [{e['r_ci'][0]:.2f},{e['r_ci'][1]:.2f}] r_iid {e['r_iid']:.2f}  dmu_min {e['dmu_min_TUR']:.2f} kT  "
                f"N_T(run) {e['NT_mean_run']:.2f}  ATP for N_T=2 {e['ATP_for_two_instants']:.0f}")
        atp = [e for e in rows if e["atp"]]
        res["kinesin"] = dict(q_two_instants=q_for_two_instants(),
                              ATP_two_range=[min(e["ATP_for_two_instants"] for e in atp), max(e["ATP_for_two_instants"] for e in atp)],conditions=rows, n_traces=sum(e["n_traces"] for e in rows),
                              n_steps=sum(e["n_steps"] for e in rows),
                              r_range=[min(e["r"] for e in atp), max(e["r"] for e in atp)],
                              dmu_min_max=max(e["dmu_min_TUR"] for e in atp),
                              eta_max=max(max(e["eta"]) for e in atp))
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    try:
        figures(res, out)
    except Exception as ex:  # figures are optional in CI
        log(f"figures skipped: {ex}")
    return res


def figures(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    cols = {"cs5071a": "#1f6fb4", "gps": "#7a7a7a", "ocxo": "#c26a00"}
    for c in res["clocks"]:
        T = [r["T"] for r in c["curve"]]
        ax[0].loglog(T, [r["NT"] for r in c["curve"]], "-", color=cols[c["id"]], label=f"{c['name']} (data)")
        if c["P"]:
            ax[0].loglog(T, [r["TUR"] for r in c["curve"]], "--", color=cols[c["id"]], lw=1,
                         label=f"TUR ceiling at {c['P']:.0f} W")
    ax[0].set_xlabel("history length T (s)")
    ax[0].set_ylabel("quantity of time $N_T$")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Clocks against a hydrogen maser")
    if res["kinesin"]:
        ks = res["kinesin"]["conditions"]
        y = np.arange(len(ks))
        r = np.array([e["r"] for e in ks])
        lo = r - np.array([e["r_ci"][0] for e in ks])
        hi = np.array([e["r_ci"][1] for e in ks]) - r
        ax[1].errorbar(r, y, xerr=[lo, hi], fmt="o", color="#2a7d2a", ms=4)
        ax[1].axvline(2 / 20, color="k", ls="--", lw=1)
        ax[1].text(2 / 20 * 1.1, -0.6, "TUR limit\nat 20 $k_BT$/ATP", fontsize=7)
        ax[1].set_xscale("log")
        ax[1].set_yticks(y)
        ax[1].set_yticklabels([e["condition"] for e in ks], fontsize=7)
        ax[1].set_xlabel("randomness r = 2D/(v·8 nm)")
        ax[1].set_title("Kinesin-1 (MINFLUX, Wolff et al. 2023)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "q1_real_clocks.png"), dpi=160)
    fig.savefig(os.path.join(out, "fig5_real_clocks.pdf"))
    plt.close(fig)


def paper_inputs(res, out):
    """numbers_clocks.tex (macros) and table_kinesin.tex for the paper's experiment section."""
    k = res["kinesin"]
    atp = [e for e in k["conditions"] if e["atp"]]
    macros = {
        "KinRmin": f"{k['r_range'][0]:.2f}", "KinRmax": f"{k['r_range'][1]:.1f}",
        "KinDmuMin": f"{k['dmu_min_max']:.1f}", "KinEtaMax": f"{k['eta_max']:.2f}",
        "KinAtpTwoMin": f"{min(e['ATP_for_two_instants'] for e in atp):.0f}",
        "KinAtpTwoMax": f"{max(e['ATP_for_two_instants'] for e in atp):.0f}",
    }
    with open(os.path.join(out, "numbers_clocks.tex"), "w") as f:
        f.write("% generated by nprime.clockdata.paper_inputs from docs/results/Q1_real_clocks.json\n")
        for m, v in macros.items():
            f.write(f"\\newcommand{{\\{m}}}{{{v}}}\n")
    lines = [r"\begin{tabular}{lrrrcccr}", r"\toprule",
             r"Condition & runs & steps & $v$ (nm/s) & $r$ [95\%] & $2/r$ ($\kB T$) & $\NT$ (run) & ATP for $\NT=2$\\", r"\midrule"]
    for e in k["conditions"]:
        c = e["condition"].replace("uM", r"\,$\mu$M").replace("mM", r"\,mM").replace("ATPyS", r"ATP$\gamma$S").replace("/", " ")
        lines.append(f"{c} & {e['n_traces']} & {e['n_steps']} & {e['v']:.0f} & {e['r']:.2f} [{e['r_ci'][0]:.2f}, {e['r_ci'][1]:.2f}] & "
                     f"{e['dmu_min_TUR']:.2f} & {e['NT_mean_run']:.2f} & {e['ATP_for_two_instants']:.0f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, "table_kinesin.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return macros
