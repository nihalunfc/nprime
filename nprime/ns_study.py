"""Navier-Stokes blow-up probe: the full study driver.

    nprime navier --out navier/            full study (about 40 min on 4 cores)
    nprime navier --out /tmp/ns --quick    small grids, about 1 min (CI)

Writes raw/<run>.npz (time series only, a few MB in total), results.json and figures.
"""
from __future__ import annotations
import json, os, time
from multiprocessing import Pool
import numpy as np

from .ns_models import gclm_run, hl_run, tg_run
from .ns_analysis import fit_blowup, predicted_arrest_exponent, fit_power, delta_from_spectra

A_VALUES = [-1.0, -0.5, 0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 1.0]


def _plan(quick):
    if quick:
        return dict(
            gclm=[(a, 0.0, 2048) for a in (-1.0, 0.0, 0.5)] + [(a, 1e-2, 1024) for a in (-1.0, 0.0)],
            hl=[(0.0, 4096), (1e-2, 1024), (3e-3, 2048)],
            tg=[(0.02, 32, 3.0)], chk=[(0.0, 1e-2, 1024), (0.0, 1e-2, 2048)])
    gc = [(a, 0.0, 16384) for a in A_VALUES]
    gc += [(a, nu, 4096 if nu >= 3e-3 else 8192) for a in A_VALUES for nu in (1e-2, 3e-3, 1e-3)]
    hl = [(0.0, 16384)]
    hl += [(1e-2, 4096), (3e-3, 4096), (1e-3, 8192), (3e-4, 8192), (1e-4, 16384), (3e-5, 32768), (1e-5, 65536),
           (1e-3, 16384), (1e-4, 32768)]  # last two: grid-doubling checks
    tg = [(0.01, 64, 10), (0.005, 64, 10), (0.0025, 128, 10), (0.00125, 128, 10), (0.000625, 128, 10), (0.0, 128, 4)]
    conv = [(a, nu, N) for a in (0.0, 0.25) for nu in (1e-2, 1e-3) for N in (4096, 16384, 65536)]
    onset = [(a, nu, 8192) for a in (-0.4, -0.3, -0.2, -0.1, -0.05) for nu in (3e-3, 1e-3)]
    onset += [(a, nu, 16384) for a in (-0.02, 0.02, 0.1) for nu in (1e-2, 1e-3)] + [(-0.05, 1e-3, 32768), (-0.1, 1e-3, 16384)]
    oinv = [(a, 0.0, 16384) for a in (-0.4, -0.3, -0.2, -0.1, -0.05)]
    return dict(gclm=gc + oinv, hl=hl, tg=tg, chk=conv + onset)


def _name(kind, *p):
    return kind + "_" + "_".join(f"{v:g}" for v in p)


def _job(args):
    kind, p, raw = args
    path = os.path.join(raw, _name(kind, *p) + ".npz")
    if os.path.exists(path):
        return path
    if kind == "gclm":
        a, nu, N = p
        r = gclm_run(a=a, nu=nu, N=N, tmax=6, wstop=1e6 if nu == 0 else 1e5, save_every=2 if nu == 0 else 5)
    elif kind == "hl":
        nu, N = p
        x = 2 * np.pi * np.arange(N) / N - np.pi
        r = hl_run(nu=nu, N=N, tmax=4, theta0=-np.cos(x), save_every=5, wstop=1e6)
    elif kind == "chk":  # viscous blow-up checks: summary only
        a, nu, N = p
        r = gclm_run(a=a, nu=nu, N=N, tmax=6, wstop=1e4, save_every=5)
        np.savez_compressed(path, status=np.array(r["status"]), t_end=r["t"][-1], wpk=r["winf"].max(),
                            ellmin=r["ell"][1:].min())
        return path
    else:
        nu, N, tmax = p
        r = tg_run(nu=nu, N=N, tmax=tmax, save_dt=0.1)
    np.savez_compressed(path, status=np.array(r.get("status", "tmax")),
                        **{k: v.astype(np.float32) if k != "t" else v for k, v in r.items() if isinstance(v, np.ndarray)})
    return path


def load(raw, kind, *p):
    d = np.load(os.path.join(raw, _name(kind, *p) + ".npz"))
    return {k: (d[k] if d[k].ndim else d[k].item()) for k in d.files}


def _have(raw, kind, *p):
    return os.path.exists(os.path.join(raw, _name(kind, *p) + ".npz"))


def analyse(raw, plan):
    plan = {k: [p for p in v if _have(raw, k, *p)] for k, v in plan.items()}
    R = {"gclm": {}, "hl": {}, "tg": {}, "chk": {}, "plan_done": plan}
    for a, nu, N in plan.get("chk", []):
        d = load(raw, "chk", a, nu, N)
        R["chk"][_name("chk", a, nu, N)] = dict(a=a, nu=nu, N=N, status=str(d["status"]), t_end=float(d["t_end"]),
                                                wpk=float(d["wpk"]), ellmin=float(d["ellmin"]))
    for a, nu, N in plan["gclm"]:
        d = load(raw, "gclm", a, nu, N)
        e = dict(a=a, nu=nu, N=N, status=str(d["status"]), t_end=float(d["t"][-1]),
                 wpk=float(d["winf"].max()), tpk=float(d["t"][np.argmax(d["winf"])]),
                 ellmin=float(d["ell"][1:].min()), Smax=float(np.nanmax(d["S"][1:])))
        if nu == 0 and e["status"] != "tmax":
            e["fit"] = fit_blowup(d["t"], d["winf"], d["ell"], frac=0.3)
        R["gclm"][_name("gclm", a, nu, N)] = e
    for nu, N in plan["hl"]:
        d = load(raw, "hl", nu, N)
        e = dict(nu=nu, N=N, status=str(d["status"]), t_end=float(d["t"][-1]), wpk=float(d["winf"].max()),
                 tpk=float(d["t"][np.argmax(d["winf"])]), gthpk=float(d["gth"].max()),
                 ellmin=float(d["ell"][1:].min()), Smax=float(np.nanmax(d["S"][1:])))
        if nu == 0:
            e["fit"] = fit_blowup(d["t"], d["winf"], d["ell"], frac=0.35)
        R["hl"][_name("hl", nu, N)] = e
    for nu, N, tmax in plan["tg"]:
        d = load(raw, "tg", nu, N, tmax)
        if "spec" in d:
            dl, _ = delta_from_spectra(d["t"], d["spec"], N // 3)
        else:
            dl = d["delta"][d["t"] > 1.0]
        ok = np.isfinite(dl) & (dl > 0)
        R["tg"][_name("tg", nu, N, tmax)] = dict(spectra=bool("spec" in d),
            nu=nu, Re=(1 / nu if nu else None), N=N, Zmax=float(d["Z"].max()), tZmax=float(d["t"][np.argmax(d["Z"])]),
            winfmax=float(d["winf"].max()), Smax=float(np.nanmax(d["S"][1:])),
            delta_min=float(dl[ok].min()) if ok.any() else None, kmax_delta_min=float(dl[ok].min() * (N // 3)) if ok.any() else None)
    # derived: viscous arrest exponent for the HL model
    best = {}
    for e in R["hl"].values():  # finest grid per viscosity
        if e["nu"] > 0 and (e["nu"] not in best or e["N"] > best[e["nu"]]["N"]):
            best[e["nu"]] = e
    vis = [(e["nu"], e["wpk"], e["Smax"]) for e in best.values()]
    inv = [e for e in R["hl"].values() if e["nu"] == 0 and e.get("fit")]
    if len(vis) >= 3:
        nus, wp, sm = map(np.array, zip(*sorted(vis)))
        q, _, r2 = fit_power(1 / nus, wp)
        sl = np.polyfit(np.log(1 / nus), sm, 1)[0]
        g = inv[-1]["fit"]["gamma"] if inv else np.nan
        gth = np.array([best[n]["gthpk"] for n in nus])
        ellm = np.array([best[n]["ellmin"] for n in nus])
        R["hl_arrest"] = dict(ell_exponent=fit_power(nus, ellm)[0], q_measured=q, r2=r2, q_theta=fit_power(1 / nus, gth)[0], S_slope=float(sl), gamma_inviscid=g,
                              q_predicted=predicted_arrest_exponent(g) if np.isfinite(g) else None,
                              S_slope_predicted=float(g / (2 * g - 1)) if np.isfinite(g) and g > 0.5 else None)
    # arrest law in the gCLM family: peak vorticity vs nu for each a whose viscous runs all stop
    arr = []
    for a in sorted({p[0] for p in plan["gclm"]}):
        inv = R["gclm"].get(_name("gclm", a, 0.0, 16384), {}).get("fit")
        pts = {}
        for e in list(R["gclm"].values()) + list(R["chk"].values()):
            if e["a"] == a and e["nu"] > 0 and (e["nu"] not in pts or e["N"] > pts[e["nu"]]["N"]):
                pts[e["nu"]] = e
        if not inv or len(pts) < 2 or any(e["status"] == "wstop" for e in pts.values()):
            continue
        nus_a = sorted(pts)
        qa = fit_power([1 / n for n in nus_a], [pts[n]["wpk"] for n in nus_a])[0]
        arr.append(dict(a=a, gamma=inv["gamma"], q_predicted=predicted_arrest_exponent(inv["gamma"]),
                        q_measured=qa, nus=nus_a))
    R["gclm_arrest"] = arr
    # approach to the switch at a = 0: W_peak(a) at fixed nu for -0.4 <= a <= -0.05
    on = {}
    for nu in (3e-3, 1e-3):
        pts = {}
        for e in list(R["gclm"].values()) + list(R["chk"].values()):
            if e["nu"] == nu and -0.41 < e["a"] < -0.04 and e["status"] != "wstop" and \
                    (e["a"] not in pts or e["N"] > pts[e["a"]]["N"]):
                pts[e["a"]] = e
        if len(pts) >= 3:
            A_ = sorted(pts)
            p_, c_, r2_ = fit_power([-a for a in A_], [pts[a]["wpk"] for a in A_])
            on[f"{nu:g}"] = dict(a=A_, wpk=[pts[a]["wpk"] for a in A_], p=-p_, C=c_, r2=r2_)
    R["gclm_onset"] = on
    sv = sorted((e["nu"], e["Smax"]) for e in R["tg"].values() if e["nu"])
    dv = sorted((e["nu"], e["delta_min"]) for e in R["tg"].values()
                if e["nu"] and e["spectra"] and e["delta_min"] and e["kmax_delta_min"] > 1)
    if len(sv) >= 3:
        nus, sm = map(np.array, zip(*sv))
        R["tg_scaling"] = dict(S_slope=float(np.polyfit(np.log(1 / nus), sm, 1)[0]),
                               kolmogorov_delta_exponent=-0.75, kolmogorov_S_slope=0.75, delta_exponent=None)
        if len(dv) >= 3:
            n2, dm = map(np.array, zip(*dv))
            R["tg_scaling"]["delta_exponent"] = fit_power(1 / n2, dm)[0]
            R["tg_scaling"]["delta_runs"] = [float(1 / n) for n in n2]
    return R


def run_all(out, quick=False, procs=4):
    raw = os.path.join(out, "raw"); os.makedirs(raw, exist_ok=True)
    plan = _plan(quick)
    jobs = [("chk", p, raw) for p in plan["chk"]] + [("tg", p, raw) for p in plan["tg"]] + [("hl", p, raw) for p in plan["hl"]] + \
           [("gclm", p, raw) for p in plan["gclm"]]
    t0 = time.time()
    with Pool(procs) as pool:
        for path in pool.imap_unordered(_job, jobs):
            print(f"[{time.time() - t0:6.0f}s] {os.path.basename(path)}", flush=True)
    R = analyse(raw, plan)
    R["plan"] = plan; R["quick"] = quick
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else str(o))
    return R
