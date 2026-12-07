"""`nprime turbulence`: study T2, Kolmogorov intermittency tested on data.

Stages (each cached in --work, never committed):
  nrel   fetch snapshots of the public NREL OEDI "3C scalar mixing" DNS (256^3, velocity
         identical in every run file) by HTTP range requests, ~200 MB each
  dns    our own forced DNS (128^3; optional 256^3 continuation)
  sabra  Sabra shell model, Reynolds scan nu = 3e-1 ... 1e-9
  emerg  low-Reynolds DNS series for the onset of anomalous gradient statistics
  analyse + figures -> --out (results.json, t01..t09)

--quick runs a 32^3 DNS for a few steps, a short Sabra run and every analysis on them (CI).
"""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

NREL_URL = "https://oedi-data-lake.s3.amazonaws.com/3c-scalar-mixing/run_0000.h5"
NREL_NU = 0.025


def fetch_nrel(work, idxs=(0, 50, 100, 150, 200, 250, 301), threads=3):
    import h5py
    from concurrent.futures import ThreadPoolExecutor
    from .rangefile import RangeFile
    d = os.path.join(work, "nrel")
    os.makedirs(d, exist_ok=True)

    def slab(args):
        ti, x0 = args
        h = h5py.File(RangeFile(NREL_URL, block=8 << 20), "r")
        return x0, h["velocity"][ti, x0:x0 + 16]

    for ti in idxs:
        fn = os.path.join(d, f"r00_t{ti:03d}.npy")
        if os.path.exists(fn):
            continue
        u = np.empty((256, 256, 256, 3), np.float32)
        with ThreadPoolExecutor(threads) as ex:
            for x0, a in ex.map(slab, [(ti, x) for x in range(0, 256, 16)]):
                u[x0:x0 + 16] = a
        np.save(fn, np.ascontiguousarray(np.moveaxis(u, -1, 0)))
        print("nrel", ti, flush=True)
    return sorted(glob.glob(os.path.join(d, "r00_t*.npy")))


def analyse_fields(files, nu, cache):
    from . import study
    recs = []
    for fn in files:
        cj = os.path.join(cache, os.path.basename(fn).replace(".npy", ".rec.json"))
        if os.path.exists(cj):
            recs.append(json.load(open(cj)))
            continue
        u = np.load(fn)
        r = study.field_record(u, nu)
        os.makedirs(cache, exist_ok=True)
        json.dump(r, open(cj, "w"))
        recs.append(r)
        print("analysed", fn, flush=True)
    return recs


def quick(out):
    from .dns import Box
    from . import study, sabra
    os.makedirs(out, exist_ok=True)
    b = Box(32, 0.02, 0.1)
    dt = 0.01
    for _ in range(60):
        um = b.step(dt)
        dt = min(0.4 * (2 * np.pi / 32) / um, 0.05)
    s = b.stats()
    assert np.isfinite(s["E"]) and s["E"] > 0
    rec = study.field_record(b.velocity(), b.nu, n_lines=8)
    c = study.combine([rec, rec], fit_lo_eta=1, fit_hi_L=3)
    k, r, meta = sabra.run(nshell=14, nu=1e-3, t_spin=5, t_run=40, samples=20000)
    sr = study.sabra_record(k, r)
    res = dict(dns=dict(Re_lam=s["Re_lam"], zeta_L=c["zeta_L"]), sabra=dict(zeta=sr["zeta"]))
    json.dump(res, open(os.path.join(out, "quick.json"), "w"), indent=1)
    print(json.dumps(res))
    return res


def _sabra_all(work):
    from . import study
    cj = os.path.join(work, "sabra_results.json")
    if os.path.exists(cj):
        return json.load(open(cj))
    from . import sabra
    d = os.path.join(work, "sabra")
    os.makedirs(d, exist_ok=True)
    grid = [(3e-1, 10, 3000), (1e-1, 10, 3000), (3e-2, 12, 3000), (1e-2, 12, 3000), (3e-3, 13, 2000), (1e-3, 14, 2000),
            (3e-4, 15, 2000), (1e-4, 16, 2000), (3e-5, 17, 1500), (1e-5, 19, 1500), (1e-6, 22, 800), (1e-7, 25, 400),
            (1e-8, 28, 200), (1e-9, 31, 80)]
    out = {}
    for nu, ns, tr in grid:
        tag = f"{nu:.0e}"
        fr = os.path.join(d, f"rec_nu{tag}.npy")
        if not os.path.exists(fr):
            k, rec, meta = sabra.run(nshell=ns, nu=nu, t_spin=20, t_run=tr, samples=200000)
            np.save(fr, rec.astype(np.complex64))
            np.save(os.path.join(d, f"k_nu{tag}.npy"), k)
            json.dump(meta, open(os.path.join(d, f"meta_nu{tag}.json"), "w"), default=float)
        k = np.load(os.path.join(d, f"k_nu{tag}.npy"))
        rec = np.load(fr).astype(np.complex128)
        meta = json.load(open(os.path.join(d, f"meta_nu{tag}.json")))
        r = _sabra_one(k, rec)
        r["meta"] = meta
        out[tag] = r
        print("sabra", tag, flush=True)
    json.dump(out, open(cj, "w"))
    return out


def _sabra_one(k, rec):
    """Exponents where an inertial range exists; dissipation-shell flatness always (the emergence observable)."""
    from . import study, analysis as A
    a2 = np.mean(np.abs(rec) ** 2, 0)
    nd = int(np.argmax(k ** 2 * a2))
    x = rec[:, nd].real
    F_d = float(np.mean(x ** 4) / np.mean(x ** 2) ** 2)
    # "gradient" analogue: g = sum_n k_n Re(u_n) (a 1D derivative of a shell 'signal')
    g = (k[None, :] * rec.real).sum(1)
    F_g = float(np.mean(g ** 4) / np.mean(g ** 2) ** 2)
    # Reynolds number of the shell model: Re = u_0 / (k_0 nu)
    nu_eff = None
    try:
        r = study.sabra_record(k, rec)
    except Exception:
        r = dict(zeta=None, idx=[], mi=None)
    r.update(F_diss_shell=F_d, F_grad=F_g, n_diss=nd, urms0=float(np.sqrt(a2[0])))
    for key in ("H",):
        r.pop(key, None)
    return r


def full(work, out, figures_only=False):
    from . import study, analysis as A, figs
    os.makedirs(out, exist_ok=True)
    rj = os.path.join(out, "results.json")
    if figures_only:
        res = json.load(open(rj))
        figs.make_all(res, out, work)
        return res
    res = dict(created=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    # datasets
    sets = {}
    nrel = sorted(glob.glob(os.path.join(work, "nrel", "r00_t*.npy")))
    if not nrel:
        nrel = fetch_nrel(work)
    sets["NREL 256^3 (public DNS)"] = (nrel, NREL_NU)
    for tag, pat in (("Own DNS 128^3", "A128/u_N128_*.npy"), ("Own DNS 256^3", "B256/u_N256_*.npy")):
        fs = sorted(glob.glob(os.path.join(work, pat)))
        if fs:
            nu = json.load(open(fs[0].replace(".npy", ".json"))).get("nu") if False else None
            sets[tag] = (fs, {"Own DNS 128^3": 3.2e-3, "Own DNS 256^3": 1.25e-3}[tag])
    res["fields"] = {}
    for tag, (fs, nu) in sets.items():
        recs = analyse_fields(fs, nu, os.path.join(work, "records"))
        c = study.combine(recs)
        for which in ("L", "T"):
            c["fits_" + which] = A.fit_models(A.PS, np.array(c["zeta_" + which]), np.array(c["dzeta_" + which]))
        # pooled extras: geometry, hvg, spectra
        c["geometry"] = {k: dict(linearity=float(np.nanmedian([r["geometry"][k]["linearity"] for r in recs])),
                                 planarity=float(np.nanmedian([r["geometry"][k]["planarity"] for r in recs])),
                                 frac=float(np.mean([r["geometry"][k]["frac"] for r in recs])),
                                 n_struct=float(np.mean([r["geometry"][k]["n_struct"] for r in recs])),
                                 sizes=recs[0]["geometry"][k]["sizes"],
                                 counts=np.mean([r["geometry"][k]["counts"] for r in recs], 0).tolist())
                         for k in recs[0]["geometry"]}
        c["hvg"] = {k: np.sum([r["hvg"][k] for r in recs], 0).tolist() for k in recs[0]["hvg"]}
        c["E"] = np.mean([r["stats"]["E"] for r in recs], 0).tolist()
        c["nu"] = nu
        c["eps"] = float(np.mean([r["stats"]["eps"] for r in recs]))
        c["urms"] = float(np.mean([r["stats"]["urms"] for r in recs]))
        res["fields"][tag] = c
        print(tag, "Re_lam", round(c["Re_lam"], 1), "zeta_L", np.round(c["zeta_L"], 3), flush=True)
    res["sabra"] = _sabra_all(work)
    for tag, s in res["sabra"].items():
        if s.get("zeta") and len(s.get("idx", [])) >= 3:
            s["fits"] = A.fit_models(A.PS, np.array(s["zeta"]), np.maximum(np.array(s["dzeta"]), 0.01))
    ej = os.path.join(work, "emerg_dns.json")
    res["emergence_dns"] = json.load(open(ej)) if os.path.exists(ej) else []
    res["bridge"] = bridge(res)
    # Castaing reference curve for the entropy view
    lam2 = np.geomspace(1e-3, 1.0, 40)
    res["castaing"] = [A.castaing_kl(l) for l in lam2]
    json.dump(res, open(rj, "w"))
    figs.make_all(res, out, work)
    return res


def bridge(res):
    """Gradient-flatness growth predicted from inertial exponents (multifractal bridge) vs measured."""
    from . import analysis as A
    from .figs import chi_pred
    s = res["sabra"]
    tags = [t for t in s if float(t) <= 1e-3]
    nu = np.array([float(t) for t in tags])
    Fg = np.array([s[t]["F_grad"] for t in tags])
    X = np.log(1 / nu)
    Y = np.log(Fg)
    sl, ic = np.polyfit(X, Y, 1)
    # jackknife error of the slope
    js = [np.polyfit(np.delete(X, i), np.delete(Y, i), 1)[0] for i in range(len(X))]
    err = float(np.sqrt((len(X) - 1) / len(X) * np.sum((np.array(js) - np.mean(js)) ** 2)))
    out = dict(sabra_slope=float(sl), sabra_slope_err=err, sabra_pred={}, dns_pred={})
    z = np.array(s["1e-09"]["zeta"])
    fits = A.fit_models(A.PS, z, np.full(8, 0.01))
    for name in ("K62 log-normal", "She-Leveque", "log-Poisson (beta, C free)", "p-model"):
        f, _ = A.MODELS[name]
        par = fits[name]["params"]
        out["sabra_pred"][name] = float(chi_pred(lambda p: f(p, *par)))
    # DNS: F ~ Re^chi = Re_lambda^(2 chi), from the NREL longitudinal exponents
    c = res["fields"].get("NREL 256^3 (public DNS)")
    if c:
        for name in ("K62 log-normal", "She-Leveque", "log-Poisson (beta, C free)", "p-model"):
            f, _ = A.MODELS[name]
            par = c["fits_L"][name]["params"]
            out["dns_pred"][name] = float(2 * chi_pred(lambda p: f(p, *par)))
    em = res.get("emergence_dns", [])
    if em:
        R = np.array([e["Re_lam"] for e in em])
        F4 = np.array([e["M"]["4"] for e in em])
        o = np.argsort(R)
        R, F4 = R[o], F4[o]
        cross = None
        for i in range(len(R) - 1):
            if F4[i] < 3 <= F4[i + 1]:
                cross = float(np.exp(np.interp(3, F4[i:i + 2], np.log(R[i:i + 2]))))
        out["dns_onset"] = cross
        hi = R >= 15
        allR = list(R[hi]) + [res["fields"][t]["Re_lam"] for t in res["fields"]]
        allF = list(F4[hi]) + [res["fields"][t]["grad"]["4"] for t in res["fields"]]
        if len(allR) >= 3:
            out["dns_slope"] = float(np.polyfit(np.log(allR), np.log(allF), 1)[0])
    return out
