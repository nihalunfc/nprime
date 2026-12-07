"""Production and quick runs for study Y1 (SU(2) Yang-Mills). See docs/research/YANG_MILLS.md."""
from __future__ import annotations

import os
import time
from multiprocessing import Pool

import numpy as np

from . import yangmills as y
from . import yangmills_analysis as an

# Production setup used for the published numbers (about 1.5 h on 4 cores).
# Published run: beta=2.3 6000, 2.4 5000, 2.5 13000 measurements (four independent chains of
# 4000/3500/3000/2500 merged by the analysis; files spec*_b2.5_L16x16.npz).
SPECTRUM = [(2.3, 10, 12, 6000), (2.4, 12, 16, 5000), (2.5, 16, 16, 4000)]
NT2_L = [4, 6, 8, 10, 12, 16]
NT2_EPS = [-0.16, -0.08, -0.04, -0.02, 0.0, 0.02, 0.04, 0.08, 0.16]
# plus an extended scan (poly_nt2_ext.npz): eps = +-0.01, 0.03, 0.06, 0.12 for L = 4..16 and
# eps = +-0.01, 0.02, 0.04, 0.08 at L = 20, 1500 measurements each.
NT4 = dict(L=[8, 12, 16], beta=[2.26, 2.28, 2.29, 2.30, 2.31, 2.32, 2.34])


def _log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def _spec(args):
    beta, L, T, ntot, cache, chunk = args
    U, acc = None, None
    for c in range(max(1, ntot // chunk)):
        r = y.run_spectrum(beta, L, T, 300 if c == 0 else 0, min(chunk, ntot), U=U, seed_=11 + c, log=_log,
                           **({} if chunk >= 100 else dict(smear=(0, 2, 4), Tmax=3)))
        U = r.pop("U")
        if acc is None:
            acc = r
        else:
            for k in ("plaq", "poly", "ops", "wl"):
                acc[k] = np.concatenate([acc[k], r[k]])
            acc["seconds"] += r["seconds"]
        np.savez_compressed(os.path.join(cache, f"spec_b{beta}_L{L}x{T}.npz"), **acc)


def _poly(args):
    cache, Ls, eps, ntherm, nmeas = args
    res = {}
    for L in Ls:
        for e in eps:
            r = y.run_polyakov(round(an.BETAC_NT2 + e, 4), L, 2, ntherm, nmeas, n_or=1, seed_=7)
            res[f"{L}_{e}"] = r["P"]
            res[f"pl_{L}_{e}"] = r["plaq"]
        np.savez_compressed(os.path.join(cache, "poly_nt2.npz"), **res)


def _poly4(args):
    cache, Ls, betas, ntherm, nmeas = args
    res = {}
    for L in Ls:
        for b in betas:
            r = y.run_polyakov(b, L, 4, ntherm, nmeas, n_or=2, seed_=5)
            res[f"{L}_{b}"] = r["P"]
            res[f"pl_{L}_{b}"] = r["plaq"]
        np.savez_compressed(os.path.join(cache, "poly_nt4.npz"), **res)


def run_all(cache, out, quick=False, analyse_only=False):
    os.makedirs(cache, exist_ok=True)
    if not analyse_only:
        if quick:
            jobs = [(_spec, (2.4, 4, 6, 40, cache, 40))]
            jobs.append((_poly, (cache, [3, 4], [-0.16, 0.0, 0.16], 30, 60)))
        else:
            jobs = [(_spec, (b, L, T, n, cache, 500)) for b, L, T, n in SPECTRUM]
            jobs.append((_poly, (cache, NT2_L, NT2_EPS, 300, 1500)))
            jobs.append((_poly4, (cache, NT4["L"], NT4["beta"], 200, 800)))
        with Pool(min(4, len(jobs))) as p:
            p.map(_call, jobs)
    os.makedirs(out, exist_ok=True)
    res = an.main(cache, out)
    an.figures(res, out)
    _log(f"wrote {out}/results.json and figures")
    return res


def _call(job):
    f, a = job
    return f(a)
