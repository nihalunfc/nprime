"""Study T2: Kolmogorov intermittency tested on data. Per-field analysis + aggregation.

Pipeline:
  field_record(u, nu)    -> everything measured on one 3D snapshot (json-able)
  combine(records)       -> pooled structure functions, ESS exponents with snapshot bootstrap
  sabra_record(k, rec)   -> the same quantities for a Sabra shell-model record
"""
from __future__ import annotations

import numpy as np

from . import analysis as A


def field_record(u, nu, n_lines=192, seed=0):
    u = (u - u.mean(axis=(1, 2, 3), keepdims=True)).astype(np.float32)
    st = A.flow_stats(u, nu)
    inc = A.increments(u)
    gr = A.gradients(u)
    rec = dict(stats=st, r=inc["r"].tolist(), SL=inc["SL"].tolist(), ST=inc["ST"].tolist(), S3=inc["S3"].tolist(),
               H=inc["H"].tolist(), grad_moments=gr["moments"])
    # geometry: box-counting dimension + shape of the most intense dissipation / enstrophy sets
    geo = {}
    for name, fld in (("eps", gr["eps_over_nu"]), ("enst", gr["enst"])):
        m = fld.mean()
        for thr in (4, 8, 16):
            mask = fld > thr * m
            s, c = A.box_dimension(mask)
            ev = A.shape_eigs(mask)
            if len(ev):
                lin = float(np.median(1 - ev[:, 1] / ev[:, 0]))  # 1 = line-like
                pla = float(np.median(1 - ev[:, 2] / ev[:, 1]))  # 1 = sheet-like (given not a line)
            else:
                lin = pla = float("nan")
            geo[f"{name}>{thr}"] = dict(sizes=s.tolist(), counts=c.tolist(), frac=float(mask.mean()),
                                        n_struct=int(len(ev)), linearity=lin, planarity=pla)
    rec["geometry"] = geo
    # network: horizontal visibility graph of 1D cuts of u_x and of local dissipation, vs phase surrogates
    rng = np.random.default_rng(seed)
    N = u.shape[1]
    kmax = 40
    deg = {"u": np.zeros(kmax), "u_sur": np.zeros(kmax), "eps": np.zeros(kmax), "eps_sur": np.zeros(kmax)}
    for _ in range(n_lines):
        j, k = rng.integers(0, N, 2)
        d = rng.integers(0, 3)
        if d == 0:
            line_u, line_e = u[0][:, j, k], gr["eps_over_nu"][:, j, k]
        elif d == 1:
            line_u, line_e = u[1][j, :, k], gr["eps_over_nu"][j, :, k]
        else:
            line_u, line_e = u[2][j, k, :], gr["eps_over_nu"][j, k, :]
        for key, x in (("u", line_u), ("eps", np.log(line_e))):
            x = np.asarray(x, float) + 1e-9 * rng.standard_normal(N)
            deg[key] += np.bincount(np.minimum(A.hvg_degrees(x), kmax - 1), minlength=kmax)
            deg[key + "_sur"] += np.bincount(np.minimum(A.hvg_degrees(A.phase_surrogate(x, rng)), kmax - 1), minlength=kmax)
    rec["hvg"] = {k: v.tolist() for k, v in deg.items()}
    return rec


def combine(records, fit_lo_eta=None, fit_hi_L=None):
    """Pool snapshots; ESS exponents per snapshot for a bootstrap error."""
    r = np.array(records[0]["r"])
    SL = np.mean([x["SL"] for x in records], 0)
    ST = np.mean([x["ST"] for x in records], 0)
    S3 = np.mean([x["S3"] for x in records], 0)
    H = np.sum([x["H"] for x in records], 0)
    st = records[0]["stats"]
    dx, eta, L = st["dx"], np.mean([x["stats"]["eta"] for x in records]), np.mean([x["stats"]["L"] for x in records])
    rr = r * dx
    lo = 10 * eta if fit_lo_eta is None else fit_lo_eta * eta
    hi = 0.8 * L if fit_hi_L is None else fit_hi_L * L
    idx = np.where((rr >= lo) & (rr <= hi))[0]
    if len(idx) < 3:
        idx = np.arange(2, min(len(r), 8))
    zs = np.array([A.ess_exponents(np.array(x["SL"]), idx=idx) for x in records])
    zt = np.array([A.ess_exponents(np.array(x["ST"]), idx=idx) for x in records])
    z = A.ess_exponents(SL, idx=idx)
    ztr = A.ess_exponents(ST, idx=idx)
    dz = zs.std(0) / np.sqrt(len(records)) if len(records) > 1 else np.full(len(z), 0.02)
    # 4/5 law check: -S3 / (4/5 eps r)
    eps = np.mean([x["stats"]["eps"] for x in records])
    four5 = (-S3 / (0.8 * eps * rr)).tolist()
    kl, deficit = A.kl_from_gauss(H)
    F = A.flatness_from_hist(H)
    return dict(r=r.tolist(), rr=rr.tolist(), fit_idx=idx.tolist(), SL=SL.tolist(), ST=ST.tolist(), S3=S3.tolist(),
                zeta_L=z.tolist(), dzeta_L=np.maximum(dz, 0.005).tolist(), zeta_T=ztr.tolist(),
                dzeta_T=np.maximum(zt.std(0) / np.sqrt(max(1, len(records))), 0.005).tolist(),
                four_fifths=four5, KL=kl.tolist(), deficit=deficit.tolist(), F=F.tolist(),
                Re_lam=float(np.mean([x["stats"]["Re_lam"] for x in records])), eta=float(eta), L=float(L),
                kmax_eta=float(np.mean([x["stats"]["kmax_eta"] for x in records])),
                grad={str(k): float(np.mean([x["grad_moments"][k] for x in records])) for k in records[0]["grad_moments"]},
                n=len(records))


def sabra_record(k, rec, ps=A.PS, lo=3, hi=None):
    """Flux-based exponents with batch-mean errors, KL of normalised Re(u_n), multiplier mutual information."""
    from . import sabra
    nb = 10
    m = rec.shape[0] // nb
    Ss = [sabra.flux_moments(k, rec[i * m:(i + 1) * m], ps) for i in range(nb)]
    S = np.mean(Ss, 0)
    # inertial range: shells where S3 (flux) is within 15% of its plateau and above the dissipative falloff
    n = len(k)
    hi = hi if hi is not None else n - 1
    flux = S[2]
    plateau = np.median(flux[lo: max(lo + 3, hi // 2)])
    ok = [i for i in range(lo, n - 2) if abs(flux[i] / plateau - 1) < 0.15]
    idx = np.array(ok)
    if len(idx) < 3:
        raise ValueError("no inertial range")
    def zeta(Sx):
        return np.array([ps[i] / 3 - np.polyfit(np.log(k[idx]), np.log(Sx[i, idx]), 1)[0] for i in range(len(ps))])
    z = zeta(S)
    zb = np.array([zeta(s) for s in Ss])
    # PDFs of Re(u_n)/sigma per shell -> KL, flatness
    H = np.array([np.histogram(rec[:, i].real / rec[:, i].real.std(), A.EDGES)[0] for i in range(n)])
    kl, deficit = A.kl_from_gauss(H)
    F = A.flatness_from_hist(H)
    mi = A.multiplier_info(np.abs(rec[:, idx[0]: idx[-1] + 1]))
    return dict(k=k.tolist(), S=S.tolist(), idx=idx.tolist(), zeta=z.tolist(), dzeta=(zb.std(0) / np.sqrt(nb)).tolist(),
                KL=kl.tolist(), deficit=deficit.tolist(), F=F.tolist(), H=H.tolist(), mi=mi.tolist())
