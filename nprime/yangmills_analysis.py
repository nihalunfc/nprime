"""Analysis of the SU(2) lattice runs (study Y1): plaquette, string tension, glueball
gap, continuum ratio, fault map of strong-coupling and perturbative predictions,
deconfinement onset (twin test) and an entropy (mutual-information) view of the gap.

Input: .npz files written by `nprime yangmills` (spec_b*_L*.npz, poly_nt2.npz).
Output: results.json + figures (PNG for the web, PDF for the paper).
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np

from . import yangmills as y

# Teper's 16^4 values at beta=2.5 are 0.1834(26), 0.660(22), 1.028(27); we compare with his
# larger 20^4 lattice. Published values (Wilson action, SU(2)). Teper, hep-th/9812187 (1998), Table 10 etc.;
# Lucini, Teper, Wenger, JHEP 0406:012 (2004), hep-lat/0404008.
TEPER = {  # beta: (a sqrt(sigma), err, a m0++, err, a m2++, err, lattice)
    2.3: (0.3687, 0.0022, 1.216, 0.023, 1.94, 0.08, "10^4"),
    2.4: (0.2660, 0.0021, 0.936, 0.023, 1.520, 0.030, "16^4"),
    2.5: (0.1881, 0.0028, 0.723, 0.023, 1.051, 0.026, "20^4"),
}
CONT = {"0++": (3.78, 0.07, "Lucini-Teper-Wenger 2004"), "2++": (5.45, 0.11, "Lucini-Teper-Wenger 2004"),
        "0++_teper98": (3.74, 0.12, "Teper 1998"), "2++_teper98": (5.62, 0.26, "Teper 1998"),
        "Tc": (0.694, 0.018, "Teper 1998")}
BETAC_NT2 = 1.8800  # Fingberg, Heller, Karsch, Nucl. Phys. B392 (1993) 493
BETAC_NT4 = 2.29895  # same reference
NU_ISING3 = 0.62997  # 3D Ising (conformal bootstrap)
BETA_ISING3, GAMMA_ISING3 = 0.326419, 1.237075


def _plateau(m, dm, tmin=1):
    """First t >= tmin with finite, positive m and dm/m < 0.5; returns (t, m, dm)."""
    for t in range(tmin, len(m)):
        if np.isfinite(m[t]) and m[t] > 0 and np.isfinite(dm[t]) and dm[t] < 0.5 * m[t]:
            return t, float(m[t]), float(dm[t])
    return None, float("nan"), float("nan")


def load_spectrum(paths):
    """Merge independent Markov chains (spec_b*.npz, specB_b*.npz, ...) of one coupling."""
    d = None
    for p in paths:
        z = dict(np.load(p))
        if d is None:
            d = z
            d["chains"] = 1
        else:
            for k in ("plaq", "poly", "ops", "wl"):
                d[k] = np.concatenate([d[k], z[k]])
            d["seconds"] = d["seconds"] + z["seconds"]
            d["chains"] += 1
    return d


def analyse_spectrum(path, Tfit=None):
    d = load_spectrum(path if isinstance(path, list) else [path])
    beta, Ls, Lt = float(d["beta"]), int(d["Ls"]), int(d["Lt"])
    N = len(d["plaq"])
    out = dict(beta=beta, Ls=Ls, Lt=Lt, nmeas=N, nwl=int(len(d["wl"])), seconds=float(d["seconds"]))
    p, dp = y.jackknife(d["plaq"][:, None], lambda m: m)
    out["plaq"] = [float(p[0]), float(dp[0])]
    out["plaq_strong_coupling"] = float(y.strong_coupling_plaq(beta))
    out["poly_abs"] = float(np.abs(d["poly"]).mean())
    # static potential and string tension
    wl = d["wl"]
    Vt, dVt = y.potential(wl)
    out["V_RT"] = np.where(np.isfinite(Vt), Vt, None).tolist()
    out["dV_RT"] = np.where(np.isfinite(dVt), dVt, None).tolist()
    recs = []
    for T in range(2, wl.shape[2] - 1):
        try:
            par, err, V, dV = y.string_tension(wl, T, Rmin=2)
        except Exception:
            continue
        if not np.all(np.isfinite(par)) or not np.all(np.isfinite(err)):
            continue
        recs.append(dict(T=T, V0=float(par[0]), sigma=float(par[1]), e=float(par[2]),
                         dV0=float(err[0]), dsigma=float(err[1]), de=float(err[2])))
    out["cornell_by_T"] = recs
    # plateau rule: smallest T >= 3 whose sigma agrees with sigma(T+1) within one combined error
    best = None
    for r1, r2 in zip(recs, recs[1:]):
        if r1["T"] >= 3 and abs(r1["sigma"] - r2["sigma"]) < math.hypot(r1["dsigma"], r2["dsigma"]):
            best = r1
            break
    if Tfit is not None:
        best = next((r for r in recs if r["T"] == Tfit), best)
    out["cornell"] = best
    if best and best["sigma"] > 0:
        out["a_sqrt_sigma"] = [math.sqrt(best["sigma"]), 0.5 * best["dsigma"] / math.sqrt(best["sigma"])]
    # glueballs
    for kind in ("0++", "E++"):
        prod, single = y.glueball_corr_samples(d["ops"], kind)
        nl = prod.shape[1]
        res = {}
        for name, lv in (("gevp", list(range(nl))), ("best_single", None), ("unsmeared", [0])):
            if lv is None:
                # single operator with the largest normalised C(1)/C(0)
                C = prod.mean(axis=0)
                o = single.mean(axis=0)
                if kind == "0++":
                    C = C - np.outer(o, o)[..., None]
                r = [C[i, i, 1] / C[i, i, 0] for i in range(nl)]
                i = int(np.nanargmax(r))
                sel = [i]
                res["best_level"] = int(d["smear"][i])
            else:
                sel = lv
            pp = prod[:, sel][:, :, sel]
            ss = single[:, sel]
            m, dm = y.gevp_masses(pp, ss, sub=(kind == "0++"))
            res[name] = dict(meff=[None if not np.isfinite(v) else float(v) for v in m],
                             dmeff=[None if not np.isfinite(v) else float(v) for v in dm])
            t, mv, dmv = _plateau(m, dm, tmin=1)
            res[name]["plateau"] = dict(t=t, m=mv, dm=dmv)
            res[name]["upper_bound_t0"] = [float(m[0]), float(dm[0])]
        out[kind] = res
    # entropy view: mutual information between time slices of the best 0++ operator
    out["mi"] = mutual_information(d["ops"], out["0++"]["best_level"], list(d["smear"]))
    return out


def mutual_information(ops, level, smear, kmax=4):
    """Mutual information I(t) between the 0++ operator on slices t' and t'+t, two ways:
    Gaussian (-1/2 ln(1-rho^2)) and a binned plug-in estimate with a shuffle baseline."""
    i = smear.index(level)
    O = ops[:, i].sum(axis=2)  # (N, Lt)
    N, Lt = O.shape
    O = (O - O.mean()) / O.std()
    rng = np.random.default_rng(0)
    res = []
    for t in range(0, min(kmax, Lt // 2) + 1):
        a = O.ravel()
        b = np.roll(O, -t, axis=1).ravel()
        rho = float(np.corrcoef(a, b)[0, 1])
        mig = -0.5 * math.log(max(1e-300, 1 - rho * rho)) if t > 0 else float("inf")
        nb = 16
        qa = np.quantile(a, np.linspace(0, 1, nb + 1)[1:-1])
        ia, ib = np.searchsorted(qa, a), np.searchsorted(qa, b)
        H = np.zeros((nb, nb))
        np.add.at(H, (ia, ib), 1)
        P = H / H.sum()
        pa, pb = P.sum(1), P.sum(0)
        with np.errstate(all="ignore"):
            mib = float(np.nansum(P * np.log(P / np.outer(pa, pb))))
        # shuffle baseline (bias of the plug-in estimator)
        ib2 = rng.permutation(ib)
        H2 = np.zeros((nb, nb))
        np.add.at(H2, (ia, ib2), 1)
        P2 = H2 / H2.sum()
        with np.errstate(all="ignore"):
            bias = float(np.nansum(P2 * np.log(P2 / np.outer(P2.sum(1), P2.sum(0)))))
        res.append(dict(t=t, rho=rho, mi_gauss=None if t == 0 else mig, mi_binned=mib - bias, bias=bias))
    return res


def analyse_polyakov(paths):
    d = {}
    for path in ([paths] if isinstance(paths, str) else paths):
        z = np.load(path)
        for k in z.files:
            d[k] = z[k]
    d = _D(d)
    keys = [k for k in d.files if not k.startswith("pl_")]
    Ls = sorted({int(k.split("_")[0]) for k in keys})
    eps = sorted({float(k.split("_")[1]) for k in keys})
    table = []
    for L in Ls:
        for e in eps:
            k = f"{L}_{e}"
            if k not in d.files:
                continue
            P = d[k]
            a = np.abs(P)
            V = L ** 3
            n = len(P)
            B = 10
            bins = [a[i * n // B:(i + 1) * n // B].mean() for i in range(B)]
            table.append(dict(L=L, eps=e, beta=round(BETAC_NT2 + e, 4), absP=float(a.mean()),
                              dabsP=float(np.std(bins) / math.sqrt(B - 1)),
                              chi=float(V * (np.mean(P ** 2) - a.mean() ** 2)),
                              binder=float(1 - np.mean(P ** 4) / (3 * np.mean(P ** 2) ** 2)),
                              plaq=float(d[f"pl_{k}"].mean())))
    # twin test: smallest L (interpolated in ln L) where <|P|>(bc+e)/<|P|>(bc-e) >= f
    twins = []
    for f in (2.0, 4.0):
        for e in [x for x in eps if x > 0]:
            r = []
            for L in Ls:
                hi = [t for t in table if t["L"] == L and t["eps"] == e]
                lo = [t for t in table if t["L"] == L and t["eps"] == -e]
                if hi and lo:
                    r.append((L, hi[0]["absP"] / lo[0]["absP"]))
            Lstar = None
            for (L1, r1), (L2, r2) in zip(r, r[1:]):
                if r1 < f <= r2:
                    u = (math.log(f) - math.log(r1)) / (math.log(r2) - math.log(r1))
                    Lstar = math.exp(math.log(L1) + u * (math.log(L2) - math.log(L1)))
                    break
            if r and r[0][1] >= f:
                Lstar = float(r[0][0])  # already there at the smallest L (upper bound)
            twins.append(dict(f=f, eps=e, ratios=r, Lstar=Lstar,
                              Nstar=None if Lstar is None else Lstar ** 3))
    fits = {}
    for f in (2.0, 4.0):
        pts = [(t["eps"], t["Nstar"]) for t in twins if t["f"] == f and t["Nstar"]
               and t["Lstar"] > min(Ls)]
        if len(pts) >= 2:
            x = np.log([p[0] for p in pts])
            yv = np.log([p[1] for p in pts])
            if len(pts) >= 3:
                (s, c), cov = np.polyfit(x, yv, 1, cov=True)
                es = float(math.sqrt(cov[0, 0]))
            else:
                s, c = np.polyfit(x, yv, 1)
                es = float("nan")
            fits[str(f)] = dict(exponent=float(-s), err=es, C=float(math.exp(c)), n=len(pts),
                                points=[list(p) for p in pts])
    # beta_c from Binder crossings of successive L
    cross = []
    for L1, L2 in zip(Ls, Ls[1:]):
        b1 = sorted([(t["beta"], t["binder"]) for t in table if t["L"] == L1])
        b2 = sorted([(t["beta"], t["binder"]) for t in table if t["L"] == L2])
        for (x1, u1), (x2, u2), (_, v1), (_, v2) in zip(b1, b1[1:], b2, b2[1:]):
            d1, d2 = u1 - v1, u2 - v2
            if d1 * d2 < 0:
                cross.append(dict(L1=L1, L2=L2, beta=float(x1 + (x2 - x1) * d1 / (d1 - d2))))
    pred = 3 * NU_ISING3
    return dict(table=table, twins=twins, fits=fits, binder_crossings=cross,
                prediction=dict(exponent=pred, two_beta_plus_gamma=2 * BETA_ISING3 + GAMMA_ISING3,
                                note="N* = L*^3 ~ eps^-(d nu); hyperscaling d nu = 2 beta + gamma (3D Ising)"),
                betac_ref=BETAC_NT2)


class _D(dict):
    @property
    def files(self):
        return list(self.keys())


def fault_map(spec):
    """Strong-coupling and two-loop predictions against the measured scale."""
    rows = []
    for s in spec:
        b = s["beta"]
        u = y.strong_coupling_plaq(b)
        sc_sigma = -math.log(u)  # leading strong coupling: a^2 sigma = -ln u
        sc_m0 = -4 * math.log(u)  # leading: 0++ = smallest closed tube of 4 plaquettes
        r = dict(beta=b, sc_a_sqrt_sigma=math.sqrt(sc_sigma), sc_am0=sc_m0, aLambda=y.a_lambda(b))
        if s.get("a_sqrt_sigma"):
            r["sqrt_sigma_over_Lambda"] = s["a_sqrt_sigma"][0] / y.a_lambda(b)
        rows.append(r)
    for b, (asig, dasig, *_rest) in TEPER.items():
        rows.append(dict(beta=b, ref=True, sqrt_sigma_over_Lambda=asig / y.a_lambda(b),
                         d=dasig / y.a_lambda(b)))
    return rows


def continuum(spec):
    out = {}
    for kind in ("0++", "E++"):
        pts = []
        for s in spec:
            if not s.get("a_sqrt_sigma"):
                continue
            pl = s[kind]["gevp"]["plateau"]
            if not np.isfinite(pl["m"]):
                continue
            a, da = s["a_sqrt_sigma"]
            r = pl["m"] / a
            dr = r * math.hypot(pl["dm"] / pl["m"], da / a)
            pts.append(dict(beta=s["beta"], a2sigma=a * a, ratio=r, dratio=dr))
        res = dict(points=pts)
        if len(pts) >= 2:
            x = np.array([p["a2sigma"] for p in pts])
            yv = np.array([p["ratio"] for p in pts])
            w = 1 / np.array([p["dratio"] for p in pts]) ** 2
            if len(pts) >= 3:
                A = np.stack([np.ones_like(x), x], 1)
                cov = np.linalg.inv(A.T @ (A * w[:, None]))
                c = cov @ A.T @ (w * yv)
                res["linear_a2"] = dict(value=float(c[0]), err=float(math.sqrt(cov[0, 0])), slope=float(c[1]))
            m = float((w * yv).sum() / w.sum())
            res["constant"] = dict(value=m, err=float(1 / math.sqrt(w.sum())),
                                   chi2=float((w * (yv - m) ** 2).sum()), n=len(pts))
        # control: the same linear fit applied to Teper's published points at the same couplings
        tp = [(t[0] ** 2, (t[2] if kind == "0++" else t[4]) / t[0],
               ((t[2] if kind == "0++" else t[4]) / t[0]) * math.hypot((t[3] if kind == "0++" else t[5]) / (t[2] if kind == "0++" else t[4]), t[1] / t[0]))
              for t in TEPER.values()]
        x = np.array([p[0] for p in tp]); yv = np.array([p[1] for p in tp]); w = 1 / np.array([p[2] for p in tp]) ** 2
        A = np.stack([np.ones_like(x), x], 1)
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        c = cov @ A.T @ (w * yv)
        res["control_teper_linear_a2"] = dict(value=float(c[0]), err=float(math.sqrt(cov[0, 0])))
        if pts:
            f = min(pts, key=lambda p: p["a2sigma"])
            res["finest"] = dict(beta=f["beta"], value=f["ratio"], err=f["dratio"])
        out[kind] = res
    return out


def main(cache, out):
    os.makedirs(out, exist_ok=True)
    spec = []
    groups = {}
    for p in sorted(glob.glob(os.path.join(cache, "spec*_b*.npz"))):
        groups.setdefault(os.path.basename(p).split("_", 1)[1], []).append(p)
    for key in sorted(groups):
        s = analyse_spectrum(groups[key])
        s["file"] = key
        s["chains"] = len(groups[key])
        ref = TEPER.get(round(s["beta"], 2))
        if ref:
            s["reference"] = dict(a_sqrt_sigma=ref[:2], am0=ref[2:4], am2=ref[4:6], lattice=ref[6],
                                  source="Teper 1998 (hep-th/9812187)")
        spec.append(s)
    res = dict(study="Y1 SU(2) Yang-Mills mass gap", spectrum=spec, continuum=continuum(spec),
               fault_map=fault_map(spec), references=dict(continuum=CONT, teper=TEPER,
                                                          betac_nt2=BETAC_NT2, betac_nt4=BETAC_NT4))
    pp = sorted(glob.glob(os.path.join(cache, "poly_nt2*.npz")))
    if pp:
        res["deconfinement"] = analyse_polyakov(pp)
    pp4 = os.path.join(cache, "poly_nt4.npz")
    if os.path.exists(pp4):
        res["deconfinement_nt4"] = analyse_nt4(pp4, spec)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else o)
    return res


def analyse_nt4(path, spec):
    d = np.load(path)
    rows = []
    for k in d.files:
        if k.startswith("pl_"):
            continue
        L, b = k.split("_")
        P = d[k]
        V = int(L) ** 3
        rows.append(dict(L=int(L), beta=float(b), absP=float(np.abs(P).mean()),
                         chi=float(V * (np.mean(P ** 2) - np.abs(P).mean() ** 2))))
    rows.sort(key=lambda r: (r["L"], r["beta"]))
    Lmax = max(r["L"] for r in rows)
    big = [r for r in rows if r["L"] == Lmax]
    i = int(np.argmax([r["chi"] for r in big]))
    # parabola through the peak and its neighbours
    if 0 < i < len(big) - 1:
        xs = [big[j]["beta"] for j in (i - 1, i, i + 1)]
        ys = [big[j]["chi"] for j in (i - 1, i, i + 1)]
        c = np.polyfit(xs, ys, 2)
        bpk = float(-c[1] / (2 * c[0]))
    else:
        bpk = big[i]["beta"]
    out = dict(rows=rows, beta_peak=bpk, Lmax=Lmax, beta_ref=BETAC_NT4)
    s23 = [s for s in spec if abs(s["beta"] - 2.3) < 1e-6 and s.get("a_sqrt_sigma")]
    if s23:
        a, da = s23[0]["a_sqrt_sigma"]
        # a(beta_c) from a(2.3) via the measured scale; beta_c(Nt=4) ~ 2.299 is within 0.001 of 2.3
        out["Tc_over_sqrt_sigma"] = [1 / (4 * a), da / (4 * a * a)]
    return out


# ---------------------------------------------------------------- figures

PAL = dict(b23="#338ced", b24="#e76624", b25="#00a888", ref="#555555", fail="#eb6263", purple="#8a5cc7")


def figures(res, out, fmt=("png", "pdf")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2,
                         "savefig.bbox": "tight", "legend.frameon": False})
    cols = {2.3: PAL["b23"], 2.4: PAL["b24"], 2.5: PAL["b25"]}
    spec = res["spectrum"]

    def save(fig, name):
        for f in fmt:
            fig.savefig(os.path.join(out, f"{name}.{f}"), dpi=160)
        plt.close(fig)

    # Y1: static potential in units of sqrt(sigma)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    rr = np.linspace(0.25, 3.2, 200)
    for s in spec:
        c = s.get("cornell")
        if not c or not s.get("a_sqrt_sigma"):
            continue
        a = s["a_sqrt_sigma"][0]
        T = c["T"]
        V = np.array([v[T - 1] if v[T - 1] is not None else np.nan for v in s["V_RT"]], float)
        dV = np.array([v[T - 1] if v[T - 1] is not None else np.nan for v in s["dV_RT"]], float)
        R = np.arange(1, len(V) + 1)
        ax.errorbar(R * a, (V - c["V0"]) / a, dV / a, fmt="o", ms=5, color=cols.get(s["beta"]),
                    label=f"β = {s['beta']}  ({s['Ls']}³×{s['Lt']})", capsize=2)
    ax.plot(rr, rr - (math.pi / 12) / rr, color=PAL["ref"], lw=1.5, ls="--",
            label="string: r − π/(12r)  (no fit)")
    ax.set_xlabel("distance  r √σ")
    ax.set_ylabel("[V(r) − V₀] / √σ")
    ax.set_ylim(-2.5, 3.5)
    ax.legend(fontsize=8)
    ax.set_title("Static quark potential: confinement (linear rise)", fontsize=10)
    save(fig, "y01_potential")

    # Y2: effective masses
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, kind, lab in ((axs[0], "0++", "0⁺⁺ (scalar glueball)"), (axs[1], "E++", "2⁺⁺ (E rep, tensor glueball)")):
        ref = CONT["0++" if kind == "0++" else "2++"]
        ax.axhspan(ref[0] - ref[1], ref[0] + ref[1], color=PAL["ref"], alpha=0.18, lw=0)
        ax.axhline(ref[0], color=PAL["ref"], lw=1, ls="--", label=f"continuum {ref[0]}({int(ref[1]*100)}) [LTW 2004]")
        for k, s in enumerate(spec):
            if not s.get("a_sqrt_sigma"):
                continue
            a = s["a_sqrt_sigma"][0]
            m = np.array([np.nan if v is None else v for v in s[kind]["gevp"]["meff"]], float)
            dm = np.array([np.nan if v is None else v for v in s[kind]["gevp"]["dmeff"]], float)
            t = np.arange(len(m)) + 0.5 + 0.06 * (k - 1)
            ok = np.isfinite(m) & np.isfinite(dm) & (dm < 1.0 * np.abs(m) + 1e-9) & (t < 4)
            ax.errorbar(t[ok], m[ok] / a, dm[ok] / a, fmt="o", ms=5, capsize=2, color=cols.get(s["beta"]),
                        label=f"β = {s['beta']}")
        ax.set_xlabel("time separation t (lattice units, point at t+½)")
        ax.set_title(lab, fontsize=10)
        ax.set_ylim(0, 12)
    axs[0].set_ylabel("effective mass  m_eff / √σ")
    axs[0].legend(fontsize=7.5)
    save(fig, "y02_effective_mass")

    # Y3: continuum extrapolation
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for kind, mk, ref in (("0++", "o", CONT["0++"]), ("E++", "s", CONT["2++"])):
        pts = res["continuum"][kind]["points"]
        for p in pts:
            ax.errorbar(p["a2sigma"], p["ratio"], p["dratio"], fmt=mk, ms=6, capsize=2,
                        color=cols.get(p["beta"]))
        ax.errorbar([0], [ref[0]], [ref[1]], fmt="*", ms=11, color=PAL["ref"])
        for b, t in TEPER.items():
            r = (t[2] if kind == "0++" else t[4]) / t[0]
            ax.plot(t[0] ** 2, r, mk, ms=6, mfc="none", color=PAL["ref"])
        lin = res["continuum"][kind].get("linear_a2")
        if lin:
            xx = np.linspace(0, 0.15, 10)
            ax.plot(xx, lin["value"] + lin["slope"] * xx, color=PAL["ref"], lw=1, ls=":")
        ax.text(0.152, ref[0], "2⁺⁺" if kind == "E++" else "0⁺⁺", va="center", fontsize=9)
    ax.set_xlabel("lattice spacing²  a²σ")
    ax.set_ylabel("m / √σ")
    ax.set_xlim(-0.005, 0.165)
    ax.set_title("Mass gap in physical units: filled = this work,\nopen = Teper 1998, star = continuum (LTW 2004)", fontsize=9)
    save(fig, "y03_continuum")

    # Y4: fault map of analytic approaches
    fm = res["fault_map"]
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    bs = np.linspace(1.6, 2.9, 100)
    al = np.array([y.a_lambda(b) for b in bs])
    sc = np.array([math.sqrt(-math.log(y.strong_coupling_plaq(b))) for b in bs])
    ax.semilogy(bs, sc, color=PAL["fail"], lw=1.6, label="strong coupling (leading): a√σ = √(−ln u)")
    meas = [(f["beta"], f["sqrt_sigma_over_Lambda"]) for f in fm if not f.get("ref") and "sqrt_sigma_over_Lambda" in f]
    refs = [(f["beta"], f["sqrt_sigma_over_Lambda"]) for f in fm if f.get("ref")]
    if refs:
        k = refs[-1][1]  # normalise the 2-loop curve to the finest reference point
        ax.semilogy(bs, k * al, color=PAL["purple"], lw=1.6, ls="--", label="2-loop perturbation theory (matched at β=2.5)")
    for s in spec:
        if s.get("a_sqrt_sigma"):
            ax.errorbar(s["beta"], s["a_sqrt_sigma"][0], s["a_sqrt_sigma"][1], fmt="o", ms=6, capsize=2,
                        color=cols.get(s["beta"]))
    ax.plot(list(TEPER), [t[0] for t in TEPER.values()], "o", mfc="none", ms=7, color=PAL["ref"], label="Teper 1998")
    ax.set_xlabel("β = 4/g²")
    ax.set_ylabel("a√σ  (lattice spacing in units of the confinement scale)")
    ax.set_ylim(0.05, 2)
    ax.legend(fontsize=7.5)
    ax.set_title("Where the analytic approaches fail", fontsize=10)
    save(fig, "y04_fault_map")

    # Y5: deconfinement onset
    dc = res.get("deconfinement")
    if dc:
        fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.7))
        Ls = sorted({t["L"] for t in dc["table"]})
        shades = plt.cm.Blues(np.linspace(0.35, 0.95, len(Ls)))
        for L, c in zip(Ls, shades):
            rows = sorted([t for t in dc["table"] if t["L"] == L], key=lambda t: t["beta"])
            axs[0].errorbar([t["beta"] for t in rows], [t["absP"] for t in rows], [t["dabsP"] for t in rows],
                            fmt="o-", ms=4, lw=1.3, color=c, label=f"L = {L}")
        axs[0].axvline(dc["betac_ref"], color=PAL["ref"], ls="--", lw=1)
        axs[0].text(dc["betac_ref"] + 0.005, 0.02, "β_c (Nt=2)", fontsize=8)
        axs[0].set_xlabel("β")
        axs[0].set_ylabel("⟨|Polyakov loop|⟩")
        axs[0].legend(fontsize=7, ncol=2)
        axs[0].set_title("Deconfinement at Nt = 2", fontsize=10)
        for f, mk, c in ((2.0, "o", PAL["b23"]), (4.0, "s", PAL["b24"])):
            pts = [(t["eps"], t["Nstar"]) for t in dc["twins"] if t["f"] == f and t["Nstar"] and t["Lstar"] > min(Ls)]
            if pts:
                axs[1].loglog(*zip(*pts), mk, ms=7, color=c, label=f"twin test, ratio {int(f)}×")
            fit = dc["fits"].get(str(f))
            if fit:
                ee = np.array([0.01, 0.2])
                axs[1].loglog(ee, fit["C"] * ee ** -fit["exponent"], color=c, lw=1,
                              label=f"fit slope −{fit['exponent']:.2f}")
        ee = np.array([0.01, 0.2])
        p = dc["prediction"]["exponent"]
        allN = [t["Nstar"] for t in dc["twins"] if t["Nstar"]]
        if allN:
            ax = axs[1]
            ax.loglog(ee, np.exp(np.mean(np.log(allN))) * (ee / 0.05) ** -p, color=PAL["ref"], ls="--", lw=1,
                      label=f"rule: slope −(2β+γ) = −{p:.2f}")
        axs[1].set_xlabel("distance from critical coupling ε = |β − β_c|")
        axs[1].set_ylabel("onset volume N* = L*³ (sites per slice)")
        axs[1].legend(fontsize=7)
        axs[1].set_title("At what size does deconfinement 'switch on'?", fontsize=10)
        save(fig, "y05_deconfinement")

    # Y6: entropy view
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for s in spec:
        mi = s["mi"]
        t = [r["t"] for r in mi if r["t"] > 0]
        g = [r["mi_gauss"] for r in mi if r["t"] > 0]
        bn = [r["mi_binned"] for r in mi if r["t"] > 0]
        c = cols.get(s["beta"])
        ax.semilogy(t, g, "o-", color=c, ms=5, lw=1.3, label=f"β = {s['beta']}: Gaussian −½ln(1−ρ²)")
        ok = [(a, b) for a, b in zip(t, bn) if b > 0]
        if ok:
            ax.semilogy(*zip(*ok), "x", color=c, ms=7)
        pl = s["0++"]["gevp"]["plateau"]
        if np.isfinite(pl["m"]) and g and g[0]:
            tt = np.array([1, 4])
            ax.semilogy(tt, g[0] * np.exp(-2 * pl["m"] * (tt - 1)), color=c, lw=1, ls=":")
    ax.set_xlabel("time separation t")
    ax.set_ylabel("mutual information between slices (nats)")
    ax.set_title("Entropy view: information decays as e^(−2 m t)\n(dotted = slope set by the measured gap; × = binned estimate)", fontsize=9)
    ax.legend(fontsize=7)
    save(fig, "y06_entropy")


# ---------------------------------------------------------------- paper macros

def _f(x, dx, nd=None):
    """value(error) notation with the error to 2 significant digits."""
    if x is None or dx is None or not np.isfinite(x) or not np.isfinite(dx) or dx <= 0:
        return "--"
    if nd is None:
        nd = max(0, 1 - int(math.floor(math.log10(dx))))
    e = int(round(dx * 10 ** nd))
    return f"{x:.{nd}f}({e})"


def paper_tables(res, out):
    os.makedirs(out, exist_ok=True)
    spec = res["spectrum"]
    L = []
    L.append(r"\begin{tabular}{lcccccccc}")
    L.append(r"\toprule")
    L.append(r"$\beta$ & lattice & $N_{\rm meas}$ & $\langle P\rangle$ & $a\sqrt\sigma$ & $a\sqrt\sigma$ [ref] & $am_{0^{++}}$ & $am_{0^{++}}$ [ref] & $am_{2^{++}}$ (E) \\")
    L.append(r"\midrule")
    for s in spec:
        ref = TEPER.get(round(s["beta"], 2), (None,) * 7)
        a = s.get("a_sqrt_sigma") or [None, None]
        g0 = s["0++"]["gevp"]["plateau"]
        g2 = s["E++"]["gevp"]["plateau"]
        L.append(f"{s['beta']:.1f} & ${s['Ls']}^3\\times{s['Lt']}$ & {s['nmeas']} & {_f(*s['plaq'])} & {_f(*a)} & "
                 f"{_f(ref[0], ref[1])} & {_f(g0['m'], g0['dm'])} & {_f(ref[2], ref[3])} & {_f(g2['m'], g2['dm'])} \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    open(os.path.join(out, "table.tex"), "w").write("\n".join(L) + "\n")
    M = {}
    c0 = res["continuum"]["0++"]
    c2 = res["continuum"]["E++"]
    for nm, c in (("Zero", c0), ("Two", c2)):
        if "constant" in c:
            M[f"cont{nm}Const"] = _f(c["constant"]["value"], c["constant"]["err"])
            M[f"cont{nm}Chi"] = f"{c['constant']['chi2']:.1f}"
        if "linear_a2" in c:
            M[f"cont{nm}Lin"] = _f(c["linear_a2"]["value"], c["linear_a2"]["err"])
        if "control_teper_linear_a2" in c:
            M[f"cont{nm}Ctrl"] = _f(c["control_teper_linear_a2"]["value"], c["control_teper_linear_a2"]["err"])
        if "finest" in c:
            M[f"cont{nm}Fine"] = _f(c["finest"]["value"], c["finest"]["err"])
    for s in spec:
        tag = {2.3: "A", 2.4: "B", 2.5: "C"}.get(round(s["beta"], 2))
        if not tag:
            continue
        if s.get("a_sqrt_sigma"):
            M[f"asig{tag}"] = _f(*s["a_sqrt_sigma"])
        g0 = s["0++"]["gevp"]["plateau"]
        M[f"mzero{tag}"] = _f(g0["m"], g0["dm"])
        M[f"nmeas{tag}"] = str(s["nmeas"])
        M[f"plaq{tag}"] = _f(*s["plaq"])
        mi = s["mi"]
        if len(mi) > 2 and mi[1]["mi_gauss"] and mi[2]["mi_gauss"]:
            M[f"miRate{tag}"] = f"{math.log(mi[1]['mi_gauss'] / mi[2]['mi_gauss']):.2f}"
            M[f"twoM{tag}"] = f"{2 * g0['m']:.2f}" if np.isfinite(g0["m"]) else "--"
    fm = [f for f in res["fault_map"] if not f.get("ref") and "sqrt_sigma_over_Lambda" in f]
    if fm:
        M["lamLo"] = f"{min(f['sqrt_sigma_over_Lambda'] for f in fm):.0f}"
        M["lamHi"] = f"{max(f['sqrt_sigma_over_Lambda'] for f in fm):.0f}"
    for f in res["fault_map"]:
        if not f.get("ref") and abs(f["beta"] - 2.4) < 1e-6:
            M["scAsigB"] = f"{f['sc_a_sqrt_sigma']:.2f}"
            M["scMzeroB"] = f"{f['sc_am0']:.2f}"
    M["twoloopRatio"] = f"{y.a_lambda(2.5) / y.a_lambda(2.4):.3f}"
    M["refRatio"] = f"{TEPER[2.5][0] / TEPER[2.4][0]:.3f}"
    a24 = [s["a_sqrt_sigma"] for s in spec if abs(s["beta"] - 2.4) < 1e-6 and s.get("a_sqrt_sigma")]
    a25 = [s["a_sqrt_sigma"] for s in spec if abs(s["beta"] - 2.5) < 1e-6 and s.get("a_sqrt_sigma")]
    if a24 and a25:
        r = a25[0][0] / a24[0][0]
        M["ourRatio"] = _f(r, r * math.hypot(a25[0][1] / a25[0][0], a24[0][1] / a24[0][0]))
    dc = res.get("deconfinement")
    if dc:
        for k, v in dc["fits"].items():
            nm = "Two" if k == "2.0" else "Four"
            M[f"twin{nm}"] = _f(v["exponent"], v["err"]) if np.isfinite(v.get("err", np.nan)) else f"{v['exponent']:.2f}"
            M[f"twin{nm}N"] = str(v["n"])
        M["twinPred"] = f"{dc['prediction']['exponent']:.3f}"
        M["Lmax"] = str(max(t["L"] for t in dc["table"]))
    d4 = res.get("deconfinement_nt4")
    if d4:
        M["betaPeakFour"] = f"{d4['beta_peak']:.3f}"
        if "Tc_over_sqrt_sigma" in d4:
            M["Tc"] = _f(*d4["Tc_over_sqrt_sigma"])
    with open(os.path.join(out, "numbers.tex"), "w") as fh:
        for k, v in M.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return M
