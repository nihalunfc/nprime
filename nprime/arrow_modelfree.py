"""Study AF: the arrow-of-time floor on real data with model-free estimators.

Theorem (Roldan et al., PRL 115, 250602 (2015); Lean EntropyTime.arrow_floor): any test that tells a
film from its reversal with accuracy a needs Sigma >= (2a-1) ln(a/(1-a)) nats. Earlier checks on the
colloid (study PC1) used a fitted AR(1) model for both the test and Sigma. Here nothing is fitted:
  * the test is the sign of the net winding of the particle over a window of L steps (a reversed
    film winds the other way), and, second, a sector-Markov log-ratio trained on the other half;
  * Sigma is bounded from BELOW without a model, by (i) the TUR applied to the winding current,
    Sigma_L >= 2 <dtheta_L>^2 / Var(dtheta_L), and (ii) the KL rate of 8-sector transitions
    (coarse-graining can only lower entropy production).
If either lower bound already exceeds the floor at the measured accuracy, the floor holds on the data
with no model at all. Equilibrium traps (harmonic, double well) are the nulls: accuracy should be 1/2.
Data: Argun et al. 2020 (DeepCalib, GitHub), as in PC1.
Run: python -m nprime.arrow_modelfree --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from nprime.physclocks import load_mat


def floor(a):
    a = min(max(a, 0.5), 1 - 1e-12)
    return (2 * a - 1) * math.log(a / (1 - a))


def wilson_lower(a, n, z=1.645):
    """One-sided 95% lower confidence bound of an accuracy a measured on n windows."""
    if n <= 0:
        return 0.5
    c = a + z * z / (2 * n); r = z * math.sqrt(a * (1 - a) / n + z * z / (4 * n * n))
    return max(0.5, (c - r) / (1 + z * z / n))


def windows(z, L):
    m = (len(z) - 1) // L
    return z[L:m * L + 1:L] - z[0:(m - 1) * L + 1:L]


def sector_llr(r, nsec=8):
    ang = np.arctan2(r[:, 1], r[:, 0])
    sec = np.floor((ang + math.pi) / (2 * math.pi) * nsec).astype(int) % nsec
    n = len(sec); h = n // 2
    out = []
    for tr, ev in ((slice(0, h), slice(h, n)), (slice(h, n), slice(0, h))):
        s_tr, s_ev = sec[tr], sec[ev]
        P = np.ones((nsec, nsec)); np.add.at(P, (s_tr[:-1], s_tr[1:]), 1.0)
        Lr = np.log(P) - np.log(P.T)
        out.append(Lr[s_ev[:-1], s_ev[1:]])
    return np.concatenate(out)


def analyse(r, label, Ls):
    r = r - r.mean(0)
    th = np.unwrap(np.arctan2(r[:, 1], r[:, 0]))
    llr = sector_llr(r)
    sig_sector = float(llr.mean())
    cs = np.concatenate([[0.0], np.cumsum(llr)])
    rows = []
    for L in Ls:
        d = windows(th, L)
        if len(d) < 30:
            continue
        sgn = 1.0 if d.mean() >= 0 else -1.0
        acc_w = float(np.mean(sgn * d > 0) + 0.5 * np.mean(d == 0))
        lam = windows(cs, L)
        acc_s = float(np.mean(lam > 0) + 0.5 * np.mean(lam == 0))
        tur = float(2 * d.mean() ** 2 / d.var()) if d.var() > 0 else float("inf")
        best_lb = max(tur, sig_sector * L)
        rows.append(dict(L=int(L), windows=int(len(d)),
                         acc_winding=acc_w, acc_sector=acc_s,
                         floor_winding=floor(wilson_lower(acc_w, len(d))), floor_sector=floor(wilson_lower(acc_s, len(lam))),
                         floor_winding_point=floor(acc_w),
                         Sigma_lb_TUR=tur, Sigma_lb_sector=sig_sector * L, Sigma_lb_best=best_lb,
                         floor_holds_modelfree=bool(best_lb >= max(floor(acc_w), floor(acc_s)))))
    a90 = [x for x in rows if x["acc_winding"] >= 0.9]
    return dict(label=label, n=int(len(r)), sigma_sector_per_step=sig_sector, rows=rows,
                first_L_90pct_winding=(a90[0]["L"] if a90 else None),
                Sigma_lb_at_90=(a90[0]["Sigma_lb_best"] if a90 else None),
                all_rows_hold=bool(all(x["floor_holds_modelfree"] for x in rows)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    Ls = [2 ** k for k in range(0, 16)]
    R = {"study": "AF", "floor_at_90pct": floor(0.9)}
    d3 = load_mat(3)
    R["rotational"] = analyse(np.stack([d3["x"].ravel(), d3["y"].ravel()], 1).astype(float), "rotational trap (NESS)", Ls)
    # nulls: the two 2D double-well traces (equilibrium). 1D traces cannot be used: a delay-plane
    # winding is even under time reversal (reflection + backward traversal), so it is no arrow test.
    nulls = []
    d2 = load_mat(2)
    for j in range(d2["x"].shape[0]):
        r = np.stack([d2["x"][j], d2["y"][j]], 1).astype(float)
        nulls.append(analyse(r, f"double well trace {j + 1} (equilibrium)", Ls))
    R["nulls"] = nulls
    # the floor read backwards: any classifier's accuracy is a model-free LOWER bound on Sigma
    model = 0.07299431602687562      # PC1 cross-fitted AR(1) entropy production per step (sigma_disc)
    R["model_sigma_per_step_PC1"] = model
    R["floor_as_estimator"] = [dict(L=x["L"], floor_bound=max(x["floor_winding"], x["floor_sector"]),
                                    TUR_bound=x["Sigma_lb_TUR"], sector_bound=x["Sigma_lb_sector"],
                                    model_Sigma=model * x["L"],
                                    best=("floor" if max(x["floor_winding"], x["floor_sector"]) >= max(x["Sigma_lb_TUR"], x["Sigma_lb_sector"]) else "TUR/sector"))
                               for x in R["rotational"]["rows"]]
    json.dump(R, open(os.path.join(a.out, "AF_arrow_modelfree.json"), "w"), indent=1, default=float)
    for x in R["floor_as_estimator"]:
        print("est L", x["L"], "floor %.3f TUR %.3f sector %.3f model %.3f" % (x["floor_bound"], x["TUR_bound"], x["sector_bound"], x["model_Sigma"]))
    for blk in [R["rotational"]] + nulls:
        print(blk["label"], blk["first_L_90pct_winding"], blk["Sigma_lb_at_90"], blk["all_rows_hold"])
        for x in blk["rows"][::2]:
            print("  L", x["L"], "acc_w %.3f acc_s %.3f floor %.3f lbTUR %.3f lbSec %.3f" % (x["acc_winding"], x["acc_sector"], max(x["floor_winding"], x["floor_sector"]), x["Sigma_lb_TUR"], x["Sigma_lb_sector"]))


if __name__ == "__main__":
    main()
