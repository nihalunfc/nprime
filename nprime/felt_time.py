"""Study FT: does felt duration track the time count N_T?

Registered in docs/research/FELT_TIME_PREREG.md. Usage:
    python -m nprime.felt_time --d1 PATH_TO_self-paced-viewing-compresses-time \
        --d2 PATH_TO_working_memory_reproduction --out docs/results/FT_felt_time.json
Data are not stored in this repository; clone the two public repositories first.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
try:  # optional extra: pip install -e .[felt]
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None
from scipy import stats

RNG = np.random.default_rng(20261214)


def entropy_count(durs):
    p = np.asarray(durs, float)
    p = p / p.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def load_d1(root, excluded=False):
    f = "behavioral_trial_level_excluded.csv" if excluded else "behavioral_trial_level.csv"
    d = pd.read_csv(os.path.join(root, "data/group", f))
    d = d[d.phase == "time_estimation"].copy()
    d["sub"] = d["sub"].astype(int)
    d["E"] = d.estimated_duration_s.astype(float)
    d["T"] = d.actual_duration_s.astype(float)
    d["Npic"] = [1.0 if st == "constant" else entropy_count(json.loads(x))
                 for st, x in zip(d.session_type, d.per_picture_durations.str.strip('"'))]
    d["R"] = d.recognition_correct.astype(str).str.lower().eq("true").astype(float)
    d = d[(d.E > 0) & (d["T"] > 0)]
    d["lnE"], d["lnT"], d["lnN"] = np.log(d.E), np.log(d["T"]), np.log(d.Npic)
    return d


def fixations(root):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "data/et_summaries/sub-*_et_summary.csv"))):
        s = pd.read_csv(f, dtype={"subject": str})
        for _, r in s.iterrows():
            rows.append(dict(sub=int(r.subject), cond=r.block_type, nfix=float(r.n_fix),
                             dur=float(r.duration_s)))
    return pd.DataFrame(rows)


def triplets(d):
    w = d.pivot_table(index=["sub", "rep", "n_pictures"], columns="session_type",
                      values=["lnE", "lnN", "lnT"], aggfunc="first").dropna()
    return w


def one_sided_t(x, greater=True):
    t, p = stats.ttest_1samp(x, 0.0)
    p1 = p / 2 if (t > 0) == greater else 1 - p / 2
    return float(t), float(p1)


def spearman_one_sided(x, y):
    r, p = stats.spearmanr(x, y)
    return float(r), float(p / 2 if r > 0 else 1 - p / 2)


def mixed(d, cond):
    import statsmodels.formula.api as smf
    s = d[d.session_type == cond]
    m = smf.mixedlm("lnE ~ lnT + lnN", s, groups=s["sub"]).fit(reml=True)
    b, se = float(m.params["lnN"]), float(m.bse["lnN"])
    z = b / se
    # within-participant collinearity
    cs = []
    for _, g in s.groupby("sub"):
        if g.lnT.std() > 0 and g.lnN.std() > 0:
            cs.append(np.corrcoef(g.lnT, g.lnN)[0, 1])
    # permutation: shuffle lnN within participant
    null = []
    for _ in range(1000):
        t = s.copy()
        t["lnN"] = t.groupby("sub")["lnN"].transform(lambda v: RNG.permutation(v.values))
        try:
            null.append(float(smf.mixedlm("lnE ~ lnT + lnN", t, groups=t["sub"]).fit(reml=True).params["lnN"]))
        except Exception:
            pass
    null = np.array(null)
    return dict(beta_N=b, se=se, z=z, p_one_sided=float(1 - stats.norm.cdf(z)),
                beta_T=float(m.params["lnT"]), n_blocks=int(len(s)),
                within_corr_lnT_lnN_median=float(np.median(cs)), within_corr_max=float(np.max(cs)),
                perm_p=float((np.sum(null >= b) + 1) / (len(null) + 1)), perm_n=int(len(null)))


def study_d1(root, excluded=False):
    d = load_d1(root, excluded)
    w = triplets(d)
    out = {"n_participants": int(d["sub"].nunique()), "n_blocks": int(len(d))}
    # H1: passive vs constant
    c = pd.DataFrame({"pc": w[("lnE", "passive")] - w[("lnE", "constant")],
                      "ac": w[("lnE", "active")] - w[("lnE", "constant")],
                      "ap": w[("lnE", "active")] - w[("lnE", "passive")]})
    ps = c.groupby(level="sub").mean()
    t, p = one_sided_t(ps.pc)
    out["H1"] = dict(mean_ln_ratio=float(ps.pc.mean()), ratio=float(np.exp(ps.pc.mean())), t=t,
                     p_one_sided=p, frac_positive=float((ps.pc > 0).mean()),
                     verdict="works" if (p < 0.05 and (ps.pc > 0).mean() >= 0.6) else "fails")
    t, p = one_sided_t(ps.ac)
    out["H1b"] = dict(mean_ln_ratio=float(ps.ac.mean()), ratio=float(np.exp(ps.ac.mean())), t=t,
                      p_one_sided=p, frac_positive=float((ps.ac > 0).mean()))
    # H2
    h2 = {c: mixed(d, c) for c in ("passive", "active")}
    lim = any(v["within_corr_max"] > 0.95 for v in h2.values())
    ok = all(v["p_one_sided"] < 0.05 and v["beta_N"] > 0 for v in h2.values())
    h2["verdict"] = "limit" if lim else ("works" if ok else
                                         ("partial" if any(v["p_one_sided"] < 0.05 for v in h2.values() if isinstance(v, dict)) else "fails"))
    out["H2"] = h2
    # H3
    t, p2 = stats.ttest_1samp(ps.ap, 0.0)
    out["H3"] = dict(mean_ln_ratio=float(ps.ap.mean()), ratio=float(np.exp(ps.ap.mean())), t=float(t),
                     p_two_sided=float(p2), frac_negative=float((ps.ap < 0).mean()),
                     verdict="works" if p2 >= 0.05 else "fails")
    # H4
    R = d.groupby(["sub", "session_type"]).R.mean().unstack()
    dR = (R.active - R.passive).reindex(ps.index)
    tt, p = stats.ttest_rel(R.active, R.passive)
    h4a_p = float(p / 2 if tt < 0 else 1 - p / 2)
    rb, pb = spearman_one_sided(ps.ap, dR)
    fx = fixations(root)
    F = fx.pivot_table(index="sub", columns="cond", values="nfix")
    dF = np.log(F.active / F.passive).reindex(ps.index)
    ok_idx = dF.notna()
    rc, pc = spearman_one_sided(ps.ap[ok_idx], dF[ok_idx])
    a_ok, b_ok, c_ok = h4a_p < 0.05, pb < 0.05, pc < 0.05
    out["H4"] = dict(R_active=float(R.active.mean()), R_passive=float(R.passive.mean()),
                     R_constant=float(R.constant.mean()) if "constant" in R else None,
                     a_t=float(tt), a_p_one_sided=h4a_p, b_rho=rb, b_p_one_sided=pb,
                     c_rho=rc, c_p_one_sided=pc, c_n=int(ok_idx.sum()),
                     fix_active=float(F.active.mean()), fix_passive=float(F.passive.mean()),
                     fix_constant=float(F.constant.mean()),
                     verdict="works" if (a_ok and (b_ok or c_ok)) else ("partial" if (a_ok or b_ok or c_ok) else "fails"))
    # H5
    lnNp = w[("lnN", "passive")].groupby(level="sub").mean()
    betas = []
    subs = ps.index.values
    for _ in range(5000):
        s = RNG.choice(subs, len(subs), replace=True)
        betas.append(ps.pc.loc[s].mean() / lnNp.loc[s].mean())
    beta = float(ps.pc.mean() / lnNp.mean())
    lo, hi = np.percentile(betas, [2.5, 97.5])
    out["H5"] = dict(beta=beta, ci95=[float(lo), float(hi)], mean_lnN_passive=float(lnNp.mean()),
                     verdict="works" if (lo > 0 and hi < 1) else "fails")
    # Holm
    raw = {"H1": out["H1"]["p_one_sided"], "H2p": h2["passive"]["p_one_sided"],
           "H2a": h2["active"]["p_one_sided"], "H4a": h4a_p, "H4b": pb, "H4c": pc}
    order = sorted(raw, key=raw.get)
    holm, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, raw[k] * (len(order) - i)))
        holm[k] = run
    out["holm"] = holm
    out["per_participant"] = {int(k): dict(pc=float(ps.pc[k]), ac=float(ps.ac[k]), ap=float(ps.ap[k]),
                                           dR=float(dR[k]), dlnF=(None if pd.isna(dF[k]) else float(dF[k])))
                              for k in ps.index}
    return out, d, ps


def post_hoc(d, ps):
    """Analyses not in the pre-registration (labelled post hoc everywhere)."""
    import statsmodels.formula.api as smf
    out = {}
    # PH1: H2 restricted to participants whose within-participant corr(lnT, lnN) <= 0.95
    for cond in ("passive", "active"):
        s = d[d.session_type == cond]
        keep = [k for k, g in s.groupby("sub") if abs(np.corrcoef(g.lnT, g.lnN)[0, 1]) <= 0.95]
        t = s[s["sub"].isin(keep)]
        m = smf.mixedlm("lnE ~ lnT + lnN", t, groups=t["sub"]).fit(reml=True)
        out["PH1_" + cond] = dict(n_participants=len(keep), beta_N=float(m.params["lnN"]),
                                  se=float(m.bse["lnN"]), beta_T=float(m.params["lnT"]))
    # PH2: pooled law across all three conditions: lnE ~ lnT + lnN (constant has lnN = 0)
    m = smf.mixedlm("lnE ~ lnT + lnN", d, groups=d["sub"]).fit(reml=True)
    out["PH2_pooled"] = dict(beta_N=float(m.params["lnN"]), se=float(m.bse["lnN"]),
                             beta_T=float(m.params["lnT"]), se_T=float(m.bse["lnT"]))
    # PH3: estimate ratio by block length (does the constant-block excess grow with clock time?)
    w = d.pivot_table(index=["sub", "rep", "n_pictures"], columns="session_type",
                      values=["lnE", "lnT"], aggfunc="first").dropna()
    pc = w[("lnE", "passive")] - w[("lnE", "constant")]
    lt = w[("lnT", "constant")]
    r, p = stats.spearmanr(lt, pc)
    out["PH3_pc_vs_lnT"] = dict(rho=float(r), p_two_sided=float(p), n=int(len(pc)))
    # PH4: participants' mean estimate ratio E/T by condition
    out["PH4_E_over_T"] = {c: float(np.exp((g.lnE - g.lnT).mean())) for c, g in d.groupby("session_type")}
    return out


def study_d2(root):
    d = pd.read_csv(os.path.join(root, "data/AllValidData.csv"))
    d = d[(d.valid == 1) & (d.repDur > 0)]
    d["lr"] = np.log(d.repDur / d.curDur)
    names = {"Exp1": "baseline (no overlap)", "Exp2": "load during encoding",
             "Exp3": "load during reproduction", "Exp4": "load during both", "Exp5": "both, with gap"}
    res = {}
    for e in sorted(d.Exp.unique()):
        s = d[d.Exp == e]
        per = s.groupby(["NSub", "WMSize"]).lr.mean().unstack()
        slopes = []
        for _, r in per.iterrows():
            x = np.array(per.columns, float)
            ok = r.notna().values
            if ok.sum() >= 2:
                slopes.append(np.polyfit(x[ok], r.values[ok], 1)[0])
        slopes = np.array(slopes)
        t, p = stats.ttest_1samp(slopes, 0)
        res[e] = dict(name=names.get(e, e), n=int(len(slopes)), slope_per_item=float(slopes.mean()), t=float(t), p_two_sided=float(p))
    c1 = res.get("Exp2", {}).get("slope_per_item", 0) < 0 and res.get("Exp3", {}).get("slope_per_item", 0) > 0
    res["C1_consistent"] = bool(c1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", required=True)
    ap.add_argument("--d2")
    ap.add_argument("--out", default="docs/results/FT_felt_time.json")
    a = ap.parse_args(argv)
    res = {"study": "FT felt duration vs time count", "prereg": "docs/research/FELT_TIME_PREREG.md"}
    res["D1"], d1, ps = study_d1(a.d1)
    res["D1_post_hoc"] = post_hoc(d1, ps)
    res["D1_sensitivity_N26"] = None
    ex = os.path.join(a.d1, "data/group/behavioral_trial_level_excluded.csv")
    if os.path.exists(ex):
        d_all = pd.concat([load_d1(a.d1), load_d1(a.d1, excluded=True)])
        w = triplets(d_all)
        pc = (w[("lnE", "passive")] - w[("lnE", "constant")]).groupby(level="sub").mean()
        ap_ = (w[("lnE", "active")] - w[("lnE", "passive")]).groupby(level="sub").mean()
        res["D1_sensitivity_N26"] = dict(n=int(len(pc)), H1_ratio=float(np.exp(pc.mean())),
                                         H1_t=float(stats.ttest_1samp(pc, 0)[0]),
                                         H3_ratio=float(np.exp(ap_.mean())),
                                         H3_p=float(stats.ttest_1samp(ap_, 0)[1]))
    if a.d2:
        res["D2"] = study_d2(a.d2)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    s = dict(res["D1"]); s.pop("per_participant")
    print(json.dumps(s, indent=1))
    print(json.dumps(res["D1_post_hoc"], indent=1)); print(json.dumps(res["D1_sensitivity_N26"]))
    if "D2" in res:
        print(json.dumps(res["D2"], indent=1))


if __name__ == "__main__":
    main()
