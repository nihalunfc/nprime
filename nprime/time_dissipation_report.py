"""Collect Study TD outputs into docs/results/TD_time_dissipation.json and make the figures.

    python -m nprime.time_dissipation_report G5DIR WATSONDIR ALLENDIR EEGDIR ENSDIR THEORYJSON OUTJSON FIGDIR
"""
import glob
import json
import os
import sys

import numpy as np

from .time_dissipation_score import fresh_points, points_from, rho, score, score_fresh, within

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2 = "#191919", "#666666"


def load(d):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*.json")))]


def collect(g5dir, wdir, adir, edir, ensdir, theory):
    g5 = json.load(open("docs/results/G5_sleep_time.json"))
    ln = {(s["session"], st): v["lnNT"] for s in g5["sessions"] if s.get("time") for st, v in s["time"].items()}
    pts_g5 = points_from(load(g5dir), ln)
    for p in pts_g5:
        p["dataset"] = p["session"][:6] if p["session"][:6] in ("000061", "001695") else "000458"
    out = dict(study="TD time count vs entropy production", prereg="docs/research/TIME_DISSIPATION_PREREG.md")
    out["g5"] = dict(E1=score(pts_g5, "E1"), E1cv=score(pts_g5, "E1cv"))
    out["g5"]["H6_rate_within"] = within(pts_g5, "rate")
    out["g5"]["H8_E1cv_0.25"] = within(pts_g5, "E1cv_k5_t0.25")
    out["g5_by_dataset"] = {ds: dict(rate=within([p for p in pts_g5 if p["dataset"] == ds], "rate"),
                                     E1cv_025=within([p for p in pts_g5 if p["dataset"] == ds], "E1cv_k5_t0.25"),
                                     E1cv_005=within([p for p in pts_g5 if p["dataset"] == ds], "E1cv_k5_t0.05"),
                                     E1cv_5=within([p for p in pts_g5 if p["dataset"] == ds], "E1cv_k5_t5.0"),
                                     g5sigma=None)
                            for ds in ("000061", "001695", "000458")}
    sig = {(s["session"], st): v["sigma"] for s in g5["sessions"] if s.get("time") for st, v in s["time"].items()}
    for p in pts_g5:
        p["g5_sigma"] = sig[(p["session"], p["state"])]
    for ds in ("000061", "001695", "000458"):
        out["g5_by_dataset"][ds]["g5sigma"] = within([p for p in pts_g5 if p["dataset"] == ds], "g5_sigma")
    sets = {}
    pw = fresh_points(load(wdir))
    sets["watson"] = score_fresh(pw, (0.05, 0.25, 1.0, 5.0), 0.05, 5.0, 0.25)
    pa = fresh_points(load(adir)) if os.path.isdir(adir) else []
    if pa:
        sets["allen"] = score_fresh(pa, (0.05, 0.25, 1.0, 5.0), 0.05, 5.0, 0.25, nrem=("__none__",), wake="low")
    pe = fresh_points(load(edir))
    sets["eeg"] = score_fresh(pe, (0.016, 0.5, 1.0, 5.0), 0.016, 5.0, 0.5, nrem=("N2", "N3"), wake="W", energy="power")
    out["fresh"] = sets
    med = {}
    for nm, pts, keys in (("watson", pw, ("lnNT", "rate", "E1cv_k5_t0.05", "E1cv_k5_t0.25", "E1cv_k5_t5.0")),
                          ("allen", pa, ("lnNT", "rate", "speed", "E1cv_k5_t0.05", "E1cv_k5_t0.25", "E1cv_k5_t5.0")),
                          ("eeg", pe, ("lnNT", "power", "E1cv_k5_t0.016", "E1cv_k5_t0.5", "E1cv_k5_t5.0")),
                          ("g5", pts_g5, ("lnNT", "rate", "E0", "g5_sigma", "E1cv_k5_t0.05", "E1cv_k5_t0.25", "E1cv_k5_t5.0"))):
        med[nm] = {}
        for st in sorted({p["state"] for p in pts}):
            q = [p for p in pts if p["state"] == st]
            med[nm][st] = dict(n=len(q), **{k: float(np.nanmedian([p.get(k, np.nan) for p in q])) for k in keys if any(k in p for p in q)})
    out["state_medians"] = med
    # ensemble count
    ens = load(ensdir)
    agg = {}
    for r in ens:
        for k, v in r.items():
            if isinstance(v, dict):
                agg.setdefault(k, []).append(v["lnNT"])
    out["ensemble_count"] = {k: dict(n=len(v), median=float(np.median(v)), mean=float(np.mean(v)),
                                     positive=int(sum(x > 0 for x in v))) for k, v in agg.items()}
    out["theory"] = json.load(open(theory))
    out["points"] = dict(g5=pts_g5, watson=pw, allen=pa, eeg=pe)
    return out


def figs(res, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(figdir, exist_ok=True)
    # F1 theory
    qt = res["theory"]["quenched_count_vs_ep"]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for i, tc in enumerate((2.0, 10.0, 30.0)):
        q = [x for x in qt if x["tau_c"] == tc]
        ep = [max(x["ep_rate"], 1e-3) for x in q]
        ax.errorbar(ep, [x["lnNT"] for x in q], yerr=[x["lnNT_se"] for x in q], color=PAL[i], marker="o", ms=5,
                    lw=2, capsize=0, label=f"correlation time {tc:g} s")
        for x, e in zip(q, ep):
            if tc == 10.0 and x["period"] != float("inf"):
                ax.annotate(f"{x['period']:g} s", (e, x["lnNT"]), textcoords="offset points", xytext=(4, 4), fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("entropy production (nats/s; 0 drawn at 1e-3)")
    ax.set_ylabel("ln N_T (12 instants of 5 s)")
    ax.set_title("Simulated: circulation raises dissipation,\nfast rhythms erase instants", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "td1_theory.png"), dpi=200)
    fig.savefig(os.path.join(figdir, "td1_theory.pdf"))
    plt.close(fig)
    # F2 within-session agreement per dataset
    rows = []
    gb = res["g5_by_dataset"]
    lab = {"000061": "Rat amygdala-hippocampus sleep", "001695": "Mouse hippocampus sleep", "000458": "Mouse isoflurane"}
    for ds in ("000061", "001695", "000458"):
        d = gb[ds]
        rows.append((lab[ds], d["g5sigma"], d["E1cv_005"], d["E1cv_025"], d["E1cv_5"], d["rate"]))
    W = res["fresh"]["watson"]
    rows.append(("Rat neocortex sleep (fresh)", None, W["within_E1cv_t0.05"], W["within_E1cv_t0.25"], W["within_E1cv_t5.0"], W["H6"]))
    if "allen" in res["fresh"]:
        A = res["fresh"]["allen"]
        rows.append(("Mouse awake arousal (fresh)", None, A["within_E1cv_t0.05"], A["within_E1cv_t0.25"], A["within_E1cv_t5.0"], A["H6"]))
    E = res["fresh"]["eeg"]
    rows.append(("Human sleep EEG (fresh)", None, E["within_E1cv_t0.016"], E["within_E1cv_t0.5"], E["within_E1cv_t5.0"], E["H6"]))
    names = ["G5 estimator", "irreversibility, fast", "irreversibility, ~0.25 s", "irreversibility, 5 s", "firing rate (EEG: power)"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    n = len(rows)
    h = 0.15
    for j, nm in enumerate(names):
        ys, xs = [], []
        for i, r in enumerate(rows):
            w = r[1 + j]
            if w and w["of"]:
                ys.append(i + (j - 2) * h)
                xs.append(100 * w["same"] / w["of"])
        ax.barh(ys, xs, height=h * 0.85, color=PAL[j] if j else "#9c9c9c", label=nm)
    ax.axvline(50, color=INK2, lw=1, ls="--")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of within-session state pairs where ln N_T moves the SAME way")
    ax.set_title("What the time count moves with inside one brain", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.35, -0.16), ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "td2_within.png"), dpi=200)
    fig.savefig(os.path.join(figdir, "td2_within.pdf"))
    plt.close(fig)
    # F3 bias of the G5 estimator: per-stretch real vs shuffled (from bias check) and pooled
    b = res.get("bias_check")
    if b:
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        vals = [b["per_stretch_real"], b["per_stretch_shuffled"], b["pooled_median"]]
        ax.bar(range(3), vals, color=[PAL[0], "#9c9c9c", PAL[1]], width=0.6)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["per 60 s stretch\n(G5)", "same, shuffled\n(no arrow)", "pooled over all\nscored time"], fontsize=8)
        ax.set_ylabel("plug-in irreversibility (nats/bin)")
        ax.set_title("The G5 entropy number was mostly bias", fontsize=9, color=INK)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "td3_bias.png"), dpi=200)
        fig.savefig(os.path.join(figdir, "td3_bias.pdf"))
        plt.close(fig)


def numbers_tex(res, path):
    f = res["fresh"]
    E, A = f["eeg"], f.get("allen")
    b = res.get("bias_check", {})
    fr = lambda w: f"{w['same']}/{w['of']}"
    L = {
        "EEGopp": E["H8"]["opposite"], "EEGof": E["H8"]["of"],
        "EEGwa": fr(E["within_E1cv_t0.016"]), "EEGwb": fr(E["within_E1cv_t0.5"]), "EEGwc": fr(E["within_E1cv_t5.0"]),
        "EEGwd": fr(E["H6"]), "EEGHseven": f"{E['H7']['ok']}/{E['H7']['of']}", "EEGHsix": fr(E["H6"]),
        "BiasReal": f"{b.get('per_stretch_real', 0):.4f}", "BiasShuf": f"{b.get('per_stretch_shuffled', 0):.4f}",
        "BiasAbove": b.get("real_above_shuffled", 0), "BiasPooled": f"{b.get('pooled_median', 0):.4f}",
    }
    if A:
        L.update({"ALopp": A["H8"]["opposite"], "ALof": A["H8"]["of"], "ALn": A["n_sessions"],
                  "ALrate": fr(A["H6"]), "ALwa": fr(A["within_E1cv_t0.05"]), "ALwb": fr(A["within_E1cv_t0.25"]),
                  "ALwc": fr(A["within_E1cv_t5.0"]), "ALwd": fr(A["H6"])})
        L["ALsummary"] = (f"H6 {'passes' if A['H6']['pass_'] else 'fails'} (${fr(A['H6'])}$), "
                          f"H8 {'passes' if A['H8']['pass_'] else 'fails'} (${A['H8']['opposite']}/{A['H8']['of']}$), "
                          f"H1 {'passes' if A['H1'] else 'fails'}, H2 {'passes' if A['H2'] else 'fails'} "
                          f"(DV $\\rho={A['rho_E1_t0.05']['rho']:+.2f}$ at 50\\,ms)")
    g = res["g5"]["E1"]["robust_negative_5s"]
    nrob = sum(f[k]["robust_negative_5s"] for k in f)
    L["VerdictRobust"] = ("contradiction robust (holds on the G5 points and in %d fresh sets)" % nrob if g and nrob >= 2
                          else "mixed (G5 points %s; %d of %d fresh sets)" % ("yes" if g else "no", nrob, len(f)))
    with open(path, "w") as fh:
        for k, v in L.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return L


if __name__ == "__main__":
    a = sys.argv
    res = collect(a[1], a[2], a[3], a[4], a[5], a[6])
    if os.path.exists("docs/results/time_dissipation/bias_check.json"):
        res["bias_check"] = json.load(open("docs/results/time_dissipation/bias_check.json"))
    figs(res, a[8])
    if len(a) > 9:
        print(numbers_tex(res, a[9]))
    with open(a[7], "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("fresh",)}, default=float)[:3000])
