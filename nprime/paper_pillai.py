"""Fill docs/paper/pillai/main.tex from main.tex.in and the study results (results.json of `nprime pillai`)."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys


def fill(results, paper_dir, figs_from=None, minutes=None):
    r = json.load(open(results))
    h2, h3, h4 = r["H2"], r["H3"], r["H4"]
    from scipy import stats
    tested = [x for x in h2["rows"] if x["tested"]]
    chi = sum((x["observed"] - x["expected"]) ** 2 / x["expected"] for x in tested)
    rows = []
    for x in tested:
        star = "" if 0.85 <= x["ratio"] <= 1.15 else "$^\\ast$"
        rows.append(f"$({x['p']},{x['q']})$ & $10^{{{x['bound_log10']:.0f}}}$ & {x['expected']:.1f} & {x['observed']} & "
                    f"{x['ratio']:.3f}{star} & {x['poisson_p']:.2f}\\\\")
    table = ("\\begin{tabular}{@{}lrrrrr@{}}\\toprule\npair & bound & expected & observed & ratio & Poisson $p$\\\\\\midrule\n"
             + "\n".join(rows) + f"\n\\midrule\npooled & & {h2['pooled_expected']:.1f} & {h2['pooled_observed']} & {h2['pooled_ratio']:.3f} & \\\\"
             "\n\\bottomrule\n\\end{tabular}")
    e = r["ext23"] or {"observed": 0, "expected": 0}
    r23 = [x for x in h2["rows"] if (x["p"], x["q"]) == (2, 3)][0]
    o23 = r23["observed"] + e["observed"]
    x23 = r23["expected"] + e["expected"]
    p23 = min(1.0, 2 * min(stats.poisson.cdf(o23, x23), stats.poisson.sf(o23 - 1, x23)))
    occ = [r[k] for k in ("H5", "H5_holdout", "H5_holdout2", "H5_holdout3") if r.get(k)]
    maxz = max(abs(row["observed"] - row["predicted"]) / row["se"] for o in occ for row in o["rows"])
    widez = max(abs(row["observed"] - row["predicted_by_cutoff"].get("151", row["observed"])) / row["se"]
                for o in occ for row in o["rows"] if row.get("predicted_by_cutoff")) if any(row.get("predicted_by_cutoff") for o in occ for row in o["rows"]) else 0
    h5c = r.get("H5_holdout3")
    if h5c:
        zs = [(row["observed"] - row["predicted_rule"]) / row["se"] for row in h5c["rows"]]
        z13 = [(row["observed"] - row["predicted_by_cutoff"]["13"]) / row["se"] for row in h5c["rows"]]
        z31 = [(row["observed"] - row["predicted_by_cutoff"]["31"]) / row["se"] for row in h5c["rows"]]
        zi = [(row["observed"] - row["predicted"]) / row["se"] for row in h5c["rows"]]
        ok = all(abs(z) <= 3 for z in zs)
        hold = (f"In its four bins the rule misses by {', '.join(f'{z:+.1f}' for z in zs)} standard errors, "
                f"so H5$'''$ {'passes' if ok else 'fails'}. For comparison the fixed cutoffs $P=13$ and $P=31$ miss by "
                f"{', '.join(f'{z:+.1f}' for z in z13)} and {', '.join(f'{z:+.1f}' for z in z31)}, and independent placement by "
                f"{', '.join(f'{z:+.1f}' for z in zi)}.")
        holdz = f"{max(abs(z) for z in zs):.1f}"
        outc = "\\textbf{pass}" if ok else "\\textbf{fail}"
    else:
        hold, holdz, outc = "(not run in quick mode)", "--", "--"
    h6 = r.get("H6_window")
    if h6:
        z6 = [x["z_rule"] for x in h6["rows"]]
        zc = {P: [x["z_by_cutoff"][P] for x in h6["rows"]] for P in ("13", "19", "31", "61")}
        zi6 = [x["z_independent"] for x in h6["rows"]]
        ok6 = all(abs(z) <= 3 for z in z6)
        h6text = (f"The rule misses its two bins by {', '.join(f'{z:+.1f}' for z in z6)} standard errors, so H6 "
                  f"{'passes' if ok6 else 'fails'}. Fixed cutoffs at 13 and 19 miss by "
                  f"{', '.join(f'{z:+.1f}' for z in zc['13'])} and {', '.join(f'{z:+.1f}' for z in zc['19'])}; at 31 and 61 by "
                  f"{', '.join(f'{z:+.1f}' for z in zc['31'])} and {', '.join(f'{z:+.1f}' for z in zc['61'])}; independent placement by "
                  f"{', '.join(f'{z:+.1f}' for z in zi6)}.")
        h6z, h6out, h6pairs = f"{max(abs(z) for z in z6):.1f}", ("\\textbf{pass}" if ok6 else "\\textbf{fail}"), f"{h6['n_pairs']:,}".replace(",", "{,}")
    else:
        h6text, h6z, h6out, h6pairs = "(not run in quick mode)", "--", "--", "--"
    rep = {
        "H6TEXT": h6text, "H6Z": h6z, "H6OUT": h6out, "H6PAIRS": h6pairs,
        "H2OBS": str(h2["pooled_observed"]), "H2EXP": f"{h2['pooled_expected']:.1f}", "H2RATIO": f"{h2['pooled_ratio']:.3f}",
        "H2CHI": f"{chi:.1f}", "H2CHIP": f"{stats.chi2.sf(chi, len(tested)):.2f}", "H2KS": f"{h2['ks_uniform_p']:.2f}",
        "H3SLOPE": f"{h3['slope']:.4f}", "H3KS": f"{h3['ks_exp_p']:.3f}", "H3MEAN": f"{h3['mean_umin']:.2f}",
        "E23OBS": str(o23), "E23EXP": f"{x23:.1f}", "E23P": f"{p23:.3f}",
        "H5MAXZ": f"{maxz:.0f}", "WIDEZ": f"{widez:.0f}", "H3HOLDZ": holdz, "HOLDOUT": hold, "H5H3OUT": outc,
        "VOM": f"{r['H5']['top_var_over_mean']:.3f}", "NNONE4": str(r["H1"]["n_no_solution"]),
        "WK": str(h4["closest_k"]), "MINUTES": str(minutes or round(r["seconds"] / 60)), "TABLE": table,
    }
    s = open(os.path.join(paper_dir, "main.tex.in")).read()
    for k, v in rep.items():
        s = s.replace(f"@@{k}@@", v)
    open(os.path.join(paper_dir, "main.tex"), "w").write(s)
    if figs_from:
        os.makedirs(os.path.join(paper_dir, "figs"), exist_ok=True)
        from .pillai_figs import make
        make(r, os.path.join(paper_dir, "figs"), pdf=True)
        for f in os.listdir(os.path.join(paper_dir, "figs")):
            if f.endswith(".png"):
                os.remove(os.path.join(paper_dir, "figs", f))
    return rep


if __name__ == "__main__":
    print({k: v for k, v in fill(sys.argv[1], sys.argv[2], figs_from=True).items() if k != "TABLE"})
