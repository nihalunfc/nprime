"""Write numbers.tex and the figures for the CE1 paper (docs/paper/cern-collisions) from the
results JSON: `python -m nprime.paper_cern_collisions RESULTS.json PAPER_DIR`."""
from __future__ import annotations

import json
import os
import sys


def fmt(x, d=2):
    if x is None:
        return "--"
    return f"{x:.{d}f}"


def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return rf"\ensuremath{{{m}\times10^{{{int(e)}}}}}"


def numbers(R):
    th = R["theory"]; ss = R["E_small_systems"]["systems"]; t1 = R["T1_time_count"]; t2 = R["T2_entropy_energy"]
    t3 = R["T3_cp_arrow"]; lh = R.get("T3_lhcb", {}); p4 = R["T4_pdg"]; en = R["T4_ensemble"]; st = R["E_strangeness_pp"]
    on = R.get("E1_onset") or {}; dd = R.get("T4_decay_data", {}); tr = R.get("T2_tracklets", {}); ao = R.get("ao2d", {})
    pat = R.get("T5_patterns", {})
    N = {
        "chiOnset": fmt(th["flow_onset_chi2"]), "CatOne": fmt(th["flow_C_at_chi2_1"]), "chiArrow": fmt(th["flow_arrow_chi2"]),
        "bitNT": fmt(th["bit_clock"]["N_T"], 3), "bitI": fmt(th["bit_clock"]["I_nats"], 4), "bitT": fmt(th["bit_clock"]["T_star_lifetimes"]),
        "ppCmax": fmt(ss["pp 13 TeV"]["C_max"], 3), "pPbCmax": fmt(ss["p-Pb 5.02 TeV"]["C_max"], 3),
        "PbPbCross": fmt(ss["Pb-Pb 5.02 TeV"]["N_cross_1nat"], 0), "XeXeCross": fmt(ss["Xe-Xe 5.44 TeV"]["N_cross_1nat"], 0),
        "PbPbCmax": fmt(ss["Pb-Pb 5.02 TeV"]["C_max"], 1),
        "strDmax": fmt(st["D_max_measured"], 3), "strCross": fmt(st["dNdeta_cross_1nat_extrapolated"], 0), "strPow": fmt(st["KL_power"], 2),
        "Tbeta": fmt(t1["beta"], 2), "Ttau": fmt(t1["tau_vs_dNdeta_exponent"], 2),
        "NplCentral": fmt(t1["rows"][0]["N_planck"], 1), "NplPeriph": fmt(t1["rows"][-1]["N_planck"], 1),
        "tauCentral": fmt(t1["rows"][0]["tau_f_fm"], 1), "Scentral": f"{t1['rows'][0]['S_per_unit_eta']:,.0f}".replace(",", "{,}"),
        "NmlCentral": sci(t1["rows"][0]["N_margolus_levitin"]),
        "alpha": fmt(t2["alpha"], 3), "alphaErr": fmt(t2["alpha_err"], 3),
        "kaonNats": sci(t3["kaon"]["nats_per_event"]), "kaonEvents": sci(t3["kaon"]["events_for_arrow"]),
        "Bperfect": fmt(t3["B0"]["nats_per_tagged_pair_perfect"], 2), "Btag": fmt(t3["B0"]["nats_per_pair_with_tagging"], 2),
        "Bpairs": fmt(t3["B0"]["pairs_for_arrow_perfect"], 1),
        "pdgN": str(p4["n"]), "pdgMax": fmt(p4["log10_ticks_max"], 0), "pdgLt": fmt(100 * p4["frac_hadrons_ticks_lt2"], 1),
        "ensBeta": fmt(en["beta"], 2),
    }
    if "A_CP" in lh:
        N.update(lhcbA=fmt(lh["A_CP"], 3), lhcbAerr=fmt(lh["A_CP_err_stat"], 3), lhcbN=f"{lh['N_Bplus'] + lh['N_Bminus']:,.0f}".replace(",", "{,}"),
                 lhcbNats=sci(lh["nats_per_decay_global"]), lhcbDecays=f"{lh['decays_for_arrow_global']:,.0f}".replace(",", "{,}"),
                 lhcbDal=fmt(lh["dalitz_sym_kl_nats"], 4), lhcbNull=fmt(lh["dalitz_kl_shuffle_null_mean"], 4),
                 lhcbNullHi=fmt(lh["dalitz_kl_shuffle_null_95"], 4))
    if ao:
        N.update(nEvents=f"{ao['n_selected']:,}".replace(",", "{,}"), nFiles=str(ao["n_files"]), nRuns=str(len(ao["runs"])))
    if on:
        N.update(Nstar=fmt(on["N_star"], 0), chiStar=fmt(on["chi2_eff"], 2), chiStarTwo=fmt(on["chi2_v2"], 2))
    if R.get("E2_c24_sign_change_N"):
        N.update(cSign=fmt(R["E2_c24_sign_change_N"], 0))
    for k, key in (("K0S", "K"), ("Lambda", "L")):
        if k in dd:
            N[f"ctau{key}"] = fmt(dd[k]["ctau_cm"], 2); N[f"ctau{key}err"] = fmt(dd[k]["ctau_err_cm"], 2)
            N[f"NT{key}"] = fmt(dd[k]["N_T_empirical"], 3); N[f"ratio{key}"] = fmt(dd[k]["ratio_to_pdg"], 3)
    if tr:
        N.update(trOwn=fmt(tr["own_ratio"], 1), trPub=fmt(tr["published_ratio"], 1), trDiff=fmt(100 * tr["rel_diff"], 1))
    if pat:
        N.update(patN=str(pat["n_tests"]), patMinP=sci(min(t["p"] for t in pat["tests"])))
        pr = [t for t in pat["tests"] if t["test"] == "prime excess"]
        N.update(primeZ=fmt(pr[0]["z"], 2), primeZtl=fmt(pr[1]["z"], 2))
    return "\n".join(rf"\newcommand{{\n{k}}}{{{v}}}" for k, v in N.items()) + "\n"


def tex_escape(s):
    out = []
    for ch in s:
        out.append({"_": r"\_", "%": r"\%", "~": r"$\sim$", "^": r"\textasciicircum{}", "{": r"\{", "}": r"\}",
                    "\\": "/", "#": r"\#", "&": r"\&"}.get(ch, ch))
    return "".join(out)


def verdict_tex(R):
    from .cern_collisions import verdicts
    V = {v["bar"]: v for v in (R.get("verdicts") or verdicts(R))}
    def vb(k):
        return V[k]["verdict"].split(" ")[0].lower() if k in V else "not tested"
    lines = []
    on = R.get("E1_onset")
    e1 = V.get("E1", {}).get("verdict", "NOT TESTED")
    lines.append(r"\newcommand{\Everdict}{Bar E1 (" + ("$\\chi^2_{\\rm eff}$ at the crossing within 1.5--2.8" ) + "): " + e1.lower() + ".}")
    e2 = V.get("E2")
    lines.append(r"\newcommand{\Etwoclause}{(bar E2, onset within a factor 2 of the $c_2\{4\}<0$ multiplicity: " + (e2["verdict"].lower() + "; " + tex_escape(e2["numbers"]) if e2 else "not tested") + ").}")
    lines.append(r"\newcommand{\Tverdict}{the pre-registered expectation ``neither'' holds.}" if R["T1_time_count"]["verdict"] == "neither"
                 else r"\newcommand{\Tverdict}{the slope falls in the " + R["T1_time_count"]["verdict"] + " band.}")
    lines.append(r"\newcommand{\Talphaverdict}{" + vb("H2a") + "}")
    lines.append(r"\newcommand{\Ttrverdict}{" + vb("H2b") + "}")
    lh = R.get("T3_lhcb", {})
    lines.append(r"\newcommand{\Lhcbsample}{" + (" and MagnetDown" if lh.get("n_files", 1) > 1 else "") + "}")
    lines.append(r"\newcommand{\Lhcbverdict}{" + ("compatible with the published $-0.036\\pm0.008$ (bar H3c: pass)." if lh.get("H3c_pass") else "not compatible with the published $-0.036\\pm0.008$ (bar H3c: fail).") + "}")
    lines.append(r"\newcommand{\Lverdict}{bar H4a " + vb("H4a Lambda") + "}")
    rows = []
    for v in V.values():
        rows.append(tex_escape(v["bar"]) + " & " + tex_escape(v["prediction"]) + " (" + tex_escape(v["numbers"]) + ") & \\textbf{" + tex_escape(v["verdict"]) + "}\\\\")
    lines.append(r"\newcommand{\verdicttable}{" + "\n".join(rows) + "}")
    return "\n".join(lines) + "\n"


def main(res, paper):
    R = json.load(open(res))
    open(os.path.join(paper, "verdicts.tex"), "w").write(verdict_tex(R))
    open(os.path.join(paper, "numbers.tex"), "w").write(numbers(R))
    from .cern_collisions_figs import figures
    figures(R, os.path.join(paper, "figs"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
