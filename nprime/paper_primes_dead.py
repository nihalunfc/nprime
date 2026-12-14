"""Paper inputs for study PD: numbers.tex, predictions.tex and figures.

    python -m nprime.paper_primes_dead RESULTS.json docs/paper/primes-dead
"""
from __future__ import annotations

import json
import math
import os
import sys

from .primes_dead_figs import make as make_figs

LABELS = {
    "S1": "Density = Mertens $\\times e^{\\gamma}(\\omega+\\omega'/\\ln z)$ within 1\\%; first 1\\% deviation at $2\\le u\\le4$; $e^{\\gamma}/2$ at $u=2$",
    "S2": "Clock ratio 1 at $z=2$, non-increasing, never below $e^{\\gamma-1}$, ends in $[0.69,0.73]$",
    "S3": "Pair ratio = truncated singular series within 2\\% ($z\\le10^4$); primes = HL within 3\\%",
    "S3b": "$S_z(h)/S(h)>0.99$ for $z\\ge100$",
    "S4": "Gap-law deficit maximal at $z\\le13$, ends in $[0.050,0.065]$ nats",
    "S5a": "One-nat block length $k^*(5)\\le3$ and $k^*(z)$ non-decreasing",
    "S5b": "Primes fail one nat at $k=8$ in both codings",
    "S5c": "$C_8(z)$ non-increasing for $z\\ge7$ (mod-6 coding)",
    "S5d": "Primes' extrapolated one-nat block length $>50$ gaps",
    "R1": "Real windows always legal; shuffled windows illegal $\\ge99\\%$ at $k=16$",
    "R2": "Median pin time within 20\\% of the coupon collector ($q=5..97$)",
    "R3": "Horizon $q^*(k)$ within a factor 1.5 of $k/\\ln k$",
    "R4": "History share rises, $F(512)\\in[0.80,0.91]$, log law within 0.05",
    "M1": "Only fixed-phase agents give legal windows",
    "M2": "Granville within $\\times2$ of primes in mod-6 MI; coin models and Hawkins null",
}


def f(x, d=3):
    return f"{x:.{d}f}"


def make(results, out):
    os.makedirs(out, exist_ok=True)
    R = json.load(open(results))
    make_figs(results, os.path.join(out, "figs"))
    S, P = R["S"], R["predictions"]
    last = S[-1]
    X = last["explore"]
    z3 = next(r for r in S if r["z"] == 3)
    h = {r["k"]: r for r in R["R"]["history"]}
    hz = {r["k"]: r for r in R["R"]["horizon"]}
    M = R["M"]
    mean = lambda n, k: sum(r[k] for r in M[n]) / len(M[n])
    nums = dict(
        PDxzero=f"10^{{{round(math.log10(R['x0']))}}}", PDW=f"{R['W']/1e8:.0f}\\times10^{{8}}",
        PDnprimes=f"{last['n_surv']:,}".replace(",", "{,}"), PDzfinal=f"{last['z']:,}".replace(",", "{,}"),
        PDfinalratio=f(last["density_ratio"], 4), PDmaxdevplain=f(100 * P["S1"]["max_dev_plain_e_gamma_omega"], 2),
        PDmaxdevreg=f(100 * P["S1"]["max_dev_registered_formula"], 1), PDfirstu=f(P["S1"]["first_u_over_1pct"], 2),
        PDrfinal=f(last["clock_r"], 4), PDdefmax=f(z3["deficit"], 4), PDdeffinal=f(last["deficit"], 4),
        PDpairdevz=f(100 * P["S3"]["max_dev_truncated"], 2), PDpairdevHL=f(100 * P["S3"]["max_dev_primes_vs_HL"], 2),
        PDCeightmodsix=f(last["C_mod6"][-1]["C"], 2), PDCeightter=f(last["C_tercile"][-1]["C"], 4),
        PDkstar=f"{last['kstar_mod6']['k_star']}",
        PDagentshufeight=f(X["gap_mod3_agent_shuffled"][-1], 3), PDiideight=f(X["iid_agent_theory"][-1], 3),
        PDrealeight=f(X["gap_mod3_real"][-1], 3), PDgenuineeight=f(X["genuine"][-1], 3),
        PDresmodsixeight=f(X["residue_mod6"][-1], 4), PDresthirtyfour=f(X["residue_mod30"][-1], 3),
        PDresthirtytwo=f(X["residue_mod30"][1], 3),
        PDshufillfour=f(100 * R["R"]["legality"]["4"]["shuffled_illegal"], 0),
        PDshufillsixteen=f(100 * R["R"]["legality"]["16"]["shuffled_illegal"], 1),
        PDpinmin=f(P["R2"]["min_ratio"], 2), PDpinmax=f(P["R2"]["max_ratio"], 2),
        PDFeight=f(h[8]["F"], 3), PDFfive=f(h[512]["F"], 3), PDqstarfive=f"{hz[512]['q_star']}",
        PDqstarsixtyfour=f"{hz[64]['q_star']}", PDFgap=f(P["R4"]["max_theory_gap"], 2),
        PDMIprimes=f(mean("primes", "I_excess"), 4), PDMIgran=f(mean("granville13", "I_excess"), 4),
        PDMIcramer=f(mean("cramer", "I_excess"), 5), PDMIhawk=f(mean("hawkins", "I_excess"), 5),
        PDpassed=str(P["_summary"]["passed"]), PDtotal=str(P["_summary"]["total"]),
    )
    with open(os.path.join(out, "numbers.tex"), "w") as fh:
        for k, v in nums.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    with open(os.path.join(out, "predictions.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lp{11.4cm}l}\\toprule\n& Prediction (registered before the run) & Result\\\\\\midrule\n")
        for k, lab in LABELS.items():
            v = P[k]
            fh.write(f"{k} & {lab} & {'pass' if v['passed'] else '\\textbf{miss}'}\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n")
    return nums


if __name__ == "__main__":
    print(make(sys.argv[1], sys.argv[2]))
