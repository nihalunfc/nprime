"""Write numbers.tex and variants.tex for the chakravala paper from `nprime chakravala` output.

usage: python make_numbers.py RESULTS/chakravala.json [FLUCT.json]
"""
import json, sys, os
R = json.load(open(sys.argv[1]))
here = os.path.dirname(os.path.abspath(__file__))
def fmt(x, n=7): return f"{x:.{n}f}"
def big(n): return f"{n:,}".replace(",", "{,}")
P = R["pooled"]
mac = {
  "NumUpto": big(R["upto"]), "NumD": big(R["n_d"]), "NumLone": big(R["L1_holds"]),
  "NumRatio": fmt(P[-1]["C_over_R"]), "NumRatioDiff": f"{P[-1]['C_over_R'] - R['tau']:+.1e}".replace("e-0", "\\times10^{-") + "}",
  "NumGrowC": fmt(P[-1]["growth_per_chak_step"], 4), "NumGrowR": fmt(P[-1]["growth_per_rcf_step"], 4),
  "NumHalf": big(R["count_rho_half"]),
  "NumPone": big(R["bhaskara_primes"]["1"]["n"]), "NumPthree": big(R["bhaskara_primes"]["3"]["n"]),
  "NumPseven": big(R["bhaskara_primes"]["7"]["n"]), "NumPfive": big(R["bhaskara_primes"]["5"]["n"]),
  "NumPfiveEarly": fmt(R["bhaskara_primes"]["5"]["early_fraction"], 4),
  "NumPfiveEarlyPos": fmt(R["bhaskara_primes"]["5"]["early_B_over_steps"], 4),
  "NumBpP": fmt(R["bhaskara_over_pure"]["primes"], 4), "NumBpC": fmt(R["bhaskara_over_pure"]["composites"], 4),
  "NumBrP": fmt(R["bhaskara_over_rcf"]["primes"], 4), "NumBrC": fmt(R["bhaskara_over_rcf"]["composites"], 4),
  "NumGenUpto": big(R["general_compose"]["upto"]), "NumGenAll": fmt(R["general_compose"]["steps_over_rcf_all"], 4),
  "NumGenPure": fmt(R["general_compose"]["steps_over_pure_chakravala"], 4),
  "NumGenMid": fmt(R["general_compose"]["stops_within_one_of_middle"] / R["general_compose"]["n"] * 100, 1),
  "NumSigma": fmt(R["gauss_sigma2"]["sigma2"], 4), "NumSigmaSd": fmt(R["gauss_sigma2"]["sigma2"] ** 0.5, 3),
  "NumGrowPct": f"{(P[-1]['growth_per_rcf_step']/R['levy_rcf']-1)*100:.1f}",
  "NumSigmaDigits": f"{R['gauss_sigma2']['quotients']/1e6:.1f}",
  "NumMCMean": f"{R['gauss_sigma2']['mean_saving_per_quotient']:.5f}",
  "NumFlFirst": f"{R['fluctuations'][0]['sd_over_sqrt_l']:.2f}",
  "NumFlLast": f"{[r for r in R['fluctuations'] if r['n'] > 5000][-1]['sd_over_sqrt_l']:.2f}",
  "NumFlLastL": big([r for r in R['fluctuations'] if r['n'] > 5000][-1]['l_from']),
  "NumBigCheck": big(R["bigint_check"]["upto"]),
}
with open(os.path.join(here, "numbers.tex"), "w") as f:
    for k, v in mac.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
# pooled table
with open(os.path.join(here, "pooled.tex"), "w") as f:
    f.write("\\begin{tabular}{lcccc}\\toprule\n$X$ & $\\sum C/\\sum R$ & minus $\\log_2\\varphi$ & $\\ln\\varepsilon$ per RCF step & $\\ln\\varepsilon$ per chakravala step\\\\\\midrule\n")
    for q in P:
        if q["X"] < 1000: continue
        e = len(str(q["X"])) - 1; lead = q["X"] // 10 ** e
        lab = f"$10^{{{e}}}$" if lead == 1 else f"${lead}\\times10^{{{e}}}$"
        f.write(f"{lab} & {q['C_over_R']:.7f} & {q['C_over_R']-R['tau']:+.2e} & {q['growth_per_rcf_step']:.4f} & {q['growth_per_chak_step']:.4f}\\\\\n")
    f.write("\\midrule\nlimit & $0.6942419$ & & $\\pi^2/(12\\ln2)=1.1866$ & $\\pi^2/(12\\ln\\varphi)=1.7092$\\\\\\bottomrule\n\\end{tabular}\n")
# variants table (start = nearest only, plus floor for rule 0 and 2)
V = [v for v in R["variants"] if v["rule"] != "rcf"]
rcf = [v for v in R["variants"] if v["rule"] == "rcf"][0]
with open(os.path.join(here, "variants.tex"), "w") as f:
    f.write("\\begin{tabular}{p{5.6cm}lcccc}\\toprule\nstep rule & start & $k=1$ & $+(-1)$ & $+(\\pm2)$ & $+(\\pm4)$\\\\\\midrule\n")
    for rule in sorted({v["rule"] for v in V}):
        for start in (0, 1):
            row = [v for v in V if v["rule"] == rule and v["start"] == start]
            name = row[0]["rule_name"].replace("sqrt d", "$\\sqrt d$")
            st = ["nearest", "floor"][start]
            if row[0]["ratio_all"] is None:
                f.write(f"{name} & {st} & \\multicolumn{{4}}{{c}}{{does not terminate for {row[0]['nonterminating']} of the $d$}}\\\\\n"); continue
            nt = f" ({row[0]['nonterminating']} $d$ never stop)" if row[0]["nonterminating"] else ""
            f.write(f"{name}{nt} & {st} & " + " & ".join(f"{r['ratio_all']:.4f}" for r in row) + "\\\\\n")
    f.write("\\midrule\n")
    f.write("regular continued fraction, same stop rules & floor & " + " & ".join(f"{v['ratio_all']:.4f}" for v in rcf["stops"].values()) + "\\\\\\bottomrule\n\\end{tabular}\n")
print("ok", len(mac))
