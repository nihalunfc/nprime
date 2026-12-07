"""Numbers and figures for the B1 paper (docs/paper/bose-saha). Reads bosesaha.json + the figure PNGs."""
from __future__ import annotations

import json
import math
import os
import shutil


def run(results="bosesaha", out="docs/paper/bose-saha"):
    R = json.load(open(os.path.join(results, "bosesaha.json")))
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    for f in R.get("figures", []):
        shutil.copy(os.path.join(results, f), os.path.join(out, "figs", f))
    X = max(R["runs"], key=int)
    r = R["runs"][X]
    x = int(X)
    def maxerr(rows):
        return max(abs(row[f"nu{p}"] / row[f"nu{p}_theory"] - 1) for row in rows for p in (3, 5, 7))
    # core of the condensed phase: well past the transition, with at least 20,000 integers per k
    deep = [row for row in r["B2"] if "nu3_theory" in row and row["k"] >= r["two_L"] + 9 and row["N"] >= 20000]
    wide = [row for row in r["B2"] if "nu3_theory" in row and row["k"] >= r["two_L"] + 7 and row["N"] >= 5000]
    err, werr = maxerr(deep), maxerr(wide)
    kmin, kmax = deep[0]["k"], deep[-1]["k"]
    tot = sum(r["N_k"])
    s = R["saha"]
    ex = int(math.floor(math.log10(x) + 1e-9))
    m = {
        "numX": f"{x / 10**ex:g}\\times10^{{{ex}}}" if x != 10**ex else f"10^{{{ex}}}",
        "numL": f"{r['L']:.3f}", "numtwoL": f"{r['two_L']:.2f}", "numc": f"{r['c_fit']:.2f}",
        "numdeepkmin": str(kmin), "numdeepkmax": str(kmax), "numdeeperr": f"{100 * err:.1f}", "numwideerr": f"{100 * werr:.1f}",
        "numwidekmin": str(wide[0]["k"]), "numwidekmax": str(wide[-1]["k"]),
        "numtimeX": f"{R.get('timing_compute_s', R['timing']).get(X, 0):.0f}",
        "numTone": f"{s['T1_IE1_primeZ']['p_two_sided']:.2f}", "numToneN": str(s['T1_IE1_primeZ']['n']),
        "numTtwoNe": f"{s['T2_electron_count_prime']['p_two_sided']:.3f}",
        "numTtwoZ": f"{s['T2_Z_prime']['p_two_sided']:.2f}",
        "numTtwob": f"{s['T2b_electron_count_prime_no_alkali']['p_two_sided']:.2f}",
        "numTtwobDiff": f"{s['T2b_electron_count_prime_no_alkali']['diff']:.4f}",
        "numTtwoNeDiff": f"{s['T2_electron_count_prime']['diff']:.3f}",
        "numBenchi": f"{s['T4_benford']['chi2']:.1f}", "numBenp": f"{s['T4_benford']['p']:.2f}",
        "numNenergies": str(s['T4_benford']['n']),
        "numshellstates": f"{R['shell']['states']:,}".replace(",", "{,}"),
        "numbetatwo": f"{R['shell']['loglog_fit']['two_term']['beta']:.2f}",
        "numbetafour": f"{R['shell']['loglog_fit']['with_next_order']['beta']:.2f}",
        "numBratio": f"{R['shell']['A_at'][-1]['B_ratio']:.2f}",
    }
    with open(os.path.join(out, "numbers.tex"), "w") as fh:
        for k, v in m.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    # table of the condensed phase
    rows = [row for row in r["B2"] if "nu3_theory" in row and row["N"] >= 300]
    with open(os.path.join(out, "table.tex"), "w") as fh:
        fh.write("\\begin{tabular}{rrrcccccc}\\toprule\n$k$ & $N_k(x)$ & $Y=x/2^k$ & $\\langle\\nu_3\\rangle$ & theory & "
                 "$\\langle\\nu_5\\rangle$ & theory & $\\langle\\nu_7\\rangle$ & theory\\\\\\midrule\n")
        for row in rows:
            fh.write(f"{row['k']} & {row['N']:,} & {row['Y']:.3g} & {row['nu3']:.3f} & {row['nu3_theory']:.3f} & "
                     f"{row['nu5']:.3f} & {row['nu5_theory']:.3f} & {row['nu7']:.3f} & {row['nu7_theory']:.3f}\\\\\n".replace(",", "{,}"))
        fh.write("\\bottomrule\\end{tabular}\n")
    return m
